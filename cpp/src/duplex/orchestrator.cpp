#include "duplex/orchestrator.h"
#include "server/events_json.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>

namespace rwkv_duplex {

namespace {

constexpr int kTokAudioStart = 65530;
constexpr int kTokAudioEnd = 65531;
constexpr int kTokIncomplete = 65532;
constexpr int kTokIgnore = 65533;
constexpr int kTokResponse = 65534;
constexpr int kTokNewline = 11;          // RWKV World vocab "\n"
constexpr int kTokSpace = 33;            // RWKV World vocab " "
constexpr int kTokDoubleNewline = 261;   // RWKV World vocab "\n\n"
constexpr int kTokRwkvUser = 24281;      // RWKV World vocab "User"
constexpr int kTokRwkvSystem = 40812;    // RWKV World vocab "System"

// Official BlinkDL RWKV-7 G1/World multi-turn QA format (RWKV7-G1x-templates.txt):
//   "System: xxx\n\nUser: xxx\n\nAssistant: xxx\n\nUser: xxx\n\nAssistant:"
// Rules:
//   1) Strictly NO trailing space after `Assistant:` (the model generates leading token 33 ' ' itself).
//   2) No `<think>\n</think>\n` injected into multi-turn RNN state (prevents token-261 split & state drift).
constexpr const char* kAssistantOpenPrefix = "\n\nAssistant:";

std::string trim_copy(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  size_t b = s.size();
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return s.substr(a, b - a);
}

std::string ltrim_ws(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  return s.substr(a);
}

// Strip complete `<think>...</think>` blocks and any in-progress `<think>...` tail
// so spontaneous G1 thinking never leaks into UI subtitles or triggers premature EOT.
std::string strip_think_blocks_for_display(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t open = raw.find("<think>", pos);
    if (open == std::string::npos) {
      out.append(raw, pos, raw.size() - pos);
      break;
    }
    out.append(raw, pos, open - pos);
    const size_t close = raw.find("</think>", open + 7);
    if (close == std::string::npos) {
      break;  // Still inside an unclosed <think> block
    }
    pos = close + 8;
  }
  size_t stray = 0;
  while ((stray = out.find("</think>", stray)) != std::string::npos) {
    out.erase(stray, 8);
  }
  return out;
}

// Official BlinkDL clean_txt(): normalize CRLF -> LF, collapse >=2 newlines to single '\n', strip edges.
std::string clean_rwkv_text(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  bool prev_nl = false;
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    if (c == '\r') {
      if (i + 1 < s.size() && s[i + 1] == '\n') continue;
      c = '\n';
    }
    if (c == '\n') {
      if (!prev_nl) out.push_back('\n');
      prev_nl = true;
    } else {
      out.push_back(c);
      prev_nl = false;
    }
  }
  return trim_copy(out);
}

std::string format_system_prefix(const std::string& sys_prompt) {
  std::string clean = clean_rwkv_text(sys_prompt);
  if (clean.empty()) return {};
  return "System: " + clean;
}

std::string format_user_only(
    const std::string& user_text, bool has_prior_context, const std::string& prior_ctx = "") {
  std::string clean = clean_rwkv_text(user_text);
  if (!has_prior_context) {
    return "User: " + clean;
  }
  // Ensure exact "\n\n" role separator without ever stacking 3+ newlines if prior state ended in '\n'
  if (prior_ctx.size() >= 2 && prior_ctx.compare(prior_ctx.size() - 2, 2, "\n\n") == 0) {
    return "User: " + clean;
  }
  if (!prior_ctx.empty() && prior_ctx.back() == '\n') {
    return "\nUser: " + clean;
  }
  return "\n\nUser: " + clean;
}

std::string format_user_continuation(const std::string& user_text) {
  return "\n" + clean_rwkv_text(user_text);
}

// Check if byte string ends with an incomplete UTF-8 multi-byte character
bool is_incomplete_utf8(const std::string& s) {
  if (s.empty()) return false;
  // Walk back at most 3 bytes from the end to find the leading byte of the last char
  size_t n = s.size();
  size_t check = std::min<size_t>(n, 4);
  for (size_t back = 1; back <= check; ++back) {
    unsigned char b = static_cast<unsigned char>(s[n - back]);
    if ((b & 0xC0) == 0x80) continue;  // continuation byte
    size_t expected = 1;
    if ((b & 0x80) == 0x00) expected = 1;
    else if ((b & 0xE0) == 0xC0) expected = 2;
    else if ((b & 0xF0) == 0xE0) expected = 3;
    else if ((b & 0xF8) == 0xF0) expected = 4;
    else return false;  // invalid lead byte
    return back < expected;
  }
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// NullAudioOutputSink
// ---------------------------------------------------------------------------

std::pair<double, double> NullAudioOutputSink::enqueue_audio(
    const float* /*pcm_f32*/, size_t n, int sample_rate, int turn_id, int snapshot_id) {
  std::lock_guard<std::mutex> lk(mu_);
  double dur_ms = (sample_rate > 0) ? (static_cast<double>(n) / static_cast<double>(sample_rate)) * 1000.0 : 0.0;
  double start = pts_ms_;
  double end = start + dur_ms;
  pts_ms_ = end;
  chunks_.push_back({turn_id, snapshot_id, start, end, n, sample_rate});
  return {start, end};
}

void NullAudioOutputSink::flush(int turn_id, const std::string& reason) {
  std::lock_guard<std::mutex> lk(mu_);
  playing_ = false;
  flushes_.emplace_back(turn_id, reason);
}

double NullAudioOutputSink::get_sent_pts_ms() const {
  std::lock_guard<std::mutex> lk(mu_);
  return pts_ms_;
}

bool NullAudioOutputSink::is_playing() const {
  std::lock_guard<std::mutex> lk(mu_);
  return playing_;
}

void NullAudioOutputSink::set_playing(bool playing) {
  std::lock_guard<std::mutex> lk(mu_);
  playing_ = playing;
}

std::vector<NullAudioOutputSink::EnqueuedChunk> NullAudioOutputSink::chunks() const {
  std::lock_guard<std::mutex> lk(mu_);
  return chunks_;
}

std::vector<std::pair<int, std::string>> NullAudioOutputSink::flushes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return flushes_;
}

// ---------------------------------------------------------------------------
// DuplexOrchestrator
// ---------------------------------------------------------------------------

double DuplexOrchestrator::steady_now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

DuplexOrchestrator::DuplexOrchestrator(
    const AppConfig& config,
    const RwkvEngine& engine,
    std::unique_ptr<VadEngine> vad,
    std::unique_ptr<TtsBackend> tts,
    AudioOutputSink& audio_sink,
    TelemetryCallback emit_json_cb,
    std::shared_ptr<SenseVoiceFrontend> audio_frontend,
    std::shared_ptr<ControlHead> ctrl_head,
    const std::filesystem::path& ctrl_init_state_pth)
    : cfg_(config),
      engine_(engine),
      vad_(std::move(vad)),
      tts_(std::shared_ptr<TtsBackend>(std::move(tts))),
      sink_(audio_sink),
      emit_(std::move(emit_json_cb)),
      ring_(engine, config.duplex.ring_buffer_capacity),
      pid_gate_(config.duplex.pid_gate, 20.0),
      arbitrator_(config.duplex.turn_taking),
      fsm_([this](const TransitionRecord& rec) { handle_fsm_transition(rec); }),
      frontend_(std::move(audio_frontend)),
      ctrl_head_(std::move(ctrl_head)) {
  recent_pre_roll_samples_ = static_cast<size_t>(std::llround(
      std::max(0.0, cfg_.duplex.pid_gate.pre_roll_ms) *
      static_cast<double>(std::max(8000, cfg_.speech.sample_rate_in)) / 1000.0));

  // Start dedicated GPU worker thread
  gpu_thread_ = std::thread([this]() { gpu_worker_loop(); });

  l2_hybrid_ = (cfg_.duplex.phase == 2 && frontend_ != nullptr);
  run_gpu([&]() {
    state_ = engine_.create_state();
    if (l2_hybrid_) {
      l2_ctrl_state_ = engine_.create_state();
      if (!ctrl_init_state_pth.empty() && std::filesystem::exists(ctrl_init_state_pth)) {
        l2_ctrl_init_state_ = engine_.load_state_pth(ctrl_init_state_pth);
      }
      if (!is_l2_plugin()) {
        // Only L2-Hybrid (vocab control mode) wraps audio slices in <|a_start|> / <|a_end|>.
        // Skipping this in L2-Plugin / Native Audio-In avoids lazily allocating a second
        // 320 MiB raw_emb_f16 table on GPU inside RWKV-Infer4CUDA.
        a_start_embed_f16_ = engine_.lookup_raw_embeds_f16({kTokAudioStart});
        a_end_embed_f16_ = engine_.lookup_raw_embeds_f16({kTokAudioEnd});
      }
      reset_l2_ctrl_state_gpu();
    }
  });
}

DuplexOrchestrator::~DuplexOrchestrator() {
  close();
}

void DuplexOrchestrator::gpu_worker_loop() {
  while (true) {
    std::function<void()> task;
    {
      std::unique_lock<std::mutex> lk(gpu_mu_);
      gpu_cv_.wait(lk, [&]() { return gpu_stop_ || !gpu_tasks_.empty(); });
      if (gpu_stop_ && gpu_tasks_.empty()) break;
      task = std::move(gpu_tasks_.front());
      gpu_tasks_.pop_front();
    }
    task();
  }
}

void DuplexOrchestrator::initialize() {
  run_gpu([this]() { prefill_system_gpu(); });
  if (auto t = get_tts()) t->warmup_async();
  emit_session_info();
}

void DuplexOrchestrator::set_tts_backend(std::shared_ptr<TtsBackend> new_tts) {
  if (!new_tts) return;
  std::lock_guard<std::recursive_mutex> op_lk(turn_op_mu_);
  cancel_active_turn("switch_tts_backend");
  {
    std::lock_guard<std::mutex> lk(tts_mu_);
    tts_ = std::move(new_tts);
  }
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    if (fsm_.state() == DuplexState::SPEAKING || fsm_.state() == DuplexState::ARBITRATING ||
        fsm_.state() == DuplexState::ROLLING_BACK) {
      fsm_.transition(DuplexState::IDLE, "switch_tts_backend");
    }
  }
  if (auto t = get_tts()) t->warmup_async();
  emit_session_info();
}

void DuplexOrchestrator::prefill_system_gpu() {
  engine_.reset_state(*state_);
  ring_.clear();
  std::string sys_text = format_system_prefix(cfg_.duplex.system_prompt);
  if (!sys_text.empty()) {
    auto ids = engine_.encode(sys_text);
    engine_.forward_prefill(*state_, ids, cfg_.rwkv.prefill_chunk_size);
    has_system_prefilled_ = true;
  } else {
    has_system_prefilled_ = false;
  }
  const int elapsed = engine_.get_elapsed(*state_);
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    rwkv_context_ = sys_text;
    rwkv_elapsed_tokens_ = elapsed;
  }
  ring_.capture(*state_, 0, elapsed, "", true, false, sys_text);
}

void DuplexOrchestrator::reset_l2_ctrl_state_gpu() {
  if (!l2_ctrl_state_) return;
  // Invariant: always reset_state before copy_state_d2d to avoid incompatible adapter state
  engine_.reset_state(*l2_ctrl_state_);
  if (l2_ctrl_init_state_) {
    engine_.copy_state_d2d(*l2_ctrl_init_state_, *l2_ctrl_state_);
  }
  if (frontend_) {
    frontend_->reset();
  }
}

void DuplexOrchestrator::emit_json(const std::string& payload) {
  if (emit_ && !payload.empty()) {
    emit_(payload);
  }
}

void DuplexOrchestrator::emit_session_info() {
  auto info = engine_.info();
  bool has_sv_ctc = (frontend_ != nullptr && frontend_->has_ctc_asr());
  bool has_native_audio = is_native_audio_in();
  std::string asr_label = has_native_audio
                              ? "SenseVoiceSmall -> NativeAudioAdapter (Zero-ASR Audio-In)"
                              : ((l2_hybrid_ && has_sv_ctc)
                                     ? "SenseVoiceSmall-CTC-ONNX (Local C++)"
                                     : "Browser/Injected-ASR");
  std::string backend_label = engine_.name();
  if (has_native_audio && is_l2_plugin()) {
    backend_label += " [NativeAudio + L2-Plugin C++]";
  } else if (has_native_audio) {
    backend_label += " [NativeAudio C++]";
  } else if (is_l2_plugin()) {
    backend_label += " [L2-Plugin C++]";
  } else if (l2_hybrid_) {
    backend_label += " [L2-Hybrid C++]";
  } else {
    backend_label += " [C++]";
  }
  auto cur_tts = get_tts();
  emit_json(make_session_info_json(
      backend_label,
      info.vocab_size,
      info.hidden_size,
      info.num_layers,
      ring_.bytes_per_slot(),
      vad_ ? vad_->name() : "None",
      asr_label,
      cur_tts ? cur_tts->name() : "None",
      pid_gate_.enabled(),
      cfg_.duplex.timeslice_ms,
      cfg_.duplex.turn_taking.nearfield_rms_threshold));

  std::string ctx_copy;
  int tok_cnt = 0;
  int tid = 0;
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    ctx_copy = rwkv_context_;
    tok_cnt = rwkv_elapsed_tokens_;
    tid = turn_counter_;
  }
  emit_json(make_context_snapshot_json(tid, tok_cnt, ctx_copy, "session_info"));
}

void DuplexOrchestrator::handle_fsm_transition(const TransitionRecord& rec) {
  emit_json(make_state_transition_json(
      duplex_state_str(rec.prev_state),
      duplex_state_str(rec.new_state),
      rec.reason,
      pid_gate_.frozen(),
      pid_gate_.skipped_silence_frames()));
}

DuplexState DuplexOrchestrator::fsm_state() const {
  std::lock_guard<std::mutex> lk(ctrl_mu_);
  return fsm_.state();
}

void DuplexOrchestrator::update_client_played_ms(double played_ms) {
  std::lock_guard<std::mutex> lk(played_mu_);
  client_played_ms_ = played_ms;
  client_played_updated_ms_ = steady_now_ms();
}

void DuplexOrchestrator::update_client_buffer_ms(double buffer_ms) {
  if (!std::isfinite(buffer_ms)) return;
  std::lock_guard<std::mutex> lk(played_mu_);
  client_buffer_ms_ = std::clamp(buffer_ms, 0.0, 400.0);
  client_buffer_updated_ms_ = steady_now_ms();
}

double DuplexOrchestrator::get_effective_played_ms() const {
  double sent_pts = sink_.get_sent_pts_ms();
  double jitter = cfg_.duplex.turn_taking.playback_jitter_compensation_ms;
  double now = steady_now_ms();
  std::lock_guard<std::mutex> lk(played_mu_);
  if (client_played_ms_.has_value() && (now - client_played_updated_ms_) < 500.0) {
    return std::min(sent_pts, std::max(0.0, *client_played_ms_));
  }
  if (client_buffer_ms_.has_value() && (now - client_buffer_updated_ms_) < 500.0) {
    jitter = *client_buffer_ms_;
  }
  const double idle_ms = std::max(0.0, sink_.get_idle_since_last_audio_ms());
  const double effective_jitter = std::max(0.0, jitter - idle_ms);
  return std::max(0.0, sent_pts - effective_jitter);
}

void DuplexOrchestrator::set_pid_gate_enabled(bool enabled) {
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    pid_gate_.set_enabled(enabled);
  }
  emit_session_info();
}

void DuplexOrchestrator::set_nearfield_rms_threshold(float threshold) {
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    cfg_.duplex.turn_taking.nearfield_rms_threshold = std::clamp(threshold, 0.0f, 0.25f);
  }
  emit_session_info();
}

void DuplexOrchestrator::clear_browser_partial_state() {
  browser_partial_text_.clear();
  browser_partial_updated_ms_ = 0.0;
  browser_listening_started_ms_ = 0.0;
}

bool DuplexOrchestrator::has_recent_nearfield_speech(double now_ms, double window_ms) const {
  if (audio_frames_received_ == 0) return true;
  return (now_ms - last_nearfield_speech_ms_) <= window_ms;
}

void DuplexOrchestrator::reset_session() {
  std::lock_guard<std::recursive_mutex> op_lk(turn_op_mu_);
  cancel_active_turn("session_reset");
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    if (vad_) vad_->reset();
    pid_gate_.reset();
    pending_interrupted_prefix_ = false;
    pending_pre_assistant_continuation_ = false;
    turn_counter_ = 0;
    session_epoch_ += 1;
    last_assistant_opening_tokens_.clear();
    clear_browser_partial_state();
    l2_pcm_buf_.clear();
    l2_utt_pcm_.clear();
    l2_overlap_pcm_.clear();
    recent_pcm_16k_.clear();
    l2_overlap_silence_ms_ = 0.0;
    l2_overlap_inc_slices_ = 0;
    l2_speech_slices_ = 0;
    l2_post_silence_slices_ = 0;
    l2_partial_counter_ = 0;
    l2_user_spoke_in_turn_ = false;
    l2_browser_caption_.clear();
    l2_user_bubble_turn_id_.reset();
  }
  {
    std::lock_guard<std::mutex> lk(played_mu_);
    client_played_ms_.reset();
    client_buffer_ms_.reset();
  }
  run_gpu([this]() {
    prefill_system_gpu();
    if (l2_hybrid_) reset_l2_ctrl_state_gpu();
  });
  std::string ctx_copy;
  int tok_cnt = 0;
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    fsm_.reset();
    ctx_copy = rwkv_context_;
    tok_cnt = rwkv_elapsed_tokens_;
  }
  emit_json(make_context_snapshot_json(0, tok_cnt, ctx_copy, "session_reset"));
}

// ---------------------------------------------------------------------------
// L2-Plugin / L2-Hybrid 360ms Control Step
// ---------------------------------------------------------------------------

DuplexOrchestrator::L2StepDecision DuplexOrchestrator::step_l2_control_slice(
    const float* pcm_slice, size_t n, bool assistant_speaking, bool allow_new_response) {
  L2StepDecision dec;
  if (!frontend_ || !l2_ctrl_state_) return dec;

  const double t0 = steady_now_ms();
  auto audio_embeds = frontend_->encode_timeslice_f16(pcm_slice, n);
  const double t1 = steady_now_ms();
  dec.frontend_ms = t1 - t0;

  const int rwkv_dim = frontend_->rwkv_dim();
  const int n_audio_toks = static_cast<int>(audio_embeds.size()) / rwkv_dim;

  const double t2 = steady_now_ms();
  std::array<float, 3> logits{0.0f, 0.0f, 0.0f};
  const bool use_plugin = (ctrl_head_ && ctrl_head_->loaded());
  if (use_plugin) {
    // L2-Plugin: feed strictly 3 audio embeddings directly -> post-ln_out hidden -> 15 KB ctrl_head
    auto hidden = run_gpu([&]() {
      return engine_.forward_embeds_hidden_f16(*l2_ctrl_state_, audio_embeds.data(), n_audio_toks, true);
    });
    logits = ctrl_head_->predict(hidden.data());
  } else {
    // L2-Hybrid (merged LoRA): feed 5 embeds [<|a_start|>, a0, a1, a2, <|a_end|>] -> vocab control logits
    const int seq_len = 1 + n_audio_toks + 1;
    std::vector<uint16_t> seq_embeds;
    seq_embeds.reserve(static_cast<size_t>(seq_len) * static_cast<size_t>(rwkv_dim));
    seq_embeds.insert(seq_embeds.end(), a_start_embed_f16_.begin(), a_start_embed_f16_.end());
    seq_embeds.insert(seq_embeds.end(), audio_embeds.begin(), audio_embeds.end());
    seq_embeds.insert(seq_embeds.end(), a_end_embed_f16_.begin(), a_end_embed_f16_.end());

    auto v = run_gpu([&]() {
      engine_.forward_embeds_f16(*l2_ctrl_state_, seq_embeds.data(), seq_len, true);
      return engine_.get_token_logits_f32(*l2_ctrl_state_, {kTokIncomplete, kTokIgnore, kTokResponse});
    });
    if (v.size() >= 3) logits = {v[0], v[1], v[2]};
  }

  dec.token = ControlHead::arbitrate(logits, cfg_.duplex.phase2_response_threshold, dec.probs);
  if (!assistant_speaking && !allow_new_response && dec.token == ControlToken::Response) {
    dec.token = ControlToken::Ignore;
  }
  if (!use_plugin) {
    const int ctrl_id = (dec.token == ControlToken::Response)
                            ? kTokResponse
                            : ((dec.token == ControlToken::Ignore) ? kTokIgnore : kTokIncomplete);
    run_gpu([&]() { engine_.forward_decode(*l2_ctrl_state_, ctrl_id); });
  }
  dec.rwkv_ms = steady_now_ms() - t2;
  return dec;
}

// ---------------------------------------------------------------------------
// Real-Time 20ms Audio Frame Loop
// ---------------------------------------------------------------------------

void DuplexOrchestrator::process_audio_frame(const float* pcm_16k_f32, size_t n, int sample_rate) {
  if (closed_.load() || n == 0 || !pcm_16k_f32) return;

  const double frame_ms = (static_cast<double>(n) / static_cast<double>(sample_rate)) * 1000.0;
  const double now = steady_now_ms();

  VadResult vad_res = vad_ ? vad_->process_frame(pcm_16k_f32, n, sample_rate) : VadResult{};
  GateDecision gate_res;
  bool is_nearfield_speech = false;
  bool emit_vad = false;
  DuplexState cur_state = DuplexState::IDLE;

  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    audio_frames_received_ += 1;
    const float nf_thresh = cfg_.duplex.turn_taking.nearfield_rms_threshold;
    is_nearfield_speech = (vad_res.is_speech && vad_res.rms >= nf_thresh);
    if (is_nearfield_speech) {
      last_nearfield_speech_ms_ = now;
      nearfield_silence_ms_ = 0.0;
    } else {
      nearfield_silence_ms_ += frame_ms;
    }

    cur_state = fsm_.state();
    bool assistant_speaking = (cur_state == DuplexState::SPEAKING || cur_state == DuplexState::ARBITRATING);
    gate_res = pid_gate_.update(pcm_16k_f32, n, is_nearfield_speech, assistant_speaking);

    if (now - last_vad_emit_ms_ >= 200.0) {
      last_vad_emit_ms_ = now;
      emit_vad = true;
    }

    if (!gate_res.should_step_rwkv && cur_state == DuplexState::IDLE) {
      // Keep continuous rolling pre-roll updated even during frozen silence!
      recent_pcm_16k_.insert(recent_pcm_16k_.end(), pcm_16k_f32, pcm_16k_f32 + n);
      while (recent_pcm_16k_.size() > recent_pre_roll_samples_) recent_pcm_16k_.pop_front();
      if (emit_vad) {
        emit_json(make_vad_telemetry_json(
            is_nearfield_speech, vad_res.prob, vad_res.rms,
            gate_res.frozen, gate_res.silence_ms, gate_res.skipped_silence_frames));
      }
      return;
    }
  }

  if (emit_vad) {
    emit_json(make_vad_telemetry_json(
        is_nearfield_speech, vad_res.prob, vad_res.rms,
        gate_res.frozen, gate_res.silence_ms, gate_res.skipped_silence_frames));
  }

  // Grab the continuous rolling pre-roll BEFORE appending the current frame so speech onset
  // NEVER loses its initial consonant ("不", "分", "停") in either IDLE or SPEAKING!
  std::vector<float> rolling_pre_roll;
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    rolling_pre_roll.assign(recent_pcm_16k_.begin(), recent_pcm_16k_.end());
    recent_pcm_16k_.insert(recent_pcm_16k_.end(), pcm_16k_f32, pcm_16k_f32 + n);
    while (recent_pcm_16k_.size() > recent_pre_roll_samples_) recent_pcm_16k_.pop_front();
  }

  // Phase 2 L2-Hybrid / L2-Plugin path
  if (l2_hybrid_) {
    process_phase2_hybrid_audio_frame(
        pcm_16k_f32, n, frame_ms, now, vad_res.prob, vad_res.rms,
        is_nearfield_speech, rolling_pre_roll);
    return;
  }

  // Phase 1 Browser ASR auto-endpointing & playback completion check
  std::shared_ptr<TurnContext> finished_turn;
  std::optional<std::string> pending_browser_turn;
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    if (fsm_.state() == DuplexState::SPEAKING && active_turn_ != nullptr &&
        active_turn_->gen_done.load() && active_turn_->tts_done.load() && !sink_.is_playing()) {
      active_turn_->completed.store(true);
      finished_turn = std::move(active_turn_);
      fsm_.transition(DuplexState::IDLE, "playback_completed");
    } else if (fsm_.state() == DuplexState::LISTENING) {
      pending_browser_turn = check_browser_listening_endpoint(now);
    }
  }
  if (finished_turn) {
    if (finished_turn->gen_thread.joinable()) finished_turn->gen_thread.join();
    if (finished_turn->tts_thread.joinable()) finished_turn->tts_thread.join();
    if (finished_turn->progress_thread.joinable()) finished_turn->progress_thread.join();
  }
  if (pending_browser_turn.has_value()) {
    trigger_assistant_turn(*pending_browser_turn);
  }
}

void DuplexOrchestrator::process_phase2_hybrid_audio_frame(
    const float* pcm_16k,
    size_t n,
    double frame_ms,
    double now_ms,
    float vad_prob,
    float vad_rms,
    bool is_nearfield_speech,
    const std::vector<float>& pre_roll_pcm) {
  const auto tt = cfg_.duplex.turn_taking;
  const size_t slice_samples = static_cast<size_t>(std::llround(16000.0 * cfg_.duplex.timeslice_ms / 1000.0));
  const size_t max_utt_samples =
      static_cast<size_t>(std::llround(16000.0 * std::max(12.0, tt.max_listening_ms / 1000.0)));

  DuplexState st = fsm_state();

  // 1. IDLE: remain silent until near-field user speech begins
  if (st == DuplexState::IDLE) {
    if (!is_nearfield_speech) return;
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    l2_user_spoke_in_turn_ = true;
    l2_speech_slices_ = 0;
    l2_post_silence_slices_ = 0;
    l2_partial_counter_ = 0;
    l2_browser_caption_.clear();
    l2_pcm_buf_.clear();
    if (!pre_roll_pcm.empty()) {
      l2_pcm_buf_.insert(l2_pcm_buf_.end(), pre_roll_pcm.begin(), pre_roll_pcm.end());
    }
    l2_pcm_buf_.insert(l2_pcm_buf_.end(), pcm_16k, pcm_16k + n);
    l2_utt_pcm_ = l2_pcm_buf_;
    fsm_.transition(DuplexState::LISTENING, "l2_user_speech");
    if (auto t = get_tts()) t->warmup_async();
    return;
  }

  // 2. LISTENING: stream 360ms slices through L2 control brain + live SenseVoice 4-header CTC
  if (st == DuplexState::LISTENING) {
    std::vector<std::vector<float>> ready_slices;
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      l2_pcm_buf_.insert(l2_pcm_buf_.end(), pcm_16k, pcm_16k + n);
      // Only append up to ~450ms of trailing silence into CTC utterance buffer (prevents silent drift)
      if (nearfield_silence_ms_ <= 450.0 && l2_utt_pcm_.size() < max_utt_samples) {
        l2_utt_pcm_.insert(l2_utt_pcm_.end(), pcm_16k, pcm_16k + n);
      }
      while (l2_pcm_buf_.size() >= slice_samples) {
        ready_slices.emplace_back(l2_pcm_buf_.begin(), l2_pcm_buf_.begin() + static_cast<std::ptrdiff_t>(slice_samples));
        l2_pcm_buf_.erase(l2_pcm_buf_.begin(), l2_pcm_buf_.begin() + static_cast<std::ptrdiff_t>(slice_samples));
      }
    }

    for (const auto& chunk : ready_slices) {
      bool allow_resp = false;
      {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        if (fsm_.state() != DuplexState::LISTENING) break;
        allow_resp = l2_user_spoke_in_turn_;
      }

      auto dec = step_l2_control_slice(chunk.data(), chunk.size(), false, allow_resp);

      bool vad_hard_silence = false;
      bool hit_cap = false;
      {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        vad_hard_silence =
            (!is_nearfield_speech && nearfield_silence_ms_ >= std::max(tt.end_of_turn_silence_ms + 300.0, 800.0));
        hit_cap = (l2_utt_pcm_.size() >= max_utt_samples);
      }

      if (!vad_hard_silence && !hit_cap && (dec.token == ControlToken::Incomplete || is_nearfield_speech)) {
        std::vector<float> utt_copy;
        int bubble_tid = 0;
        {
          std::lock_guard<std::mutex> lk(ctrl_mu_);
          l2_speech_slices_ += 1;
          l2_post_silence_slices_ = 0;
          l2_partial_counter_ += 1;
          // Only refresh partial CTC while user is actively speaking (silence < 400ms) to prevent word flickering
          if (nearfield_silence_ms_ < 400.0 && l2_partial_counter_ % 2 == 0 &&
              l2_utt_pcm_.size() >= 4800 && frontend_->has_ctc_asr()) {
            utt_copy = l2_utt_pcm_;
            bubble_tid = turn_counter_ + 1;
          }
        }
        if (!utt_copy.empty()) {
          auto rich = frontend_->transcribe_pcm_rich(
              utt_copy.data(), utt_copy.size(), cfg_.duplex.phase2_asr_language, true);
          std::string clean = rich.clean_text();
          if (!clean.empty() && StreamingTextChunker::has_speakable_content(clean)) {
            emit_json(make_transcript_json("user", bubble_tid, false, clean));
          }
        }
        continue;
      }

      bool should_eot = false;
      std::vector<float> utt_pcm;
      uint64_t listen_epoch = 0;
      {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        l2_post_silence_slices_ += 1;
        bool l2_eot = (dec.token == ControlToken::Response && nearfield_silence_ms_ >= 220.0);
        bool silence_eot = (l2_post_silence_slices_ >= 2 && nearfield_silence_ms_ >= tt.end_of_turn_silence_ms);
        if (l2_eot || silence_eot || vad_hard_silence || hit_cap) {
          should_eot = true;
          listen_epoch = session_epoch_;
          utt_pcm = std::move(l2_utt_pcm_);
          l2_utt_pcm_.clear();
          l2_pcm_buf_.clear();
          l2_user_spoke_in_turn_ = false;
          l2_speech_slices_ = 0;
          l2_post_silence_slices_ = 0;
          l2_partial_counter_ = 0;
        }
      }

      if (should_eot) {
        SenseVoiceRichResult rich;
        std::vector<uint16_t> native_embeds;
        int native_toks = 0;
        if (is_native_audio_in()) {
          auto na = frontend_->encode_utterance_native_f16(
              utt_pcm.data(), utt_pcm.size(), cfg_.duplex.phase2_asr_language, true);
          native_embeds = std::move(na.embeds_f16);
          native_toks = na.num_tokens;
          rich = std::move(na.rich);
        } else if (frontend_->has_ctc_asr()) {
          rich = frontend_->transcribe_pcm_rich(
              utt_pcm.data(), utt_pcm.size(), cfg_.duplex.phase2_asr_language, true);
        } else {
          std::lock_guard<std::mutex> lk(ctrl_mu_);
          rich.text = l2_browser_caption_;
        }

        // Re-verify under turn_op_mu_ that a concurrent reset_session() or text_turn did not
        // supersede this LISTENING turn while SenseVoice/NativeAudio ONNX was running!
        std::lock_guard<std::recursive_mutex> op_lk(turn_op_mu_);
        bool still_valid_listening = false;
        {
          std::lock_guard<std::mutex> lk(ctrl_mu_);
          l2_browser_caption_.clear();
          still_valid_listening =
              (!closed_.load() && session_epoch_ == listen_epoch && fsm_.state() == DuplexState::LISTENING);
        }
        if (!still_valid_listening) {
          break;
        }

        run_gpu([this]() { reset_l2_ctrl_state_gpu(); });

        const bool use_rich = cfg_.duplex.phase2_use_rich_tags;
        const std::string clean = rich.clean_text();
        if (use_rich && rich.is_non_speech_noise()) {
          std::lock_guard<std::mutex> lk(ctrl_mu_);
          fsm_.transition(DuplexState::IDLE, "l2_non_speech:" + rich.event);
        } else if (!native_embeds.empty() && native_toks > 4) {
          // Zero-ASR Native Audio-In: feed continuous [4 + T_out, 2560] embeddings directly into RWKV-7!
          std::string display = !clean.empty() ? clean : ("[语音输入 · " + std::to_string(native_toks) + " tok]");
          std::string tts_lang =
              (use_rich && StreamingTextChunker::utf8_char_count(clean) >= 4) ? rich.lang_code() : "";
          trigger_assistant_turn(display, display, tts_lang, std::move(native_embeds), native_toks);
        } else if (clean.empty() || !StreamingTextChunker::has_speakable_content(clean)) {
          std::lock_guard<std::mutex> lk(ctrl_mu_);
          fsm_.transition(DuplexState::IDLE, "l2_empty_utterance");
        } else {
          std::string llm_text = rich.format_llm_prompt_text(use_rich);
          // Only trust SenseVoice auto-LID for TTS routing on substantive utterances (>= 4 chars)
          std::string tts_lang =
              (use_rich && StreamingTextChunker::utf8_char_count(clean) >= 4) ? rich.lang_code() : "";
          trigger_assistant_turn(clean, llm_text, tts_lang);
        }
        break;
      }
    }
    return;
  }

  // 3. SPEAKING: native L2 barge-in & backchannel monitoring while 2.9B speaks
  if (st == DuplexState::SPEAKING) {
    // High threshold triggers overlap onset; normal nearfield threshold tracks continuation cleanly
    bool is_barge_onset = (vad_prob >= tt.barge_in_vad_threshold && vad_rms >= tt.nearfield_rms_threshold);
    bool is_barge_cont = (is_barge_onset || is_nearfield_speech);
    std::vector<std::vector<float>> ready_slices;
    bool evaluate_short_burst = false;
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      if (!is_barge_onset && l2_overlap_pcm_.empty()) return;

      if (l2_overlap_pcm_.empty()) {
        arbitrate_start_wall_ms_ = now_ms;
        l2_overlap_silence_ms_ = 0.0;
        l2_overlap_inc_slices_ = 0;
        l2_overlap_pcm_.clear();
        if (!pre_roll_pcm.empty()) {
          l2_overlap_pcm_.insert(l2_overlap_pcm_.end(), pre_roll_pcm.begin(), pre_roll_pcm.end());
        }
        l2_overlap_pcm_.insert(l2_overlap_pcm_.end(), pcm_16k, pcm_16k + n);
        l2_pcm_buf_ = l2_overlap_pcm_;
      } else {
        if (l2_overlap_pcm_.size() < max_utt_samples) {
          l2_overlap_pcm_.insert(l2_overlap_pcm_.end(), pcm_16k, pcm_16k + n);
        }
        l2_pcm_buf_.insert(l2_pcm_buf_.end(), pcm_16k, pcm_16k + n);
        if (is_barge_cont) {
          l2_overlap_silence_ms_ = 0.0;
        } else {
          l2_overlap_silence_ms_ += frame_ms;
          // Evaluate crisp short commands (e.g. "不用了", "停") immediately once user stops speaking
          if (l2_overlap_silence_ms_ >= 200.0 && l2_overlap_inc_slices_ == 0 && l2_overlap_pcm_.size() >= 4800) {
            evaluate_short_burst = true;
          } else if (l2_overlap_silence_ms_ >= 480.0 && l2_overlap_inc_slices_ == 0) {
            l2_overlap_pcm_.clear();
            l2_pcm_buf_.clear();
            return;
          }
        }
      }

      while (l2_pcm_buf_.size() >= slice_samples) {
        ready_slices.emplace_back(l2_pcm_buf_.begin(), l2_pcm_buf_.begin() + static_cast<std::ptrdiff_t>(slice_samples));
        l2_pcm_buf_.erase(l2_pcm_buf_.begin(), l2_pcm_buf_.begin() + static_cast<std::ptrdiff_t>(slice_samples));
      }
    }

    if (evaluate_short_burst && ready_slices.empty()) {
      std::vector<float> ov_copy;
      double ov_sil = 0.0;
      int overlap_turn_id = 0;
      {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        ov_copy = l2_overlap_pcm_;
        ov_sil = l2_overlap_silence_ms_;
        overlap_turn_id = turn_counter_;
      }
      SenseVoiceRichResult rich_ov;
      std::vector<uint16_t> native_ov_embeds;
      int native_ov_toks = 0;
      if (is_native_audio_in()) {
        auto na = frontend_->encode_utterance_native_f16(
            ov_copy.data(), ov_copy.size(), cfg_.duplex.phase2_asr_language, true);
        native_ov_embeds = std::move(na.embeds_f16);
        native_ov_toks = na.num_tokens;
        rich_ov = std::move(na.rich);
      } else if (frontend_->has_ctc_asr()) {
        rich_ov = frontend_->transcribe_pcm_rich(
            ov_copy.data(), ov_copy.size(), cfg_.duplex.phase2_asr_language, true);
      }
      if (!rich_ov.is_non_speech_noise()) {
        const std::string overlap_text = rich_ov.clean_text();
        auto res = arbitrator_.evaluate_overlap(
            static_cast<double>(ov_copy.size()) / 16.0, ov_sil, overlap_text);
        if (res.verdict == ArbitrationVerdict::BARGE_IN) {
          std::lock_guard<std::recursive_mutex> op_lk(turn_op_mu_);
          bool still_same_speaking_turn = false;
          bool already_idle = false;
          {
            std::lock_guard<std::mutex> lk(ctrl_mu_);
            const DuplexState cur_st = fsm_.state();
            still_same_speaking_turn =
                (turn_counter_ == overlap_turn_id &&
                 (cur_st == DuplexState::SPEAKING || cur_st == DuplexState::ARBITRATING));
            already_idle = (turn_counter_ == overlap_turn_id && cur_st == DuplexState::IDLE);
            l2_overlap_pcm_.clear();
            l2_pcm_buf_.clear();
            l2_overlap_inc_slices_ = 0;
            l2_overlap_silence_ms_ = 0.0;
          }
          if (!still_same_speaking_turn && !already_idle) {
            return;
          }
          if (still_same_speaking_turn) {
            execute_barge_in_rollback("l2_barge_in:" + res.reason);
          } else {
            run_gpu([this]() { reset_l2_ctrl_state_gpu(); });
          }
          std::string display_text = overlap_text;
          if (display_text.empty() && !native_ov_embeds.empty() && native_ov_toks > 4) {
            display_text = "[语音输入 · " + std::to_string(native_ov_toks) + " tok]";
          }
          std::string llm_text =
              (!native_ov_embeds.empty() && native_ov_toks > 4)
                  ? display_text
                  : rich_ov.format_llm_prompt_text(cfg_.duplex.phase2_use_rich_tags);
          std::string tts_lang = (cfg_.duplex.phase2_use_rich_tags &&
                                  StreamingTextChunker::utf8_char_count(overlap_text) >= 4)
                                     ? rich_ov.lang_code()
                                     : "";
          trigger_assistant_turn(
              display_text, llm_text, tts_lang, std::move(native_ov_embeds), native_ov_toks);
          return;
        }
      }
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      l2_overlap_pcm_.clear();
      l2_pcm_buf_.clear();
      l2_overlap_silence_ms_ = 0.0;
      return;
    }

    for (const auto& chunk : ready_slices) {
      auto dec = step_l2_control_slice(chunk.data(), chunk.size(), true, false);
      if (dec.token == ControlToken::Incomplete) {
        std::vector<float> ov_copy;
        double ov_sil = 0.0;
        int inc_slices = 0;
        int overlap_turn_id = 0;
        {
          std::lock_guard<std::mutex> lk(ctrl_mu_);
          l2_overlap_inc_slices_ += 1;
          inc_slices = l2_overlap_inc_slices_;
          ov_copy = l2_overlap_pcm_;
          ov_sil = l2_overlap_silence_ms_;
          overlap_turn_id = turn_counter_;
        }

        SenseVoiceRichResult rich_ov;
        if (frontend_->has_ctc_asr()) {
          rich_ov = frontend_->transcribe_pcm_rich(
              ov_copy.data(), ov_copy.size(), cfg_.duplex.phase2_asr_language, true);
        }

        // Anti-interrupt shield for cough / sneeze / BGM / applause / laughter-only
        if (cfg_.duplex.phase2_use_rich_tags && rich_ov.is_non_speech_noise()) {
          std::lock_guard<std::mutex> lk(ctrl_mu_);
          l2_overlap_pcm_.clear();
          l2_pcm_buf_.clear();
          l2_overlap_inc_slices_ = 0;
          break;
        }

        const std::string overlap_text = rich_ov.clean_text();
        const std::string clean_norm = Phase1Arbitrator::normalize_text(overlap_text);
        auto res = arbitrator_.evaluate_overlap(
            static_cast<double>(ov_copy.size()) / 16.0, ov_sil, overlap_text);

        if (res.verdict == ArbitrationVerdict::BACKCHANNEL && inc_slices < 2) {
          int cur_tid = 0;
          {
            std::lock_guard<std::mutex> lk(ctrl_mu_);
            cur_tid = turn_counter_;
            l2_overlap_pcm_.clear();
            l2_pcm_buf_.clear();
            l2_overlap_inc_slices_ = 0;
          }
          if (!clean_norm.empty()) {
            emit_json(make_transcript_json("user", cur_tid, true, "[附和已忽略] " + overlap_text));
          }
          break;
        }

        if (res.verdict == ArbitrationVerdict::BARGE_IN ||
            (inc_slices >= 2 && StreamingTextChunker::utf8_char_count(clean_norm) >= 2)) {
          std::lock_guard<std::recursive_mutex> op_lk(turn_op_mu_);
          std::vector<float> carried;
          bool still_same_speaking_turn = false;
          {
            std::lock_guard<std::mutex> lk(ctrl_mu_);
            const DuplexState cur_st = fsm_.state();
            still_same_speaking_turn =
                (turn_counter_ == overlap_turn_id &&
                 (cur_st == DuplexState::SPEAKING || cur_st == DuplexState::ARBITRATING));
            carried = std::move(l2_overlap_pcm_);
            l2_overlap_pcm_.clear();
            l2_pcm_buf_.clear();
            l2_overlap_inc_slices_ = 0;
            l2_overlap_silence_ms_ = 0.0;
          }
          if (!still_same_speaking_turn) {
            break;
          }
          execute_barge_in_rollback("l2_barge_in:" + res.reason);
          int next_tid = 0;
          {
            std::lock_guard<std::mutex> lk(ctrl_mu_);
            l2_utt_pcm_ = std::move(carried);
            l2_user_spoke_in_turn_ = true;
            l2_speech_slices_ = 1;
            l2_post_silence_slices_ = 0;
            l2_partial_counter_ = 0;
            next_tid = turn_counter_ + 1;
            fsm_.transition(DuplexState::LISTENING, "l2_barge_in_listening");
          }
          if (!clean_norm.empty()) {
            emit_json(make_transcript_json("user", next_tid, false, overlap_text));
          }
          break;
        }
      } else {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        if (l2_overlap_silence_ms_ >= 360.0) {
          l2_overlap_pcm_.clear();
          l2_pcm_buf_.clear();
          l2_overlap_inc_slices_ = 0;
          break;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Browser ASR / Direct Text / Manual Barge-In APIs
// ---------------------------------------------------------------------------

std::optional<std::string> DuplexOrchestrator::check_browser_listening_endpoint(double now_ms) {
  // Caller holds ctrl_mu_
  const auto& tt = cfg_.duplex.turn_taking;
  double since_partial = (browser_partial_updated_ms_ > 0.0) ? (now_ms - browser_partial_updated_ms_) : 0.0;
  double since_start = (browser_listening_started_ms_ > 0.0) ? (now_ms - browser_listening_started_ms_) : 0.0;

  bool nearfield_ended = (nearfield_silence_ms_ >= tt.browser_endpoint_silence_ms && since_partial >= 350.0);
  bool partial_stalled = (since_partial >= tt.browser_partial_timeout_ms);
  bool hit_cap = (since_start >= tt.max_listening_ms);
  if (!(nearfield_ended || partial_stalled || hit_cap)) return std::nullopt;

  std::string pending = trim_copy(browser_partial_text_);
  clear_browser_partial_state();
  if (!pending.empty() && has_recent_nearfield_speech(now_ms, 4000.0)) {
    last_auto_committed_text_ = pending;
    last_auto_committed_ms_ = now_ms;
    return pending;
  }
  fsm_.transition(DuplexState::IDLE, "browser_listening_timeout_bystander");
  return std::nullopt;
}

void DuplexOrchestrator::handle_text_turn(const std::string& text) {
  handle_browser_asr_transcript(text, true, false);
}

void DuplexOrchestrator::handle_browser_asr_transcript(
    const std::string& text, bool is_final, bool from_mic_asr) {
  std::string clean = trim_copy(text);
  if (clean.empty()) return;

  if (l2_hybrid_ && from_mic_asr) {
    if (frontend_ && frontend_->has_ctc_asr()) return;
    int tid = 0;
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      l2_browser_caption_ = clean;
      if (!l2_user_bubble_turn_id_.has_value()) {
        l2_user_bubble_turn_id_ = turn_counter_ + 1;
      }
      tid = *l2_user_bubble_turn_id_;
    }
    emit_json(make_transcript_json("user", tid, is_final, clean));
    return;
  }

  const double now = steady_now_ms();
  DuplexState st = DuplexState::IDLE;
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    if (from_mic_asr && is_final && !last_auto_committed_text_.empty() &&
        (now - last_auto_committed_ms_) < 4000.0 &&
        (clean == last_auto_committed_text_ ||
         clean.rfind(last_auto_committed_text_, 0) == 0 ||
         last_auto_committed_text_.rfind(clean, 0) == 0)) {
      last_auto_committed_text_.clear();
      return;
    }

    if (from_mic_asr && !has_recent_nearfield_speech(now, 1200.0)) {
      if (fsm_.state() == DuplexState::LISTENING && browser_partial_text_.empty()) {
        fsm_.transition(DuplexState::IDLE, "bystander_murmur_ignored");
      }
      return;
    }

    if (from_mic_asr && !is_final && fsm_.state() == DuplexState::LISTENING &&
        audio_frames_received_ > 0 && nearfield_silence_ms_ >= 450.0 &&
        !browser_partial_text_.empty()) {
      return;
    }

    st = fsm_.state();
  }

  if (st == DuplexState::SPEAKING || st == DuplexState::ARBITRATING) {
    auto res = arbitrator_.evaluate_overlap(is_final ? 420.0 : 220.0, is_final ? 200.0 : 0.0, clean);
    if (res.verdict == ArbitrationVerdict::BACKCHANNEL) {
      int cur_tid = 0;
      {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        cur_tid = turn_counter_;
      }
      emit_json(make_transcript_json("user", cur_tid, true, "[附和已忽略] " + clean));
      return;
    }
    if (res.verdict == ArbitrationVerdict::BARGE_IN || is_final) {
      std::lock_guard<std::recursive_mutex> op_lk(turn_op_mu_);
      bool still_speaking = false;
      {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        still_speaking = (fsm_.state() == DuplexState::SPEAKING ||
                          fsm_.state() == DuplexState::ARBITRATING);
        if (still_speaking) {
          arbitrate_start_wall_ms_ = now;
          clear_browser_partial_state();
        }
      }
      if (still_speaking) {
        execute_barge_in_rollback("browser_barge_in:" + res.reason);
      }
      if (is_final) {
        trigger_assistant_turn(clean);
      } else if (still_speaking) {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        browser_partial_text_ = clean;
        browser_partial_updated_ms_ = now;
        browser_listening_started_ms_ = now;
        fsm_.transition(DuplexState::LISTENING, "browser_barge_in_partial");
      }
      return;
    }
  }

  if (is_final) {
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      clear_browser_partial_state();
    }
    trigger_assistant_turn(clean);
  } else {
    int tid = 0;
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      if (fsm_.state() == DuplexState::IDLE) {
        browser_listening_started_ms_ = now;
        fsm_.transition(DuplexState::LISTENING, "browser_partial");
        if (auto t = get_tts()) t->warmup_async();
      }
      if (clean != browser_partial_text_) {
        browser_partial_text_ = clean;
        browser_partial_updated_ms_ = now;
      }
      tid = turn_counter_ + 1;
    }
    emit_json(make_transcript_json("user", tid, false, clean));
  }
}

std::optional<RollbackResult> DuplexOrchestrator::force_barge_in(const std::string& new_user_text) {
  std::lock_guard<std::recursive_mutex> op_lk(turn_op_mu_);
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    arbitrate_start_wall_ms_ = steady_now_ms();
  }
  auto rb = execute_barge_in_rollback("manual_barge_in");
  std::string clean = trim_copy(new_user_text);
  if (!clean.empty()) {
    trigger_assistant_turn(clean);
  } else {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    if (fsm_.state() != DuplexState::IDLE) {
      fsm_.transition(DuplexState::IDLE, "manual_barge_in_stopped");
    }
  }
  return rb;
}

// ---------------------------------------------------------------------------
// Cascade Cancel + Playback-PTS State Rollback
// ---------------------------------------------------------------------------

std::shared_ptr<DuplexOrchestrator::TurnContext> DuplexOrchestrator::cancel_active_turn(
    const std::string& reason) {
  std::shared_ptr<TurnContext> turn;
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    turn = std::move(active_turn_);
  }
  if (!turn) return nullptr;

  turn->cancel.store(true);
  {
    std::lock_guard<std::mutex> lk(turn->inflight_mu);
  }
  turn->inflight_cv.notify_all();
  {
    auto end_slot = std::make_shared<PrefetchSlot>();
    end_slot->is_end = true;
    std::lock_guard<std::mutex> lk(turn->queue_mu);
    for (auto& s : turn->tts_queue) {
      if (s) s->cv.notify_all();
    }
    turn->tts_queue.push_back(std::move(end_slot));
  }
  turn->queue_cv.notify_all();

  // Only emit FLUSH_AUDIO if the previous turn is actually still running/playing
  const bool was_still_active =
      !turn->completed.load() &&
      (!turn->gen_done.load() || !turn->tts_done.load() || sink_.is_playing());
  if (was_still_active) {
    sink_.flush(turn->turn_id, reason);
    emit_json(make_flush_audio_json(turn->turn_id, reason));
  }

  if (turn->gen_thread.joinable()) turn->gen_thread.join();
  if (turn->tts_thread.joinable()) turn->tts_thread.join();
  if (turn->progress_thread.joinable()) turn->progress_thread.join();
  return turn;
}

std::optional<RollbackResult> DuplexOrchestrator::execute_barge_in_rollback(const std::string& reason) {
  std::lock_guard<std::recursive_mutex> op_lk(turn_op_mu_);
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    const DuplexState cur_st = fsm_.state();
    const bool turn_active = (active_turn_ != nullptr && !active_turn_->completed.load());
    const bool has_interruptible_turn =
        turn_active || cur_st == DuplexState::SPEAKING || cur_st == DuplexState::ARBITRATING;
    // Always clear any pending L2 overlap buffers (covers manual/browser barge-in too)
    l2_overlap_pcm_.clear();
    l2_pcm_buf_.clear();
    l2_overlap_inc_slices_ = 0;
    l2_overlap_silence_ms_ = 0.0;
    if (!has_interruptible_turn) {
      return std::nullopt;
    }
    fsm_.transition(DuplexState::ROLLING_BACK, reason);
  }
  const double played_ms = get_effective_played_ms();
  auto turn = cancel_active_turn(reason);

  int turn_id = 0;
  std::string full_gen;
  if (turn) {
    turn_id = turn->turn_id;
    std::lock_guard<std::mutex> lk(turn->text_mu);
    full_gen = turn->full_generated_text;
  } else {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    turn_id = turn_counter_;
  }

  const bool turn_touched_state = (!turn || turn->state_modified.load());
  auto rb = run_gpu([&]() -> std::optional<RollbackResult> {
    std::optional<RollbackResult> res;
    if (turn_touched_state) {
      res = ring_.rollback_to_pts(played_ms, *state_, turn_id, full_gen, true);
      if (!res.has_value()) {
        // Emergency fallback if turn modified state before capturing is_turn_start (e.g. exception):
        // restore latest valid snapshot from prior turn so GPU state is never left half-written.
        res = ring_.rollback_to_pts(played_ms, *state_, std::nullopt, full_gen, true);
      }
    }
    if (l2_hybrid_) {
      reset_l2_ctrl_state_gpu();
    }
    return res;
  });
  if (auto t = get_tts()) t->warmup_async();

  if (rb.has_value()) {
    double barge_in_ms = rb->restore_dma_ms;
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      pending_pre_assistant_continuation_ = rb->target_meta.is_pre_assistant;
      pending_interrupted_prefix_ = !pending_pre_assistant_continuation_;
      rwkv_context_ = rb->target_meta.rwkv_context;
      rwkv_elapsed_tokens_ = rb->target_meta.token_count;
      if (arbitrate_start_wall_ms_ > 0.0) {
        barge_in_ms = steady_now_ms() - arbitrate_start_wall_ms_;
      }
    }
    emit_json(make_rollback_json(
        turn_id, reason, played_ms, rb->target_meta.snapshot_id,
        rb->restore_dma_ms, rb->kept_text, rb->discarded_text));
    emit_json(make_transcript_json(
        "assistant", turn_id, true, rb->kept_text, "", rb->discarded_text));
    emit_json(make_context_snapshot_json(
        turn_id, rb->target_meta.token_count, rb->target_meta.rwkv_context,
        "rollback_snap_#" + std::to_string(rb->target_meta.snapshot_id)));
    emit_latency_metrics(turn_id, std::nullopt, barge_in_ms, std::nullopt, rb->restore_dma_ms);
  }
  return rb;
}

// ---------------------------------------------------------------------------
// Assistant Generation & Streaming TTS Pipeline
// ---------------------------------------------------------------------------

void DuplexOrchestrator::trigger_assistant_turn(
    const std::string& display_user_text,
    const std::string& llm_user_text,
    const std::string& preferred_tts_lang,
    std::vector<uint16_t> native_audio_embeds_f16,
    int native_audio_tokens) {
  std::lock_guard<std::recursive_mutex> op_lk(turn_op_mu_);
  if (closed_.load()) return;
  cancel_active_turn("superseded_by_new_turn");

  int turn_id = 0;
  bool interrupted_prev = false;
  bool pre_assistant_cont = false;
  auto turn = std::make_shared<TurnContext>();

  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    turn_counter_ += 1;
    turn_id = turn_counter_;
    interrupted_prev = pending_interrupted_prefix_;
    pre_assistant_cont = pending_pre_assistant_continuation_;
    pending_interrupted_prefix_ = false;
    pending_pre_assistant_continuation_ = false;
    // Clear any stale overlap buffers from a previous speaking turn so the new turn starts clean
    l2_overlap_pcm_.clear();
    l2_pcm_buf_.clear();
    l2_overlap_inc_slices_ = 0;
    l2_overlap_silence_ms_ = 0.0;
    l2_user_bubble_turn_id_.reset();

    turn->turn_id = turn_id;
    turn->started_at_ms = steady_now_ms();
    turn->preferred_tts_lang = preferred_tts_lang;
    active_turn_ = turn;
  }

  emit_json(make_transcript_json("user", turn_id, true, display_user_text));
  {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    fsm_.transition(DuplexState::SPEAKING, "assistant_turn_" + std::to_string(turn_id));
  }

  std::string prompt_text = trim_copy(llm_user_text.empty() ? display_user_text : llm_user_text);
  turn->tts_thread = std::thread([this, turn]() { tts_turn_worker(turn); });
  turn->progress_thread = std::thread([this, turn]() {
    // Sync white ("committed") subtitle strictly to real WebRTC audio playback PTS (not enqueue speed!)
    auto utf8_prefix = [](const std::string& s, size_t max_chars) -> std::string {
      size_t i = 0;
      size_t chars = 0;
      while (i < s.size() && chars < max_chars) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if ((c & 0x80) == 0) len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        i = std::min(s.size(), i + len);
        ++chars;
      }
      return s.substr(0, i);
    };

    std::string last_emitted_committed;
    while (!turn->cancel.load() && !closed_.load()) {
      const double played = get_effective_played_ms();
      std::string computed_committed;
      {
        std::lock_guard<std::mutex> mlk(turn->milestone_mu);
        for (const auto& m : turn->milestones) {
          if (played >= m.end_pts_ms) {
            computed_committed = m.committed_up_to;
          } else if (played > m.start_pts_ms && m.end_pts_ms > m.start_pts_ms) {
            // Smooth karaoke-style character sync within the currently spoken clause!
            double frac = std::clamp((played - m.start_pts_ms) / (m.end_pts_ms - m.start_pts_ms), 0.0, 1.0);
            if (m.committed_up_to.size() >= m.prev_committed.size() &&
                m.committed_up_to.compare(0, m.prev_committed.size(), m.prev_committed) == 0) {
              std::string delta = m.committed_up_to.substr(m.prev_committed.size());
              size_t total_chars = StreamingTextChunker::utf8_char_count(delta);
              size_t spoken_chars = static_cast<size_t>(std::floor(frac * static_cast<double>(total_chars)));
              computed_committed = m.prev_committed + utf8_prefix(delta, spoken_chars);
            } else {
              computed_committed = m.prev_committed;
            }
            break;
          } else {
            break;
          }
        }
      }

      if (computed_committed.size() > last_emitted_committed.size()) {
        std::string full_now;
        {
          std::lock_guard<std::mutex> tlk(turn->text_mu);
          turn->committed_spoken_text = computed_committed;
          full_now = turn->full_generated_text;
        }
        last_emitted_committed = computed_committed;
        std::string spec = (full_now.size() >= computed_committed.size())
                               ? full_now.substr(computed_committed.size())
                               : std::string{};
        emit_json(make_transcript_json("assistant", turn->turn_id, false, computed_committed, spec));
      }

      if (turn->gen_done.load() && turn->tts_done.load() && !sink_.is_playing()) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  });
  turn->gen_thread = std::thread([this, turn, prompt_text = std::move(prompt_text),
                                  interrupted_prev, pre_assistant_cont,
                                  native_embeds = std::move(native_audio_embeds_f16),
                                  native_audio_tokens]() mutable {
    generate_turn_worker(
        turn, std::move(prompt_text), interrupted_prev, pre_assistant_cont,
        std::move(native_embeds), native_audio_tokens);
  });
}

void DuplexOrchestrator::generate_turn_worker(
    std::shared_ptr<TurnContext> turn,
    std::string prompt_user_text,
    bool interrupted_prev,
    bool pre_assistant_cont,
    std::vector<uint16_t> native_audio_embeds_f16,
    int native_audio_tokens) {
  StreamingTextChunker chunker;
  const auto sampling = cfg_.sampling;

  auto finish_gen = [&]() {
    turn->gen_done.store(true);
    {
      auto end_slot = std::make_shared<PrefetchSlot>();
      end_slot->is_end = true;
      std::lock_guard<std::mutex> lk(turn->queue_mu);
      turn->tts_queue.push_back(std::move(end_slot));
    }
    turn->queue_cv.notify_one();
  };

  int pre_nl_snap_id = -1;
  size_t pre_nl_raw_len = 0;
  bool pre_nl_snap_shared = false;
  auto release_pre_nl_snap = [&]() {
    if (pre_nl_snap_id >= 0) {
      if (!pre_nl_snap_shared) {
        ring_.invalidate_snapshot(pre_nl_snap_id);
      }
      pre_nl_snap_id = -1;
      pre_nl_raw_len = 0;
      pre_nl_snap_shared = false;
    }
  };

  try {
    if (turn->cancel.load() || closed_.load()) {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      pending_interrupted_prefix_ = pending_interrupted_prefix_ || interrupted_prev;
      pending_pre_assistant_continuation_ = pending_pre_assistant_continuation_ || pre_assistant_cont;
      finish_gen();
      return;
    }

    // 1. Decay cross-turn repetition penalties (instead of zeroing!) + lightly penalize previous
    // turn's opening content tokens (never structural whitespace tokens!) so RWKV-7 never locks
    // into a multi-turn copy-attractor loop.
    std::vector<int> prev_open_toks;
    std::string ctx_before_turn;
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      prev_open_toks = last_assistant_opening_tokens_;
      ctx_before_turn = rwkv_context_;
    }

    const bool use_native_audio =
        (!native_audio_embeds_f16.empty() && native_audio_tokens > 0);
    std::string user_part;
    std::string user_display_part;
    if (use_native_audio) {
      // Exact match with Stage 2 Native Spoken QA format:
      //   "System: ...\n\nUser: <audio_embeds [4+T_out, 2560]>\n\nAssistant:"
      if (pre_assistant_cont) {
        user_part = "\n";
      } else {
        bool has_prior = interrupted_prev || has_system_prefilled_ || turn->turn_id > 1;
        if (!has_prior) {
          user_part = "User: ";
        } else if (ctx_before_turn.size() >= 2 &&
                   ctx_before_turn.compare(ctx_before_turn.size() - 2, 2, "\n\n") == 0) {
          user_part = "User: ";
        } else if (!ctx_before_turn.empty() && ctx_before_turn.back() == '\n') {
          user_part = "\nUser: ";
        } else {
          user_part = "\n\nUser: ";
        }
      }
      user_display_part =
          user_part + "[NativeAudio: " + std::to_string(native_audio_tokens) + " tok" +
          (prompt_user_text.empty() ? "]" : (" | " + prompt_user_text + "]"));
    } else if (pre_assistant_cont) {
      user_part = format_user_continuation(prompt_user_text);
      user_display_part = user_part;
    } else if (interrupted_prev) {
      user_part = format_user_only(prompt_user_text, true, ctx_before_turn);
      user_display_part = user_part;
    } else {
      user_part = format_user_only(
          prompt_user_text, has_system_prefilled_ || turn->turn_id > 1, ctx_before_turn);
      user_display_part = user_part;
    }

    const std::string ctx_after_user = ctx_before_turn + user_display_part;
    const std::string ctx_after_open = ctx_after_user + kAssistantOpenPrefix;
    int open_elapsed = 0;
    int turn_start_snap_id = -1;
    bool skipped_prefill = false;
    run_gpu([&]() {
      if (turn->cancel.load() || closed_.load()) {
        skipped_prefill = true;
        return;
      }
      turn->state_modified.store(true);
      auto user_ids = engine_.encode(user_part);
      if (!user_ids.empty()) {
        engine_.forward_prefill(*state_, user_ids, cfg_.rwkv.prefill_chunk_size);
      }
      if (use_native_audio) {
        engine_.forward_embeds_f16(
            *state_, native_audio_embeds_f16.data(), native_audio_tokens, true);
      }
      auto start_snap = ring_.capture(
          *state_, turn->turn_id, engine_.get_elapsed(*state_), "", true, true, ctx_after_user);
      turn_start_snap_id = start_snap.snapshot_id;
      // Apply cross-turn penalty decay AFTER capturing is_turn_start so pre-speech rollback
      // does not double-decay or double-boost the prior turn's opening tokens on the next turn.
      engine_.decay_sampler(*state_, 0.65f, prev_open_toks, 0.9f);
      auto open_ids = engine_.encode(kAssistantOpenPrefix);
      engine_.forward_prefill(*state_, open_ids, cfg_.rwkv.prefill_chunk_size);
      open_elapsed = engine_.get_elapsed(*state_);
    });
    if (skipped_prefill) {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      pending_interrupted_prefix_ = pending_interrupted_prefix_ || interrupted_prev;
      pending_pre_assistant_continuation_ = pending_pre_assistant_continuation_ || pre_assistant_cont;
      finish_gen();
      return;
    }
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      rwkv_context_ = ctx_after_open;
      rwkv_elapsed_tokens_ = open_elapsed;
    }
    emit_json(make_context_snapshot_json(turn->turn_id, open_elapsed, ctx_after_open, "user_prefill"));

    double decode_ms_total = 0.0;
    int gen_tokens = 0;
    std::vector<int> pending_ids;
    std::vector<int> cur_opening_toks;
    cur_opening_toks.reserve(20);
    std::string raw_text;   // Exact verbatim decoded token stream inside RWKV-7 state (starts with ' ')
    std::string full_text;  // Think-stripped & leading-whitespace-trimmed text for UI bubble & karaoke
    size_t emitted_full_pos = 0;
    size_t emitted_raw_pos = 0;
    int anchor_snap_id = turn_start_snap_id;
    bool anchor_needs_asst_open = true;
    size_t anchor_raw_len = 0;

    auto is_stop_tok = [&](int tok) {
      return std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(), tok) !=
             sampling.stop_tokens.end();
    };

    auto enqueue_prefetch_clause = [&](std::string clause, int snap_id, std::string snap_text) {
      auto slot = std::make_shared<PrefetchSlot>();
      slot->clause = std::move(clause);
      slot->snapshot_id = snap_id;
      slot->committed_up_to = std::move(snap_text);

      // Serialize over 1 active TTS slot per turn while prefetching ahead of WebRTC playback!
      auto active_tts = get_tts();
      if (active_tts && !turn->cancel.load()) {
        slot->worker = std::thread([this, turn, slot, active_tts]() {
          constexpr int kMaxConcurrentTts = 1;
          {
            std::unique_lock<std::mutex> lk(turn->inflight_mu);
            turn->inflight_cv.wait(lk, [&]() {
              return turn->cancel.load() || closed_.load() || turn->inflight_tts < kMaxConcurrentTts;
            });
            if (turn->cancel.load() || closed_.load()) {
              std::lock_guard<std::mutex> slk(slot->mu);
              slot->done = true;
              slot->cv.notify_all();
              return;
            }
            turn->inflight_tts += 1;
          }

          try {
            active_tts->synthesize_stream(
                slot->clause,
                turn->preferred_tts_lang,
                turn->cancel,
                [&](const AudioChunk& chunk) {
                  if (turn->cancel.load() || chunk.pcm_f32.empty()) return;
                  {
                    std::lock_guard<std::mutex> slk(slot->mu);
                    slot->chunks.push_back(chunk);
                  }
                  slot->cv.notify_one();
                });
          } catch (const std::exception& exc) {
            std::cerr << "[DuplexOrchestrator] TTS prefetch error for '" << slot->clause
                      << "': " << exc.what() << "\n";
          }

          {
            std::lock_guard<std::mutex> slk(slot->mu);
            slot->done = true;
          }
          slot->cv.notify_all();

          {
            std::lock_guard<std::mutex> lk(turn->inflight_mu);
            turn->inflight_tts -= 1;
          }
          turn->inflight_cv.notify_one();
        });
      } else {
        slot->done = true;
      }

      {
        std::lock_guard<std::mutex> lk(turn->queue_mu);
        turn->tts_queue.push_back(std::move(slot));
      }
      turn->queue_cv.notify_one();
    };

    // Search for `needle` strictly outside `<think>...</think>` blocks so rehearsed phrases
    // inside `<think>` can never alias the real spoken clause boundary.
    auto find_outside_think = [](const std::string& raw, const std::string& needle, size_t start_pos) -> size_t {
      if (needle.empty() || start_pos >= raw.size()) return std::string::npos;
      size_t pos = start_pos;
      while (pos < raw.size()) {
        const size_t open_t = raw.find("<think>", pos);
        const size_t seg_end = (open_t == std::string::npos) ? raw.size() : open_t;
        if (seg_end > pos) {
          const size_t found = raw.find(needle, pos);
          if (found != std::string::npos && found + needle.size() <= seg_end) {
            return found;
          }
        }
        if (open_t == std::string::npos) break;
        const size_t close_t = raw.find("</think>", open_t + 7);
        if (close_t == std::string::npos) break;
        pos = close_t + 8;
      }
      return std::string::npos;
    };

    // Capture a clause-aligned GPU snapshot:
    //  1) If a single '\n' triggered this clause, promote `pre_nl_snap_id` so the rollback state ends
    //     cleanly BEFORE '\n' (preventing next-turn token 261 '\n\n' from splitting into [11, 11]).
    //  2) If a multi-clause token or 64-char space-split advanced GPU `*state_` past `clause`,
    //     atomically replay ONLY the exact clause delta from the last clean anchor so zero unspoken
    //     trailing tokens leak into the rollback GPU state or `rwkv_context_`, then restore live state!
    //  3) Otherwise (95% normal path), capture live `*state_` directly with zero extra work.
    auto capture_aligned_clause_snapshot = [&](const std::string& clause,
                                               const std::string& snap_text,
                                               const std::string& piece_hint,
                                               bool allow_promote_pre_nl) -> StateSnapshotMeta {
      const size_t raw_found = find_outside_think(raw_text, clause, emitted_raw_pos);
      const size_t target_raw_end =
          (raw_found != std::string::npos) ? (raw_found + clause.size()) : std::string::npos;

      bool ws_gap_to_pre_nl = false;
      if (target_raw_end != std::string::npos && target_raw_end <= pre_nl_raw_len &&
          pre_nl_raw_len <= raw_text.size()) {
        ws_gap_to_pre_nl = true;
        for (size_t i = target_raw_end; i < pre_nl_raw_len; ++i) {
          if (raw_text[i] != ' ' && raw_text[i] != '\t' && raw_text[i] != '\r') {
            ws_gap_to_pre_nl = false;
            break;
          }
        }
      }

      const bool matches_pre_nl =
          (pre_nl_snap_id >= 0 && !pre_nl_snap_shared && pre_nl_raw_len <= raw_text.size()) &&
          ((allow_promote_pre_nl && piece_hint == "\n" && chunker.pending_text().empty()) ||
           ws_gap_to_pre_nl);
      if (matches_pre_nl) {
        if (auto promoted = ring_.promote_snapshot(pre_nl_snap_id, turn->turn_id, snap_text);
            promoted.has_value()) {
          pre_nl_snap_shared = true;
          anchor_snap_id = promoted->snapshot_id;
          anchor_needs_asst_open = false;
          anchor_raw_len = pre_nl_raw_len;
          emitted_raw_pos = pre_nl_raw_len;
          return *promoted;
        }
      }

      if (target_raw_end != std::string::npos && target_raw_end < raw_text.size() &&
          anchor_snap_id >= 0 && anchor_raw_len <= target_raw_end) {
        std::optional<StateSnapshotMeta> exact_snap;
        run_gpu([&]() {
          auto saved_live = ring_.capture(
              *state_, -1, engine_.get_elapsed(*state_), "", false, false, ctx_after_open + raw_text);
          if (ring_.restore_snapshot(anchor_snap_id, *state_, true, false)) {
            std::string delta;
            if (anchor_needs_asst_open) {
              delta = kAssistantOpenPrefix;
            }
            delta += raw_text.substr(anchor_raw_len, target_raw_end - anchor_raw_len);
            auto delta_ids = engine_.encode(delta);
            if (!delta_ids.empty()) {
              engine_.forward_prefill(*state_, delta_ids, cfg_.rwkv.prefill_chunk_size);
            }
            std::string exact_ctx = ctx_after_open + raw_text.substr(0, target_raw_end);
            exact_snap = ring_.capture(
                *state_, turn->turn_id, engine_.get_elapsed(*state_), snap_text, false, false, exact_ctx);
          }
          ring_.restore_snapshot(saved_live.snapshot_id, *state_, true, true);
        });
        if (exact_snap.has_value()) {
          anchor_snap_id = exact_snap->snapshot_id;
          anchor_needs_asst_open = false;
          anchor_raw_len = target_raw_end;
          emitted_raw_pos = target_raw_end;
          return *exact_snap;
        }
      }

      std::string snap_ctx = ctx_after_open + raw_text;
      auto snap = run_gpu([&]() {
        return ring_.capture(*state_, turn->turn_id, engine_.get_elapsed(*state_), snap_text,
                             false, false, snap_ctx);
      });
      anchor_snap_id = snap.snapshot_id;
      anchor_needs_asst_open = false;
      anchor_raw_len = raw_text.size();
      emitted_raw_pos = raw_text.size();
      return snap;
    };

    for (int step = 0; step < sampling.max_tokens_per_turn; ++step) {
      if (turn->cancel.load() || closed_.load()) break;
      const bool in_think = chunker.in_think();
      const bool has_spoken =
          !in_think && !full_text.empty() && StreamingTextChunker::has_speakable_content(full_text);
      const bool prev_ends_nl = (!raw_text.empty() && raw_text.back() == '\n');

      struct StepOut {
        int tok = 0;
        bool stop = false;
        bool rolled_back_pre_nl = false;
        double ms = 0.0;
      };
      auto out = run_gpu([&]() -> StepOut {
        const double t0 = steady_now_ms();
        int tok = engine_.sample(*state_, sampling);
        // Stop cleanly BEFORE feeding "\n\n" (tok 261), second "\n", or "\nUser"/"\nSystem" into RNN state!
        // Only treat "\n\n" / second "\n" as EOT after visible speakable content (never after <think> alone).
        if ((is_stop_tok(tok) && (tok != kTokDoubleNewline || has_spoken)) ||
            (has_spoken && tok == kTokDoubleNewline) ||
            (prev_ends_nl && has_spoken && tok == kTokNewline) ||
            (prev_ends_nl && !in_think && (tok == kTokRwkvUser || tok == kTokRwkvSystem))) {
          bool rolled = false;
          if (prev_ends_nl && pre_nl_snap_id >= 0) {
            rolled = ring_.restore_snapshot(pre_nl_snap_id, *state_, true, !pre_nl_snap_shared);
            pre_nl_snap_id = -1;
            pre_nl_snap_shared = false;
          }
          return {tok, true, rolled, steady_now_ms() - t0};
        }
        // Snapshot right before feeding a single '\n' outside <think> so any subsequent
        // role marker ("\nAssistant:", "\nUser:", "\nSystem:") can roll back GPU state cleanly.
        if (tok == kTokNewline && !in_think && !prev_ends_nl) {
          if (pre_nl_snap_id >= 0 && !pre_nl_snap_shared) {
            ring_.invalidate_snapshot(pre_nl_snap_id);
          }
          auto anchor = ring_.capture(
              *state_, -1, engine_.get_elapsed(*state_), "", false, false, ctx_after_open + raw_text);
          pre_nl_snap_id = anchor.snapshot_id;
          pre_nl_raw_len = raw_text.size();
          pre_nl_snap_shared = false;
        }
        engine_.forward_decode(*state_, tok);
        return {tok, false, false, steady_now_ms() - t0};
      });

      if (turn->cancel.load() || closed_.load()) break;
      if (out.stop) {
        if (out.rolled_back_pre_nl && pre_nl_raw_len <= raw_text.size()) {
          raw_text.resize(pre_nl_raw_len);
          pre_nl_raw_len = 0;
          full_text = ltrim_ws(strip_think_blocks_for_display(raw_text));
        }
        while (!full_text.empty() && full_text.back() == '\n') full_text.pop_back();
        chunker.strip_role_markers();
        {
          std::lock_guard<std::mutex> lk(turn->text_mu);
          turn->full_generated_text = full_text;
        }
        break;
      }

      gen_tokens += 1;
      decode_ms_total += out.ms;
      // Never penalize structural whitespace tokens (' ', '\n', '\n\n') in cross-turn opening penalty!
      if (cur_opening_toks.size() < 20 &&
          out.tok != kTokSpace && out.tok != kTokNewline && out.tok != kTokDoubleNewline) {
        cur_opening_toks.push_back(out.tok);
      }
      pending_ids.push_back(out.tok);
      std::string piece = engine_.decode(pending_ids);
      if (is_incomplete_utf8(piece) && pending_ids.size() < 6) {
        continue;
      }
      pending_ids.clear();
      raw_text += piece;
      full_text = ltrim_ws(strip_think_blocks_for_display(raw_text));

      // Guard against explicit role-turn markers (outside <think> blocks)
      const size_t last_open_think = raw_text.rfind("<think>");
      const size_t last_close_think = raw_text.rfind("</think>");
      const bool inside_think_now =
          (last_open_think != std::string::npos &&
           (last_close_think == std::string::npos || last_close_think < last_open_think));
      bool role_stop = false;
      std::vector<std::string> role_stop_clauses;
      if (!inside_think_now) {
        static constexpr std::array<const char*, 6> kRoleMarkers = {
            "\nUser:", "\nAssistant:", "\nSystem:", "\nUser", "\nAssistant", "\nSystem",
        };
        for (const char* marker : kRoleMarkers) {
          auto pos = full_text.find(marker);
          if (pos != std::string::npos) {
            if (pre_nl_snap_id >= 0) {
              const int snap_to_restore = pre_nl_snap_id;
              const bool invalidate_pre = !pre_nl_snap_shared;
              pre_nl_snap_id = -1;
              pre_nl_snap_shared = false;
              run_gpu([&]() { ring_.restore_snapshot(snap_to_restore, *state_, true, invalidate_pre); });
              if (pre_nl_raw_len <= raw_text.size()) {
                raw_text.resize(pre_nl_raw_len);
              }
              pre_nl_raw_len = 0;
              full_text = ltrim_ws(strip_think_blocks_for_display(raw_text));
            } else {
              full_text.resize(pos);
              auto raw_pos = find_outside_think(raw_text, marker, 0);
              if (raw_pos == std::string::npos) raw_pos = raw_text.find(marker);
              if (raw_pos != std::string::npos) raw_text.resize(raw_pos);
              while (!raw_text.empty() && raw_text.back() == '\n') raw_text.pop_back();
              // Even when a role marker arrived inside a single multi-char token (no pre_nl anchor),
              // scrub GPU `*state_` from the last clean anchor so hallucinated role text never persists!
              if (anchor_snap_id >= 0 && anchor_raw_len <= raw_text.size()) {
                run_gpu([&]() {
                  if (ring_.restore_snapshot(anchor_snap_id, *state_, true, false)) {
                    std::string delta;
                    if (anchor_needs_asst_open) delta = kAssistantOpenPrefix;
                    delta += raw_text.substr(anchor_raw_len);
                    auto delta_ids = engine_.encode(delta);
                    if (!delta_ids.empty()) {
                      engine_.forward_prefill(*state_, delta_ids, cfg_.rwkv.prefill_chunk_size);
                    }
                  }
                });
              }
            }
            while (!full_text.empty() && full_text.back() == '\n') full_text.pop_back();
            while (!raw_text.empty() && raw_text.back() == '\n') raw_text.pop_back();
            emitted_raw_pos = std::min(emitted_raw_pos, raw_text.size());
            anchor_raw_len = std::min(anchor_raw_len, raw_text.size());
            // Rebuild chunker cleanly so partial role tokens (e.g. "Ass" after a flushed '\n')
            // are never leaked to TTS via chunker.flush(), while preserving any complete clauses
            // extracted from the clean unemitted remainder.
            chunker.reset();
            if (emitted_full_pos < full_text.size()) {
              std::string rem = trim_copy(full_text.substr(emitted_full_pos));
              if (!rem.empty() && StreamingTextChunker::has_speakable_content(rem)) {
                role_stop_clauses = chunker.feed(rem);
              }
            }
            role_stop = true;
            break;
          }
        }
      }
      // Release unused pre-newline anchor once text moves safely past any role marker length
      if (!role_stop && pre_nl_snap_id >= 0 && raw_text.size() > pre_nl_raw_len + 14) {
        release_pre_nl_snap();
      }

      std::string committed_now;
      {
        std::lock_guard<std::mutex> lk(turn->text_mu);
        turn->full_generated_text = full_text;
        committed_now = turn->committed_spoken_text;
      }
      if (role_stop) {
        for (auto& clause : role_stop_clauses) {
          if (turn->cancel.load()) break;
          std::string snap_text;
          const size_t found = full_text.find(clause, emitted_full_pos);
          if (found != std::string::npos) {
            emitted_full_pos = found + clause.size();
            snap_text = trim_copy(full_text.substr(0, emitted_full_pos));
          } else {
            snap_text = trim_copy(full_text);
            emitted_full_pos = std::max(emitted_full_pos, snap_text.size());
          }
          auto snap = capture_aligned_clause_snapshot(clause, snap_text, "", false);
          {
            std::lock_guard<std::mutex> lk(ctrl_mu_);
            rwkv_context_ = ctx_after_open + raw_text;
            rwkv_elapsed_tokens_ = snap.token_count;
          }
          emit_json(make_context_snapshot_json(turn->turn_id, snap.token_count, snap.rwkv_context, "generating"));
          enqueue_prefetch_clause(std::move(clause), snap.snapshot_id, std::move(snap_text));
        }
        break;
      }

      if (!full_text.empty()) {
        std::string spec = (full_text.size() >= committed_now.size())
                               ? full_text.substr(committed_now.size())
                               : std::string{};
        emit_json(make_transcript_json("assistant", turn->turn_id, false, committed_now, spec));
      }

      auto clauses = chunker.feed(piece);
      const bool allow_promote_nl = (clauses.size() == 1);
      for (auto& clause : clauses) {
        if (turn->cancel.load()) break;
        // Align snap_text strictly to the emitted clause boundary (never leaking chunker.pending_text())
        std::string snap_text;
        const size_t found = full_text.find(clause, emitted_full_pos);
        if (found != std::string::npos) {
          emitted_full_pos = found + clause.size();
          snap_text = trim_copy(full_text.substr(0, emitted_full_pos));
        } else {
          const std::string& pending = chunker.pending_text();
          if (!pending.empty() && full_text.size() >= pending.size() &&
              full_text.compare(full_text.size() - pending.size(), pending.size(), pending) == 0) {
            snap_text = trim_copy(full_text.substr(0, full_text.size() - pending.size()));
          } else {
            snap_text = trim_copy(full_text);
          }
          emitted_full_pos = std::max(emitted_full_pos, snap_text.size());
        }
        auto snap = capture_aligned_clause_snapshot(clause, snap_text, piece, allow_promote_nl);
        const std::string live_ctx = ctx_after_open + raw_text;
        {
          std::lock_guard<std::mutex> lk(ctrl_mu_);
          rwkv_context_ = live_ctx;
          rwkv_elapsed_tokens_ = snap.token_count;
        }
        emit_json(make_context_snapshot_json(turn->turn_id, snap.token_count, live_ctx, "generating"));
        enqueue_prefetch_clause(std::move(clause), snap.snapshot_id, std::move(snap_text));
      }
    }

    release_pre_nl_snap();

    if (!turn->cancel.load() && !closed_.load()) {
      std::string tail = chunker.flush();
      if (!tail.empty()) {
        std::string snap_text = trim_copy(full_text);
        std::string snap_ctx = ctx_after_open + raw_text;
        auto snap = run_gpu([&]() {
          return ring_.capture(*state_, turn->turn_id, engine_.get_elapsed(*state_), snap_text,
                               false, false, snap_ctx);
        });
        {
          std::lock_guard<std::mutex> lk(ctrl_mu_);
          rwkv_context_ = snap_ctx;
          rwkv_elapsed_tokens_ = snap.token_count;
        }
        emit_json(make_context_snapshot_json(turn->turn_id, snap.token_count, snap_ctx, "turn_complete"));
        enqueue_prefetch_clause(std::move(tail), snap.snapshot_id, std::move(snap_text));
      } else {
        std::string final_ctx = ctx_after_open + raw_text;
        int final_elapsed = run_gpu([&]() { return engine_.get_elapsed(*state_); });
        {
          std::lock_guard<std::mutex> lk(ctrl_mu_);
          rwkv_context_ = final_ctx;
          rwkv_elapsed_tokens_ = final_elapsed;
        }
        emit_json(make_context_snapshot_json(turn->turn_id, final_elapsed, final_ctx, "turn_complete"));
      }
      if (gen_tokens > 0) {
        emit_latency_metrics(turn->turn_id, std::nullopt, std::nullopt, decode_ms_total / gen_tokens);
      }
    }
    if (!turn->cancel.load() && !closed_.load() && !cur_opening_toks.empty()) {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      last_assistant_opening_tokens_ = std::move(cur_opening_toks);
    }
  } catch (const std::exception& exc) {
    std::cerr << "[DuplexOrchestrator] generate_turn error: " << exc.what() << "\n";
  }

  release_pre_nl_snap();
  finish_gen();
}

void DuplexOrchestrator::tts_turn_worker(std::shared_ptr<TurnContext> turn) {
  auto drain_and_join_remaining = [&]() {
    std::deque<std::shared_ptr<PrefetchSlot>> leftover;
    {
      std::lock_guard<std::mutex> lk(turn->queue_mu);
      leftover.swap(turn->tts_queue);
    }
    for (auto& s : leftover) {
      if (s) {
        s->cv.notify_all();
        if (s->worker.joinable()) s->worker.join();
      }
    }
  };

  while (true) {
    std::shared_ptr<PrefetchSlot> slot;
    {
      std::unique_lock<std::mutex> lk(turn->queue_mu);
      turn->queue_cv.wait(lk, [&]() { return turn->cancel.load() || !turn->tts_queue.empty(); });
      if (turn->cancel.load()) break;
      slot = std::move(turn->tts_queue.front());
      turn->tts_queue.pop_front();
    }
    if (!slot || slot->is_end || turn->cancel.load()) {
      if (slot && slot->worker.joinable()) slot->worker.join();
      break;
    }

    std::optional<double> first_start_pts;
    std::optional<double> last_end_pts;

    // Stream prefetched chunks in strict order with 0ms inter-clause wait
    while (true) {
      AudioChunk chunk;
      bool got_chunk = false;
      {
        std::unique_lock<std::mutex> slk(slot->mu);
        slot->cv.wait_for(slk, std::chrono::milliseconds(25), [&]() {
          return turn->cancel.load() || !slot->chunks.empty() || slot->done;
        });
        if (turn->cancel.load()) break;
        if (!slot->chunks.empty()) {
          chunk = std::move(slot->chunks.front());
          slot->chunks.pop_front();
          got_chunk = true;
        } else if (slot->done) {
          break;
        }
      }
      if (got_chunk && !chunk.pcm_f32.empty()) {
        auto [start_pts, end_pts] = sink_.enqueue_audio(
            chunk.pcm_f32.data(), chunk.pcm_f32.size(), chunk.sample_rate,
            turn->turn_id, slot->snapshot_id);
        if (!first_start_pts.has_value()) first_start_pts = start_pts;
        last_end_pts = end_pts;

        if (!turn->first_audio_sent) {
          turn->first_audio_sent = true;
          double ttfa = steady_now_ms() - turn->started_at_ms;
          emit_latency_metrics(turn->turn_id, ttfa);
        }
      }
    }

    if (slot->worker.joinable()) slot->worker.join();
    if (turn->cancel.load()) break;

    if (first_start_pts.has_value() && last_end_pts.has_value()) {
      ring_.bind_audio_pts(slot->snapshot_id, *first_start_pts, *last_end_pts);
      std::lock_guard<std::mutex> mlk(turn->milestone_mu);
      std::string prev = turn->milestones.empty() ? std::string{} : turn->milestones.back().committed_up_to;
      turn->milestones.push_back(SpokenMilestone{
          *first_start_pts, *last_end_pts, std::move(prev), slot->committed_up_to});
    }
  }

  // Always join any remaining queued prefetch threads before exiting (especially after barge-in!)
  while (!turn->gen_done.load() && turn->cancel.load()) {
    drain_and_join_remaining();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  drain_and_join_remaining();

  if (!turn->cancel.load() && !closed_.load()) {
    // Flush any sub-20ms trailing PCM buffered in the WebRTC sink so the final word is never clipped
    sink_.mark_turn_audio_complete();
  }
  turn->tts_done.store(true);

  if (!turn->cancel.load() && !closed_.load()) {
    // Wait for outbound WebRTC audio buffer to finish draining BEFORE marking bubble final/all-white!
    while (!turn->cancel.load() && !closed_.load() && sink_.is_playing()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    if (!turn->cancel.load() && !closed_.load()) {
      std::string full_final;
      {
        std::lock_guard<std::mutex> lk(turn->text_mu);
        turn->committed_spoken_text = turn->full_generated_text;
        full_final = turn->full_generated_text;
      }
      emit_json(make_transcript_json("assistant", turn->turn_id, true, full_final));
      {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        if (active_turn_.get() == turn.get()) {
          turn->completed.store(true);
          l2_overlap_pcm_.clear();
          l2_pcm_buf_.clear();
          l2_overlap_inc_slices_ = 0;
          l2_overlap_silence_ms_ = 0.0;
          fsm_.transition(DuplexState::IDLE, "playback_completed");
        }
      }
      if (auto t = get_tts()) t->warmup_async();
    }
  }
}

void DuplexOrchestrator::emit_latency_metrics(
    int turn_id,
    std::optional<double> ttfa_ms,
    std::optional<double> barge_in_ms,
    std::optional<double> rwkv_decode_ms_per_tok,
    std::optional<double> ring_restore_ms) {
  auto st = ring_.stats();
  auto vram = engine_.vram_info_mb();
  emit_json(make_latency_metrics_json(
      turn_id,
      ttfa_ms,
      barge_in_ms,
      rwkv_decode_ms_per_tok,
      st.last_capture_ms,
      ring_restore_ms.value_or(st.last_restore_ms),
      st.used_slots,
      st.capacity,
      vram ? std::optional<double>(vram->first) : std::nullopt,
      vram ? std::optional<double>(vram->second) : std::nullopt));
}

void DuplexOrchestrator::wait_active_turn_done(int timeout_ms) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    std::shared_ptr<TurnContext> t;
    {
      std::lock_guard<std::mutex> lk(ctrl_mu_);
      t = active_turn_;
    }
    if (closed_.load() || !t || t->completed.load() ||
        (t->cancel.load() && t->gen_done.load() && t->tts_done.load())) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

void DuplexOrchestrator::close() {
  if (closed_.exchange(true)) return;
  {
    std::lock_guard<std::recursive_mutex> op_lk(turn_op_mu_);
    cancel_active_turn("session_closed");
  }

  // Clean up GPU states on GPU worker thread before stopping it
  if (gpu_thread_.joinable()) {
    try {
      run_gpu([this]() {
        state_.reset();
        l2_ctrl_state_.reset();
        l2_ctrl_init_state_.reset();
      });
    } catch (...) {
    }
    {
      std::lock_guard<std::mutex> lk(gpu_mu_);
      gpu_stop_ = true;
    }
    gpu_cv_.notify_all();
    gpu_thread_.join();
  }
}

}  // namespace rwkv_duplex
