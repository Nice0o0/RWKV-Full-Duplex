#include "server/webrtc_session.h"
#include "audio/resampler.h"
#include "audio/silero_vad.h"
#include "speech/edge_tts.h"
#include "speech/sherpa_tts.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstring>
#include <future>
#include <iostream>
#include <nlohmann/json.hpp>
#include <random>

#ifdef _WIN32
#include <windows.h>
#include <mmsystem.h>
#pragma comment(lib, "winmm.lib")
#endif

namespace rwkv_duplex {

namespace {

uint8_t extract_opus_payload_type(const rtc::Description::Media& media) {
  for (int pt : media.payloadTypes()) {
    const auto* rm = media.rtpMap(pt);
    if (!rm) continue;
    std::string fmt = rm->format;
    std::transform(fmt.begin(), fmt.end(), fmt.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (fmt == "opus") {
      return static_cast<uint8_t>(pt);
    }
  }
  return 111;
}

uint32_t random_u32() {
  static thread_local std::mt19937 rng{std::random_device{}()};
  return rng();
}

}  // namespace

// ---------------------------------------------------------------------------
// WebRtcAudioOutputSink
// ---------------------------------------------------------------------------

WebRtcAudioOutputSink::WebRtcAudioOutputSink() {
  int err = 0;
  encoder_ = opus_encoder_create(kSampleRate, 1, OPUS_APPLICATION_VOIP, &err);
  if (encoder_ && err == OPUS_OK) {
    opus_encoder_ctl(encoder_, OPUS_SET_BITRATE(64000));
    opus_encoder_ctl(encoder_, OPUS_SET_SIGNAL(OPUS_SIGNAL_VOICE));
    opus_encoder_ctl(encoder_, OPUS_SET_INBAND_FEC(1));
    opus_encoder_ctl(encoder_, OPUS_SET_COMPLEXITY(5));
  }
  rtp_timestamp_ = random_u32() & 0x0FFFFFFFu;
  pending_pcm_.reserve(kSamplesPerFrame * 2);
}

WebRtcAudioOutputSink::~WebRtcAudioOutputSink() {
  stop();
  if (encoder_) {
    opus_encoder_destroy(encoder_);
    encoder_ = nullptr;
  }
}

void WebRtcAudioOutputSink::attach_track(std::shared_ptr<rtc::Track> track, uint8_t opus_pt) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    track_ = std::move(track);
    opus_pt_ = opus_pt;
  }
  if (!pacing_thread_.joinable() && !stop_.load()) {
    pacing_thread_ = std::thread([this]() { pacing_loop(); });
  }
}

void WebRtcAudioOutputSink::stop() {
  if (stop_.exchange(true)) return;
  if (pacing_thread_.joinable()) {
    pacing_thread_.join();
  }
  std::lock_guard<std::mutex> lk(mu_);
  track_.reset();
  queue_.clear();
}

std::pair<double, double> WebRtcAudioOutputSink::enqueue_audio(
    const float* pcm_f32, size_t n, int sample_rate, int turn_id, int snapshot_id) {
  if (!pcm_f32 || n == 0) {
    std::lock_guard<std::mutex> lk(mu_);
    const double cur = exact_queued_pts_ms_locked();
    return {cur, cur};
  }

  auto pcm_48k = resample_mono_f32(pcm_f32, n, sample_rate, kSampleRate);
  std::lock_guard<std::mutex> lk(mu_);
  const double start_pts = exact_queued_pts_ms_locked();

  const auto now_tp = std::chrono::steady_clock::now();
  if (!playback_active_ && queue_.empty() && pending_pcm_.empty()) {
    first_queued_at_ = now_tp;
  }
  last_enqueued_at_ = now_tp;
  turn_audio_complete_ = false;

  // Append into continuous carry-over buffer so arbitrary chunk lengths (e.g. MP3 576-sample frames)
  // NEVER inject zero-padded silence gaps in the middle of words!
  const size_t old_sz = pending_pcm_.size();
  pending_pcm_.resize(old_sz + pcm_48k.size());
  for (size_t i = 0; i < pcm_48k.size(); ++i) {
    float s = std::clamp(pcm_48k[i], -1.0f, 1.0f);
    pending_pcm_[old_sz + i] = static_cast<int16_t>(std::lrintf(s * 32767.0f));
  }

  size_t consumed = 0;
  while (pending_pcm_.size() - consumed >= static_cast<size_t>(kSamplesPerFrame)) {
    QueuedFrame f;
    f.turn_id = turn_id;
    f.snapshot_id = snapshot_id;
    std::memcpy(f.pcm.data(), pending_pcm_.data() + consumed,
                static_cast<size_t>(kSamplesPerFrame) * sizeof(int16_t));
    queued_audio_pts_ms_ += static_cast<double>(kFrameMs);
    f.end_pts_ms = queued_audio_pts_ms_;
    queue_.push_back(std::move(f));
    consumed += static_cast<size_t>(kSamplesPerFrame);
  }
  if (consumed > 0) {
    pending_pcm_.erase(pending_pcm_.begin(), pending_pcm_.begin() + static_cast<std::ptrdiff_t>(consumed));
  }

  return {start_pts, exact_queued_pts_ms_locked()};
}

void WebRtcAudioOutputSink::flush(int /*turn_id*/, const std::string& /*reason*/) {
  std::lock_guard<std::mutex> lk(mu_);
  queue_.clear();
  pending_pcm_.clear();
  playback_active_ = false;
  turn_audio_complete_ = false;
  queued_audio_pts_ms_ = sent_audio_pts_ms_;
}

double WebRtcAudioOutputSink::get_sent_pts_ms() const {
  std::lock_guard<std::mutex> lk(mu_);
  return sent_audio_pts_ms_;
}

double WebRtcAudioOutputSink::get_idle_since_last_audio_ms() const {
  std::lock_guard<std::mutex> lk(mu_);
  if (!has_sent_audio_ || !queue_.empty() || !pending_pcm_.empty()) {
    return 0.0;
  }
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - last_audio_sent_at_)
      .count();
}

void WebRtcAudioOutputSink::mark_turn_audio_complete() {
  std::lock_guard<std::mutex> lk(mu_);
  turn_audio_complete_ = true;
}

bool WebRtcAudioOutputSink::is_playing() const {
  std::lock_guard<std::mutex> lk(mu_);
  return !queue_.empty() || !pending_pcm_.empty();
}

void WebRtcAudioOutputSink::pacing_loop() {
#ifdef _WIN32
  // Request 1ms Windows OS timer resolution (default 15.625ms causes severe 31ms/0ms RTP burst jitter!)
  timeBeginPeriod(1);
#endif
  std::array<int16_t, kSamplesPerFrame> silence{};
  std::array<unsigned char, 4000> opus_out{};
  auto next_tick = std::chrono::steady_clock::now();

  while (!stop_.load()) {
    next_tick += std::chrono::milliseconds(kFrameMs);
    auto now = std::chrono::steady_clock::now();
    if (now > next_tick + std::chrono::milliseconds(60)) {
      // Snap clock after OS stalls so we never burst-flood Opus packets
      next_tick = now;
    } else if (next_tick > now) {
      std::this_thread::sleep_until(next_tick);
    }
    if (stop_.load()) break;

    std::shared_ptr<rtc::Track> trk;
    std::array<int16_t, kSamplesPerFrame> pcm = silence;
    {
      std::lock_guard<std::mutex> lk(mu_);
      trk = track_;
      if (!queue_.empty()) {
        // Smooth 80ms (4-frame) startup jitter pre-buffer so Chrome never starves on the first packets
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - first_queued_at_)
                              .count();
        if (playback_active_ || queue_.size() >= 4 || turn_audio_complete_ || elapsed_ms >= 80) {
          playback_active_ = true;
          const auto& item = queue_.front();
          pcm = item.pcm;
          sent_audio_pts_ms_ = item.end_pts_ms;
          last_audio_sent_at_ = std::chrono::steady_clock::now();
          has_sent_audio_ = true;
          queue_.pop_front();
        }
      } else if (!pending_pcm_.empty()) {
        // Flush final <20ms tail immediately on end-of-turn or after >= 80ms idle
        auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - last_enqueued_at_)
                           .count();
        if (turn_audio_complete_ || idle_ms >= 80) {
          const double tail_ms =
              (static_cast<double>(pending_pcm_.size()) * 1000.0) / static_cast<double>(kSampleRate);
          std::memcpy(pcm.data(), pending_pcm_.data(), pending_pcm_.size() * sizeof(int16_t));
          pending_pcm_.clear();
          queued_audio_pts_ms_ += tail_ms;
          sent_audio_pts_ms_ = queued_audio_pts_ms_;
          last_audio_sent_at_ = std::chrono::steady_clock::now();
          has_sent_audio_ = true;
          playback_active_ = false;
          turn_audio_complete_ = false;
        }
      } else {
        playback_active_ = false;
        turn_audio_complete_ = false;
      }
    }

    if (!trk || !trk->isOpen() || !encoder_) {
      continue;
    }

    int encoded = opus_encode(
        encoder_, pcm.data(), kSamplesPerFrame, opus_out.data(), static_cast<opus_int32>(opus_out.size()));
    if (encoded > 0) {
      try {
        rtc::FrameInfo info(rtp_timestamp_);
        trk->sendFrame(reinterpret_cast<const rtc::byte*>(opus_out.data()),
                       static_cast<size_t>(encoded), info);
      } catch (...) {
      }
      rtp_timestamp_ += static_cast<uint32_t>(kSamplesPerFrame);
    }
  }
#ifdef _WIN32
  timeEndPeriod(1);
#endif
}

// ---------------------------------------------------------------------------
// SharedPhase2Assets
// ---------------------------------------------------------------------------

SharedPhase2Assets SharedPhase2Assets::discover(const AppConfig& cfg) {
  SharedPhase2Assets assets;
  if (cfg.duplex.phase != 2) return assets;
  auto bundle_dir = AppConfig::resolve_path(cfg.duplex.phase2_bundle_dir, cfg.root_dir);
  assets.encoder_onnx = bundle_dir / "sensevoice_encoder.onnx";
  assets.frontend_npz = bundle_dir / "sensevoice_frontend.npz";
  assets.projector_npz = bundle_dir / "audio_projector.npz";
  assets.ctc_npz = bundle_dir / "sensevoice_ctc.npz";
  if (!cfg.duplex.phase2_native_adapter_path.empty()) {
    assets.native_adapter_npz = AppConfig::resolve_path(cfg.duplex.phase2_native_adapter_path, cfg.root_dir);
  } else {
    auto auto_na = bundle_dir / "native_audio_adapter.npz";
    if (std::filesystem::exists(auto_na)) {
      assets.native_adapter_npz = auto_na;
    }
  }
  assets.ctrl_head_npz = bundle_dir / "ctrl_head.npz";
  assets.ctrl_init_state_pth = bundle_dir / "ctrl_init_state.pth";

  if (std::filesystem::exists(assets.encoder_onnx) &&
      std::filesystem::exists(assets.frontend_npz) &&
      std::filesystem::exists(assets.projector_npz)) {
    assets.available = true;
    if (std::filesystem::exists(assets.ctrl_head_npz)) {
      assets.ctrl_head = std::make_shared<ControlHead>(ControlHead::from_npz(assets.ctrl_head_npz));
    }
  }
  return assets;
}

// ---------------------------------------------------------------------------
// WebRtcSession
// ---------------------------------------------------------------------------

WebRtcSession::WebRtcSession(
    std::string session_id,
    const AppConfig& config,
    const RwkvEngine& engine,
    const SharedPhase2Assets& phase2_assets)
    : session_id_(std::move(session_id)), cfg_(config), engine_(engine) {
  int err = 0;
  decoder_ = opus_decoder_create(48000, 1, &err);
  out_ssrc_ = (random_u32() | 0x10000000u);

  auto vad = VadEngine::create(
      AppConfig::resolve_path(cfg_.speech.silero_onnx_path, cfg_.root_dir),
      cfg_.speech.vad_backend,
      cfg_.duplex.turn_taking.vad_speech_threshold,
      cfg_.duplex.turn_taking.rms_speech_threshold);
  std::unique_ptr<TtsBackend> tts;
  try {
    tts = create_tts_backend(cfg_.speech, cfg_.root_dir);
  } catch (const std::exception& tts_exc) {
    std::cerr << "[" << session_id_ << "] Requested TTS '" << cfg_.speech.tts_backend
              << "' unavailable (" << tts_exc.what() << "); falling back to Edge-TTS.\n";
    cfg_.speech.tts_backend = "edge";
    tts = create_tts_backend(cfg_.speech, cfg_.root_dir);
  }

  std::shared_ptr<SenseVoiceFrontend> fe;
  std::shared_ptr<ControlHead> head;
  std::filesystem::path init_state;
  if (phase2_assets.available) {
    fe = std::make_shared<SenseVoiceFrontend>(
        phase2_assets.encoder_onnx,
        phase2_assets.frontend_npz,
        phase2_assets.projector_npz,
        std::filesystem::exists(phase2_assets.ctc_npz) ? phase2_assets.ctc_npz : std::filesystem::path{},
        4,
        4,
        std::filesystem::exists(phase2_assets.native_adapter_npz) ? phase2_assets.native_adapter_npz
                                                                  : std::filesystem::path{});
    head = phase2_assets.ctrl_head;
    if (std::filesystem::exists(phase2_assets.ctrl_init_state_pth)) {
      init_state = phase2_assets.ctrl_init_state_pth;
    }
    std::cout << "[" << session_id_ << "] Loaded Phase 2 L2 frontend (ctc="
              << (fe->has_ctc_asr() ? "yes" : "no")
              << ", native_audio_in=" << (fe->has_native_audio_adapter() ? "yes" : "no")
              << ", plugin_head=" << (head && head->loaded() ? "yes" : "no")
              << ", state_tuning=" << (!init_state.empty() ? "yes" : "no") << ")\n";
  }

  orchestrator_ = std::make_unique<DuplexOrchestrator>(
      cfg_,
      engine_,
      std::move(vad),
      std::move(tts),
      out_sink_,
      [this](const std::string& json_payload) { send_telemetry(json_payload); },
      std::move(fe),
      std::move(head),
      init_state);

  rtc::Configuration pc_cfg;
  pc_cfg.disableAutoNegotiation = true;
  pc_cfg.enableIceTcp = false;
  // Bind all interfaces (default) so libjuice matches Chrome's LAN/loopback host candidates;
  // Clash/VPN fake-IP (198.18.0.0/15) & link-local candidates are filtered from the returned SDP.
  pc_ = std::make_shared<rtc::PeerConnection>(pc_cfg);

  in_thread_ = std::thread([this]() { inbound_audio_loop(); });
  cmd_thread_ = std::thread([this]() { dc_worker_loop(); });
}

WebRtcSession::~WebRtcSession() {
  close();
  if (decoder_) {
    opus_decoder_destroy(decoder_);
    decoder_ = nullptr;
  }
}

void WebRtcSession::setup_track(const std::shared_ptr<rtc::Track>& track, uint8_t opus_pt) {
  {
    std::lock_guard<std::mutex> lk(dc_mu_);
    if (closed_.load()) return;
    audio_track_ = track;
  }

  auto desc = track->description();
  desc.clearSSRCs();
  for (const auto& attr : desc.attributes()) {
    if (attr.rfind("msid:", 0) == 0 || attr == "msid") {
      desc.removeAttribute(attr);
    }
  }
  desc.addSSRC(out_ssrc_, "rwkv-duplex-audio", "rwkv-stream", "rwkv-audio-track");
  track->setDescription(desc);

  auto rtp_cfg = std::make_shared<rtc::RtpPacketizationConfig>(
      out_ssrc_, "rwkv-duplex-audio", opus_pt, 48000);
  auto packetizer = std::make_shared<rtc::RtpPacketizer>(rtp_cfg);
  auto sr_reporter = std::make_shared<rtc::RtcpSrReporter>(rtp_cfg);
  auto depacketizer = std::make_shared<rtc::RtpDepacketizer>(48000);
  packetizer->addToChain(sr_reporter);
  packetizer->addToChain(depacketizer);
  track->setMediaHandler(packetizer);

  auto weak_self = weak_from_this();
  track->onOpen([weak_self, track, opus_pt]() {
    auto self = weak_self.lock();
    if (!self || self->closed_.load()) return;
    std::cout << "[" << self->session_id_ << "] Audio track OPEN (mid=" << track->mid()
              << ", pt=" << static_cast<int>(opus_pt) << ")\n";
    self->out_sink_.attach_track(track, opus_pt);
  });

  track->onFrame([weak_self](rtc::binary data, rtc::FrameInfo /*info*/) {
    auto self = weak_self.lock();
    if (!self || self->closed_.load() || data.empty()) return;
    {
      std::lock_guard<std::mutex> lk(self->in_mu_);
      if (self->in_packets_.size() < 200) {  // Cap queue at ~4s to prevent unbounded lag
        self->in_packets_.push_back(std::move(data));
      }
    }
    self->in_cv_.notify_one();
  });
}

WebRtcSession::AnswerResult WebRtcSession::accept_offer(
    const std::string& sdp, const std::string& type) {
  orchestrator_->initialize();

  rtc::Description remote_desc(sdp, type);
  uint8_t negotiated_opus_pt = 111;
  for (int i = 0; i < remote_desc.mediaCount(); ++i) {
    auto entry = remote_desc.media(i);
    if (auto* media = std::get_if<rtc::Description::Media*>(&entry);
        media != nullptr && *media != nullptr && (*media)->type() == "audio") {
      negotiated_opus_pt = extract_opus_payload_type(**media);
      break;
    }
  }

  auto gather_prom = std::make_shared<std::promise<void>>();
  auto gather_done = std::make_shared<std::atomic<bool>>(false);
  auto gather_fut = gather_prom->get_future();

  pc_->onGatheringStateChange([gather_prom, gather_done](rtc::PeerConnection::GatheringState state) {
    if (state == rtc::PeerConnection::GatheringState::Complete) {
      if (!gather_done->exchange(true)) {
        gather_prom->set_value();
      }
    }
  });

  auto weak_self = weak_from_this();
  pc_->onStateChange([weak_self](rtc::PeerConnection::State state) {
    auto self = weak_self.lock();
    if (!self) return;
    std::cout << "[" << self->session_id_ << "] WebRTC state: " << state << std::endl;
    if (state == rtc::PeerConnection::State::Failed ||
        state == rtc::PeerConnection::State::Closed) {
      if (!self->closed_.load()) {
        // Close asynchronously off libdatachannel's callback thread to prevent self-join deadlock
        std::thread([self]() { self->close(); }).detach();
      }
    }
  });

  pc_->onIceStateChange([weak_self](rtc::PeerConnection::IceState state) {
    auto self = weak_self.lock();
    if (!self) return;
    std::cout << "[" << self->session_id_ << "] ICE state: " << state << std::endl;
  });

  pc_->onDataChannel([weak_self](std::shared_ptr<rtc::DataChannel> dc) {
    auto self = weak_self.lock();
    if (!self || self->closed_.load()) return;
    std::cout << "[" << self->session_id_ << "] DataChannel connected: " << dc->label() << std::endl;
    {
      std::lock_guard<std::mutex> lk(self->dc_mu_);
      self->dc_ = dc;
    }
    auto info_sent = std::make_shared<std::atomic<bool>>(false);
    auto send_once = [weak_self, info_sent]() {
      auto s = weak_self.lock();
      if (s && !info_sent->exchange(true) && !s->closed_.load() && s->orchestrator_) {
        s->orchestrator_->emit_session_info();
      }
    };
    dc->onOpen(send_once);
    dc->onMessage([weak_self](rtc::message_variant msg) {
      auto s = weak_self.lock();
      if (!s || s->closed_.load()) return;
      if (auto* str = std::get_if<std::string>(&msg)) {
        s->enqueue_dc_message(*str);
      }
    });
    if (dc->isOpen()) {
      send_once();
    }
  });

  pc_->onTrack([weak_self, negotiated_opus_pt](std::shared_ptr<rtc::Track> track) {
    auto self = weak_self.lock();
    if (!self || self->closed_.load()) return;
    if (track && track->description().type() == "audio") {
      std::cout << "[" << self->session_id_ << "] Negotiated audio track (mid=" << track->mid() << ")\n";
      self->setup_track(track, negotiated_opus_pt);
    }
  });

  // Set remote offer -> triggers onTrack -> attach SSRC/MSID/Opus handlers -> generate answer!
  pc_->setRemoteDescription(remote_desc);
  pc_->setLocalDescription(rtc::Description::Type::Answer);

  // Wait for ICE candidates to finish gathering (non-trickle SDP answer for web/app.js)
  if (pc_->gatheringState() != rtc::PeerConnection::GatheringState::Complete) {
    gather_fut.wait_for(std::chrono::milliseconds(2000));
  }

  auto local_opt = pc_->localDescription();
  if (!local_opt.has_value()) {
    throw std::runtime_error("Failed to generate local WebRTC SDP answer");
  }
  // Filter out Clash/VPN fake-IP (198.18.0.0/15) and APIPA (169.254.0.0/16) ICE candidates
  std::string raw_sdp = local_opt->generateSdp();
  std::string clean_sdp;
  clean_sdp.reserve(raw_sdp.size());
  size_t pos = 0;
  while (pos < raw_sdp.size()) {
    size_t nl = raw_sdp.find("\r\n", pos);
    std::string line = (nl == std::string::npos) ? raw_sdp.substr(pos) : raw_sdp.substr(pos, nl - pos);
    bool drop = (line.rfind("a=candidate:", 0) == 0) &&
                (line.find(" 198.18.") != std::string::npos ||
                 line.find(" 198.19.") != std::string::npos ||
                 line.find(" 169.254.") != std::string::npos);
    if (!drop) {
      clean_sdp += line;
      if (nl != std::string::npos) clean_sdp += "\r\n";
    }
    if (nl == std::string::npos) break;
    pos = nl + 2;
  }
  return AnswerResult{
      session_id_,
      std::move(clean_sdp),
      local_opt->typeString(),
  };
}

void WebRtcSession::send_telemetry(const std::string& json_payload) {
  std::shared_ptr<rtc::DataChannel> dc;
  {
    std::lock_guard<std::mutex> lk(dc_mu_);
    dc = dc_;
  }
  if (dc && dc->isOpen()) {
    try {
      dc->send(json_payload);
    } catch (...) {
    }
  }
}

void WebRtcSession::enqueue_dc_message(std::string raw_msg) {
  if (closed_.load()) return;
  {
    std::lock_guard<std::mutex> lk(cmd_mu_);
    cmd_queue_.push_back(std::move(raw_msg));
  }
  cmd_cv_.notify_one();
}

void WebRtcSession::dc_worker_loop() {
  while (true) {
    std::string raw;
    {
      std::unique_lock<std::mutex> lk(cmd_mu_);
      cmd_cv_.wait(lk, [&]() { return closed_.load() || !cmd_queue_.empty(); });
      if (closed_.load() && cmd_queue_.empty()) break;
      raw = std::move(cmd_queue_.front());
      cmd_queue_.pop_front();
    }
    if (closed_.load() || !orchestrator_) break;

    try {
      auto j = nlohmann::json::parse(raw);
      std::string msg_type = j.value("type", "");
      if (msg_type == "playback_ack") {
        if (j.contains("buffer_ms") && j["buffer_ms"].is_number()) {
          orchestrator_->update_client_buffer_ms(j["buffer_ms"].get<double>());
        }
        if (j.contains("played_ms") && j["played_ms"].is_number()) {
          orchestrator_->update_client_played_ms(j["played_ms"].get<double>());
        }
      } else if (msg_type == "browser_asr") {
        orchestrator_->handle_browser_asr_transcript(
            j.value("text", ""), j.value("is_final", false), j.value("from_mic", true));
      } else if (msg_type == "text_turn") {
        orchestrator_->handle_text_turn(j.value("text", ""));
      } else if (msg_type == "force_barge_in") {
        std::string txt = (j.contains("text") && j["text"].is_string()) ? j["text"].get<std::string>() : "";
        orchestrator_->force_barge_in(txt);
      } else if (msg_type == "toggle_pid_gate") {
        orchestrator_->set_pid_gate_enabled(j.value("enabled", true));
      } else if (msg_type == "set_nearfield_rms") {
        orchestrator_->set_nearfield_rms_threshold(j.value("threshold", 0.018f));
      } else if (msg_type == "set_tts_backend") {
        std::string mode = j.value("tts_backend", "");
        if (!mode.empty()) {
          SpeechConfig sc = cfg_.speech;
          sc.tts_backend = mode;
          try {
            auto new_tts = create_tts_backend(sc, cfg_.root_dir);
            cfg_.speech.tts_backend = mode;
            orchestrator_->set_tts_backend(std::shared_ptr<TtsBackend>(std::move(new_tts)));
          } catch (const std::exception& tts_err) {
            nlohmann::json err_ev = {
                {"type", "tts_error"},
                {"message", tts_err.what()},
            };
            send_telemetry(err_ev.dump());
          }
        }
      } else if (msg_type == "reset_session") {
        orchestrator_->reset_session();
      }
    } catch (const std::exception& exc) {
      std::cerr << "[" << session_id_ << "] DataChannel msg error: " << exc.what() << "\n";
    }
  }
}

void WebRtcSession::inbound_audio_loop() {
  std::vector<float> decode_buf(5760, 0.0f);  // up to 120ms @ 48kHz
  std::vector<float> pcm_16k_fifo;
  pcm_16k_fifo.reserve(1600);
  Resampler48To16 resampler;
  constexpr size_t kChunk16k = 320;  // 20ms @ 16kHz

  while (true) {
    rtc::binary pkt;
    {
      std::unique_lock<std::mutex> lk(in_mu_);
      in_cv_.wait(lk, [&]() { return closed_.load() || !in_packets_.empty(); });
      if (closed_.load()) break;
      pkt = std::move(in_packets_.front());
      in_packets_.pop_front();
    }

    if (!decoder_ || pkt.empty() || !orchestrator_) continue;
    int decoded = opus_decode_float(
        decoder_,
        reinterpret_cast<const unsigned char*>(pkt.data()),
        static_cast<opus_int32>(pkt.size()),
        decode_buf.data(),
        static_cast<int>(decode_buf.size()),
        0);
    if (decoded <= 0) continue;

    auto pcm_16k = resampler.process(decode_buf.data(), static_cast<size_t>(decoded));
    pcm_16k_fifo.insert(pcm_16k_fifo.end(), pcm_16k.begin(), pcm_16k.end());
    while (pcm_16k_fifo.size() >= kChunk16k && !closed_.load()) {
      try {
        orchestrator_->process_audio_frame(pcm_16k_fifo.data(), kChunk16k, 16000);
      } catch (const std::exception& exc) {
        std::cerr << "[" << session_id_ << "] inbound audio error: " << exc.what() << "\n";
      } catch (...) {
        std::cerr << "[" << session_id_ << "] inbound audio unknown error\n";
      }
      pcm_16k_fifo.erase(pcm_16k_fifo.begin(), pcm_16k_fifo.begin() + static_cast<std::ptrdiff_t>(kChunk16k));
    }
  }
}

void WebRtcSession::close() {
  if (closed_.exchange(true)) return;
  in_cv_.notify_all();
  cmd_cv_.notify_all();
  out_sink_.stop();

  std::shared_ptr<rtc::DataChannel> old_dc;
  std::shared_ptr<rtc::Track> old_track;
  {
    std::lock_guard<std::mutex> lk(dc_mu_);
    old_dc = std::move(dc_);
    old_track = std::move(audio_track_);
  }
  if (old_dc) {
    try {
      old_dc->resetCallbacks();
      old_dc->close();
    } catch (...) {
    }
  }
  if (old_track) {
    try {
      old_track->resetCallbacks();
      old_track->close();
    } catch (...) {
    }
  }
  if (pc_) {
    try {
      pc_->resetCallbacks();
      pc_->close();
    } catch (...) {
    }
  }

  if (in_thread_.joinable()) in_thread_.join();
  if (cmd_thread_.joinable()) cmd_thread_.join();
  if (orchestrator_) {
    orchestrator_->close();
  }
}

}  // namespace rwkv_duplex
