#pragma once

#include "audio/sensevoice_frontend.h"
#include "audio/silero_vad.h"
#include "config/app_config.h"
#include "duplex/arbitrator.h"
#include "duplex/control_head.h"
#include "duplex/fsm.h"
#include "duplex/pid_gate.h"
#include "duplex/state_ring_manager.h"
#include "duplex/text_chunker.h"
#include "rwkv/rwkv_engine.h"
#include "speech/tts_interface.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rwkv_duplex {

// Abstract outbound audio sink (implemented by WebRTC Opus track or headless NullAudioOutputSink)
class AudioOutputSink {
 public:
  virtual ~AudioOutputSink() = default;
  // Returns (start_pts_ms, end_pts_ms)
  virtual std::pair<double, double> enqueue_audio(
      const float* pcm_f32, size_t n, int sample_rate, int turn_id, int snapshot_id) = 0;
  virtual void flush(int turn_id, const std::string& reason) = 0;
  virtual double get_sent_pts_ms() const = 0;
  virtual double get_idle_since_last_audio_ms() const { return 0.0; }
  virtual void mark_turn_audio_complete() {}
  virtual bool is_playing() const = 0;
};

// Headless in-memory audio sink for automated tests & benchmarks
class NullAudioOutputSink final : public AudioOutputSink {
 public:
  struct EnqueuedChunk {
    int turn_id = 0;
    int snapshot_id = 0;
    double start_pts_ms = 0.0;
    double end_pts_ms = 0.0;
    size_t samples = 0;
    int sample_rate = 24000;
  };

  std::pair<double, double> enqueue_audio(
      const float* pcm_f32, size_t n, int sample_rate, int turn_id, int snapshot_id) override;
  void flush(int turn_id, const std::string& reason) override;
  double get_sent_pts_ms() const override;
  bool is_playing() const override;

  void set_playing(bool playing);
  std::vector<EnqueuedChunk> chunks() const;
  std::vector<std::pair<int, std::string>> flushes() const;

 private:
  mutable std::mutex mu_;
  double pts_ms_ = 0.0;
  bool playing_ = false;
  std::vector<EnqueuedChunk> chunks_;
  std::vector<std::pair<int, std::string>> flushes_;
};

// Coordinates full-duplex RWKV-7 streaming inference, StateRingBuffer rollback,
// PID silence freeze, Silero VAD, SenseVoice 4-header L2-Plugin control, and streaming TTS.
class DuplexOrchestrator {
 public:
  using TelemetryCallback = std::function<void(const std::string& json_payload)>;

  DuplexOrchestrator(
      const AppConfig& config,
      const RwkvEngine& engine,
      std::unique_ptr<VadEngine> vad,
      std::unique_ptr<TtsBackend> tts,
      AudioOutputSink& audio_sink,
      TelemetryCallback emit_json = nullptr,
      std::shared_ptr<SenseVoiceFrontend> audio_frontend = nullptr,
      std::shared_ptr<ControlHead> ctrl_head = nullptr,
      const std::filesystem::path& ctrl_init_state_pth = {});

  ~DuplexOrchestrator();

  DuplexOrchestrator(const DuplexOrchestrator&) = delete;
  DuplexOrchestrator& operator=(const DuplexOrchestrator&) = delete;

  void initialize();
  void emit_session_info();
  void close();

  DuplexState fsm_state() const;
  RingStats ring_stats() const { return ring_.stats(); }
  bool is_l2_plugin() const { return l2_hybrid_ && ctrl_head_ != nullptr && ctrl_head_->loaded(); }
  bool is_native_audio_in() const { return frontend_ != nullptr && frontend_->has_native_audio_adapter(); }

  // Process one 20ms 16kHz mono float32 frame from WebRTC inbound track
  void process_audio_frame(const float* pcm_16k_f32, size_t n, int sample_rate = 16000);

  // Client DataChannel commands
  void update_client_played_ms(double played_ms);
  void update_client_buffer_ms(double buffer_ms);
  void handle_browser_asr_transcript(const std::string& text, bool is_final, bool from_mic_asr = false);
  void handle_text_turn(const std::string& text);
  std::optional<RollbackResult> force_barge_in(const std::string& new_user_text = "");
  void set_pid_gate_enabled(bool enabled);
  void set_nearfield_rms_threshold(float threshold);
  void set_tts_backend(std::shared_ptr<TtsBackend> new_tts);
  void reset_session();

  // Wait until current assistant turn (generation + TTS) completes (used in tests)
  void wait_active_turn_done(int timeout_ms = 30000);

 private:
  struct PrefetchSlot {
    std::string clause;
    int snapshot_id = 0;
    std::string committed_up_to;
    bool is_end = false;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<AudioChunk> chunks;
    bool done = false;
    std::thread worker;
  };

  struct SpokenMilestone {
    double start_pts_ms = 0.0;
    double end_pts_ms = 0.0;
    std::string prev_committed;
    std::string committed_up_to;
  };

  struct TurnContext {
    int turn_id = 0;
    std::atomic<bool> cancel{false};
    std::atomic<bool> gen_done{false};
    std::atomic<bool> tts_done{false};
    std::atomic<bool> completed{false};
    std::atomic<bool> state_modified{false};
    double started_at_ms = 0.0;
    bool first_audio_sent = false;
    std::string preferred_tts_lang;

    mutable std::mutex text_mu;
    std::string full_generated_text;
    std::string committed_spoken_text;

    std::mutex milestone_mu;
    std::vector<SpokenMilestone> milestones;

    std::mutex queue_mu;
    std::condition_variable queue_cv;
    std::deque<std::shared_ptr<PrefetchSlot>> tts_queue;

    // Limit concurrent Edge-TTS connections per turn (default 3) for smooth pipelining
    std::mutex inflight_mu;
    std::condition_variable inflight_cv;
    int inflight_tts = 0;

    std::thread gen_thread;
    std::thread tts_thread;
    std::thread progress_thread;
  };

  struct L2StepDecision {
    ControlToken token = ControlToken::Ignore;
    std::array<float, 3> probs{0.0f, 1.0f, 0.0f};
    double frontend_ms = 0.0;
    double rwkv_ms = 0.0;
  };

  // Dedicated single-thread GPU actor so CUDA state & ring DMA stay 100% deterministic
  template <typename Fn>
  auto run_gpu(Fn&& fn) -> decltype(fn()) {
    using R = decltype(fn());
    auto prom = std::make_shared<std::promise<R>>();
    auto fut = prom->get_future();
    {
      std::lock_guard<std::mutex> lk(gpu_mu_);
      if (gpu_stop_) {
        throw std::runtime_error("DuplexOrchestrator GPU worker already stopped");
      }
      gpu_tasks_.emplace_back([prom, f = std::forward<Fn>(fn)]() mutable {
        try {
          if constexpr (std::is_void_v<R>) {
            f();
            prom->set_value();
          } else {
            prom->set_value(f());
          }
        } catch (...) {
          prom->set_exception(std::current_exception());
        }
      });
    }
    gpu_cv_.notify_one();
    return fut.get();
  }

  void gpu_worker_loop();
  void prefill_system_gpu();
  void reset_l2_ctrl_state_gpu();
  L2StepDecision step_l2_control_slice(const float* pcm_slice, size_t n, bool assistant_speaking, bool allow_new_response);

  void emit_json(const std::string& payload);
  void handle_fsm_transition(const TransitionRecord& rec);
  double get_effective_played_ms() const;
  bool has_recent_nearfield_speech(double now_ms, double window_ms = 1500.0) const;
  void clear_browser_partial_state();
  std::optional<std::string> check_browser_listening_endpoint(double now_ms);

  void process_phase2_hybrid_audio_frame(
      const float* pcm_16k,
      size_t n,
      double frame_ms,
      double now_ms,
      float vad_prob,
      float vad_rms,
      bool is_nearfield_speech,
      const std::vector<float>& pre_roll_pcm);

  std::shared_ptr<TurnContext> cancel_active_turn(const std::string& reason);
  std::optional<RollbackResult> execute_barge_in_rollback(const std::string& reason);

  void trigger_assistant_turn(
      const std::string& display_user_text,
      const std::string& llm_user_text = "",
      const std::string& preferred_tts_lang = "",
      std::vector<uint16_t> native_audio_embeds_f16 = {},
      int native_audio_tokens = 0);

  void generate_turn_worker(
      std::shared_ptr<TurnContext> turn,
      std::string prompt_user_text,
      bool interrupted_prev,
      bool pre_assistant_cont,
      std::vector<uint16_t> native_audio_embeds_f16 = {},
      int native_audio_tokens = 0);

  void tts_turn_worker(std::shared_ptr<TurnContext> turn);

  void emit_latency_metrics(
      int turn_id,
      std::optional<double> ttfa_ms = std::nullopt,
      std::optional<double> barge_in_ms = std::nullopt,
      std::optional<double> rwkv_decode_ms_per_tok = std::nullopt,
      std::optional<double> ring_restore_ms = std::nullopt);

  static double steady_now_ms();

  std::shared_ptr<TtsBackend> get_tts() const {
    std::lock_guard<std::mutex> lk(tts_mu_);
    return tts_;
  }

  AppConfig cfg_;
  const RwkvEngine& engine_;
  std::unique_ptr<VadEngine> vad_;
  mutable std::mutex tts_mu_;
  std::shared_ptr<TtsBackend> tts_;
  AudioOutputSink& sink_;
  TelemetryCallback emit_;

  // GPU actor thread
  std::mutex gpu_mu_;
  std::condition_variable gpu_cv_;
  std::deque<std::function<void()>> gpu_tasks_;
  bool gpu_stop_ = false;
  std::thread gpu_thread_;

  // GPU states (ONLY touched inside gpu_thread_)
  std::unique_ptr<RwkvState> state_;
  std::unique_ptr<RwkvState> l2_ctrl_state_;
  std::unique_ptr<RwkvState> l2_ctrl_init_state_;
  std::vector<uint16_t> a_start_embed_f16_;
  std::vector<uint16_t> a_end_embed_f16_;

  StateRingManager ring_;
  PidSilenceGate pid_gate_;
  Phase1Arbitrator arbitrator_;
  TurnTakingFSM fsm_;

  // Optional L2-Plugin / L2-Hybrid frontend & control head
  std::shared_ptr<SenseVoiceFrontend> frontend_;
  std::shared_ptr<ControlHead> ctrl_head_;
  bool l2_hybrid_ = false;

  // Serializes turn transitions, barge-in rollbacks, resets, and TTS swaps across audio & DC threads
  std::recursive_mutex turn_op_mu_;

  // Orchestrator state (protected by ctrl_mu_)
  mutable std::mutex ctrl_mu_;
  std::atomic<bool> closed_{false};
  bool has_system_prefilled_ = false;
  bool pending_interrupted_prefix_ = false;
  bool pending_pre_assistant_continuation_ = false;
  int turn_counter_ = 0;
  uint64_t session_epoch_ = 0;
  std::string rwkv_context_;  // Exact verbatim prompt stream currently inside RWKV-7 GPU state
  int rwkv_elapsed_tokens_ = 0;
  std::vector<int> last_assistant_opening_tokens_;
  std::shared_ptr<TurnContext> active_turn_;

  // Audio / VAD / Browser ASR tracking
  uint64_t audio_frames_received_ = 0;
  double last_nearfield_speech_ms_ = -1e9;
  double nearfield_silence_ms_ = 0.0;
  double last_vad_emit_ms_ = 0.0;
  double arbitrate_start_wall_ms_ = 0.0;
  std::string browser_partial_text_;
  double browser_partial_updated_ms_ = 0.0;
  double browser_listening_started_ms_ = 0.0;
  std::string last_auto_committed_text_;
  double last_auto_committed_ms_ = 0.0;

  // Client playback clock
  mutable std::mutex played_mu_;
  std::optional<double> client_played_ms_;
  double client_played_updated_ms_ = 0.0;
  std::optional<double> client_buffer_ms_;
  double client_buffer_updated_ms_ = 0.0;

  // L2-Hybrid buffers
  size_t recent_pre_roll_samples_ = 3840;  // Derived from cfg.duplex.pid_gate.pre_roll_ms @ sample_rate_in
  std::deque<float> recent_pcm_16k_;
  std::vector<float> l2_pcm_buf_;
  std::vector<float> l2_utt_pcm_;
  std::vector<float> l2_overlap_pcm_;
  double l2_overlap_silence_ms_ = 0.0;
  int l2_overlap_inc_slices_ = 0;
  int l2_speech_slices_ = 0;
  int l2_post_silence_slices_ = 0;
  int l2_partial_counter_ = 0;
  bool l2_user_spoke_in_turn_ = false;
  std::string l2_browser_caption_;
  std::optional<int> l2_user_bubble_turn_id_;
};

}  // namespace rwkv_duplex
