#pragma once

#include "audio/sensevoice_frontend.h"
#include "config/app_config.h"
#include "duplex/control_head.h"
#include "duplex/orchestrator.h"
#include "rwkv/rwkv_engine.h"

#include <opus/opus.h>
#include <rtc/rtc.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rwkv_duplex {

// Interruptible 48kHz 20ms Opus WebRTC audio sink with exact monotonic PTS accounting.
class WebRtcAudioOutputSink final : public AudioOutputSink {
 public:
  static constexpr int kSampleRate = 48000;
  static constexpr int kFrameMs = 20;
  static constexpr int kSamplesPerFrame = kSampleRate * kFrameMs / 1000;  // 960

  WebRtcAudioOutputSink();
  ~WebRtcAudioOutputSink() override;

  void attach_track(std::shared_ptr<rtc::Track> track, uint8_t opus_pt);
  void stop();

  std::pair<double, double> enqueue_audio(
      const float* pcm_f32, size_t n, int sample_rate, int turn_id, int snapshot_id) override;
  void flush(int turn_id, const std::string& reason) override;
  double get_sent_pts_ms() const override;
  double get_idle_since_last_audio_ms() const override;
  void mark_turn_audio_complete() override;
  bool is_playing() const override;

 private:
  struct QueuedFrame {
    std::array<int16_t, kSamplesPerFrame> pcm{};
    int turn_id = 0;
    int snapshot_id = 0;
    double end_pts_ms = 0.0;
  };

  double exact_queued_pts_ms_locked() const {
    return queued_audio_pts_ms_ +
           (static_cast<double>(pending_pcm_.size()) * 1000.0) / static_cast<double>(kSampleRate);
  }
  void pacing_loop();

  OpusEncoder* encoder_ = nullptr;
  mutable std::mutex mu_;
  std::shared_ptr<rtc::Track> track_;
  uint8_t opus_pt_ = 111;
  std::vector<int16_t> pending_pcm_;  // Continuous carry-over buffer (prevents mid-word zero-padding!)
  std::deque<QueuedFrame> queue_;
  double queued_audio_pts_ms_ = 0.0;  // End PTS of complete 20ms frames queued so far
  double sent_audio_pts_ms_ = 0.0;
  uint32_t rtp_timestamp_ = 0;
  bool playback_active_ = false;
  bool turn_audio_complete_ = false;
  bool has_sent_audio_ = false;
  std::chrono::steady_clock::time_point first_queued_at_{};
  std::chrono::steady_clock::time_point last_enqueued_at_{};
  std::chrono::steady_clock::time_point last_audio_sent_at_{};

  std::atomic<bool> stop_{false};
  std::thread pacing_thread_;
};

// Shared immutable heavy models loaded once at server startup and reused across WebRTC sessions
struct SharedPhase2Assets {
  std::filesystem::path encoder_onnx;
  std::filesystem::path frontend_npz;
  std::filesystem::path projector_npz;
  std::filesystem::path ctc_npz;
  std::filesystem::path native_adapter_npz;
  std::filesystem::path ctrl_head_npz;
  std::filesystem::path ctrl_init_state_pth;
  std::shared_ptr<ControlHead> ctrl_head;
  bool available = false;

  static SharedPhase2Assets discover(const AppConfig& cfg);
};

// Owns one browser WebRTC PeerConnection + Opus audio tracks + DataChannel + DuplexOrchestrator.
class WebRtcSession : public std::enable_shared_from_this<WebRtcSession> {
 public:
  WebRtcSession(
      std::string session_id,
      const AppConfig& config,
      const RwkvEngine& engine,
      const SharedPhase2Assets& phase2_assets);
  ~WebRtcSession();

  struct AnswerResult {
    std::string session_id;
    std::string sdp;
    std::string type;
  };

  AnswerResult accept_offer(const std::string& sdp, const std::string& type);
  void close();
  bool is_closed() const { return closed_.load(); }
  const std::string& session_id() const { return session_id_; }

 private:
  void setup_track(const std::shared_ptr<rtc::Track>& track, uint8_t opus_pt);
  void send_telemetry(const std::string& json_payload);
  void enqueue_dc_message(std::string raw_msg);
  void dc_worker_loop();
  void inbound_audio_loop();

  std::string session_id_;
  AppConfig cfg_;
  const RwkvEngine& engine_;
  std::shared_ptr<rtc::PeerConnection> pc_;
  std::shared_ptr<rtc::Track> audio_track_;
  std::mutex dc_mu_;
  std::shared_ptr<rtc::DataChannel> dc_;

  WebRtcAudioOutputSink out_sink_;
  std::unique_ptr<DuplexOrchestrator> orchestrator_;

  // Inbound Opus decode thread (decouples libdatachannel callback from VAD/SenseVoice/GPU)
  OpusDecoder* decoder_ = nullptr;
  std::mutex in_mu_;
  std::condition_variable in_cv_;
  std::deque<rtc::binary> in_packets_;
  std::thread in_thread_;

  // Control DataChannel worker thread (decouples SCTP callback from GPU prefill/rollback)
  std::mutex cmd_mu_;
  std::condition_variable cmd_cv_;
  std::deque<std::string> cmd_queue_;
  std::thread cmd_thread_;

  uint32_t out_ssrc_ = 0x52574B56u;  // "RWKV"
  std::atomic<bool> closed_{false};
};

}  // namespace rwkv_duplex
