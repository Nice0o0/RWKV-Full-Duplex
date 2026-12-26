#pragma once

#include "config/app_config.h"
#include "speech/tts_interface.h"

#include <filesystem>
#include <memory>
#include <string>

namespace rwkv_duplex {

enum class SherpaTtsKind {
  Kokoro,
  Matcha,
};

// Pure C++20 offline local neural TTS backend powered by sherpa-onnx C API (Apache-2.0, zero GPL):
// - Kokoro-v1.1-zh (82M StyleTTS2 INT8/FP32, 24kHz, 103 ZH/EN voices, natural prosody)
// - Matcha-icefall-zh-en + Vocos-16kHz (ultra-fast CPU flow-matching, ~40-100ms TTFA, 0 VRAM)
// Shares loaded ONNX engine handles across WebRTC sessions (0ms session start after first load).
class SherpaLocalTtsBackend final : public TtsBackend {
 public:
  SherpaLocalTtsBackend(
      SherpaTtsKind kind,
      std::filesystem::path model_dir,
      std::filesystem::path root_dir,
      int target_sample_rate = 24000,
      int speaker_id = -1,
      float speed = 1.05f,
      int num_threads = 4);
  ~SherpaLocalTtsBackend() override;

  std::string name() const override;
  int sample_rate() const override { return target_sr_; }
  void warmup_async() override;

  bool synthesize_stream(
      const std::string& text,
      const std::string& preferred_lang,
      const std::atomic<bool>& cancel_flag,
      const std::function<void(const AudioChunk&)>& on_chunk) override;

  static bool is_compiled_in();
  static bool is_model_available(
      SherpaTtsKind kind,
      const std::filesystem::path& model_dir,
      const std::filesystem::path& root_dir);
  static void clear_cache();
  static std::string normalize_text_for_tts(const std::string& raw, bool is_zh);
  static bool has_speakable_text(const std::string& s);

 private:
  struct SharedEngine;
  SherpaTtsKind kind_;
  std::filesystem::path model_dir_;
  std::filesystem::path root_dir_;
  int target_sr_ = 24000;
  int speaker_id_ = -1;  // -1 = auto (Kokoro: 3=zf_001 for ZH, 0=af_maple for EN; Matcha: 0)
  float speed_ = 1.05f;
  int num_threads_ = 4;
  std::shared_ptr<SharedEngine> engine_;
  std::string display_name_;
};

// Unified factory: supports "auto", "edge", "kokoro", "matcha", "mock"/"tone"
std::unique_ptr<TtsBackend> create_tts_backend(
    const SpeechConfig& cfg,
    const std::filesystem::path& root_dir = std::filesystem::current_path());

}  // namespace rwkv_duplex
