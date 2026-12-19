#pragma once

#include "config/app_config.h"
#include "speech/tts_interface.h"

#include <memory>
#include <optional>
#include <string>

namespace rwkv_duplex {

// Pure C++20 Microsoft Edge-TTS streaming client:
// - Exact Sec-MS-GEC v2 (CS64 + salted SHA-256) + automatic HTTP 403 Date clock-skew sync
// - Cross-platform OpenSSL TLS + RFC 6455 WebSocket + HTTP CONNECT proxy auto-discovery
// - Real-time streaming dr_mp3 MP3 -> 24kHz float32 PCM decoding
// - Automatic ZH / EN / YUE / JA / KO voice routing
class EdgeTtsBackend final : public TtsBackend {
 public:
  EdgeTtsBackend(
      std::string default_voice = "zh-CN-XiaoxiaoNeural",
      std::string english_voice = "en-US-AriaNeural",
      std::string proxy_url = "");
  ~EdgeTtsBackend() override;

  std::string name() const override { return "Edge-TTS (" + default_voice_ + ")"; }
  int sample_rate() const override { return 24000; }
  void warmup_async() override;

  bool synthesize_stream(
      const std::string& text,
      const std::string& preferred_lang,
      const std::atomic<bool>& cancel_flag,
      const std::function<void(const AudioChunk&)>& on_chunk) override;

  std::string select_voice(const std::string& text, const std::string& preferred_lang) const;

  // Exposed for unit parity testing against Python `edge_tts.drm.generate_sec_ms_gec_v2`
  static std::string generate_sec_ms_gec_v2(std::optional<double> unix_timestamp = std::nullopt);
  static std::string detect_system_proxy();

 private:
  struct PersistentWs;
  std::unique_ptr<PersistentWs> ws_;
  std::string default_voice_;
  std::string english_voice_;
  std::string proxy_url_;
};

// Offline synthetic tone TTS for `--mock` / CI tests (zero network dependency)
class ToneTestTtsBackend final : public TtsBackend {
 public:
  explicit ToneTestTtsBackend(int sample_rate = 24000) : sample_rate_(sample_rate) {}
  std::string name() const override { return "ToneTest-TTS (Offline)"; }
  int sample_rate() const override { return sample_rate_; }

  bool synthesize_stream(
      const std::string& text,
      const std::string& preferred_lang,
      const std::atomic<bool>& cancel_flag,
      const std::function<void(const AudioChunk&)>& on_chunk) override;

 private:
  int sample_rate_ = 24000;
};

std::unique_ptr<TtsBackend> create_tts_backend(const SpeechConfig& cfg);

}  // namespace rwkv_duplex
