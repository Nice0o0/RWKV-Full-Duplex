#pragma once

#include <atomic>
#include <functional>
#include <string>
#include <vector>

namespace rwkv_duplex {

struct AudioChunk {
  std::vector<float> pcm_f32;
  int sample_rate = 24000;
};

class TtsBackend {
 public:
  virtual ~TtsBackend() = default;
  virtual std::string name() const = 0;
  virtual int sample_rate() const = 0;

  // Optional non-blocking connection pre-warming (eliminates cold TLS/WSS latency on Turn 1 & post-barge-in)
  virtual void warmup_async() {}

  // Synthesizes `text` into streaming float32 PCM chunks.
  // Returns true if at least one audio chunk was produced (or cancelled cleanly).
  virtual bool synthesize_stream(
      const std::string& text,
      const std::string& preferred_lang,
      const std::atomic<bool>& cancel_flag,
      const std::function<void(const AudioChunk&)>& on_chunk) = 0;
};

}  // namespace rwkv_duplex
