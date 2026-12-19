#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace rwkv_duplex {

// High-quality mono float32 resampler optimized for WebRTC (48kHz <-> 16kHz, 24kHz <-> 48kHz).
std::vector<float> resample_mono_f32(const float* src, size_t count, int src_rate, int dst_rate);

// Seamless stateful 48kHz -> 16kHz 3:1 anti-aliased FIR decimator.
// Maintains 14-sample history across 20ms WebRTC packets so ZERO boundary clicks enter VAD/SenseVoice.
class Resampler48To16 {
 public:
  Resampler48To16() { reset(); }
  void reset();
  std::vector<float> process(const float* src_48k, size_t count);

 private:
  static constexpr int kTaps = 15;
  static constexpr int kHist = kTaps - 1;  // 14
  std::array<float, kHist> hist_{};
  bool initialized_ = false;
};

}  // namespace rwkv_duplex
