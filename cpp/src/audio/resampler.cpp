#include "audio/resampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rwkv_duplex {

namespace {

const std::array<float, 15>& fir_48_to_16_kernel() {
  static const auto kKernel = []() {
    constexpr int N = 15;
    constexpr int H = N / 2;
    constexpr double kPi = 3.14159265358979323846;
    constexpr double fc = 0.90 / 6.0;  // 7.2 kHz cutoff at 48 kHz (anti-alias for 16 kHz)
    std::array<float, N> w{};
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
      int n = i - H;
      double sinc = (n == 0) ? (2.0 * fc) : (std::sin(2.0 * kPi * fc * n) / (kPi * n));
      double hann = 0.5 * (1.0 - std::cos(2.0 * kPi * i / (N - 1)));
      w[i] = static_cast<float>(sinc * hann);
      sum += w[i];
    }
    for (float& v : w) v = static_cast<float>(v / sum);
    return w;
  }();
  return kKernel;
}

}  // namespace

void Resampler48To16::reset() {
  hist_.fill(0.0f);
  initialized_ = false;
}

std::vector<float> Resampler48To16::process(const float* src_48k, size_t count) {
  if (!src_48k || count < 3) return {};
  const auto& k = fir_48_to_16_kernel();
  if (!initialized_) {
    hist_.fill(src_48k[0]);
    initialized_ = true;
  }

  // Contiguous [hist(14) | src(count)] avoids any boundary clamping artifacts across 20ms packets
  std::vector<float> buf(kHist + count);
  std::memcpy(buf.data(), hist_.data(), kHist * sizeof(float));
  std::memcpy(buf.data() + kHist, src_48k, count * sizeof(float));

  const size_t out_n = count / 3;
  std::vector<float> out(out_n);
  for (size_t i = 0; i < out_n; ++i) {
    // Center at buf[kHist - 7 + i*3] -> filter span [i*3 .. i*3 + 14] (exact causal 7-sample group delay)
    const float* p = buf.data() + (i * 3);
    float acc = 0.0f;
    for (int t = 0; t < kTaps; ++t) {
      acc += p[t] * k[static_cast<size_t>(t)];
    }
    out[i] = acc;
  }

  // Save last 14 samples for next 20ms packet
  const size_t keep_from = buf.size() - kHist;
  std::memcpy(hist_.data(), buf.data() + keep_from, kHist * sizeof(float));
  return out;
}

std::vector<float> resample_mono_f32(const float* src, size_t count, int src_rate, int dst_rate) {
  if (count == 0 || src_rate <= 0 || dst_rate <= 0) {
    return {};
  }
  if (src_rate == dst_rate) {
    return std::vector<float>(src, src + count);
  }

  // Anti-aliased 3:1 decimation (48kHz -> 16kHz)
  if (src_rate == 48000 && dst_rate == 16000) {
    const auto& kKernel = fir_48_to_16_kernel();
    const size_t out_n = count / 3;
    std::vector<float> out(out_n);
    constexpr int H = 7;
    const int n_in = static_cast<int>(count);
    for (size_t i = 0; i < out_n; ++i) {
      int center = static_cast<int>(i * 3 + 1);
      float acc = 0.0f;
      for (int k = -H; k <= H; ++k) {
        int idx = std::clamp(center + k, 0, n_in - 1);
        acc += src[idx] * kKernel[static_cast<size_t>(k + H)];
      }
      out[i] = acc;
    }
    return out;
  }

  // Smooth 1:2 upsampling (24kHz -> 48kHz) using Catmull-Rom cubic interpolation
  if (src_rate * 2 == dst_rate) {
    const size_t out_n = count * 2;
    std::vector<float> out(out_n);
    const int n_in = static_cast<int>(count);
    for (size_t i = 0; i < count; ++i) {
      int idx = static_cast<int>(i);
      float y0 = src[std::max(0, idx - 1)];
      float y1 = src[idx];
      float y2 = src[std::min(n_in - 1, idx + 1)];
      float y3 = src[std::min(n_in - 1, idx + 2)];
      out[2 * i] = y1;
      out[2 * i + 1] = (-y0 + 9.0f * y1 + 9.0f * y2 - y3) * 0.0625f;
    }
    return out;
  }

  // General linear interpolation fallback
  const double ratio = static_cast<double>(dst_rate) / static_cast<double>(src_rate);
  const size_t out_n = std::max<size_t>(1, static_cast<size_t>(std::llround(count * ratio)));
  std::vector<float> out(out_n);
  if (count == 1) {
    std::fill(out.begin(), out.end(), src[0]);
    return out;
  }
  const double inv_ratio = static_cast<double>(src_rate) / static_cast<double>(dst_rate);
  for (size_t i = 0; i < out_n; ++i) {
    double pos = i * inv_ratio;
    size_t idx0 = static_cast<size_t>(pos);
    if (idx0 >= count - 1) {
      out[i] = src[count - 1];
    } else {
      float frac = static_cast<float>(pos - static_cast<double>(idx0));
      out[i] = src[idx0] * (1.0f - frac) + src[idx0 + 1] * frac;
    }
  }
  return out;
}

}  // namespace rwkv_duplex
