#include "duplex/control_head.h"

#include "audio/npz_reader.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rwkv_duplex {

ControlHead ControlHead::from_npz(const std::filesystem::path& npz_path) {
  auto npz = NpzArchive::load(npz_path);
  const auto& w_arr = npz.at("weight");
  const auto& b_arr = npz.at("bias");
  if (w_arr.shape.size() != 2 || w_arr.shape[0] != 3 || b_arr.numel() != 3) {
    throw std::runtime_error("Invalid ctrl_head.npz shapes");
  }
  ControlHead head;
  head.hidden_size_ = static_cast<int>(w_arr.shape[1]);
  head.weight_ = w_arr.to_float32();
  auto b = b_arr.to_float32();
  head.bias_ = {b[0], b[1], b[2]};
  return head;
}

std::array<float, 3> ControlHead::predict(const float* hidden_f32) const {
  std::array<float, 3> out = bias_;
  for (int c = 0; c < 3; ++c) {
    const float* wrow = weight_.data() + static_cast<size_t>(c * hidden_size_);
    float acc = bias_[static_cast<size_t>(c)];
    for (int i = 0; i < hidden_size_; ++i) {
      acc += wrow[i] * hidden_f32[i];
    }
    out[static_cast<size_t>(c)] = acc;
  }
  return out;
}

ControlToken ControlHead::arbitrate(
    const std::array<float, 3>& logits,
    float response_threshold,
    std::array<float, 3>& out_probs) {
  const double m = std::max({logits[0], logits[1], logits[2]});
  const double e0 = std::exp(static_cast<double>(logits[0]) - m);
  const double e1 = std::exp(static_cast<double>(logits[1]) - m);
  const double e2 = std::exp(static_cast<double>(logits[2]) - m);
  const double s = e0 + e1 + e2;
  out_probs[0] = static_cast<float>(e0 / s);
  out_probs[1] = static_cast<float>(e1 / s);
  out_probs[2] = static_cast<float>(e2 / s);

  if (out_probs[2] >= response_threshold && out_probs[2] >= out_probs[0]) {
    return ControlToken::Response;
  }
  if (out_probs[0] >= out_probs[1]) {
    return ControlToken::Incomplete;
  }
  return ControlToken::Ignore;
}

}  // namespace rwkv_duplex
