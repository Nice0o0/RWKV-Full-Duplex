#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace rwkv_duplex {

enum class ControlToken : int {
  Incomplete = 0,  // User still speaking / interrupting
  Ignore = 1,      // Silence / background noise / backchannel
  Response = 2,    // Assistant should speak
};

inline const char* control_token_str(ControlToken tok) {
  switch (tok) {
    case ControlToken::Incomplete: return "<|incomplete|>";
    case ControlToken::Ignore: return "<|ignore|>";
    case ControlToken::Response: return "<|response|>";
  }
  return "<|ignore|>";
}

// 15 KB pure C++ 3-way control classifier `Linear(C -> 3)` over post-ln_out hidden state.
class ControlHead {
 public:
  ControlHead() = default;
  static ControlHead from_npz(const std::filesystem::path& npz_path);

  int hidden_size() const { return hidden_size_; }
  bool loaded() const { return hidden_size_ > 0; }

  // Returns logits `[incomplete, ignore, response]`
  std::array<float, 3> predict(const float* hidden_f32) const;

  // Softmax + threshold arbitration matching Python `Phase2ControlTokenArbitrator`
  static ControlToken arbitrate(
      const std::array<float, 3>& logits,
      float response_threshold,
      std::array<float, 3>& out_probs);

 private:
  int hidden_size_ = 0;
  std::vector<float> weight_;  // [3, C] row-major
  std::array<float, 3> bias_{0.0f, 0.0f, 0.0f};
};

}  // namespace rwkv_duplex
