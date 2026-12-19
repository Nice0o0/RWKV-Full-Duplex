#include "duplex/pid_gate.h"

#include <algorithm>
#include <cmath>

namespace rwkv_duplex {

PidSilenceGate::PidSilenceGate(const PidGateConfig& cfg, double frame_ms)
    : cfg_(cfg), frame_ms_(frame_ms), enabled_(cfg.enabled) {
  pre_roll_max_frames_ = std::max<size_t>(1, static_cast<size_t>(std::ceil(cfg.pre_roll_ms / frame_ms)));
}

void PidSilenceGate::reset() {
  frozen_ = false;
  silence_ms_ = 0.0;
  skipped_frames_ = 0;
  pre_roll_.clear();
}

GateDecision PidSilenceGate::update(
    const float* pcm_f32, size_t n, bool is_speech, bool assistant_speaking) {
  if (!enabled_) {
    return GateDecision{true, false, false, 0.0, skipped_frames_, {}};
  }

  if (assistant_speaking) {
    frozen_ = false;
    silence_ms_ = 0.0;
    if (n > 0) {
      pre_roll_.emplace_back(pcm_f32, pcm_f32 + n);
      while (pre_roll_.size() > pre_roll_max_frames_) {
        pre_roll_.pop_front();
      }
    }
    return GateDecision{true, false, false, 0.0, skipped_frames_, {}};
  }

  if (is_speech) {
    bool was_frozen = frozen_;
    frozen_ = false;
    silence_ms_ = 0.0;
    std::vector<float> pre_roll_out;
    if (was_frozen && !pre_roll_.empty()) {
      size_t total = 0;
      for (const auto& f : pre_roll_) total += f.size();
      pre_roll_out.reserve(total);
      for (const auto& f : pre_roll_) {
        pre_roll_out.insert(pre_roll_out.end(), f.begin(), f.end());
      }
      pre_roll_.clear();
    }
    return GateDecision{true, false, was_frozen, 0.0, skipped_frames_, std::move(pre_roll_out)};
  }

  // Silence frame
  silence_ms_ += frame_ms_;
  if (n > 0) {
    pre_roll_.emplace_back(pcm_f32, pcm_f32 + n);
    while (pre_roll_.size() > pre_roll_max_frames_) {
      pre_roll_.pop_front();
    }
  }
  if (silence_ms_ >= cfg_.silence_freeze_ms) {
    frozen_ = true;
    skipped_frames_ += 1;
    return GateDecision{false, true, false, silence_ms_, skipped_frames_, {}};
  }
  return GateDecision{true, false, false, silence_ms_, skipped_frames_, {}};
}

}  // namespace rwkv_duplex
