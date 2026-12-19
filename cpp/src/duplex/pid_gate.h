#pragma once

#include "config/app_config.h"

#include <cstddef>
#include <deque>
#include <vector>

namespace rwkv_duplex {

struct GateDecision {
  bool should_step_rwkv = true;
  bool frozen = false;
  bool just_unfroze = false;
  double silence_ms = 0.0;
  int skipped_silence_frames = 0;
  std::vector<float> pre_roll_pcm;
};

// Zero-drift PID silence freeze gate (S_t = S_{t-1} during silence) with 160ms pre-roll ring.
class PidSilenceGate {
 public:
  explicit PidSilenceGate(const PidGateConfig& cfg, double frame_ms = 20.0);

  bool enabled() const { return enabled_; }
  void set_enabled(bool enabled) {
    enabled_ = enabled;
    if (!enabled) {
      frozen_ = false;
      silence_ms_ = 0.0;
    }
  }
  bool frozen() const { return frozen_; }
  int skipped_silence_frames() const { return skipped_frames_; }
  double silence_ms() const { return silence_ms_; }

  void reset();
  GateDecision update(const float* pcm_f32, size_t n, bool is_speech, bool assistant_speaking);

 private:
  PidGateConfig cfg_;
  double frame_ms_ = 20.0;
  bool enabled_ = true;
  bool frozen_ = false;
  double silence_ms_ = 0.0;
  int skipped_frames_ = 0;
  size_t pre_roll_max_frames_ = 8;
  std::deque<std::vector<float>> pre_roll_;
};

}  // namespace rwkv_duplex
