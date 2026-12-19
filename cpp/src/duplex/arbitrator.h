#pragma once

#include "config/app_config.h"

#include <string>

namespace rwkv_duplex {

enum class ArbitrationVerdict {
  CONTINUE_WAIT,
  BACKCHANNEL,
  BARGE_IN,
  NOISE,
};

struct ArbitrationResult {
  ArbitrationVerdict verdict = ArbitrationVerdict::CONTINUE_WAIT;
  std::string reason;
  double confidence = 1.0;
};

class Phase1Arbitrator {
 public:
  explicit Phase1Arbitrator(const TurnTakingConfig& cfg) : cfg_(cfg) {}

  ArbitrationResult evaluate_overlap(
      double speech_duration_ms,
      double trailing_silence_ms,
      const std::string& partial_asr_text) const;

  static std::string normalize_text(const std::string& text);
  static bool is_backchannel(const std::string& text);

 private:
  TurnTakingConfig cfg_;
};

}  // namespace rwkv_duplex
