#pragma once

#include <chrono>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace rwkv_duplex {

enum class DuplexState {
  IDLE,
  LISTENING,
  SPEAKING,
  ARBITRATING,
  ROLLING_BACK,
};

inline const char* duplex_state_str(DuplexState s) {
  switch (s) {
    case DuplexState::IDLE: return "IDLE";
    case DuplexState::LISTENING: return "LISTENING";
    case DuplexState::SPEAKING: return "SPEAKING";
    case DuplexState::ARBITRATING: return "ARBITRATING";
    case DuplexState::ROLLING_BACK: return "ROLLING_BACK";
  }
  return "IDLE";
}

struct TransitionRecord {
  DuplexState prev_state = DuplexState::IDLE;
  DuplexState new_state = DuplexState::IDLE;
  std::string reason;
  double ts_ms = 0.0;
};

class TurnTakingFSM {
 public:
  using TransitionCallback = std::function<void(const TransitionRecord&)>;

  explicit TurnTakingFSM(TransitionCallback cb = nullptr) : on_transition_(std::move(cb)) {}

  DuplexState state() const { return state_; }

  std::optional<TransitionRecord> transition(DuplexState new_state, const std::string& reason) {
    if (new_state == state_) {
      return std::nullopt;
    }
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const double now_ms = std::chrono::duration<double, std::milli>(now).count();
    TransitionRecord rec{state_, new_state, reason, now_ms};
    state_ = new_state;
    history_.push_back(rec);
    if (history_.size() > 200) {
      history_.erase(history_.begin(), history_.begin() + 100);
    }
    if (on_transition_) {
      on_transition_(rec);
    }
    return rec;
  }

  void reset() { transition(DuplexState::IDLE, "session_reset"); }

 private:
  DuplexState state_ = DuplexState::IDLE;
  TransitionCallback on_transition_;
  std::vector<TransitionRecord> history_;
};

}  // namespace rwkv_duplex
