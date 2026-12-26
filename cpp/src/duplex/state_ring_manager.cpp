#include "duplex/state_ring_manager.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace rwkv_duplex {

StateRingManager::StateRingManager(const RwkvEngine& engine, int capacity)
    : capacity_(capacity), slots_(static_cast<size_t>(capacity)) {
  if (capacity <= 1) {
    throw std::invalid_argument("StateRingManager capacity must be >= 2");
  }
  pool_ = engine.create_ring_pool(capacity);
}

int StateRingManager::allocate_slot_locked(int incoming_turn_id) {
  // 1. Reuse any free slot (e.g. freed by invalidate_snapshot / invalidate_future_locked)
  for (int i = 0; i < capacity_; ++i) {
    const int idx = (write_cursor_ + i) % capacity_;
    if (!slots_[idx].has_value()) {
      write_cursor_ = (idx + 1) % capacity_;
      return idx;
    }
  }

  // Determine the active turn to protect (for temp anchors with incoming_turn_id < 0,
  // protect the highest turn_id currently present in the ring).
  int protected_turn_id = incoming_turn_id;
  if (protected_turn_id < 0) {
    for (const auto& s : slots_) {
      if (s.has_value() && s->turn_id > protected_turn_id) {
        protected_turn_id = s->turn_id;
      }
    }
  }

  // 2. Evict the oldest snapshot belonging to a prior turn before touching the active turn
  int best_other_idx = -1;
  int best_other_id = 0;
  for (int i = 0; i < capacity_; ++i) {
    const auto& s = slots_[i];
    if (s.has_value() && s->turn_id >= 0 && s->turn_id != protected_turn_id) {
      if (best_other_idx < 0 || s->snapshot_id < best_other_id) {
        best_other_idx = i;
        best_other_id = s->snapshot_id;
      }
    }
  }
  if (best_other_idx >= 0) {
    write_cursor_ = (best_other_idx + 1) % capacity_;
    return best_other_idx;
  }

  // 3. All slots belong to the active turn (or temp anchors): NEVER evict active turn's is_turn_start!
  int best_same_idx = -1;
  int best_same_id = 0;
  for (int i = 0; i < capacity_; ++i) {
    const auto& s = slots_[i];
    if (s.has_value() && !(s->turn_id == protected_turn_id && s->is_turn_start)) {
      if (best_same_idx < 0 || s->snapshot_id < best_same_id) {
        best_same_idx = i;
        best_same_id = s->snapshot_id;
      }
    }
  }
  if (best_same_idx >= 0) {
    write_cursor_ = (best_same_idx + 1) % capacity_;
    return best_same_idx;
  }

  const int idx = write_cursor_;
  write_cursor_ = (write_cursor_ + 1) % capacity_;
  return idx;
}

StateSnapshotMeta StateRingManager::capture(
    const RwkvState& state,
    int turn_id,
    int token_count,
    const std::string& committed_text,
    bool is_turn_start,
    bool is_pre_assistant,
    const std::string& rwkv_context) {
  std::lock_guard<std::mutex> lock(mu_);
  const int slot_index = allocate_slot_locked(turn_id);

  if (slots_[slot_index].has_value()) {
    id_to_slot_.erase(slots_[slot_index]->snapshot_id);
  }

  double dma_ms = pool_->capture(slot_index, state);
  int snap_id = next_id_++;
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  const double now_ms = std::chrono::duration<double, std::milli>(now).count();

  StateSnapshotMeta meta;
  meta.snapshot_id = snap_id;
  meta.slot_index = slot_index;
  meta.turn_id = turn_id;
  meta.token_count = token_count;
  meta.committed_text = committed_text;
  meta.rwkv_context = rwkv_context;
  meta.capture_dma_ms = dma_ms;
  meta.created_at_ms = now_ms;
  meta.is_turn_start = is_turn_start;
  meta.is_pre_assistant = is_pre_assistant;

  slots_[slot_index] = meta;
  id_to_slot_[snap_id] = slot_index;
  last_capture_ms_ = dma_ms;
  capture_ms_sum_ += dma_ms;
  capture_count_ += 1;
  return meta;
}

bool StateRingManager::bind_audio_pts(int snapshot_id, double start_pts_ms, double end_pts_ms) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = id_to_slot_.find(snapshot_id);
  if (it == id_to_slot_.end()) return false;
  auto& slot = slots_[it->second];
  if (!slot.has_value() || slot->snapshot_id != snapshot_id) return false;
  slot->start_pts_ms = start_pts_ms;
  slot->end_pts_ms = end_pts_ms;
  return true;
}

std::optional<StateSnapshotMeta> StateRingManager::find_snapshot_for_pts_locked(
    double played_ms, std::optional<int> turn_id) const {
  std::vector<StateSnapshotMeta> candidates;
  for (const auto& s : slots_) {
    if (!s.has_value()) continue;
    if (turn_id.has_value()) {
      if (s->turn_id != *turn_id) continue;
    } else {
      if (s->turn_id < 0) continue;  // Never select internal temp anchors (turn_id == -1)
    }
    candidates.push_back(*s);
  }
  if (candidates.empty()) return std::nullopt;
  std::sort(candidates.begin(), candidates.end(),
            [](const StateSnapshotMeta& a, const StateSnapshotMeta& b) {
              return a.snapshot_id < b.snapshot_id;
            });

  // 1. Highest snapshot fully heard (end_pts_ms <= played_ms).
  //    Never keep a partially-heard clause snapshot (captured at clause END),
  //    otherwise unplayed tail words of Clause 1 would leak into RWKV-7 state.
  for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
    if (it->end_pts_ms.has_value() && *it->end_pts_ms <= played_ms) {
      return *it;
    }
  }
  // 2. Turn's start snapshot (interrupted before Clause 1 finished playing)
  for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
    if (it->is_turn_start) {
      return *it;
    }
  }
  // 3. Never jump forward to a future clause known to end strictly after played_ms
  if (candidates.front().end_pts_ms.has_value() && *candidates.front().end_pts_ms > played_ms) {
    return std::nullopt;
  }
  return candidates.front();
}

void StateRingManager::invalidate_future_locked(int turn_id, int after_snapshot_id) {
  for (auto& s : slots_) {
    if (s.has_value() && s->turn_id == turn_id && s->snapshot_id > after_snapshot_id) {
      id_to_slot_.erase(s->snapshot_id);
      s.reset();
    }
  }
}

std::optional<StateSnapshotMeta> StateRingManager::find_snapshot_for_pts(
    double played_ms, std::optional<int> turn_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  return find_snapshot_for_pts_locked(played_ms, turn_id);
}

std::optional<RollbackResult> StateRingManager::rollback_to_pts(
    double played_ms,
    RwkvState& dst_state,
    std::optional<int> turn_id,
    const std::string& full_generated_text,
    bool restore_sampler_penalties) {
  StateSnapshotMeta meta;
  double dma_ms = 0.0;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto meta_opt = find_snapshot_for_pts_locked(played_ms, turn_id);
    if (!meta_opt.has_value()) return std::nullopt;
    meta = *meta_opt;
    dma_ms = pool_->restore(meta.slot_index, dst_state, restore_sampler_penalties);
    invalidate_future_locked(meta.turn_id, meta.snapshot_id);
    last_restore_ms_ = dma_ms;
    restore_ms_sum_ += dma_ms;
    restore_count_ += 1;
  }

  auto rtrim_ws = [](std::string s) {
    while (!s.empty() &&
           (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
      s.pop_back();
    }
    return s;
  };
  auto ltrim_nl = [](std::string s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == '\n' || s[i] == '\r')) ++i;
    return s.substr(i);
  };

  std::string kept = rtrim_ws(meta.committed_text);
  std::string full = rtrim_ws(full_generated_text);
  std::string discarded;
  if (full.empty()) {
    // Preserve snapshot's committed_text when caller has no full_generated_text
    discarded.clear();
  } else if (full.size() >= kept.size() && full.compare(0, kept.size(), kept) == 0) {
    discarded = ltrim_nl(full.substr(kept.size()));
  } else if (kept.size() >= full.size() && kept.compare(0, full.size(), full) == 0) {
    // Entire generated reply was already spoken & kept -> nothing discarded
    kept = full;
    discarded.clear();
  } else {
    // Fallback: advance past longest UTF-8-safe common prefix so kept text is never duplicated
    size_t n = std::min(kept.size(), full.size());
    size_t common = 0;
    while (common < n && kept[common] == full[common]) ++common;
    while (common > 0 && (static_cast<unsigned char>(full[common]) & 0xC0) == 0x80) --common;
    discarded = ltrim_nl(full.substr(common));
  }

  return RollbackResult{std::move(meta), dma_ms, played_ms, std::move(kept), std::move(discarded)};
}

bool StateRingManager::restore_snapshot(
    int snapshot_id,
    RwkvState& dst_state,
    bool restore_sampler_penalties,
    bool invalidate_after) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = id_to_slot_.find(snapshot_id);
  if (it == id_to_slot_.end()) return false;
  auto& slot = slots_[it->second];
  if (!slot.has_value() || slot->snapshot_id != snapshot_id) return false;
  const int slot_idx = slot->slot_index;
  const double dma_ms = pool_->restore(slot_idx, dst_state, restore_sampler_penalties);
  last_restore_ms_ = dma_ms;
  restore_ms_sum_ += dma_ms;
  restore_count_ += 1;
  if (invalidate_after) {
    id_to_slot_.erase(it);
    slot.reset();
  }
  return true;
}

std::optional<StateSnapshotMeta> StateRingManager::promote_snapshot(
    int snapshot_id,
    int new_turn_id,
    const std::string& new_committed_text) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = id_to_slot_.find(snapshot_id);
  if (it == id_to_slot_.end()) return std::nullopt;
  auto& slot = slots_[it->second];
  if (!slot.has_value() || slot->snapshot_id != snapshot_id) return std::nullopt;
  slot->turn_id = new_turn_id;
  slot->committed_text = new_committed_text;
  return *slot;
}

bool StateRingManager::invalidate_snapshot(int snapshot_id) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = id_to_slot_.find(snapshot_id);
  if (it == id_to_slot_.end()) return false;
  auto& slot = slots_[it->second];
  if (slot.has_value() && slot->snapshot_id == snapshot_id) {
    slot.reset();
  }
  id_to_slot_.erase(it);
  return true;
}

void StateRingManager::clear() {
  std::lock_guard<std::mutex> lock(mu_);
  for (auto& s : slots_) s.reset();
  id_to_slot_.clear();
  write_cursor_ = 0;
}

RingStats StateRingManager::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  RingStats st;
  st.capacity = capacity_;
  st.used_slots = static_cast<int>(id_to_slot_.size());
  st.bytes_per_slot = pool_ ? pool_->bytes_per_slot() : 0;
  st.last_capture_ms = last_capture_ms_;
  st.avg_capture_ms = capture_ms_sum_ / std::max(1, capture_count_);
  st.last_restore_ms = last_restore_ms_;
  st.avg_restore_ms = restore_ms_sum_ / std::max(1, restore_count_);
  st.capture_count = capture_count_;
  st.restore_count = restore_count_;
  return st;
}

}  // namespace rwkv_duplex
