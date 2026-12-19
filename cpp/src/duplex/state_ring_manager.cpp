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

StateSnapshotMeta StateRingManager::capture(
    const RwkvState& state,
    int turn_id,
    int token_count,
    const std::string& committed_text,
    bool is_turn_start,
    bool is_pre_assistant,
    const std::string& rwkv_context) {
  std::lock_guard<std::mutex> lock(mu_);
  int slot_index = write_cursor_;
  write_cursor_ = (write_cursor_ + 1) % capacity_;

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

std::optional<StateSnapshotMeta> StateRingManager::find_snapshot_for_pts(
    double played_ms, std::optional<int> turn_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<StateSnapshotMeta> candidates;
  for (const auto& s : slots_) {
    if (s.has_value() && (!turn_id.has_value() || s->turn_id == *turn_id)) {
      candidates.push_back(*s);
    }
  }
  if (candidates.empty()) return std::nullopt;
  std::sort(candidates.begin(), candidates.end(),
            [](const StateSnapshotMeta& a, const StateSnapshotMeta& b) {
              return a.snapshot_id < b.snapshot_id;
            });

  // 1. Highest snapshot fully heard (end_pts_ms <= played_ms)
  for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
    if (it->end_pts_ms.has_value() && *it->end_pts_ms <= played_ms) {
      return *it;
    }
  }
  // 2. Highest snapshot partially heard (start_pts_ms <= played_ms)
  for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
    if (it->start_pts_ms.has_value() && *it->start_pts_ms <= played_ms) {
      return *it;
    }
  }
  // 3. Turn's start snapshot (interrupted before first word)
  for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
    if (it->is_turn_start) {
      return *it;
    }
  }
  return candidates.front();
}

std::optional<RollbackResult> StateRingManager::rollback_to_pts(
    double played_ms,
    RwkvState& dst_state,
    std::optional<int> turn_id,
    const std::string& full_generated_text,
    bool restore_sampler_penalties) {
  auto meta_opt = find_snapshot_for_pts(played_ms, turn_id);
  if (!meta_opt.has_value()) return std::nullopt;

  StateSnapshotMeta meta = *meta_opt;
  double dma_ms = 0.0;
  {
    std::lock_guard<std::mutex> lock(mu_);
    dma_ms = pool_->restore(meta.slot_index, dst_state, restore_sampler_penalties);
    last_restore_ms_ = dma_ms;
    restore_ms_sum_ += dma_ms;
    restore_count_ += 1;
  }

  std::string kept = meta.committed_text;
  std::string discarded;
  if (full_generated_text.size() >= kept.size() &&
      full_generated_text.compare(0, kept.size(), kept) == 0) {
    discarded = full_generated_text.substr(kept.size());
  } else {
    discarded = full_generated_text;
  }

  return RollbackResult{std::move(meta), dma_ms, played_ms, std::move(kept), std::move(discarded)};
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
