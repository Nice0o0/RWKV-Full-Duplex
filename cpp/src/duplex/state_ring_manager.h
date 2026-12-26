#pragma once

#include "rwkv/rwkv_engine.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace rwkv_duplex {

struct StateSnapshotMeta {
  int snapshot_id = 0;
  int slot_index = 0;
  int turn_id = 0;
  int token_count = 0;
  std::string committed_text;
  std::string rwkv_context;
  double capture_dma_ms = 0.0;
  double created_at_ms = 0.0;
  bool is_turn_start = false;
  bool is_pre_assistant = false;
  std::optional<double> start_pts_ms;
  std::optional<double> end_pts_ms;
};

struct RollbackResult {
  StateSnapshotMeta target_meta;
  double restore_dma_ms = 0.0;
  double played_ms = 0.0;
  std::string kept_text;
  std::string discarded_text;
};

struct RingStats {
  int capacity = 0;
  int used_slots = 0;
  uint64_t bytes_per_slot = 0;
  double last_capture_ms = 0.0;
  double avg_capture_ms = 0.0;
  double last_restore_ms = 0.0;
  double avg_restore_ms = 0.0;
  int capture_count = 0;
  int restore_count = 0;
};

// Manages fixed-capacity Pinned CPU RAM state snapshots aligned to outbound playback PTS.
class StateRingManager {
 public:
  StateRingManager(const RwkvEngine& engine, int capacity = 64);

  int capacity() const { return capacity_; }
  uint64_t bytes_per_slot() const { return pool_ ? pool_->bytes_per_slot() : 0; }

  StateSnapshotMeta capture(
      const RwkvState& state,
      int turn_id,
      int token_count,
      const std::string& committed_text,
      bool is_turn_start = false,
      bool is_pre_assistant = false,
      const std::string& rwkv_context = "");

  bool bind_audio_pts(int snapshot_id, double start_pts_ms, double end_pts_ms);

  std::optional<StateSnapshotMeta> find_snapshot_for_pts(
      double played_ms, std::optional<int> turn_id = std::nullopt) const;

  std::optional<RollbackResult> rollback_to_pts(
      double played_ms,
      RwkvState& dst_state,
      std::optional<int> turn_id = std::nullopt,
      const std::string& full_generated_text = "",
      bool restore_sampler_penalties = false);

  bool restore_snapshot(
      int snapshot_id,
      RwkvState& dst_state,
      bool restore_sampler_penalties = true,
      bool invalidate_after = false);

  std::optional<StateSnapshotMeta> promote_snapshot(
      int snapshot_id,
      int new_turn_id,
      const std::string& new_committed_text);

  bool invalidate_snapshot(int snapshot_id);

  void clear();
  RingStats stats() const;

 private:
  int allocate_slot_locked(int incoming_turn_id);
  std::optional<StateSnapshotMeta> find_snapshot_for_pts_locked(
      double played_ms, std::optional<int> turn_id) const;
  void invalidate_future_locked(int turn_id, int after_snapshot_id);

  std::unique_ptr<RwkvRingPool> pool_;
  int capacity_ = 64;
  mutable std::mutex mu_;
  std::vector<std::optional<StateSnapshotMeta>> slots_;
  std::unordered_map<int, int> id_to_slot_;
  int write_cursor_ = 0;
  int next_id_ = 1;
  double capture_ms_sum_ = 0.0;
  int capture_count_ = 0;
  double restore_ms_sum_ = 0.0;
  int restore_count_ = 0;
  double last_capture_ms_ = 0.0;
  double last_restore_ms_ = 0.0;
};

}  // namespace rwkv_duplex
