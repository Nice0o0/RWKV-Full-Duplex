"""Zero-VRAM Pinned CPU RAM State Ring Buffer with playback-PTS rollback alignment."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from rwkv_duplex.core.rwkv_backend import RWKVBackend


@dataclass
class StateSnapshotMeta:
    snapshot_id: int
    slot_index: int
    turn_id: int
    token_count: int
    committed_text: str
    capture_dma_ms: float
    created_at_ms: float
    is_turn_start: bool = False
    is_pre_assistant: bool = False
    start_pts_ms: float | None = None
    end_pts_ms: float | None = None
    rwkv_context: str = ""


@dataclass(frozen=True)
class RollbackResult:
    target_meta: StateSnapshotMeta
    restore_dma_ms: float
    played_ms: float
    kept_text: str
    discarded_text: str


class StateRingBuffer:
    """Manages fixed-capacity recurrent state snapshots aligned to audio playback PTS."""

    def __init__(self, backend: RWKVBackend, capacity: int = 64) -> None:
        if capacity <= 1:
            raise ValueError("StateRingBuffer capacity must be >= 2")
        self._backend = backend
        self._capacity = capacity
        self._native_ring = backend.create_native_ring(capacity)
        self._bytes_per_slot = backend.ring_bytes_per_slot(self._native_ring)
        self._slots: list[StateSnapshotMeta | None] = [None] * capacity
        self._id_to_slot: dict[int, int] = {}
        self._write_cursor = 0
        self._next_id = 1
        self._capture_ms_sum = 0.0
        self._capture_count = 0
        self._restore_ms_sum = 0.0
        self._restore_count = 0
        self._last_capture_ms = 0.0
        self._last_restore_ms = 0.0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def bytes_per_slot(self) -> int:
        return self._bytes_per_slot

    @property
    def used_slots(self) -> int:
        return len(self._id_to_slot)

    def _allocate_slot(self, incoming_turn_id: int) -> int:
        # 1. Prefer reusing any empty slot (freed by invalidate_snapshot / _invalidate_future)
        for i in range(self._capacity):
            idx = (self._write_cursor + i) % self._capacity
            if self._slots[idx] is None:
                self._write_cursor = (idx + 1) % self._capacity
                return idx

        # Protect the active turn (when capturing temp anchors with turn_id < 0, protect max turn_id)
        protected_turn_id = incoming_turn_id
        if protected_turn_id < 0:
            for meta in self._slots:
                if meta is not None and meta.turn_id > protected_turn_id:
                    protected_turn_id = meta.turn_id

        # 2. Evict oldest snapshot belonging to a prior turn before touching the active turn
        best_other_idx = -1
        best_other_id = 0
        for idx, meta in enumerate(self._slots):
            if meta is not None and meta.turn_id >= 0 and meta.turn_id != protected_turn_id:
                if best_other_idx < 0 or meta.snapshot_id < best_other_id:
                    best_other_idx = idx
                    best_other_id = meta.snapshot_id
        if best_other_idx >= 0:
            self._write_cursor = (best_other_idx + 1) % self._capacity
            return best_other_idx

        # 3. All slots belong to active turn / temp anchors: NEVER evict active turn's is_turn_start!
        best_same_idx = -1
        best_same_id = 0
        for idx, meta in enumerate(self._slots):
            if meta is not None and not (meta.turn_id == protected_turn_id and meta.is_turn_start):
                if best_same_idx < 0 or meta.snapshot_id < best_same_id:
                    best_same_idx = idx
                    best_same_id = meta.snapshot_id
        if best_same_idx >= 0:
            self._write_cursor = (best_same_idx + 1) % self._capacity
            return best_same_idx

        idx = self._write_cursor
        self._write_cursor = (self._write_cursor + 1) % self._capacity
        return idx

    def capture(
        self,
        state: Any,
        turn_id: int,
        token_count: int,
        committed_text: str,
        is_turn_start: bool = False,
        is_pre_assistant: bool = False,
        rwkv_context: str = "",
    ) -> StateSnapshotMeta:
        """Capture an isolated snapshot of GPU RWKV-7 state into Pinned CPU RAM."""
        slot_index = self._allocate_slot(turn_id)

        old = self._slots[slot_index]
        if old is not None:
            self._id_to_slot.pop(old.snapshot_id, None)

        dma_ms = self._backend.capture_native_ring(self._native_ring, slot_index, state)
        snap_id = self._next_id
        self._next_id += 1

        meta = StateSnapshotMeta(
            snapshot_id=snap_id,
            slot_index=slot_index,
            turn_id=turn_id,
            token_count=token_count,
            committed_text=committed_text,
            capture_dma_ms=dma_ms,
            created_at_ms=time.perf_counter() * 1000.0,
            is_turn_start=is_turn_start,
            is_pre_assistant=is_pre_assistant,
            rwkv_context=rwkv_context,
        )
        self._slots[slot_index] = meta
        self._id_to_slot[snap_id] = slot_index

        self._last_capture_ms = dma_ms
        self._capture_ms_sum += dma_ms
        self._capture_count += 1
        return meta

    def bind_audio_pts(
        self, snapshot_id: int, start_pts_ms: float, end_pts_ms: float
    ) -> bool:
        """Associate a snapshot with the outbound audio PTS interval [start, end]."""
        slot_idx = self._id_to_slot.get(snapshot_id)
        if slot_idx is None:
            return False
        meta = self._slots[slot_idx]
        if meta is None or meta.snapshot_id != snapshot_id:
            return False
        meta.start_pts_ms = float(start_pts_ms)
        meta.end_pts_ms = float(end_pts_ms)
        return True

    def get_meta(self, snapshot_id: int) -> StateSnapshotMeta | None:
        slot_idx = self._id_to_slot.get(snapshot_id)
        if slot_idx is None:
            return None
        meta = self._slots[slot_idx]
        if meta is None or meta.snapshot_id != snapshot_id:
            return None
        return meta

    def latest_for_turn(self, turn_id: int) -> StateSnapshotMeta | None:
        best: StateSnapshotMeta | None = None
        for meta in self._slots:
            if meta is not None and meta.turn_id == turn_id:
                if best is None or meta.snapshot_id > best.snapshot_id:
                    best = meta
        return best

    def _invalidate_future(self, turn_id: int, after_snapshot_id: int) -> None:
        """Drop invalidated future snapshots of the same turn so later rollbacks cannot jump forward."""
        for idx, meta in enumerate(self._slots):
            if meta is not None and meta.turn_id == turn_id and meta.snapshot_id > after_snapshot_id:
                self._id_to_slot.pop(meta.snapshot_id, None)
                self._slots[idx] = None

    def promote_snapshot(
        self, snapshot_id: int, new_turn_id: int, new_committed_text: str
    ) -> StateSnapshotMeta | None:
        """Promote an internal pre-newline anchor into a real PTS-bindable clause snapshot."""
        meta = self.get_meta(snapshot_id)
        if meta is None:
            return None
        meta.turn_id = new_turn_id
        meta.committed_text = new_committed_text
        return meta

    def invalidate_snapshot(self, snapshot_id: int) -> bool:
        slot_idx = self._id_to_slot.pop(snapshot_id, None)
        if slot_idx is None:
            return False
        meta = self._slots[slot_idx]
        if meta is not None and meta.snapshot_id == snapshot_id:
            self._slots[slot_idx] = None
        return True

    def restore_snapshot(
        self,
        snapshot_id: int,
        dst_state: Any,
        *,
        restore_sampler_penalties: bool = False,
        invalidate_after: bool = False,
    ) -> bool:
        """Direct snapshot restore by ID (used for internal pre-newline role_stop rollback)."""
        meta = self.get_meta(snapshot_id)
        if meta is None:
            return False
        dma_ms = self._backend.restore_native_ring(
            self._native_ring,
            meta.slot_index,
            dst_state,
            restore_sampler_penalties=restore_sampler_penalties,
        )
        self._last_restore_ms = dma_ms
        self._restore_ms_sum += dma_ms
        self._restore_count += 1
        if invalidate_after:
            self.invalidate_snapshot(snapshot_id)
        return True

    def find_snapshot_for_pts(
        self, played_ms: float, turn_id: int | None = None
    ) -> StateSnapshotMeta | None:
        """Select the latest snapshot whose audio had already finished playing by `played_ms`.

        Priority:
        1. Highest snapshot_id with `end_pts_ms <= played_ms` (fully heard by user).
        2. Fallback to the turn's `is_turn_start` snapshot (interrupted before Clause 1 finished,
           preventing unplayed tail words of Clause 1 from leaking into RWKV-7 state).
        3. Fallback to oldest snapshot overall if none have PTS yet.
        """
        candidates = [
            m
            for m in self._slots
            if m is not None
            and ((m.turn_id == turn_id) if turn_id is not None else (m.turn_id >= 0))
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda m: m.snapshot_id)

        fully_heard = [
            m for m in candidates if m.end_pts_ms is not None and m.end_pts_ms <= played_ms
        ]
        if fully_heard:
            return fully_heard[-1]

        turn_starts = [m for m in candidates if m.is_turn_start]
        if turn_starts:
            return turn_starts[-1]

        if candidates[0].end_pts_ms is not None and candidates[0].end_pts_ms > played_ms:
            return None
        return candidates[0]

    def rollback_to_snapshot(
        self,
        snapshot_id: int,
        dst_state: Any,
        *,
        full_generated_text: str = "",
        played_ms: float = 0.0,
        restore_sampler_penalties: bool = False,
    ) -> RollbackResult:
        meta = self.get_meta(snapshot_id)
        if meta is None:
            raise KeyError(f"Snapshot {snapshot_id} no longer exists in ring buffer")

        dma_ms = self._backend.restore_native_ring(
            self._native_ring,
            meta.slot_index,
            dst_state,
            restore_sampler_penalties=restore_sampler_penalties,
        )
        self._invalidate_future(meta.turn_id, meta.snapshot_id)
        self._last_restore_ms = dma_ms
        self._restore_ms_sum += dma_ms
        self._restore_count += 1

        kept = meta.committed_text.rstrip(" \t\r\n")
        full = full_generated_text.rstrip(" \t\r\n")
        if not full:
            # Preserve snapshot's committed_text when caller did not pass full_generated_text
            discarded = ""
        elif full.startswith(kept):
            discarded = full[len(kept) :].lstrip("\r\n")
        elif kept.startswith(full):
            kept = full
            discarded = ""
        else:
            common = 0
            limit = min(len(kept), len(full))
            while common < limit and kept[common] == full[common]:
                common += 1
            discarded = full[common:].lstrip("\r\n")

        return RollbackResult(
            target_meta=meta,
            restore_dma_ms=dma_ms,
            played_ms=played_ms,
            kept_text=kept,
            discarded_text=discarded,
        )

    def rollback_to_pts(
        self,
        played_ms: float,
        dst_state: Any,
        *,
        turn_id: int | None = None,
        full_generated_text: str = "",
        restore_sampler_penalties: bool = False,
    ) -> RollbackResult | None:
        meta = self.find_snapshot_for_pts(played_ms=played_ms, turn_id=turn_id)
        if meta is None:
            return None
        return self.rollback_to_snapshot(
            meta.snapshot_id,
            dst_state,
            full_generated_text=full_generated_text,
            played_ms=played_ms,
            restore_sampler_penalties=restore_sampler_penalties,
        )

    def clear(self) -> None:
        self._slots = [None] * self._capacity
        self._id_to_slot.clear()
        self._write_cursor = 0

    def stats(self) -> dict[str, Any]:
        return {
            "capacity": self._capacity,
            "used_slots": self.used_slots,
            "bytes_per_slot": self._bytes_per_slot,
            "total_pinned_mb": round(
                (self._bytes_per_slot * self._capacity) / (1024.0 * 1024.0), 2
            ),
            "last_capture_ms": round(self._last_capture_ms, 3),
            "avg_capture_ms": round(
                self._capture_ms_sum / max(1, self._capture_count), 3
            ),
            "last_restore_ms": round(self._last_restore_ms, 3),
            "avg_restore_ms": round(
                self._restore_ms_sum / max(1, self._restore_count), 3
            ),
            "capture_count": self._capture_count,
            "restore_count": self._restore_count,
        }

    def close(self) -> None:
        if self._native_ring is not None:
            self._backend.destroy_native_ring(self._native_ring)
            self._native_ring = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
