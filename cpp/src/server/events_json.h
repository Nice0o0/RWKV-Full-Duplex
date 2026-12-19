#pragma once

#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>

namespace rwkv_duplex {

inline double round_n(double val, int decimals) {
  double p = std::pow(10.0, decimals);
  return std::round(val * p) / p;
}

inline std::string make_session_info_json(
    const std::string& backend,
    int vocab_size,
    int hidden_size,
    int num_layers,
    uint64_t state_bytes_per_slot,
    const std::string& vad_backend,
    const std::string& asr_backend,
    const std::string& tts_backend,
    bool pid_gate_enabled,
    int timeslice_ms,
    float nearfield_rms_threshold) {
  nlohmann::json j = {
      {"type", "session_info"},
      {"backend", backend},
      {"model_name", backend},
      {"vocab_size", vocab_size},
      {"hidden_size", hidden_size},
      {"num_layers", num_layers},
      {"state_bytes_per_slot", state_bytes_per_slot},
      {"vad_backend", vad_backend},
      {"asr_backend", asr_backend},
      {"tts_backend", tts_backend},
      {"pid_gate_enabled", pid_gate_enabled},
      {"timeslice_ms", timeslice_ms},
      {"nearfield_rms_threshold", round_n(nearfield_rms_threshold, 4)},
  };
  return j.dump();
}

inline std::string make_state_transition_json(
    const std::string& prev_state,
    const std::string& new_state,
    const std::string& reason,
    bool pid_frozen,
    int skipped_silence_frames) {
  nlohmann::json j = {
      {"type", "state_transition"},
      {"prev_state", prev_state},
      {"new_state", new_state},
      {"reason", reason},
      {"pid_frozen", pid_frozen},
      {"skipped_silence_frames", skipped_silence_frames},
  };
  return j.dump();
}

inline std::string make_vad_telemetry_json(
    bool is_speech,
    float prob,
    float rms,
    bool pid_frozen,
    double silence_ms,
    int skipped_silence_frames) {
  nlohmann::json j = {
      {"type", "vad_telemetry"},
      {"is_speech", is_speech},
      {"prob", round_n(prob, 3)},
      {"rms", round_n(rms, 4)},
      {"pid_frozen", pid_frozen},
      {"silence_ms", round_n(silence_ms, 1)},
      {"skipped_silence_frames", skipped_silence_frames},
  };
  return j.dump();
}

inline std::string make_transcript_json(
    const std::string& role,
    int turn_id,
    bool is_final,
    const std::string& committed_text,
    const std::string& speculative_text = "",
    const std::string& discarded_text = "") {
  nlohmann::json j = {
      {"type", "transcript"},
      {"role", role},
      {"turn_id", turn_id},
      {"is_final", is_final},
      {"committed_text", committed_text},
      {"speculative_text", speculative_text},
      {"discarded_text", discarded_text},
  };
  return j.dump();
}

inline std::string make_rollback_json(
    int turn_id,
    const std::string& reason,
    double played_ms,
    int target_snapshot_id,
    double restore_dma_ms,
    const std::string& kept_text,
    const std::string& discarded_text) {
  nlohmann::json j = {
      {"type", "rollback"},
      {"turn_id", turn_id},
      {"reason", reason},
      {"played_ms", round_n(played_ms, 1)},
      {"target_snapshot_id", target_snapshot_id},
      {"restore_dma_ms", round_n(restore_dma_ms, 3)},
      {"kept_text", kept_text},
      {"discarded_text", discarded_text},
  };
  return j.dump();
}

inline std::string make_flush_audio_json(int turn_id, const std::string& reason) {
  nlohmann::json j = {
      {"type", "flush_audio"},
      {"turn_id", turn_id},
      {"reason", reason},
  };
  return j.dump();
}

inline std::string make_context_snapshot_json(
    int turn_id,
    int elapsed_tokens,
    const std::string& raw_context,
    const std::string& note = "") {
  nlohmann::json j = {
      {"type", "context_snapshot"},
      {"turn_id", turn_id},
      {"elapsed_tokens", elapsed_tokens},
      {"raw_context", raw_context},
      {"note", note},
  };
  return j.dump();
}

inline std::string make_latency_metrics_json(
    int turn_id,
    std::optional<double> ttfa_ms,
    std::optional<double> barge_in_ms,
    std::optional<double> rwkv_decode_ms_per_tok,
    double ring_capture_ms,
    double ring_restore_ms,
    int ring_used_slots,
    int ring_capacity,
    std::optional<double> vram_used_mb,
    std::optional<double> vram_total_mb) {
  nlohmann::json j = {
      {"type", "latency_metrics"},
      {"turn_id", turn_id},
      {"ttfa_ms", ttfa_ms ? nlohmann::json(round_n(*ttfa_ms, 1)) : nlohmann::json(nullptr)},
      {"barge_in_ms", barge_in_ms ? nlohmann::json(round_n(*barge_in_ms, 1)) : nlohmann::json(nullptr)},
      {"rwkv_decode_ms_per_tok",
       rwkv_decode_ms_per_tok ? nlohmann::json(round_n(*rwkv_decode_ms_per_tok, 2)) : nlohmann::json(nullptr)},
      {"ring_capture_ms", round_n(ring_capture_ms, 3)},
      {"ring_restore_ms", round_n(ring_restore_ms, 3)},
      {"ring_used_slots", ring_used_slots},
      {"ring_capacity", ring_capacity},
      {"vram_used_mb", vram_used_mb ? nlohmann::json(round_n(*vram_used_mb, 1)) : nlohmann::json(nullptr)},
      {"vram_total_mb", vram_total_mb ? nlohmann::json(round_n(*vram_total_mb, 1)) : nlohmann::json(nullptr)},
  };
  return j.dump();
}

}  // namespace rwkv_duplex
