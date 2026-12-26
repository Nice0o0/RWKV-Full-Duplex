#pragma once

#include "rwkv/rwkv_engine.h"

#include <filesystem>
#include <string>
#include <vector>

namespace rwkv_duplex {

struct PidGateConfig {
  bool enabled = true;
  double silence_freeze_ms = 300.0;
  double pre_roll_ms = 240.0;
};

struct TurnTakingConfig {
  float vad_speech_threshold = 0.55f;
  float barge_in_vad_threshold = 0.78f;
  float rms_speech_threshold = 0.032f;
  float nearfield_rms_threshold = 0.018f;
  double end_of_turn_silence_ms = 480.0;
  double browser_endpoint_silence_ms = 750.0;
  double browser_partial_timeout_ms = 1600.0;
  double max_listening_ms = 12000.0;
  double barge_in_min_speech_ms = 180.0;
  double barge_in_confirm_ms = 400.0;
  double playback_jitter_compensation_ms = 60.0;
};

struct DuplexConfig {
  int phase = 2;
  int timeslice_ms = 360;
  int ring_buffer_capacity = 64;
  int snapshot_interval_chars = 4;
  std::string phase2_bundle_dir = "checkpoints/g1n-2.9b-l2-plugin/local_bundle";
  std::string phase2_native_adapter_path;  // Optional native_audio_adapter.npz for zero-ASR native audio-in
  std::string phase2_mode = "hybrid";
  std::string phase2_asr_language = "auto";
  bool phase2_use_rich_tags = true;
  float phase2_response_threshold = 0.38f;
  int phase2_max_tokens_per_slice = 8;
  std::string system_prompt;
  PidGateConfig pid_gate;
  TurnTakingConfig turn_taking;
};

struct SpeechConfig {
  int sample_rate_in = 16000;
  int sample_rate_out = 24000;
  std::string vad_backend = "auto";
  std::string silero_onnx_path = "models/silero_vad.onnx";
  std::string tts_backend = "auto";  // auto | edge | kokoro | matcha | mock
  std::string kokoro_model_dir = "models/kokoro-v1.1-zh";
  std::string matcha_model_dir = "models/matcha-icefall-zh-en";
  int local_tts_speaker_id = -1;  // -1 = auto (Kokoro: 3=zf_001 ZH, 0=af_maple EN; Matcha: 0)
  float local_tts_speed = 1.05f;
  int local_tts_threads = 4;
  std::string edge_tts_voice = "zh-CN-XiaoxiaoNeural";
  std::string edge_tts_voice_en = "en-US-AriaNeural";
};

struct ServerConfig {
  std::string host = "127.0.0.1";
  int port = 8765;
};

struct AppConfig {
  RwkvEngineConfig rwkv;
  SamplingParams sampling;
  DuplexConfig duplex;
  SpeechConfig speech;
  ServerConfig server;
  std::filesystem::path root_dir;
  std::filesystem::path config_path;
  bool model_path_overridden_by_shared_local = false;

  static std::filesystem::path find_repo_root(const std::filesystem::path& start = std::filesystem::current_path());
  static std::string expand_env_vars(const std::string& raw);
  static std::filesystem::path resolve_path(const std::string& raw, const std::filesystem::path& root);
  static std::filesystem::path resolve_cli_path(const std::string& raw, const std::filesystem::path& root);
  static std::filesystem::path resolve_model_path(
      const std::string& configured,
      int phase,
      const std::filesystem::path& root,
      bool native_audio_mode = false);
  static AppConfig load(
      const std::filesystem::path& yaml_path,
      bool load_local_overrides = true,
      const std::filesystem::path& root_override = {});
};

}  // namespace rwkv_duplex
