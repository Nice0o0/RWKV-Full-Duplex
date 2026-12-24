#pragma once

#include <onnxruntime_cxx_api.h>

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace rwkv_duplex {

// Process-wide singleton Ort::Env (ONNX Runtime forbids multiple Ort::Env instances in one process)
Ort::Env& shared_ort_env();

struct VadResult {
  bool is_speech = false;
  float prob = 0.0f;
  float rms = 0.0f;
};

class VadEngine {
 public:
  // Creates Silero VAD ONNX if `onnx_path` exists and loads cleanly, else RMS adaptive VAD.
  static std::unique_ptr<VadEngine> create(
      const std::filesystem::path& onnx_path,
      const std::string& backend_mode,  // "auto" | "silero" | "rms"
      float vad_threshold,
      float rms_threshold);

  virtual ~VadEngine() = default;
  virtual std::string name() const = 0;
  virtual void reset() = 0;
  virtual VadResult process_frame(const float* pcm_f32, size_t num_samples, int sample_rate = 16000) = 0;
};

}  // namespace rwkv_duplex
