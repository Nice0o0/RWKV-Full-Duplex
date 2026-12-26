#include "audio/silero_vad.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

namespace rwkv_duplex {

Ort::Env& shared_ort_env() {
  static Ort::Env* env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "rwkv_duplex_ort");
  return *env;
}

namespace {

float compute_rms(const float* p, size_t n) {
  if (n == 0) return 0.0f;
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double v = static_cast<double>(p[i]);
    sum += v * v;
  }
  return static_cast<float>(std::sqrt(sum / static_cast<double>(n)));
}

class RmsVadImpl final : public VadEngine {
 public:
  explicit RmsVadImpl(float rms_threshold)
      : base_threshold_(rms_threshold), noise_floor_(rms_threshold * 0.4f) {}

  std::string name() const override { return "RMS-Adaptive-VAD"; }

  void reset() override {
    std::lock_guard<std::mutex> lk(mu_);
    noise_floor_ = base_threshold_ * 0.4f;
    hangover_frames_ = 0;
  }

  VadResult process_frame(const float* pcm_f32, size_t num_samples, int /*sample_rate*/) override {
    if (num_samples == 0) return {};
    std::lock_guard<std::mutex> lk(mu_);
    const float rms = compute_rms(pcm_f32, num_samples);
    const float thresh = std::max(base_threshold_, noise_floor_ * 2.5f);
    const float prob = std::min(1.0f, rms / std::max(thresh * 1.5f, 1e-6f));
    bool speech = false;
    if (rms >= thresh) {
      hangover_frames_ = 4;
      speech = true;
    } else {
      noise_floor_ = 0.97f * noise_floor_ + 0.03f * rms;
      if (hangover_frames_ > 0) {
        --hangover_frames_;
        speech = true;
      }
    }
    return {speech, prob, rms};
  }

 private:
  std::mutex mu_;
  float base_threshold_;
  float noise_floor_;
  int hangover_frames_ = 0;
};

class SileroOnnxVadImpl final : public VadEngine {
 public:
  static constexpr size_t kWindowSamples = 512;

  SileroOnnxVadImpl(const std::filesystem::path& onnx_path, float threshold)
      : threshold_(threshold) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#ifdef _WIN32
    session_ = std::make_unique<Ort::Session>(shared_ort_env(), onnx_path.wstring().c_str(), opts);
#else
    session_ = std::make_unique<Ort::Session>(shared_ort_env(), onnx_path.string().c_str(), opts);
#endif
    Ort::AllocatorWithDefaultOptions alloc;
    const size_t n_in = session_->GetInputCount();
    for (size_t i = 0; i < n_in; ++i) {
      auto nm = session_->GetInputNameAllocated(i, alloc);
      if (std::string(nm.get()) == "state") {
        is_v5_ = true;
      }
    }
    reset();
  }

  std::string name() const override { return "Silero-VAD-ONNX (CPU)"; }

  void reset() override {
    std::lock_guard<std::mutex> lk(mu_);
    buf_.clear();
    context_.fill(0.0f);
    state_.fill(0.0f);
    h_.fill(0.0f);
    c_.fill(0.0f);
    last_prob_ = 0.0f;
  }

  VadResult process_frame(const float* pcm_f32, size_t num_samples, int sample_rate) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (num_samples == 0) return {false, last_prob_, 0.0f};
    const float rms = compute_rms(pcm_f32, num_samples);
    buf_.insert(buf_.end(), pcm_f32, pcm_f32 + num_samples);
    while (buf_.size() >= kWindowSamples) {
      last_prob_ = run_window(buf_.data(), sample_rate);
      buf_.erase(buf_.begin(), buf_.begin() + static_cast<ptrdiff_t>(kWindowSamples));
    }
    return {last_prob_ >= threshold_, last_prob_, rms};
  }

 private:
  float run_window(const float* win, int sample_rate) {
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int64_t sr_val = static_cast<int64_t>(sample_rate);
    const int64_t sr_shape[1] = {1};

    if (is_v5_) {
      std::array<float, 64 + kWindowSamples> x_ctx{};
      std::memcpy(x_ctx.data(), context_.data(), 64 * sizeof(float));
      std::memcpy(x_ctx.data() + 64, win, kWindowSamples * sizeof(float));

      const int64_t x_shape[2] = {1, 64 + static_cast<int64_t>(kWindowSamples)};
      const int64_t st_shape[3] = {2, 1, 128};
      Ort::Value inputs[3] = {
          Ort::Value::CreateTensor<float>(mem, x_ctx.data(), x_ctx.size(), x_shape, 2),
          Ort::Value::CreateTensor<float>(mem, state_.data(), state_.size(), st_shape, 3),
          Ort::Value::CreateTensor<int64_t>(mem, &sr_val, 1, sr_shape, 1),
      };
      const char* in_names[3] = {"input", "state", "sr"};
      const char* out_names[2] = {"output", "stateN"};
      auto outs = session_->Run(Ort::RunOptions{nullptr}, in_names, inputs, 3, out_names, 2);
      const float prob = outs[0].GetTensorData<float>()[0];
      std::memcpy(state_.data(), outs[1].GetTensorData<float>(), state_.size() * sizeof(float));
      std::memcpy(context_.data(), x_ctx.data() + kWindowSamples, 64 * sizeof(float));
      return prob;
    }

    const int64_t x_shape[2] = {1, static_cast<int64_t>(kWindowSamples)};
    const int64_t hc_shape[3] = {2, 1, 64};
    Ort::Value inputs[4] = {
        Ort::Value::CreateTensor<float>(mem, const_cast<float*>(win), kWindowSamples, x_shape, 2),
        Ort::Value::CreateTensor<int64_t>(mem, &sr_val, 1, sr_shape, 1),
        Ort::Value::CreateTensor<float>(mem, h_.data(), h_.size(), hc_shape, 3),
        Ort::Value::CreateTensor<float>(mem, c_.data(), c_.size(), hc_shape, 3),
    };
    const char* in_names[4] = {"input", "sr", "h", "c"};
    const char* out_names[3] = {"output", "hn", "cn"};
    auto outs = session_->Run(Ort::RunOptions{nullptr}, in_names, inputs, 4, out_names, 3);
    const float prob = outs[0].GetTensorData<float>()[0];
    std::memcpy(h_.data(), outs[1].GetTensorData<float>(), h_.size() * sizeof(float));
    std::memcpy(c_.data(), outs[2].GetTensorData<float>(), c_.size() * sizeof(float));
    return prob;
  }

  std::mutex mu_;
  std::unique_ptr<Ort::Session> session_;
  bool is_v5_ = false;
  float threshold_ = 0.55f;
  std::vector<float> buf_;
  std::array<float, 64> context_{};
  std::array<float, 2 * 1 * 128> state_{};
  std::array<float, 2 * 1 * 64> h_{};
  std::array<float, 2 * 1 * 64> c_{};
  float last_prob_ = 0.0f;
};

}  // namespace

std::unique_ptr<VadEngine> VadEngine::create(
    const std::filesystem::path& onnx_path,
    const std::string& backend_mode,
    float vad_threshold,
    float rms_threshold) {
  if (backend_mode == "silero") {
    if (!std::filesystem::exists(onnx_path)) {
      throw std::runtime_error("Silero VAD ONNX not found: " + onnx_path.string());
    }
    return std::make_unique<SileroOnnxVadImpl>(onnx_path, vad_threshold);
  }
  if (backend_mode == "auto" && !onnx_path.empty() && std::filesystem::exists(onnx_path)) {
    try {
      return std::make_unique<SileroOnnxVadImpl>(onnx_path, vad_threshold);
    } catch (...) {
    }
  }
  return std::make_unique<RmsVadImpl>(rms_threshold);
}

}  // namespace rwkv_duplex
