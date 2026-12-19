#pragma once

#include <filesystem>
#include <vector>

namespace rwkv_duplex {

// Exact C++20 mirror of Python `KaldiLfrFrontend` (FunASR SenseVoiceSmall WavFrontend).
// Produces CMVN-normalized LFR(7, 6) 560-dim log-mel features matching Python cos >= 0.99999.
class KaldiLfrFrontend {
 public:
  KaldiLfrFrontend() = default;
  static KaldiLfrFrontend from_npz(const std::filesystem::path& npz_path);

  // Extract `[T_lfr, lfr_dim]` row-major float32 features from 16kHz mono float32 PCM in [-1, 1].
  // Returns `out_frames = T_lfr`, `out_dim = lfr_m * n_mels` (560).
  std::vector<float> extract(const float* pcm_16k, size_t num_samples, int& out_frames, int& out_dim) const;

  int feat_dim() const { return lfr_m_ * n_mels_; }

 private:
  void init_tables();

  int fs_ = 16000;
  int n_mels_ = 80;
  float frame_length_ms_ = 25.0f;
  float frame_shift_ms_ = 10.0f;
  int lfr_m_ = 7;
  int lfr_n_ = 6;

  int frame_len_ = 400;
  int frame_shift_ = 160;
  int n_fft_ = 512;

  std::vector<float> add_shift_;  // [560]
  std::vector<float> rescale_;    // [560]
  std::vector<float> window_;     // [400] Hamming
  std::vector<float> mel_bank_;   // [n_mels, n_fft/2 + 1] row-major
};

}  // namespace rwkv_duplex
