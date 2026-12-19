#include "audio/kaldi_lfr.h"

#include "audio/npz_reader.h"
#include "pocketfft_hdronly.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace rwkv_duplex {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double hz_to_mel_kaldi(double hz) {
  return 1127.0 * std::log(1.0 + hz / 700.0);
}

int next_pow2(int v) {
  int p = 1;
  while (p < v) p <<= 1;
  return p;
}

}  // namespace

KaldiLfrFrontend KaldiLfrFrontend::from_npz(const std::filesystem::path& npz_path) {
  auto npz = NpzArchive::load(npz_path);
  KaldiLfrFrontend fe;
  fe.add_shift_ = npz.at("add_shift").to_float32();
  fe.rescale_ = npz.at("rescale").to_float32();
  fe.fs_ = static_cast<int>(npz.at("fs").scalar_int());
  fe.n_mels_ = static_cast<int>(npz.at("n_mels").scalar_int());
  fe.frame_length_ms_ = npz.at("frame_length").scalar_float();
  fe.frame_shift_ms_ = npz.at("frame_shift").scalar_float();
  fe.lfr_m_ = static_cast<int>(npz.at("lfr_m").scalar_int());
  fe.lfr_n_ = static_cast<int>(npz.at("lfr_n").scalar_int());
  fe.init_tables();
  return fe;
}

void KaldiLfrFrontend::init_tables() {
  frame_len_ = static_cast<int>(std::lround(fs_ * frame_length_ms_ / 1000.0f));
  frame_shift_ = static_cast<int>(std::lround(fs_ * frame_shift_ms_ / 1000.0f));
  n_fft_ = next_pow2(frame_len_);

  // Hamming window matching FunASR WavFrontend (`window='hamming'`)
  window_.resize(static_cast<size_t>(frame_len_));
  for (int i = 0; i < frame_len_; ++i) {
    window_[static_cast<size_t>(i)] = static_cast<float>(
        0.54 - 0.46 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(frame_len_ - 1)));
  }

  // Kaldi triangular mel filterbank [n_mels, n_fft/2 + 1]
  const int num_fft_bins = n_fft_ / 2;
  const int spec_bins = num_fft_bins + 1;
  const double nyquist = 0.5 * static_cast<double>(fs_);
  const double mel_lo = hz_to_mel_kaldi(20.0);
  const double mel_hi = hz_to_mel_kaldi(nyquist);
  const double mel_delta = (mel_hi - mel_lo) / static_cast<double>(n_mels_ + 1);
  const double bin_width = static_cast<double>(fs_) / static_cast<double>(n_fft_);

  mel_bank_.assign(static_cast<size_t>(n_mels_ * spec_bins), 0.0f);
  for (int m = 0; m < n_mels_; ++m) {
    const double left = mel_lo + static_cast<double>(m) * mel_delta;
    const double center = mel_lo + static_cast<double>(m + 1) * mel_delta;
    const double right = mel_lo + static_cast<double>(m + 2) * mel_delta;
    float* row = mel_bank_.data() + static_cast<size_t>(m * spec_bins);
    for (int k = 0; k < num_fft_bins; ++k) {
      const double mf = hz_to_mel_kaldi(static_cast<double>(k) * bin_width);
      const double up = (mf - left) / (center - left);
      const double down = (right - mf) / (right - center);
      row[k] = static_cast<float>(std::max(0.0, std::min(up, down)));
    }
  }
}

std::vector<float> KaldiLfrFrontend::extract(
    const float* pcm_16k, size_t num_samples, int& out_frames, int& out_dim) const {
  const size_t wav_len = std::max(num_samples, static_cast<size_t>(frame_len_));
  std::vector<float> wav(wav_len, 0.0f);
  for (size_t i = 0; i < num_samples; ++i) {
    wav[i] = pcm_16k[i] * 32768.0f;
  }

  const int num_frames = 1 + static_cast<int>(wav_len - static_cast<size_t>(frame_len_)) / frame_shift_;
  const int spec_bins = n_fft_ / 2 + 1;
  std::vector<float> fbank(static_cast<size_t>(num_frames * n_mels_), 0.0f);

  std::vector<double> fft_in(static_cast<size_t>(n_fft_), 0.0);
  std::vector<std::complex<double>> fft_out(static_cast<size_t>(spec_bins));
  std::vector<float> power(static_cast<size_t>(spec_bins));
  const pocketfft::shape_t shape_in{static_cast<size_t>(n_fft_)};
  const pocketfft::stride_t stride_in{static_cast<ptrdiff_t>(sizeof(double))};
  const pocketfft::stride_t stride_out{static_cast<ptrdiff_t>(sizeof(std::complex<double>))};

  for (int t = 0; t < num_frames; ++t) {
    const float* src = wav.data() + static_cast<size_t>(t * frame_shift_);
    // Kaldi remove_dc_offset
    double mean = 0.0;
    for (int i = 0; i < frame_len_; ++i) mean += static_cast<double>(src[i]);
    mean /= static_cast<double>(frame_len_);

    // Preemphasis(0.97) + Hamming window + zero-pad to n_fft
    const double x0 = static_cast<double>(src[0]) - mean;
    fft_in[0] = (x0 - 0.97 * x0) * static_cast<double>(window_[0]);
    double prev = x0;
    for (int i = 1; i < frame_len_; ++i) {
      const double cur = static_cast<double>(src[i]) - mean;
      fft_in[static_cast<size_t>(i)] = (cur - 0.97 * prev) * static_cast<double>(window_[static_cast<size_t>(i)]);
      prev = cur;
    }
    std::fill(fft_in.begin() + frame_len_, fft_in.end(), 0.0);

    pocketfft::r2c(shape_in, stride_in, stride_out, 0, pocketfft::FORWARD,
                   fft_in.data(), fft_out.data(), 1.0);

    for (int k = 0; k < spec_bins; ++k) {
      const double re = fft_out[static_cast<size_t>(k)].real();
      const double im = fft_out[static_cast<size_t>(k)].imag();
      power[static_cast<size_t>(k)] = static_cast<float>(re * re + im * im);
    }

    float* frow = fbank.data() + static_cast<size_t>(t * n_mels_);
    for (int m = 0; m < n_mels_; ++m) {
      const float* mrow = mel_bank_.data() + static_cast<size_t>(m * spec_bins);
      float acc = 0.0f;
      for (int k = 0; k < spec_bins; ++k) {
        acc += power[static_cast<size_t>(k)] * mrow[k];
      }
      frow[m] = std::log(std::max(acc, 1.1920929e-7f));
    }
  }

  // Apply LFR(m=7, n=6) + CMVN matching FunASR `apply_lfr`
  const int t_lfr = static_cast<int>(std::ceil(static_cast<double>(num_frames) / static_cast<double>(lfr_n_)));
  const int left_pad = (lfr_m_ - 1) / 2;
  const int d_lfr = lfr_m_ * n_mels_;
  out_frames = t_lfr;
  out_dim = d_lfr;

  std::vector<float> lfr(static_cast<size_t>(t_lfr * d_lfr));
  for (int i = 0; i < t_lfr; ++i) {
    float* dst = lfr.data() + static_cast<size_t>(i * d_lfr);
    const int base = i * lfr_n_ - left_pad;
    for (int j = 0; j < lfr_m_; ++j) {
      const int src_idx = std::clamp(base + j, 0, num_frames - 1);
      const float* srow = fbank.data() + static_cast<size_t>(src_idx * n_mels_);
      const int col_off = j * n_mels_;
      for (int m = 0; m < n_mels_; ++m) {
        const int c = col_off + m;
        dst[c] = (srow[m] + add_shift_[static_cast<size_t>(c)]) * rescale_[static_cast<size_t>(c)];
      }
    }
  }
  return lfr;
}

}  // namespace rwkv_duplex
