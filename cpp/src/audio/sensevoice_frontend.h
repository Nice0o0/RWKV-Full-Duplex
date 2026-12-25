#pragma once

#include "audio/kaldi_lfr.h"

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace rwkv_duplex {

struct SenseVoiceRichResult {
  std::string text;
  std::string language = "<|zh|>";
  std::string emotion = "<|NEUTRAL|>";
  std::string event = "<|Speech|>";
  std::string itn = "<|withitn|>";

  std::string lang_code() const;
  std::string clean_text() const;
  bool is_non_speech_noise() const;
  std::string format_llm_prompt_text(bool enable_emotion_tags = true) const;
};

// Pure-C++ Eigen3 mirror of `NumpyCausalAudioProjector` (supports `include_rich_ctx=true`)
class CausalAudioProjector {
 public:
  CausalAudioProjector() = default;
  static CausalAudioProjector from_npz(const std::filesystem::path& npz_path);

  int encoder_dim() const { return encoder_dim_; }
  int rwkv_dim() const { return rwkv_dim_; }
  int downsample_stride() const { return downsample_stride_; }
  bool include_rich_ctx() const { return include_rich_ctx_; }
  bool has_prompt_4_auto() const { return prompt_4_auto_.size() == 4 * 560; }
  const std::vector<float>& prompt_4_auto() const { return prompt_4_auto_; }

  // Project `[T_raw, D_enc]` (+ optional `[2*D_enc]` rich_ctx) -> `[T_raw/stride, D_rwkv]` FP16 bits.
  std::vector<uint16_t> project_f16(
      const float* encoder_frames,
      int t_raw,
      const float* rich_ctx = nullptr) const;

 private:
  int encoder_dim_ = 512;
  int rwkv_dim_ = 2560;
  int downsample_stride_ = 2;
  int mlp_hidden_dim_ = 2560;
  bool include_rich_ctx_ = false;
  float out_scale_ = 0.15f;

  // Row-major transposed weights for fast Eigen SGEMM: x [N, K] * W_t [K, M]
  std::vector<float> conv_mat_;    // [stride * D_enc, D_enc]
  std::vector<float> conv_bias_;   // [D_enc]
  std::vector<float> rich_w_t_;    // [2 * D_enc, D_enc]
  std::vector<float> rich_bias_;   // [D_enc]
  std::vector<float> ln_w_;        // [D_enc]
  std::vector<float> ln_b_;        // [D_enc]
  std::vector<float> fc1_w_t_;     // [D_enc, mlp_hidden]
  std::vector<float> fc1_bias_;    // [mlp_hidden]
  std::vector<float> fc2_w_t_;     // [mlp_hidden, D_rwkv]
  std::vector<float> fc2_bias_;    // [D_rwkv]
  std::vector<float> prompt_4_auto_;  // [4 * 560]
};

// Pure-C++ Eigen3 mirror of `NativeAudioAdapter` (SenseVoice 4-headers + speech -> RWKV-7 pre-ln0)
class NativeAudioAdapter {
 public:
  NativeAudioAdapter() = default;
  static NativeAudioAdapter from_npz(const std::filesystem::path& npz_path);

  bool loaded() const { return loaded_; }
  int encoder_dim() const { return encoder_dim_; }
  int rwkv_dim() const { return rwkv_dim_; }
  int downsample_stride() const { return downsample_stride_; }
  int num_header_tokens() const { return num_header_tokens_; }
  bool has_prompt_4_auto() const { return prompt_4_auto_.size() == 4 * 560; }
  const std::vector<float>& prompt_4_auto() const { return prompt_4_auto_; }

  // Project `headers [4, D_enc]` + `speech [t_raw, D_enc]` -> `[4 + ceil(t_raw/stride), D_rwkv]` FP16 bits.
  std::vector<uint16_t> project_f16(
      const float* headers_4x512,
      const float* speech_tx512,
      int t_raw,
      int& out_tokens) const;

 private:
  struct ResBlockWeights {
    int kernel_size = 5;
    int ffn_dim = 1024;
    std::vector<float> norm_w;   // [D_enc]
    std::vector<float> norm_b;   // [D_enc]
    std::vector<float> dw_w;     // [D_enc, K] row-major
    std::vector<float> dw_b;     // [D_enc]
    std::vector<float> pw1_w_t;  // [D_enc, ffn_dim]
    std::vector<float> pw1_b;    // [ffn_dim]
    std::vector<float> pw2_w_t;  // [ffn_dim, D_enc]
    std::vector<float> pw2_b;    // [D_enc]
  };

  bool loaded_ = false;
  int encoder_dim_ = 512;
  int rwkv_dim_ = 2560;
  int downsample_stride_ = 2;
  int num_header_tokens_ = 4;
  int header_hidden_dim_ = 1024;
  int mlp_hidden_dim_ = 2560;
  float header_scale_ = 0.15f;
  float out_scale_ = 0.15f;

  // Global 4-header branch
  std::vector<float> header_norm_w_;
  std::vector<float> header_norm_b_;
  std::vector<float> header_fc1_w_t_;
  std::vector<float> header_fc1_b_;
  std::vector<float> header_fc2_w_t_;
  std::vector<float> header_fc2_b_;

  // Speech sequence branch
  std::vector<float> down_conv_mat_;  // [stride * D_enc, D_enc]
  std::vector<float> down_conv_b_;    // [D_enc]
  std::vector<ResBlockWeights> res_blocks_;
  std::vector<float> out_norm_w_;
  std::vector<float> out_norm_b_;
  std::vector<float> fc1_w_t_;
  std::vector<float> fc1_b_;
  std::vector<float> fc2_w_t_;
  std::vector<float> fc2_b_;
  std::vector<float> prompt_4_auto_;  // [4 * 560]
};

struct NativeUtteranceResult {
  std::vector<uint16_t> embeds_f16;   // [num_tokens * rwkv_dim] pre-ln0 continuous audio embeddings
  int num_tokens = 0;
  SenseVoiceRichResult rich;          // Optional UI subtitle + 4-header non-speech shield / lang hint
  double adapter_ms = 0.0;
};

// Pure-C++ mirror of `SenseVoiceCtcDecoder` (4-header lang/emotion/event/itn + greedy BPE CTC)
class SenseVoiceCtcDecoder {
 public:
  SenseVoiceCtcDecoder() = default;
  static SenseVoiceCtcDecoder from_npz(const std::filesystem::path& npz_path);

  bool loaded() const { return !tokens_.empty(); }

  // Returns `[4 * 560]` row-major float32 prompt prefix `[lid, emo=1, event=2, itn]`
  std::vector<float> build_prompt_embeds(const std::string& language = "auto", bool use_itn = true) const;

  // Decode `[4 + T_lfr, 512]` full encoder output into rich 4-header + transcript result
  SenseVoiceRichResult decode_full(const float* enc_full, int total_frames, int enc_dim) const;

 private:
  std::string decode_token_ids(const std::vector<int>& pred_ids, size_t start_idx) const;

  int embed_dim_ = 560;
  int enc_dim_ = 512;
  int vocab_size_ = 0;
  int emo_unk_id_ = -1;

  std::vector<float> embed_weight_;  // [16, 560]
  std::vector<float> ctc_w_t_;       // [512, V] row-major
  std::vector<float> ctc_bias_;      // [V]
  std::vector<std::string> tokens_;
  std::unordered_map<std::string, int> lid_dict_;
  std::unordered_map<std::string, int> textnorm_dict_;
};

// Shared ONNX Runtime SenseVoiceSmall encoder + causal 1.80s lookback + rich projector + 4-header CTC
class SenseVoiceFrontend {
 public:
  SenseVoiceFrontend(
      const std::filesystem::path& encoder_onnx_path,
      const std::filesystem::path& frontend_npz_path,
      const std::filesystem::path& projector_npz_path,
      const std::filesystem::path& ctc_npz_path = {},
      int intra_op_threads = 4,
      int lookback_slices = 4,
      const std::filesystem::path& native_adapter_npz_path = {});

  void reset();

  int rwkv_dim() const { return projector_.rwkv_dim(); }
  int slice_samples() const { return slice_samples_; }
  int audio_tokens_per_slice() const { return 3; }
  bool has_ctc_asr() const { return ctc_.loaded(); }
  bool has_native_audio_adapter() const { return native_adapter_.loaded(); }
  bool include_rich_ctx() const { return projector_.include_rich_ctx(); }

  // Feed one 360ms (5760-sample) 16kHz PCM slice -> `[3, rwkv_dim]` FP16 embeddings.
  std::vector<uint16_t> encode_timeslice_f16(const float* pcm_16k, size_t num_samples);

  // Full-utterance offline 4-header + transcript decoding (reuses the same ONNX session)
  SenseVoiceRichResult transcribe_pcm_rich(
      const float* pcm_16k,
      size_t num_samples,
      const std::string& language = "auto",
      bool use_itn = true) const;

  // Single-pass Native Audio-In: runs SenseVoiceSmall ONNX once -> continuous [4+T_out, 2560] FP16
  // embeddings via NativeAudioAdapter + optional CTC subtitle/non-speech shield metadata!
  NativeUtteranceResult encode_utterance_native_f16(
      const float* pcm_16k,
      size_t num_samples,
      const std::string& language = "auto",
      bool use_itn = true) const;

 private:
  std::vector<float> run_encoder(const float* feats, int t_frames, int feat_dim, int& out_frames, int& out_dim) const;

  KaldiLfrFrontend lfr_;
  CausalAudioProjector projector_;
  NativeAudioAdapter native_adapter_;
  SenseVoiceCtcDecoder ctc_;

  mutable std::unique_ptr<Ort::Session> session_;
  mutable std::mutex ort_mutex_;

  int slice_samples_ = 5760;  // 360ms @ 16kHz
  int frames_per_slice_ = 6;  // 360ms / 60ms
  int max_history_slices_ = 5;  // 4 lookback + 1 current = 1.80s
  mutable std::mutex history_mutex_;
  std::deque<std::vector<float>> history_;
};

}  // namespace rwkv_duplex
