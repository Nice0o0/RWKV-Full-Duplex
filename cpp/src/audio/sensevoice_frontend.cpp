#include "audio/sensevoice_frontend.h"
#include "audio/silero_vad.h"

#include "audio/npz_reader.h"

#include <Eigen/Core>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace rwkv_duplex {

namespace {

using RowMatrixXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ConstRowMatrixMap = Eigen::Map<const RowMatrixXf>;
using RowMatrixMap = Eigen::Map<RowMatrixXf>;

const std::unordered_set<std::string> kNonSpeechEvents = {
    "<|Cough|>", "<|Sneeze|>", "<|Breath|>", "<|BGM|>", "<|Applause|>", "<|Speech_Noise|>",
};

const std::unordered_map<std::string, std::string> kEmotionZhMap = {
    {"<|HAPPY|>", "\xE5\xBC\x80\xE5\xBF\x83"},       // 开心
    {"<|SAD|>", "\xE4\xBD\x8E\xE8\x90\xBD"},         // 低落
    {"<|ANGRY|>", "\xE7\x94\x9F\xE6\xB0\x94"},       // 生气
    {"<|FEARFUL|>", "\xE7\xB4\xA7\xE5\xBC\xA0"},     // 紧张
    {"<|DISGUSTED|>", "\xE5\x8F\x8D\xE6\x84\x9F"},   // 反感
    {"<|SURPRISED|>", "\xE6\x83\x8A\xE8\xAE\xB6"},   // 惊讶
};

const std::unordered_map<std::string, std::string> kEventZhMap = {
    {"<|Laughter|>", "\xE7\xAC\x91\xE5\xA3\xB0"},    // 笑声
    {"<|Cry|>", "\xE5\x93\xAD\xE6\xB3\xA3"},         // 哭泣
    {"<|Sing|>", "\xE5\x93\xBC\xE5\x94\xB1"},        // 哼唱
};

// Decode one UTF-8 codepoint at `s[pos]`, advancing `pos`
uint32_t next_utf8_cp(const std::string& s, size_t& pos) {
  const uint8_t c0 = static_cast<uint8_t>(s[pos]);
  if (c0 < 0x80u) { ++pos; return c0; }
  if ((c0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
    uint32_t cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
    pos += 2;
    return cp;
  }
  if ((c0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
    uint32_t cp = ((c0 & 0x0Fu) << 12) |
                  ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                  (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
    pos += 3;
    return cp;
  }
  if ((c0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
    uint32_t cp = ((c0 & 0x07u) << 18) |
                  ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                  ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                  (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
    pos += 4;
    return cp;
  }
  ++pos;
  return 0xFFFDu;
}

bool is_cjk_cp(uint32_t cp) {
  return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
         (cp >= 0x3000u && cp <= 0x303Fu) ||
         (cp >= 0xFF00u && cp <= 0xFFEFu);
}

bool is_punct_or_space_cp(uint32_t cp) {
  if (cp <= 0x20u || cp == 0x3000u) return true;
  switch (cp) {
    case ',': case '.': case '!': case '?': case ';': case ':': case '~':
    case '-': case '_': case '"': case '\'': case '(': case ')': case '[': case ']':
    case 0xFF0C: case 0x3002: case 0xFF01: case 0xFF1F: case 0x3001:  // ，。！？、
    case 0xFF1B: case 0xFF1A: case 0x2026: case 0xFF5E: case 0x00B7:  // ；：…～·
    case 0x300A: case 0x300B: case 0x201C: case 0x201D: case 0x2018: case 0x2019:
    case 0xFF08: case 0xFF09: case 0x3010: case 0x3011: case 0x2014:
      return true;
    default:
      return false;
  }
}

void push_utf8_cp(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

// Strip `<|...|>` tags, collapse spaces between CJK chars, normalize whitespace
std::string cleanup_sensevoice_text(const std::string& raw_in) {
  // 1. Replace SentencePiece U+2581 (\xE2\x96\x81) with ASCII space & strip <|...|> tags
  std::string s;
  s.reserve(raw_in.size());
  for (size_t i = 0; i < raw_in.size();) {
    if (i + 2 < raw_in.size() &&
        static_cast<uint8_t>(raw_in[i]) == 0xE2u &&
        static_cast<uint8_t>(raw_in[i + 1]) == 0x96u &&
        static_cast<uint8_t>(raw_in[i + 2]) == 0x81u) {
      s.push_back(' ');
      i += 3;
      continue;
    }
    if (i + 1 < raw_in.size() && raw_in[i] == '<' && raw_in[i + 1] == '|') {
      const auto end = raw_in.find("|>", i + 2);
      if (end != std::string::npos) {
        i = end + 2;
        continue;
      }
    }
    s.push_back(raw_in[i++]);
  }

  // 2. Decode to codepoints to drop spaces strictly between CJK characters & collapse runs
  std::vector<uint32_t> cps;
  for (size_t p = 0; p < s.size();) {
    cps.push_back(next_utf8_cp(s, p));
  }
  std::string out;
  out.reserve(s.size());
  bool prev_space = true;
  uint32_t prev_non_space = 0;
  for (size_t i = 0; i < cps.size(); ++i) {
    const uint32_t cp = cps[i];
    if (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n') {
      // Look ahead to next non-space codepoint
      size_t j = i + 1;
      while (j < cps.size() && (cps[j] == ' ' || cps[j] == '\t' || cps[j] == '\r' || cps[j] == '\n')) ++j;
      if (j >= cps.size()) break;  // trailing space
      if (!prev_space && !(is_cjk_cp(prev_non_space) && is_cjk_cp(cps[j]))) {
        out.push_back(' ');
        prev_space = true;
      }
      i = j - 1;
    } else {
      push_utf8_cp(out, cp);
      prev_non_space = cp;
      prev_space = false;
    }
  }
  return out;
}

std::vector<float> transpose_2d(const std::vector<float>& src, int rows, int cols) {
  std::vector<float> dst(static_cast<size_t>(rows * cols));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      dst[static_cast<size_t>(c * rows + r)] = src[static_cast<size_t>(r * cols + c)];
    }
  }
  return dst;
}

}  // namespace

std::string SenseVoiceRichResult::lang_code() const {
  if (language.size() > 4 && language.substr(0, 2) == "<|" &&
      language.substr(language.size() - 2) == "|>") {
    std::string inner = language.substr(2, language.size() - 4);
    for (char& ch : inner) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return inner.empty() ? "zh" : inner;
  }
  return language.empty() ? "zh" : language;
}

std::string SenseVoiceRichResult::clean_text() const {
  std::string out;
  for (size_t p = 0; p < text.size();) {
    const uint32_t cp = next_utf8_cp(text, p);
    if (!is_punct_or_space_cp(cp)) {
      push_utf8_cp(out, cp);
    }
  }
  return out;
}

bool SenseVoiceRichResult::is_non_speech_noise() const {
  if (language == "<|nospeech|>") return true;
  const std::string clean = clean_text();
  // Count UTF-8 codepoints in `clean`
  size_t n_chars = 0;
  for (size_t p = 0; p < clean.size();) {
    next_utf8_cp(clean, p);
    ++n_chars;
  }
  if (kNonSpeechEvents.count(event) > 0) {
    return n_chars <= 2;
  }
  if (event == "<|Laughter|>" && n_chars == 0) {
    return true;
  }
  return false;
}

std::string SenseVoiceRichResult::format_llm_prompt_text(bool enable_emotion_tags) const {
  if (!enable_emotion_tags || text.empty()) return text;
  static const std::unordered_map<std::string, std::string> kEmotionEnMap = {
      {"<|HAPPY|>", "happy"},
      {"<|SAD|>", "sad"},
      {"<|ANGRY|>", "angry"},
      {"<|FEARFUL|>", "fearful"},
      {"<|DISGUSTED|>", "disgusted"},
      {"<|SURPRISED|>", "surprised"},
  };
  static const std::unordered_map<std::string, std::string> kEventEnMap = {
      {"<|Laughter|>", "laughter"},
      {"<|Cry|>", "crying"},
      {"<|Sing|>", "singing"},
  };
  const bool use_en = (lang_code() == "en");
  std::string tags;
  if (use_en) {
    if (auto it = kEmotionEnMap.find(emotion); it != kEmotionEnMap.end()) {
      tags += "[Emotion:" + it->second + "]";
    }
    if (auto it = kEventEnMap.find(event); it != kEventEnMap.end()) {
      tags += "[" + it->second + "]";
    }
  } else {
    if (auto it = kEmotionZhMap.find(emotion); it != kEmotionZhMap.end()) {
      tags += "[\xE6\x83\x85\xE7\xBB\xAA:" + it->second + "]";  // [情绪:...]
    }
    if (auto it = kEventZhMap.find(event); it != kEventZhMap.end()) {
      tags += "[" + it->second + "]";
    }
  }
  if (tags.empty()) return text;
  return tags + " " + text;
}

// =========================================================================
// CausalAudioProjector
// =========================================================================

CausalAudioProjector CausalAudioProjector::from_npz(const std::filesystem::path& npz_path) {
  auto npz = NpzArchive::load(npz_path);
  auto cfg = nlohmann::json::parse(npz.at("config_json").scalar_utf8());

  CausalAudioProjector p;
  p.encoder_dim_ = cfg.at("encoder_dim").get<int>();
  p.rwkv_dim_ = cfg.at("rwkv_dim").get<int>();
  p.downsample_stride_ = cfg.value("downsample_stride", 2);
  p.mlp_hidden_dim_ = cfg.value("mlp_hidden_dim", p.rwkv_dim_);

  // Conv1d weight [out_c, in_c, k] -> [k * in_c, out_c] matching Python `np.transpose(conv_w, (2, 1, 0))`
  const auto& cw_arr = npz.at("conv.weight");
  auto cw = cw_arr.to_float32();
  const int out_c = static_cast<int>(cw_arr.shape[0]);
  const int in_c = static_cast<int>(cw_arr.shape[1]);
  const int k = static_cast<int>(cw_arr.shape[2]);
  p.conv_mat_.resize(static_cast<size_t>(k * in_c * out_c));
  for (int o = 0; o < out_c; ++o) {
    for (int i = 0; i < in_c; ++i) {
      for (int t = 0; t < k; ++t) {
        const size_t src_idx = static_cast<size_t>((o * in_c + i) * k + t);
        const size_t dst_row = static_cast<size_t>(t * in_c + i);
        p.conv_mat_[dst_row * static_cast<size_t>(out_c) + static_cast<size_t>(o)] = cw[src_idx];
      }
    }
  }
  p.conv_bias_ = npz.at("conv.bias").to_float32();
  p.ln_w_ = npz.at("in_norm.weight").to_float32();
  p.ln_b_ = npz.at("in_norm.bias").to_float32();

  const auto& fc1_arr = npz.at("fc1.weight");
  p.fc1_w_t_ = transpose_2d(fc1_arr.to_float32(), static_cast<int>(fc1_arr.shape[0]), static_cast<int>(fc1_arr.shape[1]));
  p.fc1_bias_ = npz.at("fc1.bias").to_float32();

  const auto& fc2_arr = npz.at("fc2.weight");
  p.fc2_w_t_ = transpose_2d(fc2_arr.to_float32(), static_cast<int>(fc2_arr.shape[0]), static_cast<int>(fc2_arr.shape[1]));
  p.fc2_bias_ = npz.at("fc2.bias").to_float32();
  p.out_scale_ = npz.at("out_scale").scalar_float();

  p.include_rich_ctx_ = cfg.value("include_rich_ctx", false) && npz.contains("rich_proj.weight");
  if (p.include_rich_ctx_) {
    const auto& rw_arr = npz.at("rich_proj.weight");
    p.rich_w_t_ = transpose_2d(rw_arr.to_float32(), static_cast<int>(rw_arr.shape[0]), static_cast<int>(rw_arr.shape[1]));
    p.rich_bias_ = npz.at("rich_proj.bias").to_float32();
  }
  if (npz.contains("prompt_4_auto")) {
    p.prompt_4_auto_ = npz.at("prompt_4_auto").to_float32();
  }
  return p;
}

std::vector<uint16_t> CausalAudioProjector::project_f16(
    const float* encoder_frames, int t_raw, const float* rich_ctx) const {
  const int s = downsample_stride_;
  const int rem = t_raw % s;
  const int t_pad = rem == 0 ? t_raw : (t_raw + s - rem);
  const int t_out = t_pad / s;

  std::vector<float> padded(static_cast<size_t>(t_pad * encoder_dim_), 0.0f);
  std::memcpy(padded.data(), encoder_frames, static_cast<size_t>(t_raw * encoder_dim_) * sizeof(float));

  // 1. Causal stride-k conv: [t_out, s*D_enc] * [s*D_enc, D_enc] + conv_bias
  ConstRowMatrixMap x_in(padded.data(), t_out, s * encoder_dim_);
  ConstRowMatrixMap w_conv(conv_mat_.data(), s * encoder_dim_, encoder_dim_);
  RowMatrixXf x = x_in * w_conv;
  Eigen::Map<const Eigen::RowVectorXf> b_conv(conv_bias_.data(), encoder_dim_);
  x.rowwise() += b_conv;

  // 2. Optional residual fusion of SenseVoice [emo_vec, event_vec] (2*D_enc -> D_enc)
  if (include_rich_ctx_ && rich_ctx != nullptr && !rich_w_t_.empty()) {
    ConstRowMatrixMap ctx(rich_ctx, 1, 2 * encoder_dim_);
    ConstRowMatrixMap w_rich(rich_w_t_.data(), 2 * encoder_dim_, encoder_dim_);
    Eigen::Map<const Eigen::RowVectorXf> b_rich(rich_bias_.data(), encoder_dim_);
    Eigen::RowVectorXf r_delta = (ctx * w_rich).row(0) + b_rich;
    x.rowwise() += r_delta;
  }

  // 3. LayerNorm (eps=1e-5)
  for (int r = 0; r < t_out; ++r) {
    float* row = x.row(r).data();
    double mean = 0.0;
    for (int c = 0; c < encoder_dim_; ++c) mean += static_cast<double>(row[c]);
    mean /= static_cast<double>(encoder_dim_);
    double var = 0.0;
    for (int c = 0; c < encoder_dim_; ++c) {
      const double d = static_cast<double>(row[c]) - mean;
      var += d * d;
    }
    const double inv_std = 1.0 / std::sqrt(var / static_cast<double>(encoder_dim_) + 1e-5);
    for (int c = 0; c < encoder_dim_; ++c) {
      row[c] = static_cast<float>((static_cast<double>(row[c]) - mean) * inv_std) *
                   ln_w_[static_cast<size_t>(c)] +
               ln_b_[static_cast<size_t>(c)];
    }
  }

  // 4. GELU MLP: fc1 -> exact erf GELU -> fc2 * out_scale
  ConstRowMatrixMap w1(fc1_w_t_.data(), encoder_dim_, mlp_hidden_dim_);
  Eigen::Map<const Eigen::RowVectorXf> b1(fc1_bias_.data(), mlp_hidden_dim_);
  RowMatrixXf h = x * w1;
  h.rowwise() += b1;

  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  float* hp = h.data();
  const Eigen::Index h_n = h.size();
  for (Eigen::Index i = 0; i < h_n; ++i) {
    const float v = hp[i];
    hp[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
  }

  ConstRowMatrixMap w2(fc2_w_t_.data(), mlp_hidden_dim_, rwkv_dim_);
  Eigen::Map<const Eigen::RowVectorXf> b2(fc2_bias_.data(), rwkv_dim_);
  RowMatrixXf out = h * w2;
  out.rowwise() += b2;
  out *= out_scale_;

  std::vector<uint16_t> out_f16(static_cast<size_t>(t_out * rwkv_dim_));
  const float* op = out.data();
  for (size_t i = 0; i < out_f16.size(); ++i) {
    out_f16[i] = fp32_to_fp16(op[i]);
  }
  return out_f16;
}

// =========================================================================
// NativeAudioAdapter
// =========================================================================

namespace {

void apply_layernorm_inplace(
    RowMatrixXf& mat, const std::vector<float>& w, const std::vector<float>& b) {
  const int rows = static_cast<int>(mat.rows());
  const int cols = static_cast<int>(mat.cols());
  for (int r = 0; r < rows; ++r) {
    float* row = mat.row(r).data();
    double mean = 0.0;
    for (int c = 0; c < cols; ++c) mean += static_cast<double>(row[c]);
    mean /= static_cast<double>(cols);
    double var = 0.0;
    for (int c = 0; c < cols; ++c) {
      const double d = static_cast<double>(row[c]) - mean;
      var += d * d;
    }
    const double inv_std = 1.0 / std::sqrt(var / static_cast<double>(cols) + 1e-5);
    for (int c = 0; c < cols; ++c) {
      row[c] = static_cast<float>((static_cast<double>(row[c]) - mean) * inv_std) *
                   w[static_cast<size_t>(c)] +
               b[static_cast<size_t>(c)];
    }
  }
}

void apply_gelu_erf_inplace(RowMatrixXf& mat) {
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  float* p = mat.data();
  const Eigen::Index n = mat.size();
  for (Eigen::Index i = 0; i < n; ++i) {
    const float v = p[i];
    p[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
  }
}

}  // namespace

NativeAudioAdapter NativeAudioAdapter::from_npz(const std::filesystem::path& npz_path) {
  auto npz = NpzArchive::load(npz_path);
  auto cfg = nlohmann::json::parse(npz.at("config_json").scalar_utf8());

  NativeAudioAdapter a;
  a.encoder_dim_ = cfg.value("encoder_dim", 512);
  a.rwkv_dim_ = cfg.value("rwkv_dim", 2560);
  a.downsample_stride_ = cfg.value("downsample_stride", 2);
  a.num_header_tokens_ = cfg.value("num_header_tokens", 4);
  a.header_hidden_dim_ = cfg.value("header_hidden_dim", 1024);
  a.mlp_hidden_dim_ = cfg.value("mlp_hidden_dim", a.rwkv_dim_);
  const int num_res_blocks = cfg.value("num_res_blocks", 2);

  // 1. Global 4-header branch
  a.header_norm_w_ = npz.at("header_norm.weight").to_float32();
  a.header_norm_b_ = npz.at("header_norm.bias").to_float32();
  {
    const auto& arr = npz.at("header_fc1.weight");
    a.header_fc1_w_t_ = transpose_2d(arr.to_float32(), static_cast<int>(arr.shape[0]), static_cast<int>(arr.shape[1]));
    a.header_fc1_b_ = npz.at("header_fc1.bias").to_float32();
  }
  {
    const auto& arr = npz.at("header_fc2.weight");
    a.header_fc2_w_t_ = transpose_2d(arr.to_float32(), static_cast<int>(arr.shape[0]), static_cast<int>(arr.shape[1]));
    a.header_fc2_b_ = npz.at("header_fc2.bias").to_float32();
  }
  a.header_scale_ = npz.at("header_scale").scalar_float();

  // 2. Downsample Conv1d [out_c, in_c, k] -> [k * in_c, out_c]
  {
    const auto& cw_arr = npz.at("down_conv.weight");
    auto cw = cw_arr.to_float32();
    const int out_c = static_cast<int>(cw_arr.shape[0]);
    const int in_c = static_cast<int>(cw_arr.shape[1]);
    const int k = static_cast<int>(cw_arr.shape[2]);
    a.down_conv_mat_.resize(static_cast<size_t>(k * in_c * out_c));
    for (int o = 0; o < out_c; ++o) {
      for (int i = 0; i < in_c; ++i) {
        for (int t = 0; t < k; ++t) {
          const size_t src_idx = static_cast<size_t>((o * in_c + i) * k + t);
          const size_t dst_row = static_cast<size_t>(t * in_c + i);
          a.down_conv_mat_[dst_row * static_cast<size_t>(out_c) + static_cast<size_t>(o)] = cw[src_idx];
        }
      }
    }
    a.down_conv_b_ = npz.at("down_conv.bias").to_float32();
  }

  // 3. TemporalResBlocks
  a.res_blocks_.reserve(static_cast<size_t>(num_res_blocks));
  for (int idx = 0; idx < num_res_blocks; ++idx) {
    const std::string p = "res_blocks." + std::to_string(idx) + ".";
    ResBlockWeights blk;
    blk.norm_w = npz.at(p + "norm.weight").to_float32();
    blk.norm_b = npz.at(p + "norm.bias").to_float32();
    const auto& dw_arr = npz.at(p + "dw_conv.weight");  // [D, 1, K]
    blk.kernel_size = static_cast<int>(dw_arr.shape[2]);
    blk.dw_w = dw_arr.to_float32();                     // flat [D * K] row-major
    blk.dw_b = npz.at(p + "dw_conv.bias").to_float32();
    const auto& pw1_arr = npz.at(p + "pw_fc1.weight");
    blk.ffn_dim = static_cast<int>(pw1_arr.shape[0]);
    blk.pw1_w_t = transpose_2d(pw1_arr.to_float32(), blk.ffn_dim, static_cast<int>(pw1_arr.shape[1]));
    blk.pw1_b = npz.at(p + "pw_fc1.bias").to_float32();
    const auto& pw2_arr = npz.at(p + "pw_fc2.weight");
    blk.pw2_w_t = transpose_2d(pw2_arr.to_float32(), static_cast<int>(pw2_arr.shape[0]), static_cast<int>(pw2_arr.shape[1]));
    blk.pw2_b = npz.at(p + "pw_fc2.bias").to_float32();
    a.res_blocks_.push_back(std::move(blk));
  }

  // 4. Speech output MLP
  a.out_norm_w_ = npz.at("out_norm.weight").to_float32();
  a.out_norm_b_ = npz.at("out_norm.bias").to_float32();
  {
    const auto& arr = npz.at("fc1.weight");
    a.fc1_w_t_ = transpose_2d(arr.to_float32(), static_cast<int>(arr.shape[0]), static_cast<int>(arr.shape[1]));
    a.fc1_b_ = npz.at("fc1.bias").to_float32();
  }
  {
    const auto& arr = npz.at("fc2.weight");
    a.fc2_w_t_ = transpose_2d(arr.to_float32(), static_cast<int>(arr.shape[0]), static_cast<int>(arr.shape[1]));
    a.fc2_b_ = npz.at("fc2.bias").to_float32();
  }
  a.out_scale_ = npz.at("out_scale").scalar_float();

  if (npz.contains("prompt_4_auto")) {
    a.prompt_4_auto_ = npz.at("prompt_4_auto").to_float32();
  }
  a.loaded_ = true;
  return a;
}

std::vector<uint16_t> NativeAudioAdapter::project_f16(
    const float* headers_4x512,
    const float* speech_tx512,
    int t_raw,
    int& out_tokens) const {
  if (!loaded_ || !headers_4x512 || !speech_tx512 || t_raw <= 0) {
    out_tokens = 0;
    return {};
  }

  // 1. Global headers [4, D_enc] -> [4, D_rwkv]
  RowMatrixXf h_in = ConstRowMatrixMap(headers_4x512, num_header_tokens_, encoder_dim_);
  apply_layernorm_inplace(h_in, header_norm_w_, header_norm_b_);
  RowMatrixXf h1 = h_in * ConstRowMatrixMap(header_fc1_w_t_.data(), encoder_dim_, header_hidden_dim_);
  h1.rowwise() += Eigen::Map<const Eigen::RowVectorXf>(header_fc1_b_.data(), header_hidden_dim_);
  apply_gelu_erf_inplace(h1);
  RowMatrixXf hdr_emb = h1 * ConstRowMatrixMap(header_fc2_w_t_.data(), header_hidden_dim_, rwkv_dim_);
  hdr_emb.rowwise() += Eigen::Map<const Eigen::RowVectorXf>(header_fc2_b_.data(), rwkv_dim_);
  hdr_emb *= header_scale_;

  // 2. Speech stride-2 Conv1d [t_raw, D_enc] -> [t_out, D_enc]
  const int s = downsample_stride_;
  const int rem = t_raw % s;
  const int t_pad = (rem == 0) ? t_raw : (t_raw + s - rem);
  const int t_out = t_pad / s;

  std::vector<float> padded(static_cast<size_t>(t_pad * encoder_dim_), 0.0f);
  std::memcpy(padded.data(), speech_tx512, static_cast<size_t>(t_raw * encoder_dim_) * sizeof(float));

  RowMatrixXf x = ConstRowMatrixMap(padded.data(), t_out, s * encoder_dim_) *
                  ConstRowMatrixMap(down_conv_mat_.data(), s * encoder_dim_, encoder_dim_);
  x.rowwise() += Eigen::Map<const Eigen::RowVectorXf>(down_conv_b_.data(), encoder_dim_);

  // 3. Masked TemporalResBlocks (B=1 -> zero-padded edges match training bit-for-bit!)
  for (const auto& blk : res_blocks_) {
    RowMatrixXf r = x;
    apply_layernorm_inplace(r, blk.norm_w, blk.norm_b);

    const int k = blk.kernel_size;
    const int pad = k / 2;
    RowMatrixXf dw_out(t_out, encoder_dim_);
    for (int t = 0; t < t_out; ++t) {
      float* dst = dw_out.row(t).data();
      for (int d = 0; d < encoder_dim_; ++d) {
        float acc = blk.dw_b[static_cast<size_t>(d)];
        const float* w_d = blk.dw_w.data() + static_cast<size_t>(d * k);
        for (int j = 0; j < k; ++j) {
          const int src_t = t + j - pad;
          if (src_t >= 0 && src_t < t_out) {
            acc += r(src_t, d) * w_d[j];
          }
        }
        dst[d] = acc;
      }
    }

    RowMatrixXf ffn = dw_out * ConstRowMatrixMap(blk.pw1_w_t.data(), encoder_dim_, blk.ffn_dim);
    ffn.rowwise() += Eigen::Map<const Eigen::RowVectorXf>(blk.pw1_b.data(), blk.ffn_dim);
    apply_gelu_erf_inplace(ffn);
    RowMatrixXf delta = ffn * ConstRowMatrixMap(blk.pw2_w_t.data(), blk.ffn_dim, encoder_dim_);
    delta.rowwise() += Eigen::Map<const Eigen::RowVectorXf>(blk.pw2_b.data(), encoder_dim_);
    x += delta;
  }

  // 4. Speech output MLP
  apply_layernorm_inplace(x, out_norm_w_, out_norm_b_);
  RowMatrixXf sp1 = x * ConstRowMatrixMap(fc1_w_t_.data(), encoder_dim_, mlp_hidden_dim_);
  sp1.rowwise() += Eigen::Map<const Eigen::RowVectorXf>(fc1_b_.data(), mlp_hidden_dim_);
  apply_gelu_erf_inplace(sp1);
  RowMatrixXf sp_emb = sp1 * ConstRowMatrixMap(fc2_w_t_.data(), mlp_hidden_dim_, rwkv_dim_);
  sp_emb.rowwise() += Eigen::Map<const Eigen::RowVectorXf>(fc2_b_.data(), rwkv_dim_);
  sp_emb *= out_scale_;

  // 5. Concat [hdr_emb; sp_emb] -> FP16 bits
  out_tokens = num_header_tokens_ + t_out;
  std::vector<uint16_t> out_f16(static_cast<size_t>(out_tokens * rwkv_dim_));
  const size_t hdr_elems = static_cast<size_t>(num_header_tokens_ * rwkv_dim_);
  const size_t sp_elems = static_cast<size_t>(t_out * rwkv_dim_);
  const float* hp = hdr_emb.data();
  for (size_t i = 0; i < hdr_elems; ++i) {
    out_f16[i] = fp32_to_fp16(hp[i]);
  }
  const float* sp = sp_emb.data();
  for (size_t i = 0; i < sp_elems; ++i) {
    out_f16[hdr_elems + i] = fp32_to_fp16(sp[i]);
  }
  return out_f16;
}

// =========================================================================
// SenseVoiceCtcDecoder
// =========================================================================

SenseVoiceCtcDecoder SenseVoiceCtcDecoder::from_npz(const std::filesystem::path& npz_path) {
  auto npz = NpzArchive::load(npz_path);
  SenseVoiceCtcDecoder dec;
  const auto& emb_arr = npz.at("embed_weight");
  dec.embed_dim_ = static_cast<int>(emb_arr.shape[1]);
  dec.embed_weight_ = emb_arr.to_float32();

  const auto& w_arr = npz.at("ctc_weight_f16");
  dec.vocab_size_ = static_cast<int>(w_arr.shape[0]);
  dec.enc_dim_ = static_cast<int>(w_arr.shape[1]);
  dec.ctc_w_t_ = transpose_2d(w_arr.to_float32(), dec.vocab_size_, dec.enc_dim_);
  dec.ctc_bias_ = npz.at("ctc_bias").to_float32();

  auto tok_json = nlohmann::json::parse(npz.at("tokens_json").scalar_utf8());
  dec.tokens_ = tok_json.get<std::vector<std::string>>();
  for (int i = 0; i < static_cast<int>(dec.tokens_.size()); ++i) {
    if (dec.tokens_[static_cast<size_t>(i)] == "<|EMO_UNKNOWN|>") {
      dec.emo_unk_id_ = i;
      break;
    }
  }
  auto lid_json = nlohmann::json::parse(npz.at("lid_dict_json").scalar_utf8());
  for (auto it = lid_json.begin(); it != lid_json.end(); ++it) {
    dec.lid_dict_[it.key()] = it.value().get<int>();
  }
  auto tn_json = nlohmann::json::parse(npz.at("textnorm_dict_json").scalar_utf8());
  for (auto it = tn_json.begin(); it != tn_json.end(); ++it) {
    dec.textnorm_dict_[it.key()] = it.value().get<int>();
  }
  return dec;
}

std::vector<float> SenseVoiceCtcDecoder::build_prompt_embeds(
    const std::string& language, bool use_itn) const {
  int lid = 0;
  if (auto it = lid_dict_.find(language); it != lid_dict_.end()) {
    lid = it->second;
  } else if (auto it2 = lid_dict_.find("auto"); it2 != lid_dict_.end()) {
    lid = it2->second;
  }
  const std::string tn_key = use_itn ? "withitn" : "woitn";
  int tn = use_itn ? 14 : 15;
  if (auto it = textnorm_dict_.find(tn_key); it != textnorm_dict_.end()) {
    tn = it->second;
  }

  const int ids[4] = {lid, 1, 2, tn};
  std::vector<float> out(static_cast<size_t>(4 * embed_dim_));
  for (int r = 0; r < 4; ++r) {
    std::memcpy(
        out.data() + static_cast<size_t>(r * embed_dim_),
        embed_weight_.data() + static_cast<size_t>(ids[r] * embed_dim_),
        static_cast<size_t>(embed_dim_) * sizeof(float));
  }
  return out;
}

std::string SenseVoiceCtcDecoder::decode_token_ids(
    const std::vector<int>& pred_ids, size_t start_idx) const {
  std::string raw;
  int prev = -1;
  const int n_toks = static_cast<int>(tokens_.size());
  for (size_t i = start_idx; i < pred_ids.size(); ++i) {
    const int tid = pred_ids[i];
    if (tid == prev) continue;
    prev = tid;
    if (tid <= 0 || tid >= n_toks) continue;
    const std::string& tok = tokens_[static_cast<size_t>(tid)];
    if (tok == "<blank>" || tok == "<unk>" || tok == "<s>" || tok == "</s>" || tok == "<pad>") {
      continue;
    }
    raw += tok;
  }
  return cleanup_sensevoice_text(raw);
}

SenseVoiceRichResult SenseVoiceCtcDecoder::decode_full(
    const float* enc_full, int total_frames, int enc_dim) const {
  SenseVoiceRichResult res;
  if (total_frames <= 4 || enc_dim != enc_dim_ || vocab_size_ <= 0) {
    return res;
  }
  ConstRowMatrixMap enc(enc_full, total_frames, enc_dim);
  ConstRowMatrixMap w_t(ctc_w_t_.data(), enc_dim, vocab_size_);
  Eigen::Map<const Eigen::RowVectorXf> bias(ctc_bias_.data(), vocab_size_);
  RowMatrixXf logits = enc * w_t;
  logits.rowwise() += bias;

  // Mask <|EMO_UNKNOWN|> on header frame 1 (matches FunASR SenseVoiceSmall inference)
  if (emo_unk_id_ >= 0 && emo_unk_id_ < vocab_size_) {
    logits(1, emo_unk_id_) = -1e9f;
  }

  std::vector<int> pred_ids(static_cast<size_t>(total_frames));
  for (int t = 0; t < total_frames; ++t) {
    Eigen::Index best_col = 0;
    logits.row(t).maxCoeff(&best_col);
    pred_ids[static_cast<size_t>(t)] = static_cast<int>(best_col);
  }

  auto safe_tok = [&](int idx, const char* fallback) -> std::string {
    if (idx > 0 && idx < static_cast<int>(tokens_.size())) {
      return tokens_[static_cast<size_t>(idx)];
    }
    return fallback;
  };

  res.language = safe_tok(pred_ids[0], "<|zh|>");
  res.emotion = safe_tok(pred_ids[1], "<|NEUTRAL|>");
  res.event = safe_tok(pred_ids[2], "<|Speech|>");
  res.itn = safe_tok(pred_ids[3], "<|withitn|>");
  res.text = decode_token_ids(pred_ids, 4);
  return res;
}

// =========================================================================
// SenseVoiceFrontend
// =========================================================================

SenseVoiceFrontend::SenseVoiceFrontend(
    const std::filesystem::path& encoder_onnx_path,
    const std::filesystem::path& frontend_npz_path,
    const std::filesystem::path& projector_npz_path,
    const std::filesystem::path& ctc_npz_path,
    int intra_op_threads,
    int lookback_slices,
    const std::filesystem::path& native_adapter_npz_path)
    : max_history_slices_(lookback_slices + 1) {
  lfr_ = KaldiLfrFrontend::from_npz(frontend_npz_path);
  projector_ = CausalAudioProjector::from_npz(projector_npz_path);

  std::filesystem::path resolved_ctc = ctc_npz_path;
  if (resolved_ctc.empty()) {
    resolved_ctc = encoder_onnx_path.parent_path() / "sensevoice_ctc.npz";
  }
  if (std::filesystem::exists(resolved_ctc)) {
    ctc_ = SenseVoiceCtcDecoder::from_npz(resolved_ctc);
  }
  if (!native_adapter_npz_path.empty() && std::filesystem::exists(native_adapter_npz_path)) {
    native_adapter_ = NativeAudioAdapter::from_npz(native_adapter_npz_path);
  }

  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(intra_op_threads);
  opts.SetInterOpNumThreads(1);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
  session_ = std::make_unique<Ort::Session>(shared_ort_env(), encoder_onnx_path.wstring().c_str(), opts);
#else
  session_ = std::make_unique<Ort::Session>(shared_ort_env(), encoder_onnx_path.string().c_str(), opts);
#endif
}

void SenseVoiceFrontend::reset() {
  std::lock_guard<std::mutex> lk(history_mutex_);
  history_.clear();
}

std::vector<float> SenseVoiceFrontend::run_encoder(
    const float* feats, int t_frames, int feat_dim, int& out_frames, int& out_dim) const {
  auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const int64_t feats_shape[3] = {1, t_frames, feat_dim};
  const int64_t len_shape[1] = {1};
  int32_t len_val = t_frames;

  Ort::Value in_tensors[2] = {
      Ort::Value::CreateTensor<float>(
          mem_info, const_cast<float*>(feats),
          static_cast<size_t>(t_frames * feat_dim), feats_shape, 3),
      Ort::Value::CreateTensor<int32_t>(mem_info, &len_val, 1, len_shape, 1),
  };
  const char* in_names[2] = {"feats", "feats_len"};
  const char* out_names[1] = {"encoder_out"};

  std::lock_guard<std::mutex> lock(ort_mutex_);
  auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, in_tensors, 2, out_names, 1);
  auto info = outputs[0].GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  out_frames = static_cast<int>(shape[1]);
  out_dim = static_cast<int>(shape[2]);
  const float* ptr = outputs[0].GetTensorData<float>();
  return std::vector<float>(ptr, ptr + static_cast<size_t>(out_frames * out_dim));
}

std::vector<uint16_t> SenseVoiceFrontend::encode_timeslice_f16(
    const float* pcm_16k, size_t num_samples) {
  std::vector<float> slice(static_cast<size_t>(slice_samples_), 0.0f);
  const size_t copy_n = std::min(num_samples, slice.size());
  if (copy_n > 0) {
    std::memcpy(slice.data(), pcm_16k, copy_n * sizeof(float));
  }
  std::vector<float> window;
  {
    std::lock_guard<std::mutex> lk(history_mutex_);
    history_.push_back(std::move(slice));
    while (static_cast<int>(history_.size()) > max_history_slices_) {
      history_.pop_front();
    }
    window.reserve(history_.size() * static_cast<size_t>(slice_samples_));
    for (const auto& h : history_) {
      window.insert(window.end(), h.begin(), h.end());
    }
  }

  int t_lfr = 0, d_lfr = 0;
  auto lfr = lfr_.extract(window.data(), window.size(), t_lfr, d_lfr);

  std::vector<float> rich_ctx;
  const float* rich_ptr = nullptr;
  std::vector<float> enc_speech;
  int speech_frames = 0, enc_dim = 0;

  if (projector_.include_rich_ctx()) {
    std::vector<float> p4;
    if (projector_.has_prompt_4_auto()) {
      p4 = projector_.prompt_4_auto();
    } else if (ctc_.loaded()) {
      p4 = ctc_.build_prompt_embeds("auto", true);
    }
    if (!p4.empty()) {
      std::vector<float> feats;
      feats.reserve(p4.size() + lfr.size());
      feats.insert(feats.end(), p4.begin(), p4.end());
      feats.insert(feats.end(), lfr.begin(), lfr.end());
      int full_frames = 0;
      auto enc_full = run_encoder(feats.data(), 4 + t_lfr, d_lfr, full_frames, enc_dim);
      // Extract [emo_vec, event_vec] = concat(enc_full[1], enc_full[2]) -> [1024]
      rich_ctx.resize(static_cast<size_t>(2 * enc_dim));
      std::memcpy(rich_ctx.data(), enc_full.data() + static_cast<size_t>(enc_dim),
                  static_cast<size_t>(enc_dim) * sizeof(float));
      std::memcpy(rich_ctx.data() + static_cast<size_t>(enc_dim),
                  enc_full.data() + static_cast<size_t>(2 * enc_dim),
                  static_cast<size_t>(enc_dim) * sizeof(float));
      rich_ptr = rich_ctx.data();

      speech_frames = std::max(0, full_frames - 4);
      enc_speech.assign(
          enc_full.begin() + static_cast<ptrdiff_t>(4 * enc_dim),
          enc_full.end());
    } else {
      enc_speech = run_encoder(lfr.data(), t_lfr, d_lfr, speech_frames, enc_dim);
    }
  } else {
    enc_speech = run_encoder(lfr.data(), t_lfr, d_lfr, speech_frames, enc_dim);
  }

  std::vector<float> tail(static_cast<size_t>(frames_per_slice_ * enc_dim), 0.0f);
  if (speech_frames >= frames_per_slice_) {
    const size_t src_off = static_cast<size_t>((speech_frames - frames_per_slice_) * enc_dim);
    std::memcpy(tail.data(), enc_speech.data() + src_off, tail.size() * sizeof(float));
  } else if (speech_frames > 0) {
    const size_t dst_off = static_cast<size_t>((frames_per_slice_ - speech_frames) * enc_dim);
    std::memcpy(tail.data() + dst_off, enc_speech.data(),
                static_cast<size_t>(speech_frames * enc_dim) * sizeof(float));
  }
  return projector_.project_f16(tail.data(), frames_per_slice_, rich_ptr);
}

SenseVoiceRichResult SenseVoiceFrontend::transcribe_pcm_rich(
    const float* pcm_16k, size_t num_samples, const std::string& language, bool use_itn) const {
  if (!ctc_.loaded() || num_samples < 400) {
    return {};
  }
  int t_lfr = 0, d_lfr = 0;
  auto lfr = lfr_.extract(pcm_16k, num_samples, t_lfr, d_lfr);

  auto decode_with_lang = [&](const std::string& lang_key) -> SenseVoiceRichResult {
    auto p4 = ctc_.build_prompt_embeds(lang_key, use_itn);
    std::vector<float> feats;
    feats.reserve(p4.size() + lfr.size());
    feats.insert(feats.end(), p4.begin(), p4.end());
    feats.insert(feats.end(), lfr.begin(), lfr.end());
    int full_frames = 0, enc_dim = 0;
    auto enc_full = run_encoder(feats.data(), 4 + t_lfr, d_lfr, full_frames, enc_dim);
    return ctc_.decode_full(enc_full.data(), full_frames, enc_dim);
  };

  auto res = decode_with_lang(language);

  // Short-clip anti-hallucination guard: SenseVoice `auto` LID frequently misclassifies short
  // (< 2.2s) Mandarin clips (e.g. "不用了", "嗯嗯嗯") as Japanese kana ("そいうな", "あほう", "ね")
  // or Korean/Cantonese. Re-decode with `zh` and prefer `zh` when it produces valid Chinese text!
  if (language == "auto" && num_samples <= 35200 &&
      (res.language == "<|ja|>" || res.language == "<|ko|>" || res.language == "<|yue|>")) {
    auto zh_res = decode_with_lang("zh");
    const std::string zh_clean = zh_res.clean_text();
    if (!zh_clean.empty()) {
      // Count CJK Hanzi characters in zh_clean
      size_t hanzi_count = 0;
      for (size_t p = 0; p < zh_clean.size();) {
        uint32_t cp = next_utf8_cp(zh_clean, p);
        if (cp >= 0x4E00u && cp <= 0x9FFFu) ++hanzi_count;
      }
      if (hanzi_count >= 1) {
        return zh_res;
      }
    }
  }
  return res;
}

NativeUtteranceResult SenseVoiceFrontend::encode_utterance_native_f16(
    const float* pcm_16k, size_t num_samples, const std::string& language, bool use_itn) const {
  NativeUtteranceResult out;
  if (!native_adapter_.loaded() || !pcm_16k || num_samples < 400) {
    return out;
  }

  int t_lfr = 0, d_lfr = 0;
  auto lfr = lfr_.extract(pcm_16k, num_samples, t_lfr, d_lfr);
  if (t_lfr <= 0) return out;

  // Always prepend exact `[auto, emo, event, withitn]` 4-prompt matching training shards bit-for-bit!
  std::vector<float> p4;
  if (native_adapter_.has_prompt_4_auto()) {
    p4 = native_adapter_.prompt_4_auto();
  } else if (ctc_.loaded()) {
    p4 = ctc_.build_prompt_embeds("auto", true);
  } else if (projector_.has_prompt_4_auto()) {
    p4 = projector_.prompt_4_auto();
  }
  if (p4.size() != 4 * 560) {
    return out;
  }

  std::vector<float> feats;
  feats.reserve(p4.size() + lfr.size());
  feats.insert(feats.end(), p4.begin(), p4.end());
  feats.insert(feats.end(), lfr.begin(), lfr.end());

  int full_frames = 0, enc_dim = 0;
  auto enc_full = run_encoder(feats.data(), 4 + t_lfr, d_lfr, full_frames, enc_dim);
  if (full_frames <= 4 || enc_dim != native_adapter_.encoder_dim()) {
    return out;
  }

  const auto t0 = std::chrono::steady_clock::now();
  out.embeds_f16 = native_adapter_.project_f16(
      enc_full.data(),
      enc_full.data() + static_cast<size_t>(4 * enc_dim),
      full_frames - 4,
      out.num_tokens);
  out.adapter_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();

  // Zero-cost metadata pass from the exact same `enc_full` (for UI caption, non-speech shield & TTS hint)
  if (ctc_.loaded()) {
    out.rich = ctc_.decode_full(enc_full.data(), full_frames, enc_dim);
    // Keep same short-clip CJK caption guard as `transcribe_pcm_rich` (only affects UI caption/lang hint!)
    if (language == "auto" && num_samples <= 35200 &&
        (out.rich.language == "<|ja|>" || out.rich.language == "<|ko|>" || out.rich.language == "<|yue|>")) {
      auto zh_p4 = ctc_.build_prompt_embeds("zh", use_itn);
      std::vector<float> zh_feats;
      zh_feats.reserve(zh_p4.size() + lfr.size());
      zh_feats.insert(zh_feats.end(), zh_p4.begin(), zh_p4.end());
      zh_feats.insert(zh_feats.end(), lfr.begin(), lfr.end());
      int zf = 0, zd = 0;
      auto zh_enc = run_encoder(zh_feats.data(), 4 + t_lfr, d_lfr, zf, zd);
      auto zh_res = ctc_.decode_full(zh_enc.data(), zf, zd);
      const std::string zh_clean = zh_res.clean_text();
      size_t hanzi_count = 0;
      for (size_t p = 0; p < zh_clean.size();) {
        uint32_t cp = next_utf8_cp(zh_clean, p);
        if (cp >= 0x4E00u && cp <= 0x9FFFu) ++hanzi_count;
      }
      if (hanzi_count >= 1) {
        out.rich = std::move(zh_res);
      }
    }
  }
  return out;
}

}  // namespace rwkv_duplex
