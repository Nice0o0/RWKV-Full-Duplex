#include "speech/sherpa_tts.h"

#include "audio/resampler.h"
#include "speech/edge_tts.h"

#ifdef RWKV_HAS_SHERPA_ONNX
#include "sherpa_onnx_c_api.h"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace rwkv_duplex {

namespace {

std::string to_lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

bool text_has_cjk(const std::string& s) {
  const auto* p = reinterpret_cast<const unsigned char*>(s.data());
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    uint32_t cp = 0;
    if ((p[i] & 0x80) == 0) {
      cp = p[i];
      i += 1;
    } else if ((p[i] & 0xE0) == 0xC0 && i + 1 < n) {
      cp = ((p[i] & 0x1F) << 6) | (p[i + 1] & 0x3F);
      i += 2;
    } else if ((p[i] & 0xF0) == 0xE0 && i + 2 < n) {
      cp = ((p[i] & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
      i += 3;
    } else if ((p[i] & 0xF8) == 0xF0 && i + 3 < n) {
      cp = ((p[i] & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) | ((p[i + 2] & 0x3F) << 6) |
           (p[i + 3] & 0x3F);
      i += 4;
    } else {
      i += 1;
      continue;
    }
    if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)) {
      return true;
    }
  }
  return false;
}

bool has_speakable_tts_chars(const std::string& s) {
  const auto* p = reinterpret_cast<const unsigned char*>(s.data());
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    uint32_t cp = 0;
    if ((p[i] & 0x80) == 0) {
      cp = p[i];
      i += 1;
      if (std::isalnum(static_cast<unsigned char>(cp))) return true;
    } else if ((p[i] & 0xE0) == 0xC0 && i + 1 < n) {
      cp = ((p[i] & 0x1F) << 6) | (p[i + 1] & 0x3F);
      i += 2;
      // Latin-1 Supplement / Latin Extended / Greek / Cyrillic / Hebrew / Arabic letters
      if ((cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) ||
          (cp >= 0x0370 && cp <= 0x052F)) {
        return true;
      }
    } else if ((p[i] & 0xF0) == 0xE0 && i + 2 < n) {
      cp = ((p[i] & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
      i += 3;
      // CJK Unified/Ext-A, Japanese Hiragana/Katakana, Korean Hangul, Fullwidth ASCII digits/letters
      if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
          (cp >= 0x3041 && cp <= 0x30FF) || (cp >= 0xAC00 && cp <= 0xD7AF) ||
          (cp >= 0xFF10 && cp <= 0xFF19) || (cp >= 0xFF21 && cp <= 0xFF3A) ||
          (cp >= 0xFF41 && cp <= 0xFF5A)) {
        return true;
      }
    } else if ((p[i] & 0xF8) == 0xF0 && i + 3 < n) {
      cp = ((p[i] & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) | ((p[i + 2] & 0x3F) << 6) |
           (p[i + 3] & 0x3F);
      i += 4;
      if (cp >= 0x20000 && cp <= 0x2FA1F) return true;  // CJK Ext B+
    } else {
      i += 1;
    }
  }
  return false;
}

std::string normalize_local_tts_text(const std::string& raw, bool is_zh) {
  std::string out = raw;
  auto replace_all = [&](const std::string& from, const std::string& to) {
    size_t pos = 0;
    while ((pos = out.find(from, pos)) != std::string::npos) {
      out.replace(pos, from.size(), to);
      pos += to.size();
    }
  };
  auto replace_ci_word = [&](const std::string& word_lower, const std::string& to) {
    std::string low = to_lower_ascii(out);
    size_t pos = 0;
    while ((pos = low.find(word_lower, pos)) != std::string::npos) {
      const bool left_ok = (pos == 0 || !std::isalnum(static_cast<unsigned char>(low[pos - 1])));
      const size_t end = pos + word_lower.size();
      const bool right_ok = (end >= low.size() || !std::isalnum(static_cast<unsigned char>(low[end])));
      if (left_ok && right_ok) {
        out.replace(pos, word_lower.size(), to);
        low.replace(pos, word_lower.size(), to);
        pos += to.size();
      } else {
        pos += 1;
      }
    }
  };

  // Convert curly right apostrophe inside English contractions (e.g. don’t -> don't) before stripping quotes
  {
    const std::string curly = "\xE2\x80\x99";  // ’ (U+2019)
    size_t pos = 0;
    while ((pos = out.find(curly, pos)) != std::string::npos) {
      const bool left_alpha = (pos > 0 && std::isalpha(static_cast<unsigned char>(out[pos - 1])));
      const bool right_alpha =
          (pos + curly.size() < out.size() &&
           std::isalpha(static_cast<unsigned char>(out[pos + curly.size()])));
      if (left_alpha && right_alpha) {
        out.replace(pos, curly.size(), "'");
        pos += 1;
      } else {
        pos += curly.size();
      }
    }
  }

  // Strip OOV quotes/markdown/brackets that sherpa-onnx Matcha skips and logs as OOV,
  // while preserving inner ASCII apostrophes inside English contractions (don't, I'm, it's)
  for (const char* sym : {"“", "”", "‘", "’", "《", "》", "【", "】", "（", "）", "—", "–",
                          "\"", "`", "*", "#", "_", "<", ">", "[", "]", "{", "}", "(", ")"}) {
    replace_all(sym, " ");
  }
  for (size_t i = 0; i < out.size(); ++i) {
    if (out[i] == '\'') {
      const bool left_alpha = (i > 0 && std::isalpha(static_cast<unsigned char>(out[i - 1])));
      const bool right_alpha = (i + 1 < out.size() && std::isalpha(static_cast<unsigned char>(out[i + 1])));
      if (!(left_alpha && right_alpha)) {
        out[i] = ' ';
      }
    }
  }

  // Handle C++ before replacing '+' so "C++" reads cleanly instead of "C加加" confusion
  replace_all("C++", is_zh ? " c 加加 " : " c plus plus ");
  replace_all("c++", is_zh ? " c 加加 " : " c plus plus ");

  // Context-aware '-' handling: preserve minus/negative sign for numbers while spacing word hyphens
  {
    std::string rebuilt;
    rebuilt.reserve(out.size() + 16);
    for (size_t i = 0; i < out.size(); ++i) {
      if (out[i] != '-') {
        rebuilt.push_back(out[i]);
        continue;
      }
      // Look at nearest non-space character on each side
      size_t l = i;
      while (l > 0 && (out[l - 1] == ' ' || out[l - 1] == '\t')) --l;
      size_t r = i + 1;
      while (r < out.size() && (out[r] == ' ' || out[r] == '\t')) ++r;
      const bool prev_digit = (l > 0 && std::isdigit(static_cast<unsigned char>(out[l - 1])));
      const bool next_digit = (r < out.size() && std::isdigit(static_cast<unsigned char>(out[r])));
      const bool next_digit_adj = (i + 1 < out.size() && std::isdigit(static_cast<unsigned char>(out[i + 1])));
      const bool prev_alpha = (i > 0 && std::isalpha(static_cast<unsigned char>(out[i - 1])));
      if (prev_digit && next_digit) {
        rebuilt += is_zh ? "减" : " minus ";
      } else if (next_digit_adj && !prev_alpha && !prev_digit) {
        rebuilt += is_zh ? "负" : " minus ";
      } else {
        rebuilt.push_back(' ');
      }
    }
    out = std::move(rebuilt);
  }

  if (is_zh) {
    replace_all("℃", "摄氏度");
    replace_all("°C", "摄氏度");
    replace_all("°c", "摄氏度");
    replace_all("℉", "华氏度");
    replace_all("°F", "华氏度");
    replace_all("×", "乘以");
    replace_all("÷", "除以");
    replace_all("=", "等于");
    replace_all("+", "加");
  } else {
    replace_all("℃", " degrees celsius");
    replace_all("°C", " degrees celsius");
    replace_all("℉", " degrees fahrenheit");
    replace_all("×", " times ");
    replace_all("÷", " divided by ");
    replace_all("=", " equals ");
    replace_all("+", " plus ");
  }

  // Expand common tech acronyms / compound names into lowercase lexicon-valid words/letters
  replace_ci_word("github", " git hub ");
  replace_ci_word("openai", " open a i ");
  replace_ci_word("chatgpt", " chat g p t ");
  replace_ci_word("deepseek", " deep seek ");
  replace_ci_word("webrtc", " web r t c ");
  replace_ci_word("rwkv", " r w k v ");
  replace_ci_word("json", " j son ");
  replace_ci_word("xml", " x m l ");
  replace_ci_word("html", " h t m l ");
  replace_ci_word("css", " c s s ");
  replace_ci_word("sql", " s q l ");
  replace_ci_word("api", " a p i ");
  replace_ci_word("http", " h t t p ");
  replace_ci_word("https", " h t t p s ");
  replace_ci_word("url", " u r l ");
  replace_ci_word("cpu", " c p u ");
  replace_ci_word("gpu", " g p u ");
  replace_ci_word("llm", " l l m ");
  replace_ci_word("rnn", " r n n ");
  replace_ci_word("asr", " a s r ");
  replace_ci_word("tts", " t t s ");
  replace_ci_word("vad", " v a d ");
  replace_ci_word("onnx", " o n n x ");
  replace_ci_word("ai", " a i ");

  // Matcha's merged US-English lexicon is lowercase-only; lowercase ASCII so 'Python' -> 'python'
  out = to_lower_ascii(std::move(out));

  // Collapse repeated ASCII spaces cleanly
  std::string collapsed;
  collapsed.reserve(out.size());
  bool prev_space = true;
  for (char ch : out) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      if (!prev_space) {
        collapsed.push_back(' ');
        prev_space = true;
      }
    } else {
      collapsed.push_back(ch);
      prev_space = false;
    }
  }
  while (!collapsed.empty() && collapsed.back() == ' ') collapsed.pop_back();
  return collapsed;
}

std::string path_utf8(const std::filesystem::path& p) {
  auto u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path find_first_existing(const std::vector<std::filesystem::path>& candidates) {
  for (const auto& p : candidates) {
    if (!p.empty() && std::filesystem::exists(p) && std::filesystem::file_size(p) > 0) {
      return p;
    }
  }
  return {};
}

std::string join_existing_csv(const std::vector<std::filesystem::path>& candidates) {
  std::string out;
  for (const auto& p : candidates) {
    if (!p.empty() && std::filesystem::exists(p) && std::filesystem::file_size(p) > 0) {
      if (!out.empty()) out.push_back(',');
      out += path_utf8(p);
    }
  }
  return out;
}

struct KokoroFiles {
  std::filesystem::path model;
  std::filesystem::path voices;
  std::filesystem::path tokens;
  std::string lexicon_csv;
  std::string rule_fsts_csv;
  bool valid() const { return !model.empty() && !voices.empty() && !tokens.empty(); }
};

KokoroFiles discover_kokoro_files(const std::filesystem::path& dir) {
  KokoroFiles f;
  if (!std::filesystem::exists(dir)) return f;
  f.model = find_first_existing({
      dir / "model.int8.onnx",
      dir / "model.onnx",
      dir / "kokoro-v1.1-zh.int8.onnx",
      dir / "kokoro-v1.1-zh.onnx",
  });
  f.voices = find_first_existing({dir / "voices.bin"});
  f.tokens = find_first_existing({dir / "tokens.txt"});
  f.lexicon_csv = join_existing_csv({
      dir / "lexicon-us-en.txt",
      dir / "lexicon-zh.txt",
      dir / "lexicon-gb-en.txt",
      dir / "lexicon.txt",
  });
  f.rule_fsts_csv = join_existing_csv({
      dir / "phone-zh.fst",
      dir / "date-zh.fst",
      dir / "number-zh.fst",
      dir / "phone.fst",
      dir / "date.fst",
      dir / "number.fst",
  });
  return f;
}

struct MatchaFiles {
  std::filesystem::path acoustic;
  std::filesystem::path vocoder;
  std::filesystem::path lexicon;
  std::filesystem::path en_lexicon;
  std::filesystem::path tokens;
  std::string rule_fsts_csv;
  bool valid() const {
    return !acoustic.empty() && !vocoder.empty() && !lexicon.empty() && !tokens.empty();
  }
};

MatchaFiles discover_matcha_files(
    const std::filesystem::path& dir, const std::filesystem::path& root_dir) {
  MatchaFiles f;
  if (!std::filesystem::exists(dir)) return f;
  f.acoustic = find_first_existing({
      dir / "model-steps-3.onnx",
      dir / "model-steps-2.onnx",
      dir / "model.onnx",
  });
  f.vocoder = find_first_existing({
      dir / "vocos-16khz-univ.onnx",
      dir / "vocos-22khz-univ.onnx",
      dir / "hifigan_v2.onnx",
      root_dir / "models" / "vocos-16khz-univ.onnx",
      root_dir / "models" / "vocos-22khz-univ.onnx",
  });
  f.lexicon = find_first_existing({dir / "lexicon.txt"});
  f.en_lexicon = find_first_existing({
      dir / "lexicon-us-en.txt",
      root_dir / "models" / "kokoro-v1.1-zh" / "lexicon-us-en.txt",
  });
  f.tokens = find_first_existing({dir / "tokens.txt"});
  f.rule_fsts_csv = join_existing_csv({
      dir / "phone-zh.fst",
      dir / "date-zh.fst",
      dir / "number-zh.fst",
      dir / "phone.fst",
      dir / "date.fst",
      dir / "number.fst",
  });
  return f;
}

// Merge Matcha Chinese lexicon + Kokoro/Misaki US-English IPA lexicon (100% phoneme-compatible with
// matcha-icefall-zh-en/tokens.txt!) into a single cached file so sherpa-onnx v2.0.4 pronounces both
// Chinese and English natively without GPL espeak-ng.
std::filesystem::path ensure_merged_matcha_lexicon(
    const std::filesystem::path& dir,
    const std::filesystem::path& zh_lex,
    const std::filesystem::path& en_lex) {
  if (en_lex.empty() || !std::filesystem::exists(en_lex)) return zh_lex;
  const auto merged = dir / "lexicon-zh-en.merged.txt";
  const auto expected_min =
      std::filesystem::file_size(zh_lex) + std::filesystem::file_size(en_lex);
  if (std::filesystem::exists(merged) && std::filesystem::file_size(merged) >= expected_min) {
    return merged;
  }
  auto tmp = merged;
  tmp += ".tmp";
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out) return zh_lex;
  auto append_file = [&](const std::filesystem::path& src) {
    std::ifstream in(src, std::ios::binary);
    if (!in) return;
    out << in.rdbuf();
    out << "\n";
  };
  append_file(zh_lex);
  append_file(en_lex);
  out.close();
  std::error_code ec;
  std::filesystem::rename(tmp, merged, ec);
  if (ec) {
    std::filesystem::copy_file(tmp, merged, std::filesystem::copy_options::overwrite_existing, ec);
    std::filesystem::remove(tmp, ec);
  }
  return std::filesystem::exists(merged) ? merged : zh_lex;
}

}  // namespace

struct SherpaLocalTtsBackend::SharedEngine {
#ifdef RWKV_HAS_SHERPA_ONNX
  const SherpaOnnxOfflineTts* handle = nullptr;
  int native_sr = 24000;
  int num_speakers = 1;
  std::mutex synth_mu;
  std::mutex warm_mu;
  bool warmed = false;
  std::thread warm_thread;

  static std::mutex& cache_mu() {
    static std::mutex m;
    return m;
  }
  static std::map<std::string, std::shared_ptr<SharedEngine>>& cache() {
    static std::map<std::string, std::shared_ptr<SharedEngine>> c;
    return c;
  }

  ~SharedEngine() {
    if (warm_thread.joinable()) warm_thread.join();
    if (handle) {
      SherpaOnnxDestroyOfflineTts(handle);
      handle = nullptr;
    }
  }
#endif
};

#ifdef RWKV_HAS_SHERPA_ONNX
namespace {

struct CallbackContext {
  const std::atomic<bool>* cancel_flag = nullptr;
  const std::function<void(const AudioChunk&)>* on_chunk = nullptr;
  int native_sr = 24000;
  int target_sr = 24000;
  bool emitted_any = false;
};

int32_t sherpa_progress_callback(const float* samples, int32_t n, float /*progress*/, void* arg) {
  auto* ctx = static_cast<CallbackContext*>(arg);
  if (!ctx) return 0;
  if (ctx->cancel_flag && ctx->cancel_flag->load()) {
    return 0;  // Abort remaining chunks immediately on barge-in!
  }
  if (samples && n > 0 && ctx->on_chunk && *ctx->on_chunk) {
    std::vector<float> pcm;
    if (ctx->native_sr == ctx->target_sr) {
      pcm.assign(samples, samples + n);
    } else {
      pcm = resample_mono_f32(samples, static_cast<size_t>(n), ctx->native_sr, ctx->target_sr);
    }
    if (!pcm.empty()) {
      ctx->emitted_any = true;
      (*ctx->on_chunk)(AudioChunk{std::move(pcm), ctx->target_sr});
    }
  }
  return (ctx->cancel_flag && ctx->cancel_flag->load()) ? 0 : 1;
}

}  // namespace
#endif

bool SherpaLocalTtsBackend::is_compiled_in() {
#ifdef RWKV_HAS_SHERPA_ONNX
  return true;
#else
  return false;
#endif
}

bool SherpaLocalTtsBackend::is_model_available(
    SherpaTtsKind kind,
    const std::filesystem::path& model_dir,
    const std::filesystem::path& root_dir) {
  if (!is_compiled_in()) return false;
  if (kind == SherpaTtsKind::Kokoro) {
    return discover_kokoro_files(model_dir).valid();
  }
  return discover_matcha_files(model_dir, root_dir).valid();
}

void SherpaLocalTtsBackend::clear_cache() {
#ifdef RWKV_HAS_SHERPA_ONNX
  std::map<std::string, std::shared_ptr<SharedEngine>> old;
  {
    std::lock_guard<std::mutex> lk(SharedEngine::cache_mu());
    old.swap(SharedEngine::cache());
  }
#endif
}

std::string SherpaLocalTtsBackend::normalize_text_for_tts(const std::string& raw, bool is_zh) {
  return normalize_local_tts_text(raw, is_zh);
}

bool SherpaLocalTtsBackend::has_speakable_text(const std::string& s) {
  return has_speakable_tts_chars(s);
}

SherpaLocalTtsBackend::SherpaLocalTtsBackend(
    SherpaTtsKind kind,
    std::filesystem::path model_dir,
    std::filesystem::path root_dir,
    int target_sample_rate,
    int speaker_id,
    float speed,
    int num_threads)
    : kind_(kind),
      model_dir_(std::move(model_dir)),
      root_dir_(std::move(root_dir)),
      target_sr_(target_sample_rate),
      speaker_id_(speaker_id),
      speed_(std::clamp(speed, 0.5f, 2.0f)),
      num_threads_(std::clamp(num_threads, 1, 16)) {
#ifndef RWKV_HAS_SHERPA_ONNX
  throw std::runtime_error(
      "Local offline TTS (Kokoro / Matcha) is not enabled in this build. "
      "Rebuild with -DSHERPA_ONNX_ROOT=<path/to/sherpa-onnx-shared-lib> or use --tts edge.");
#else
  const std::string kind_str = (kind_ == SherpaTtsKind::Kokoro) ? "kokoro" : "matcha";
  const std::string cache_key =
      kind_str + "|" + path_utf8(std::filesystem::weakly_canonical(model_dir_)) + "|" +
      std::to_string(num_threads_);

  {
    std::lock_guard<std::mutex> lk(SharedEngine::cache_mu());
    auto& c = SharedEngine::cache();
    auto it = c.find(cache_key);
    if (it != c.end()) {
      engine_ = it->second;
    }
  }

  if (!engine_) {
    SherpaOnnxOfflineTtsConfig cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.model.num_threads = num_threads_;
    cfg.model.debug = 0;
    cfg.model.provider = "cpu";
    cfg.max_num_sentences = 1;
    cfg.silence_scale = 0.15f;

    // Storage strings kept alive across SherpaOnnxCreateOfflineTts()
    std::string s_model, s_voices, s_tokens, s_lexicon, s_vocoder, s_fsts;

    if (kind_ == SherpaTtsKind::Kokoro) {
      auto f = discover_kokoro_files(model_dir_);
      if (!f.valid()) {
        throw std::runtime_error(
            "Kokoro TTS model incomplete or missing in '" + path_utf8(model_dir_) +
            "'. Run `rwkv-duplex --download-tts kokoro` first.");
      }
      s_model = path_utf8(f.model);
      s_voices = path_utf8(f.voices);
      s_tokens = path_utf8(f.tokens);
      s_lexicon = f.lexicon_csv;
      s_fsts = f.rule_fsts_csv;

      cfg.model.kokoro.model = s_model.c_str();
      cfg.model.kokoro.voices = s_voices.c_str();
      cfg.model.kokoro.tokens = s_tokens.c_str();
      cfg.model.kokoro.lexicon = s_lexicon.empty() ? nullptr : s_lexicon.c_str();
      cfg.model.kokoro.length_scale = 1.0f;
      cfg.rule_fsts = s_fsts.empty() ? nullptr : s_fsts.c_str();
    } else {
      auto f = discover_matcha_files(model_dir_, root_dir_);
      if (!f.valid()) {
        throw std::runtime_error(
            "Matcha TTS model incomplete or missing in '" + path_utf8(model_dir_) +
            "'. Run `rwkv-duplex --download-tts matcha` first.");
      }
      auto active_lex = ensure_merged_matcha_lexicon(model_dir_, f.lexicon, f.en_lexicon);
      s_model = path_utf8(f.acoustic);
      s_vocoder = path_utf8(f.vocoder);
      s_lexicon = path_utf8(active_lex);
      s_tokens = path_utf8(f.tokens);
      s_fsts = f.rule_fsts_csv;

      cfg.model.matcha.acoustic_model = s_model.c_str();
      cfg.model.matcha.vocoder = s_vocoder.c_str();
      cfg.model.matcha.lexicon = s_lexicon.c_str();
      cfg.model.matcha.tokens = s_tokens.c_str();
      cfg.model.matcha.noise_scale = 0.667f;
      cfg.model.matcha.length_scale = 1.0f;
      cfg.rule_fsts = s_fsts.empty() ? nullptr : s_fsts.c_str();
    }

    auto t0 = std::chrono::steady_clock::now();
    const SherpaOnnxOfflineTts* handle = SherpaOnnxCreateOfflineTts(&cfg);
    if (!handle) {
      throw std::runtime_error(
          "SherpaOnnxCreateOfflineTts failed for " + kind_str + " in '" + path_utf8(model_dir_) + "'");
    }
    double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    auto shared = std::make_shared<SharedEngine>();
    shared->handle = handle;
    shared->native_sr = SherpaOnnxOfflineTtsSampleRate(handle);
    shared->num_speakers = std::max(1, SherpaOnnxOfflineTtsNumSpeakers(handle));

    std::cout << "[LocalTTS] Loaded "
              << (kind_ == SherpaTtsKind::Kokoro ? "Kokoro-v1.1-zh" : "Matcha-zh-en")
              << " (" << shared->native_sr << "Hz, speakers=" << shared->num_speakers
              << ", threads=" << num_threads_ << ") in " << static_cast<int>(load_ms) << " ms\n";

    std::lock_guard<std::mutex> lk(SharedEngine::cache_mu());
    SharedEngine::cache()[cache_key] = shared;
    engine_ = std::move(shared);
  }

  if (kind_ == SherpaTtsKind::Kokoro) {
    display_name_ = "Kokoro-v1.1-zh (Local ONNX CPU)";
  } else {
    display_name_ = "Matcha-zh-en (Local ONNX CPU)";
  }
#endif
}

SherpaLocalTtsBackend::~SherpaLocalTtsBackend() = default;

std::string SherpaLocalTtsBackend::name() const {
  return display_name_;
}

void SherpaLocalTtsBackend::warmup_async() {
  // Engine graph is already loaded & cached; 1-time tiny dry run avoids first-inference
  // ONNX arena allocation spike (~40-80ms on the very first turn).
#ifdef RWKV_HAS_SHERPA_ONNX
  auto eng = engine_;
  if (!eng || !eng->handle) return;
  std::lock_guard<std::mutex> wlk(eng->warm_mu);
  if (eng->warmed) return;
  eng->warmed = true;
  const int sid = (kind_ == SherpaTtsKind::Kokoro) ? std::min(3, eng->num_speakers - 1) : 0;
  eng->warm_thread = std::thread([eng_raw = eng.get(), sid]() {
    std::lock_guard<std::mutex> lk(eng_raw->synth_mu);
    if (!eng_raw->handle) return;
    SherpaOnnxGenerationConfig gc;
    std::memset(&gc, 0, sizeof(gc));
    gc.sid = sid;
    gc.speed = 1.0f;
    gc.silence_scale = 0.1f;
    const SherpaOnnxGeneratedAudio* a =
        SherpaOnnxOfflineTtsGenerateWithConfig(eng_raw->handle, "好", &gc, nullptr, nullptr);
    if (a) SherpaOnnxDestroyOfflineTtsGeneratedAudio(a);
  });
#endif
}

#ifdef RWKV_HAS_SHERPA_ONNX
namespace {

const SherpaOnnxGeneratedAudio* call_sherpa_tts_safe(
    const SherpaOnnxOfflineTts* handle,
    const char* text,
    const SherpaOnnxGenerationConfig* gen_cfg,
    SherpaOnnxGeneratedAudioProgressCallbackWithArg cb,
    void* arg,
    unsigned long* out_seh_code) {
  if (out_seh_code) *out_seh_code = 0;
#ifdef _WIN32
  __try {
    return SherpaOnnxOfflineTtsGenerateWithConfig(handle, text, gen_cfg, cb, arg);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    if (out_seh_code) *out_seh_code = GetExceptionCode();
    return nullptr;
  }
#else
  return SherpaOnnxOfflineTtsGenerateWithConfig(handle, text, gen_cfg, cb, arg);
#endif
}

}  // namespace
#endif

bool SherpaLocalTtsBackend::synthesize_stream(
    const std::string& text,
    const std::string& preferred_lang,
    const std::atomic<bool>& cancel_flag,
    const std::function<void(const AudioChunk&)>& on_chunk) {
#ifndef RWKV_HAS_SHERPA_ONNX
  (void)text;
  (void)preferred_lang;
  (void)cancel_flag;
  (void)on_chunk;
  return false;
#else
  if (text.empty() || cancel_flag.load() || !engine_ || !engine_->handle) return false;

  const bool has_cjk = text_has_cjk(text);
  const std::string lang = to_lower_ascii(preferred_lang);
  const bool want_en = (!has_cjk && (lang.empty() || lang == "en"));
  const std::string spoken_text = normalize_local_tts_text(text, !want_en);
  if (spoken_text.empty() || !has_speakable_tts_chars(spoken_text)) return true;

  int32_t sid = 0;
  if (speaker_id_ >= 0) {
    sid = std::clamp(speaker_id_, 0, engine_->num_speakers - 1);
  } else if (kind_ == SherpaTtsKind::Kokoro) {
    // kokoro-multi-lang-v1_1: 0=af_maple (EN female), 3=zf_001 (ZH female)
    sid = want_en ? 0 : std::min(3, engine_->num_speakers - 1);
  }

  SherpaOnnxGenerationConfig gen_cfg;
  std::memset(&gen_cfg, 0, sizeof(gen_cfg));
  gen_cfg.sid = sid;
  gen_cfg.speed = speed_;
  gen_cfg.silence_scale = 0.15f;

  CallbackContext cb_ctx;
  cb_ctx.cancel_flag = &cancel_flag;
  cb_ctx.on_chunk = &on_chunk;
  cb_ctx.native_sr = engine_->native_sr;
  cb_ctx.target_sr = target_sr_;

  std::lock_guard<std::mutex> lk(engine_->synth_mu);
  if (cancel_flag.load()) return true;

  unsigned long seh_code = 0;
  const SherpaOnnxGeneratedAudio* audio = call_sherpa_tts_safe(
      engine_->handle, spoken_text.c_str(), &gen_cfg, &sherpa_progress_callback, &cb_ctx, &seh_code);
  if (seh_code != 0) {
    std::cerr << "[LocalTTS] Caught internal sherpa-onnx SEH 0x" << std::hex << seh_code << std::dec
              << " on text='" << spoken_text << "' (skipped safely)\n";
    return true;
  }

  bool ok = cb_ctx.emitted_any;
  if (audio) {
    if (!cb_ctx.emitted_any && !cancel_flag.load() && audio->samples && audio->n > 0) {
      std::vector<float> pcm;
      const int sr = audio->sample_rate > 0 ? audio->sample_rate : engine_->native_sr;
      if (sr == target_sr_) {
        pcm.assign(audio->samples, audio->samples + audio->n);
      } else {
        pcm = resample_mono_f32(audio->samples, static_cast<size_t>(audio->n), sr, target_sr_);
      }
      if (!pcm.empty()) {
        on_chunk(AudioChunk{std::move(pcm), target_sr_});
        ok = true;
      }
    }
    SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
  }
  return ok || cancel_flag.load();
#endif
}

std::unique_ptr<TtsBackend> create_tts_backend(
    const SpeechConfig& cfg, const std::filesystem::path& root_dir) {
  const std::string mode = to_lower_ascii(cfg.tts_backend);
  if (mode == "mock" || mode == "tone") {
    return std::make_unique<ToneTestTtsBackend>(cfg.sample_rate_out);
  }
  if (mode == "edge") {
    return std::make_unique<EdgeTtsBackend>(cfg.edge_tts_voice, cfg.edge_tts_voice_en);
  }

  const auto kokoro_dir = AppConfig::resolve_path(cfg.kokoro_model_dir, root_dir);
  const auto matcha_dir = AppConfig::resolve_path(cfg.matcha_model_dir, root_dir);

  if (mode == "kokoro") {
    return std::make_unique<SherpaLocalTtsBackend>(
        SherpaTtsKind::Kokoro,
        kokoro_dir,
        root_dir,
        cfg.sample_rate_out,
        cfg.local_tts_speaker_id,
        cfg.local_tts_speed,
        cfg.local_tts_threads);
  }
  if (mode == "matcha") {
    return std::make_unique<SherpaLocalTtsBackend>(
        SherpaTtsKind::Matcha,
        matcha_dir,
        root_dir,
        cfg.sample_rate_out,
        cfg.local_tts_speaker_id,
        cfg.local_tts_speed,
        cfg.local_tts_threads);
  }

  // "auto" (or unrecognized): prefer ultra-fast local Matcha -> local Kokoro -> cloud Edge-TTS
  if (SherpaLocalTtsBackend::is_model_available(SherpaTtsKind::Matcha, matcha_dir, root_dir)) {
    try {
      return std::make_unique<SherpaLocalTtsBackend>(
          SherpaTtsKind::Matcha,
          matcha_dir,
          root_dir,
          cfg.sample_rate_out,
          cfg.local_tts_speaker_id,
          cfg.local_tts_speed,
          cfg.local_tts_threads);
    } catch (const std::exception& exc) {
      std::cerr << "[TTS] Local Matcha init failed, falling back: " << exc.what() << "\n";
    }
  }
  if (SherpaLocalTtsBackend::is_model_available(SherpaTtsKind::Kokoro, kokoro_dir, root_dir)) {
    try {
      return std::make_unique<SherpaLocalTtsBackend>(
          SherpaTtsKind::Kokoro,
          kokoro_dir,
          root_dir,
          cfg.sample_rate_out,
          cfg.local_tts_speaker_id,
          cfg.local_tts_speed,
          cfg.local_tts_threads);
    } catch (const std::exception& exc) {
      std::cerr << "[TTS] Local Kokoro init failed, falling back: " << exc.what() << "\n";
    }
  }
  return std::make_unique<EdgeTtsBackend>(cfg.edge_tts_voice, cfg.edge_tts_voice_en);
}

}  // namespace rwkv_duplex
