#include "duplex/arbitrator.h"
#include "duplex/text_chunker.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <unordered_set>
#include <vector>

namespace rwkv_duplex {

namespace {

bool is_sep_at(const std::string& s, size_t pos, size_t& len) {
  unsigned char c = static_cast<unsigned char>(s[pos]);
  if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',' || c == '.' || c == '!' ||
      c == '?' || c == ';' || c == ':' || c == '~') {
    len = 1;
    return true;
  }
  static constexpr std::array<const char*, 9> kUtf8Sep = {
      "，", "。", "！", "？", "、", "；", "：", "～", "…",
  };
  for (const char* p : kUtf8Sep) {
    size_t plen = std::char_traits<char>::length(p);
    if (pos + plen <= s.size() && s.compare(pos, plen, p) == 0) {
      len = plen;
      return true;
    }
  }
  return false;
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

const std::unordered_set<std::string>& backchannel_set() {
  static const std::unordered_set<std::string> kSet = {
      "嗯", "嗯嗯", "嗯哼", "哦", "哦哦", "喔", "啊", "对", "对对", "对的",
      "是", "是的", "好", "好的", "行", "明白", "了解", "知道了", "没错",
      "可以", "原来如此", "这样啊", "有道理",
      "uh", "uh-huh", "uhhuh", "mm", "mhm", "hmm", "yeah", "yep", "yes",
      "ok", "okay", "right", "sure", "gotit", "isee",
  };
  return kSet;
}

const std::vector<std::string>& barge_in_keywords() {
  static const std::vector<std::string> kKeywords = {
      "等等", "等一下", "停", "停一下", "别说了", "先别", "不对", "不是",
      "换个", "不用", "打住", "暂停", "我问", "我想", "你等等", "其实",
      "wait", "stop", "holdon", "actually", "pause", "excuseme",
  };
  return kKeywords;
}

}  // namespace

std::string Phase1Arbitrator::normalize_text(const std::string& text) {
  std::string low = to_lower_ascii(text);
  std::string out;
  out.reserve(low.size());
  for (size_t i = 0; i < low.size();) {
    size_t slen = 0;
    if (is_sep_at(low, i, slen)) {
      i += slen;
      continue;
    }
    out.push_back(low[i]);
    ++i;
  }
  return out;
}

bool Phase1Arbitrator::is_backchannel(const std::string& text) {
  std::string norm = normalize_text(text);
  if (norm.empty()) return false;
  const auto& bc = backchannel_set();
  if (bc.count(norm) > 0) return true;

  // Split by punctuation/spaces and verify all tokens are backchannels
  std::string low = to_lower_ascii(text);
  std::vector<std::string> parts;
  std::string cur;
  for (size_t i = 0; i < low.size();) {
    size_t slen = 0;
    if (is_sep_at(low, i, slen)) {
      if (!cur.empty()) {
        parts.push_back(std::move(cur));
        cur.clear();
      }
      i += slen;
    } else {
      cur.push_back(low[i]);
      ++i;
    }
  }
  if (!cur.empty()) parts.push_back(std::move(cur));
  if (parts.empty() || StreamingTextChunker::utf8_char_count(norm) > 6) return false;
  for (const auto& p : parts) {
    if (bc.count(p) == 0) return false;
  }
  return true;
}

ArbitrationResult Phase1Arbitrator::evaluate_overlap(
    double speech_duration_ms,
    double trailing_silence_ms,
    const std::string& partial_asr_text) const {
  const std::string norm = normalize_text(partial_asr_text);
  const size_t norm_chars = StreamingTextChunker::utf8_char_count(norm);

  // 1. Explicit barge-in keywords
  if (!norm.empty()) {
    for (const auto& kw : barge_in_keywords()) {
      if (norm.find(kw) != std::string::npos) {
        return {ArbitrationVerdict::BARGE_IN, "explicit_barge_in_keyword:" + norm, 0.98};
      }
    }
  }

  // 2. Trailing silence after brief utterance
  if (trailing_silence_ms >= 140.0) {
    if (norm.empty() && speech_duration_ms < cfg_.barge_in_min_speech_ms) {
      return {ArbitrationVerdict::NOISE,
              "brief_non_speech:" + std::to_string(static_cast<int>(speech_duration_ms)) + "ms",
              0.90};
    }
    if (is_backchannel(partial_asr_text)) {
      return {ArbitrationVerdict::BACKCHANNEL, "backchannel_lexicon:" + norm, 0.95};
    }
    if (norm_chars >= 3 || speech_duration_ms >= cfg_.barge_in_confirm_ms) {
      return {ArbitrationVerdict::BARGE_IN,
              "substantive_utterance:" + (norm.empty() ? std::string("audio") : norm), 0.90};
    }
    if (norm.empty()) {
      return {ArbitrationVerdict::NOISE, "empty_asr_after_short_vad", 0.80};
    }
  }

  // 3. Sustained overlap beyond confirmation threshold
  if (speech_duration_ms >= cfg_.barge_in_confirm_ms) {
    if (is_backchannel(partial_asr_text) && speech_duration_ms < cfg_.barge_in_confirm_ms + 200.0) {
      return {ArbitrationVerdict::CONTINUE_WAIT, "possible_long_backchannel:" + norm, 0.60};
    }
    return {ArbitrationVerdict::BARGE_IN,
            "sustained_overlap:" + std::to_string(static_cast<int>(speech_duration_ms)) + "ms:" + norm,
            0.92};
  }

  // 4. Multi-char partial already clearly substantive
  if (norm_chars >= 4 && !is_backchannel(partial_asr_text)) {
    return {ArbitrationVerdict::BARGE_IN, "multi_char_overlap:" + norm, 0.93};
  }

  return {ArbitrationVerdict::CONTINUE_WAIT,
          "collecting:" + std::to_string(static_cast<int>(speech_duration_ms)) + "ms", 0.50};
}

}  // namespace rwkv_duplex
