#include "duplex/text_chunker.h"

#include <algorithm>
#include <array>

namespace rwkv_duplex {

namespace {

std::string trim_ws(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  size_t b = s.size();
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return s.substr(a, b - a);
}

bool is_strong_punct_at(const std::string& s, size_t pos, size_t& len) {
  if (pos >= s.size()) return false;
  unsigned char c = static_cast<unsigned char>(s[pos]);
  if (c == '!' || c == '?' || c == ';' || c == '\n') {
    len = 1;
    return true;
  }
  if (c == '.') {
    // Avoid splitting decimals like 3.14
    bool prev_digit = (pos > 0 && s[pos - 1] >= '0' && s[pos - 1] <= '9');
    bool next_digit = (pos + 1 < s.size() && s[pos + 1] >= '0' && s[pos + 1] <= '9');
    if (!prev_digit || !next_digit) {
      len = 1;
      return true;
    }
  }
  static constexpr std::array<const char*, 5> kStrongUtf8 = {"。", "！", "？", "；", "…"};
  for (const char* p : kStrongUtf8) {
    size_t plen = std::char_traits<char>::length(p);
    if (pos + plen <= s.size() && s.compare(pos, plen, p) == 0) {
      len = plen;
      return true;
    }
  }
  return false;
}

bool is_soft_punct_at(const std::string& s, size_t pos, size_t& len) {
  if (pos >= s.size()) return false;
  unsigned char c = static_cast<unsigned char>(s[pos]);
  if (c == ',' || c == ':') {
    len = 1;
    return true;
  }
  static constexpr std::array<const char*, 3> kSoftUtf8 = {"，", "、", "："};
  for (const char* p : kSoftUtf8) {
    size_t plen = std::char_traits<char>::length(p);
    if (pos + plen <= s.size() && s.compare(pos, plen, p) == 0) {
      len = plen;
      return true;
    }
  }
  return false;
}

size_t utf8_char_len(unsigned char lead) {
  if ((lead & 0x80) == 0) return 1;
  if ((lead & 0xE0) == 0xC0) return 2;
  if ((lead & 0xF0) == 0xE0) return 3;
  if ((lead & 0xF8) == 0xF0) return 4;
  return 1;
}

}  // namespace

size_t StreamingTextChunker::utf8_char_count(const std::string& s) {
  size_t n = 0;
  for (size_t i = 0; i < s.size();) {
    i += utf8_char_len(static_cast<unsigned char>(s[i]));
    ++n;
  }
  return n;
}

bool StreamingTextChunker::has_speakable_content(const std::string& text) {
  for (size_t i = 0; i < text.size();) {
    unsigned char c = static_cast<unsigned char>(text[i]);
    size_t clen = utf8_char_len(c);
    if (clen == 1) {
      if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
        return true;
      }
    } else {
      // Check against common CJK/Unicode punctuation
      std::string ch = text.substr(i, std::min(clen, text.size() - i));
      static constexpr std::array<const char*, 18> kPunct = {
          "，", "。", "！", "？", "、", "；", "：", "…", "～",
          "·",  "《", "》", "“",  "”",  "‘",  "’",  "（", "）",
      };
      bool is_p = false;
      for (const char* p : kPunct) {
        if (ch == p) {
          is_p = true;
          break;
        }
      }
      if (!is_p && ch != "【" && ch != "】" && ch != "—") {
        return true;
      }
    }
    i += clen;
  }
  return false;
}

void StreamingTextChunker::reset() {
  buffer_.clear();
  in_think_ = false;
  emitted_first_ = false;
}

void StreamingTextChunker::strip_role_markers() {
  static constexpr std::array<const char*, 6> kMarkers = {
      "\nUser:", "\nAssistant:", "\nSystem:", "\nUser", "\nAssistant", "\nSystem",
  };
  for (const char* m : kMarkers) {
    auto pos = buffer_.find(m);
    if (pos != std::string::npos) {
      buffer_.resize(pos);
    }
  }
  while (!buffer_.empty() && (buffer_.back() == '\n' || buffer_.back() == '\r')) {
    buffer_.pop_back();
  }
}

std::string StreamingTextChunker::clean_chunk(std::string s) const {
  // Strip any stray <think> / </think> tags
  for (const char* tag : {"<think>", "</think>"}) {
    size_t pos = 0;
    size_t tlen = std::char_traits<char>::length(tag);
    while ((pos = s.find(tag, pos)) != std::string::npos) {
      s.erase(pos, tlen);
    }
  }
  s = trim_ws(s);
  if (!has_speakable_content(s)) {
    return {};
  }
  return s;
}

std::vector<std::string> StreamingTextChunker::feed(const std::string& delta) {
  std::vector<std::string> out;
  if (delta.empty()) return out;
  buffer_ += delta;

  // Strip <think>...</think> blocks
  while (true) {
    if (in_think_) {
      auto end_pos = buffer_.find("</think>");
      if (end_pos == std::string::npos) {
        // Keep last 8 bytes in case "</think>" spans chunk boundary
        if (buffer_.size() > 8) buffer_.erase(0, buffer_.size() - 8);
        return out;
      }
      buffer_.erase(0, end_pos + 8);
      in_think_ = false;
    } else {
      auto start_pos = buffer_.find("<think>");
      if (start_pos == std::string::npos) break;
      std::string before = buffer_.substr(0, start_pos);
      buffer_.erase(0, start_pos + 7);
      in_think_ = true;
      std::string cleaned = clean_chunk(before);
      if (!cleaned.empty()) {
        out.push_back(std::move(cleaned));
        emitted_first_ = true;
      }
    }
  }

  // Extract complete clauses
  while (!buffer_.empty()) {
    size_t split_byte = std::string::npos;
    size_t chars_seen = 0;
    const size_t min_chars = emitted_first_ ? 12 : min_first_chars_;

    for (size_t i = 0; i < buffer_.size();) {
      size_t plen = 0;
      if (is_strong_punct_at(buffer_, i, plen)) {
        if (chars_seen + 1 >= 2) {
          split_byte = i + plen;
          break;
        }
        i += plen;
        ++chars_seen;
        continue;
      }
      if (is_soft_punct_at(buffer_, i, plen) && chars_seen >= min_chars) {
        split_byte = i + plen;
        break;
      }
      size_t clen = utf8_char_len(static_cast<unsigned char>(buffer_[i]));
      i += clen;
      ++chars_seen;
    }

    // Split strictly on punctuation for natural prosody; only force-split at high safety cap (64 chars)
    if (split_byte == std::string::npos && utf8_char_count(buffer_) >= max_buffer_chars_) {
      // Prefer splitting on last space if English text
      size_t last_sp = buffer_.rfind(' ');
      if (last_sp != std::string::npos && last_sp > buffer_.size() / 3) {
        split_byte = last_sp + 1;
      } else {
        split_byte = buffer_.size();
      }
    }

    if (split_byte == std::string::npos) {
      break;
    }

    std::string piece = buffer_.substr(0, split_byte);
    buffer_.erase(0, split_byte);
    std::string cleaned = clean_chunk(piece);
    if (!cleaned.empty()) {
      out.push_back(std::move(cleaned));
      emitted_first_ = true;
    }
  }
  return out;
}

std::string StreamingTextChunker::flush() {
  if (in_think_) {
    buffer_.clear();
    return {};
  }
  strip_role_markers();
  std::string out = clean_chunk(buffer_);
  buffer_.clear();
  return out;
}

}  // namespace rwkv_duplex
