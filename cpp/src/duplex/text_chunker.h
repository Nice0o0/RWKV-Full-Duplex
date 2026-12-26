#pragma once

#include <string>
#include <vector>

namespace rwkv_duplex {

// Clause-level streaming text chunker for ultra-low TTFA TTS dispatch.
// Strips `<think>...</think>` blocks and role headers (`User:`, `Assistant:`).
class StreamingTextChunker {
 public:
  // Punctuation-first streaming chunker: splits on real punctuation for natural prosody,
  // with a high safety cap (64 chars) only for completely unpunctuated runaway text.
  explicit StreamingTextChunker(size_t min_first_chars = 6, size_t max_buffer_chars = 64)
      : min_first_chars_(min_first_chars), max_buffer_chars_(max_buffer_chars) {}

  std::vector<std::string> feed(const std::string& delta);
  std::string flush();
  void strip_role_markers();
  void reset();
  const std::string& pending_text() const { return buffer_; }
  bool in_think() const { return in_think_; }

  static bool has_speakable_content(const std::string& text);
  static size_t utf8_char_count(const std::string& s);

 private:
  std::string clean_chunk(std::string s) const;

  size_t min_first_chars_ = 6;
  size_t max_buffer_chars_ = 64;
  std::string buffer_;
  bool in_think_ = false;
  bool emitted_first_ = false;
};

}  // namespace rwkv_duplex
