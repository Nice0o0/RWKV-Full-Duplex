#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace rwkv_duplex {

// IEEE-754 float16 <-> float32 conversion helpers (bit-exact with NumPy float16)
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

struct NpyArray {
  std::string descr;               // e.g. "<f4", "<f2", "<i4", "<i8", "<U123", "|S123"
  std::vector<int64_t> shape;
  bool fortran_order = false;
  std::vector<uint8_t> raw_bytes;

  int64_t numel() const;
  std::vector<float> to_float32() const;
  std::vector<uint16_t> to_float16_bits() const;
  std::vector<int64_t> to_int64() const;
  int64_t scalar_int() const;
  float scalar_float() const;
  std::string scalar_utf8() const;
};

class NpzArchive {
 public:
  static NpzArchive load(const std::filesystem::path& path);

  bool contains(const std::string& name) const;
  const NpyArray& at(const std::string& name) const;
  std::vector<std::string> keys() const;

 private:
  std::unordered_map<std::string, NpyArray> arrays_;
};

}  // namespace rwkv_duplex
