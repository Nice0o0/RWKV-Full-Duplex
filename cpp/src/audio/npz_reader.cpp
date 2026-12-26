#include "audio/npz_reader.h"

#include <zlib.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace rwkv_duplex {

float fp16_to_fp32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // Subnormal half -> normal float32
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(bits);
}

uint16_t fp32_to_fp16(float f) {
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) {
      return static_cast<uint16_t>(sign);
    }
    const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
    return static_cast<uint16_t>(sign | ((m + 0x00001000u) >> 13));
  }
  if (exp >= 31) {
    if (((bits >> 23) & 0xFFu) == 0xFFu && mant != 0) {
      return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));  // NaN
    }
    return static_cast<uint16_t>(sign | 0x7C00u);  // Inf
  }
  // Round-to-nearest-even
  const uint32_t round_bit = 0x00001000u;
  uint32_t rounded = mant + round_bit;
  if ((mant & 0x00001FFFu) == round_bit && ((mant >> 13) & 1u) == 0) {
    rounded -= 1u;
  }
  if (rounded & 0x00800000u) {
    const int32_t exp2 = exp + 1;
    if (exp2 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp2) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

namespace {

uint16_t read_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64_le(const uint8_t* p) {
  return static_cast<uint64_t>(read_u32_le(p)) |
         (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

std::vector<uint8_t> inflate_raw_deflate(const uint8_t* src, size_t src_len, size_t expected_out) {
  std::vector<uint8_t> out(expected_out);
  z_stream zs{};
  zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(src));
  zs.avail_in = static_cast<uInt>(src_len);
  zs.next_out = reinterpret_cast<Bytef*>(out.data());
  zs.avail_out = static_cast<uInt>(out.size());

  // -MAX_WBITS selects raw DEFLATE stream as used in ZIP archives
  if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
    throw std::runtime_error("zlib inflateInit2 failed");
  }
  int rc = Z_OK;
  while (rc != Z_STREAM_END) {
    if (zs.avail_out == 0) {
      const size_t cur = out.size();
      out.resize(cur * 2 + 4096);
      zs.next_out = reinterpret_cast<Bytef*>(out.data() + cur);
      zs.avail_out = static_cast<uInt>(out.size() - cur);
    }
    rc = inflate(&zs, Z_NO_FLUSH);
    if (rc != Z_OK && rc != Z_STREAM_END) {
      inflateEnd(&zs);
      throw std::runtime_error("zlib inflate failed with code " + std::to_string(rc));
    }
  }
  const size_t total = zs.total_out;
  inflateEnd(&zs);
  out.resize(total);
  return out;
}

NpyArray parse_npy_buffer(const uint8_t* data, size_t size) {
  if (size < 10 || std::memcmp(data, "\x93NUMPY", 6) != 0) {
    throw std::runtime_error("Invalid .npy magic header");
  }
  const uint8_t major = data[6];
  size_t header_len = 0;
  size_t header_offset = 0;
  if (major == 1) {
    header_len = read_u16_le(data + 8);
    header_offset = 10;
  } else if (major == 2 || major == 3) {
    if (size < 12) throw std::runtime_error("Truncated .npy v2/v3 header");
    header_len = read_u32_le(data + 8);
    header_offset = 12;
  } else {
    throw std::runtime_error("Unsupported .npy major version: " + std::to_string(major));
  }
  if (header_offset + header_len > size) {
    throw std::runtime_error("Truncated .npy header dict");
  }
  const std::string hdr(reinterpret_cast<const char*>(data + header_offset), header_len);

  NpyArray arr;
  // Parse 'descr': '...'
  {
    const auto kpos = hdr.find("'descr'");
    if (kpos == std::string::npos) throw std::runtime_error("Missing 'descr' in .npy header");
    const auto q1 = hdr.find('\'', kpos + 7);
    const auto q2 = hdr.find('\'', q1 + 1);
    if (q1 == std::string::npos || q2 == std::string::npos) {
      throw std::runtime_error("Malformed 'descr' in .npy header");
    }
    arr.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
  }
  // Parse 'fortran_order': True/False
  {
    const auto kpos = hdr.find("'fortran_order'");
    if (kpos != std::string::npos) {
      arr.fortran_order = hdr.find("True", kpos) < hdr.find(',', kpos);
    }
  }
  // Parse 'shape': (d0, d1, ...)
  {
    const auto kpos = hdr.find("'shape'");
    if (kpos == std::string::npos) throw std::runtime_error("Missing 'shape' in .npy header");
    const auto lp = hdr.find('(', kpos);
    const auto rp = hdr.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) {
      throw std::runtime_error("Malformed 'shape' in .npy header");
    }
    std::string inner = hdr.substr(lp + 1, rp - lp - 1);
    size_t i = 0;
    while (i < inner.size()) {
      while (i < inner.size() && (inner[i] == ' ' || inner[i] == ',')) ++i;
      if (i >= inner.size()) break;
      size_t j = i;
      while (j < inner.size() && inner[j] >= '0' && inner[j] <= '9') ++j;
      if (j > i) {
        arr.shape.push_back(std::stoll(inner.substr(i, j - i)));
      }
      i = j;
    }
  }

  const size_t payload_off = header_offset + header_len;
  arr.raw_bytes.assign(data + payload_off, data + size);
  return arr;
}

void append_utf8_codepoint(std::string& out, uint32_t cp) {
  if (cp == 0) return;
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

}  // namespace

int64_t NpyArray::numel() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

std::vector<float> NpyArray::to_float32() const {
  const int64_t n = numel();
  std::vector<float> out(static_cast<size_t>(n));
  if (descr == "<f4" || descr == "=f4" || descr == "f4") {
    if (raw_bytes.size() < static_cast<size_t>(n) * 4) {
      throw std::runtime_error("Truncated float32 .npy payload");
    }
    std::memcpy(out.data(), raw_bytes.data(), static_cast<size_t>(n) * 4);
    return out;
  }
  if (descr == "<f2" || descr == "=f2" || descr == "f2") {
    if (raw_bytes.size() < static_cast<size_t>(n) * 2) {
      throw std::runtime_error("Truncated float16 .npy payload");
    }
    for (int64_t i = 0; i < n; ++i) {
      out[static_cast<size_t>(i)] = fp16_to_fp32(read_u16_le(raw_bytes.data() + i * 2));
    }
    return out;
  }
  if (descr == "<f8" || descr == "=f8" || descr == "f8") {
    if (raw_bytes.size() < static_cast<size_t>(n) * 8) {
      throw std::runtime_error("Truncated float64 .npy payload");
    }
    for (int64_t i = 0; i < n; ++i) {
      double v = 0.0;
      std::memcpy(&v, raw_bytes.data() + i * 8, 8);
      out[static_cast<size_t>(i)] = static_cast<float>(v);
    }
    return out;
  }
  throw std::runtime_error("Unsupported dtype for to_float32(): " + descr);
}

std::vector<uint16_t> NpyArray::to_float16_bits() const {
  const int64_t n = numel();
  std::vector<uint16_t> out(static_cast<size_t>(n));
  if (descr == "<f2" || descr == "=f2" || descr == "f2") {
    if (raw_bytes.size() < static_cast<size_t>(n) * 2) {
      throw std::runtime_error("Truncated float16 .npy payload");
    }
    std::memcpy(out.data(), raw_bytes.data(), static_cast<size_t>(n) * 2);
    return out;
  }
  auto f32 = to_float32();
  for (int64_t i = 0; i < n; ++i) {
    out[static_cast<size_t>(i)] = fp32_to_fp16(f32[static_cast<size_t>(i)]);
  }
  return out;
}

std::vector<int64_t> NpyArray::to_int64() const {
  const int64_t n = numel();
  std::vector<int64_t> out(static_cast<size_t>(n));
  if (descr == "<i4" || descr == "=i4") {
    for (int64_t i = 0; i < n; ++i) {
      int32_t v = 0;
      std::memcpy(&v, raw_bytes.data() + i * 4, 4);
      out[static_cast<size_t>(i)] = v;
    }
    return out;
  }
  if (descr == "<i8" || descr == "=i8") {
    std::memcpy(out.data(), raw_bytes.data(), static_cast<size_t>(n) * 8);
    return out;
  }
  throw std::runtime_error("Unsupported dtype for to_int64(): " + descr);
}

int64_t NpyArray::scalar_int() const {
  auto v = to_int64();
  if (v.empty()) throw std::runtime_error("Empty array in scalar_int()");
  return v[0];
}

float NpyArray::scalar_float() const {
  auto v = to_float32();
  if (v.empty()) throw std::runtime_error("Empty array in scalar_float()");
  return v[0];
}

std::string NpyArray::scalar_utf8() const {
  if (descr.size() >= 2 && descr[1] == 'U') {
    const size_t n_chars = raw_bytes.size() / 4;
    std::string out;
    out.reserve(n_chars);
    for (size_t i = 0; i < n_chars; ++i) {
      const uint32_t cp = read_u32_le(raw_bytes.data() + i * 4);
      if (cp == 0) break;
      append_utf8_codepoint(out, cp);
    }
    return out;
  }
  if (descr.size() >= 2 && (descr[1] == 'S' || descr == "|u1" || descr == "u1")) {
    size_t len = raw_bytes.size();
    while (len > 0 && raw_bytes[len - 1] == 0) --len;
    return std::string(reinterpret_cast<const char*>(raw_bytes.data()), len);
  }
  throw std::runtime_error("Unsupported string dtype for scalar_utf8(): " + descr);
}

NpzArchive NpzArchive::load(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Failed to open .npz file: " + path.string());
  }
  const auto fsize = static_cast<size_t>(ifs.tellg());
  if (fsize < 22) {
    throw std::runtime_error("Truncated ZIP/NPZ archive (< 22 bytes): " + path.string());
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(fsize);
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(fsize))) {
    throw std::runtime_error("Failed to read .npz file: " + path.string());
  }

  // Locate ZIP End of Central Directory (PK\x05\x06)
  size_t eocd = std::string::npos;
  const size_t search_start = fsize > 65557 ? fsize - 65557 : 0;
  for (size_t i = fsize - 22; i >= search_start; --i) {
    if (buf[i] == 'P' && buf[i + 1] == 'K' && buf[i + 2] == 5 && buf[i + 3] == 6) {
      eocd = i;
      break;
    }
    if (i == 0) break;
  }
  if (eocd == std::string::npos) {
    throw std::runtime_error("Invalid ZIP/NPZ archive (missing EOCD): " + path.string());
  }

  uint64_t cd_size = read_u32_le(buf.data() + eocd + 12);
  uint64_t cd_offset = read_u32_le(buf.data() + eocd + 16);
  if (cd_offset == 0xFFFFFFFFu || cd_size == 0xFFFFFFFFu) {
    // ZIP64 EOCD locator sits 20 bytes before standard EOCD
    if (eocd < 20) throw std::runtime_error("Invalid ZIP64 locator");
    const size_t loc = eocd - 20;
    if (buf[loc] != 'P' || buf[loc + 1] != 'K' || buf[loc + 2] != 6 || buf[loc + 3] != 7) {
      throw std::runtime_error("Missing ZIP64 locator signature");
    }
    const uint64_t z64_off = read_u64_le(buf.data() + loc + 8);
    cd_size = read_u64_le(buf.data() + z64_off + 40);
    cd_offset = read_u64_le(buf.data() + z64_off + 48);
  }

  NpzArchive archive;
  size_t pos = static_cast<size_t>(cd_offset);
  const size_t cd_end = pos + static_cast<size_t>(cd_size);
  while (pos + 46 <= cd_end && pos + 46 <= fsize) {
    if (buf[pos] != 'P' || buf[pos + 1] != 'K' || buf[pos + 2] != 1 || buf[pos + 3] != 2) {
      break;
    }
    const uint16_t method = read_u16_le(buf.data() + pos + 10);
    uint64_t comp_size = read_u32_le(buf.data() + pos + 20);
    uint64_t uncomp_size = read_u32_le(buf.data() + pos + 24);
    const uint16_t name_len = read_u16_le(buf.data() + pos + 28);
    const uint16_t extra_len = read_u16_le(buf.data() + pos + 30);
    const uint16_t comment_len = read_u16_le(buf.data() + pos + 32);
    uint64_t local_off = read_u32_le(buf.data() + pos + 42);

    std::string entry_name(reinterpret_cast<const char*>(buf.data() + pos + 46), name_len);
    const uint8_t* extra = buf.data() + pos + 46 + name_len;
    if (comp_size == 0xFFFFFFFFu || uncomp_size == 0xFFFFFFFFu || local_off == 0xFFFFFFFFu) {
      size_t ep = 0;
      while (ep + 4 <= extra_len) {
        const uint16_t hid = read_u16_le(extra + ep);
        const uint16_t hsz = read_u16_le(extra + ep + 2);
        if (hid == 0x0001u) {
          size_t fp = ep + 4;
          if (uncomp_size == 0xFFFFFFFFu) { uncomp_size = read_u64_le(extra + fp); fp += 8; }
          if (comp_size == 0xFFFFFFFFu) { comp_size = read_u64_le(extra + fp); fp += 8; }
          if (local_off == 0xFFFFFFFFu) { local_off = read_u64_le(extra + fp); fp += 8; }
          break;
        }
        ep += 4 + hsz;
      }
    }
    pos += 46 + name_len + extra_len + comment_len;

    if (entry_name.size() < 4 || entry_name.substr(entry_name.size() - 4) != ".npy") {
      continue;
    }
    const std::string key = entry_name.substr(0, entry_name.size() - 4);
    const size_t lh = static_cast<size_t>(local_off);
    if (lh + 30 > fsize) throw std::runtime_error("Truncated ZIP local header");
    const uint16_t l_nlen = read_u16_le(buf.data() + lh + 26);
    const uint16_t l_elen = read_u16_le(buf.data() + lh + 28);
    const size_t data_off = lh + 30 + l_nlen + l_elen;
    if (data_off + comp_size > fsize) throw std::runtime_error("Truncated ZIP entry payload");

    if (method == 0) {
      archive.arrays_[key] = parse_npy_buffer(buf.data() + data_off, static_cast<size_t>(uncomp_size));
    } else if (method == 8) {
      auto inflated = inflate_raw_deflate(
          buf.data() + data_off, static_cast<size_t>(comp_size), static_cast<size_t>(uncomp_size));
      archive.arrays_[key] = parse_npy_buffer(inflated.data(), inflated.size());
    } else {
      throw std::runtime_error("Unsupported ZIP compression method " + std::to_string(method));
    }
  }
  return archive;
}

bool NpzArchive::contains(const std::string& name) const {
  return arrays_.find(name) != arrays_.end();
}

const NpyArray& NpzArchive::at(const std::string& name) const {
  auto it = arrays_.find(name);
  if (it == arrays_.end()) {
    throw std::runtime_error("Key not found in .npz archive: " + name);
  }
  return it->second;
}

std::vector<std::string> NpzArchive::keys() const {
  std::vector<std::string> out;
  out.reserve(arrays_.size());
  for (const auto& kv : arrays_) out.push_back(kv.first);
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace rwkv_duplex
