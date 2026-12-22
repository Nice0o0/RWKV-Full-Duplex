#include "speech/edge_tts.h"

#define DR_MP3_FLOAT_OUTPUT
#define DR_MP3_IMPLEMENTATION
#include "dr_mp3.h"

#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <openssl/ssl.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "advapi32.lib")
using SocketFd = SOCKET;
static constexpr SocketFd kInvalidSocket = INVALID_SOCKET;
static void close_socket_fd(SocketFd fd) {
  if (fd != INVALID_SOCKET) closesocket(fd);
}
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using SocketFd = int;
static constexpr SocketFd kInvalidSocket = -1;
static void close_socket_fd(SocketFd fd) {
  if (fd >= 0) close(fd);
}
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

namespace rwkv_duplex {

namespace {

constexpr const char* kEdgeHost = "speech.platform.bing.com";
constexpr int kEdgePort = 443;
constexpr const char* kTrustedClientToken = "6A5AA1D4EAFF4E9FB37E23D68491D6F4";
constexpr const char* kChromiumFullVersion = "143.0.3650.75";
constexpr const char* kChromiumMajorVersion = "143";
constexpr const char* kSecMsGecVersion = "2-143.0.3650.75";
constexpr int64_t kWinEpoch = 11644473600LL;

std::mutex g_clock_skew_mu;
double g_clock_skew_seconds = 0.0;

#ifdef _WIN32
struct WsaInit {
  WsaInit() {
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
  }
};
void ensure_net_init() { static WsaInit init; }
#else
void ensure_net_init() {}
#endif

// ---------------------------------------------------------------------------
// Microsoft Edge-TTS Sec-MS-GEC v2 (exact port of edge_tts/drm.py)
// ---------------------------------------------------------------------------

constexpr std::array<uint32_t, 8> kSha256Initial = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};
constexpr std::array<uint32_t, 8> kSha256State = {
    0xFD9FBEA2u, 0x91243CE7u, 0xBE499094u, 0xCD2E1E0Au,
    0x6C006F49u, 0x04BD35ABu, 0xFEB0A7E4u, 0x03EFFBD2u,
};
constexpr std::array<uint32_t, 14> kSha256Schedule = {
    0xEB24BF9Eu, 0x1558691Fu, 0xA0C09EE2u, 0x0CFA32BAu,
    0xA622EE8Cu, 0xD1DD9491u, 0xC0DD25A0u, 0xF9E70AB6u,
    0xF0C31573u, 0x7058CE4Eu, 0x7188E606u, 0x00E5AB33u,
    0xD258B060u, 0x72766564u,
};
constexpr std::array<uint32_t, 64> kSha256RoundConstants = {
    0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
    0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
    0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
    0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
    0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
    0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
    0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
    0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u,
};
constexpr uint32_t kSha256Adjustment = 0xC9DC06A7u;
constexpr uint32_t kSha256Sigma0Adjustment = 0x059C0B80u;
constexpr uint32_t kSha256Sigma1Adjustment = 0x000B92C0u;

constexpr std::array<std::pair<uint32_t, uint32_t>, 14> kCs64Coefficients = {{
    {0xE82E91B1u, 0xB32700D0u},
    {0x44DE24C6u, 0x88DFF51Du},
    {0x3BEB65BCu, 0x29514038u},
    {0xC89C5933u, 0xB328CBDFu},
    {0x8D1EC211u, 0xD405B4D5u},
    {0x314EF5D5u, 0x26E55F3Cu},
    {0xE92491B1u, 0x607801C6u},
    {0xF0A5B9D5u, 0x82B2C1FBu},
    {0x06064CF3u, 0xFA51A3DAu},
    {0xDA79FA60u, 0x207CC464u},
    {0xBED20560u, 0x3C3C74F3u},
    {0x89F9C9F8u, 0xD2D14B61u},
    {0x35FA38C6u, 0xBB04A2C1u},
    {0xCB49E3C6u, 0xC5626167u},
}};
constexpr uint32_t kCs64Factor = 0x82893933u;
constexpr uint32_t kCs64Adjustment0 = 0xF2F90B1Au;
constexpr uint32_t kCs64Adjustment1 = 0x0B1A0000u;

inline uint32_t rotr32(uint32_t x, unsigned r) { return (x >> r) | (x << (32u - r)); }
inline uint32_t rol16(uint32_t x) { return (x << 16u) | (x >> 16u); }
inline uint32_t sigma0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
inline uint32_t sigma1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
inline uint32_t big_sigma0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
inline uint32_t big_sigma1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }

void expand_sha256_schedule(std::array<uint32_t, 64>& w, int first_word = 16) {
  for (int i = first_word; i < 64; ++i) {
    w[i] = sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16];
  }
}

std::array<uint32_t, 8> sha256_rounds(
    const std::array<uint32_t, 8>& state,
    const std::array<uint32_t, 64>& w,
    int first_round = 0) {
  uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  for (int i = first_round; i < 64; ++i) {
    uint32_t k = (first_round == 14 && i == 14) ? kSha256Adjustment : kSha256RoundConstants[i];
    uint32_t t1 = h + big_sigma1(e) + (g ^ (e & (f ^ g))) + k + w[i];
    uint32_t t2 = big_sigma0(a) + ((a & b) | (c & (a | b)));
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  return {a, b, c, d, e, f, g, h};
}

std::array<uint32_t, 8> drm_sha256_init(const uint8_t* data7) {
  std::array<uint32_t, 64> w{};
  w[14] = (static_cast<uint32_t>(data7[0]) << 16) |
          (static_cast<uint32_t>(data7[1]) << 8) |
          static_cast<uint32_t>(data7[2]);
  w[15] = (static_cast<uint32_t>(data7[3]) << 24) |
          (static_cast<uint32_t>(data7[4]) << 16) |
          (static_cast<uint32_t>(data7[5]) << 8) |
          static_cast<uint32_t>(data7[6]);

  for (int i = 16; i < 30; ++i) {
    uint32_t val = kSha256Schedule[i - 16];
    if (i - 2 >= 14) {
      val += (i == 16) ? (sigma1(w[i - 2]) ^ kSha256Sigma1Adjustment) : sigma1(w[i - 2]);
    }
    if (i - 7 >= 14) {
      val += w[i - 7];
    }
    if (i - 15 >= 14) {
      val += (i == 29) ? (sigma0(w[i - 15]) ^ kSha256Sigma0Adjustment) : sigma0(w[i - 15]);
    }
    w[i] = val;
  }
  w[30] = sigma1(w[28]) + w[23] + sigma0(w[15]) + w[14] + kSha256Adjustment - kSha256RoundConstants[14];
  expand_sha256_schedule(w, 31);
  auto working = sha256_rounds(kSha256State, w, 14);
  std::array<uint32_t, 8> out{};
  for (int i = 0; i < 8; ++i) out[i] = kSha256Initial[i] + working[i];
  return out;
}

std::array<uint8_t, 32> drm_sha256_digest(const std::string& data) {
  const uint64_t length = 57ULL + data.size();
  std::vector<uint8_t> padded(data.begin() + 7, data.end());
  padded.push_back(0x80);
  size_t zeros = static_cast<size_t>((55ULL - (length % 64ULL) + 64ULL) % 64ULL);
  padded.insert(padded.end(), zeros, 0x00);
  uint64_t bit_len = length * 8ULL;
  for (int i = 7; i >= 0; --i) {
    padded.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFF));
  }

  auto state = drm_sha256_init(reinterpret_cast<const uint8_t*>(data.data()));
  for (size_t off = 0; off < padded.size(); off += 64) {
    std::array<uint32_t, 64> w{};
    for (int i = 0; i < 16; ++i) {
      size_t p = off + i * 4;
      w[i] = (static_cast<uint32_t>(padded[p]) << 24) |
             (static_cast<uint32_t>(padded[p + 1]) << 16) |
             (static_cast<uint32_t>(padded[p + 2]) << 8) |
             static_cast<uint32_t>(padded[p + 3]);
    }
    expand_sha256_schedule(w, 16);
    auto working = sha256_rounds(state, w, 0);
    for (int i = 0; i < 8; ++i) state[i] += working[i];
  }

  std::array<uint8_t, 32> digest{};
  for (int i = 0; i < 8; ++i) {
    digest[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFF);
    digest[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFF);
    digest[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFF);
    digest[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFF);
  }
  return digest;
}

std::pair<uint32_t, uint32_t> drm_cs64_digest(
    const std::string& data, const std::array<uint8_t, 32>& digest) {
  auto rd_le32 = [](const uint8_t* p) -> uint32_t {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
  };
  uint32_t key_a = rd_le32(digest.data()) | 1u;
  uint32_t key_b = rd_le32(digest.data() + 4) | 1u;
  uint32_t factors[2] = {key_a * kCs64Factor, key_b * kCs64Factor};

  std::vector<uint32_t> terms;
  std::vector<uint32_t> offsets;
  terms.reserve(32);
  offsets.reserve(32);
  for (size_t i = 0; i < kCs64Coefficients.size(); ++i) {
    terms.push_back(kCs64Coefficients[i].first * factors[i % 2]);
    offsets.push_back(kCs64Coefficients[i].second);
  }

  std::vector<uint8_t> prefixed;
  prefixed.reserve(1 + data.size() + 8);
  prefixed.push_back(0x00);
  prefixed.insert(prefixed.end(), data.begin(), data.end());
  while (prefixed.size() % 4 != 0) prefixed.push_back(0x00);
  std::vector<uint32_t> words;
  for (size_t i = 0; i < prefixed.size(); i += 4) {
    words.push_back(rd_le32(prefixed.data() + i));
  }
  if (words.size() % 2 != 0) words.push_back(0u);

  for (size_t i = 0; i < words.size(); ++i) {
    uint32_t word = words[i];
    uint32_t term = word * ((i % 2 == 0) ? key_a : key_b);
    uint32_t offset = rol16(word) * ((i % 2 == 0) ? 0xEF0569FBu : 0xC31713DBu);
    if (i == 0) {
      term += kCs64Adjustment0 * factors[0];
      offset += kCs64Adjustment1;
    }
    terms.push_back(term);
    offsets.push_back(offset);
  }

  uint32_t swap_acc = 0, swap_last = 0, state = 0, acc = 0;
  for (size_t i = 0; i < terms.size(); i += 2) {
    uint32_t x = terms[i];
    uint32_t y = terms[i + 1];
    uint32_t t = rol16(offsets[i] + x);
    uint32_t q = t * 0x76F50F34u;
    swap_acc += (rol16(q) * 0xC3EFEA97u + q);

    t = rol16(offsets[i + 1] + y);
    q = t * 0x1881CE3Cu;
    swap_last = (rol16(q) * 0x35BD1EC9u + q);
    swap_acc += swap_last;

    state = state * key_a + x;
    state = rol16(state) * 0xCF98B111u;
    state = rol16(state) * 0x87085B9Fu;
    state = rol16(state) * 0x12CEB96Du;
    state = rol16(state) * 0x257E1D83u;
    acc += state;

    t = state * key_b + y;
    t = rol16(t) * 0xA27416F5u;
    t = rol16(t) * 0xD38396FFu;
    state = rol16(rol16(t) * 0x7C932B89u) * 0xBFA49F69u;
    acc += state;
  }
  return {swap_last ^ state, swap_acc ^ acc};
}

std::string hex_upper(const uint8_t* data, size_t len) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.resize(len * 2);
  for (size_t i = 0; i < len; ++i) {
    out[i * 2] = kHex[(data[i] >> 4) & 0xF];
    out[i * 2 + 1] = kHex[data[i] & 0xF];
  }
  return out;
}

std::string random_hex(size_t num_bytes, bool upper) {
  std::vector<uint8_t> buf(num_bytes);
  RAND_bytes(buf.data(), static_cast<int>(num_bytes));
  const char* lut = upper ? "0123456789ABCDEF" : "0123456789abcdef";
  std::string out;
  out.resize(num_bytes * 2);
  for (size_t i = 0; i < num_bytes; ++i) {
    out[i * 2] = lut[(buf[i] >> 4) & 0xF];
    out[i * 2 + 1] = lut[buf[i] & 0xF];
  }
  return out;
}

std::string base64_encode(const uint8_t* data, size_t len) {
  std::string out(((len + 2) / 3) * 4, '\0');
  int written = EVP_EncodeBlock(reinterpret_cast<unsigned char*>(out.data()), data, static_cast<int>(len));
  out.resize(std::max(0, written));
  return out;
}

std::string js_utc_date_string() {
  std::time_t now = std::time(nullptr);
  std::tm gmt{};
#ifdef _WIN32
  gmtime_s(&gmt, &now);
#else
  gmtime_r(&now, &gmt);
#endif
  char buf[128];
  std::strftime(buf, sizeof(buf), "%a %b %d %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)", &gmt);
  return std::string(buf);
}

std::string xml_escape(const std::string& text) {
  std::string out;
  out.reserve(text.size() + 16);
  for (unsigned char c : text) {
    // Strip control chars incompatible with Edge SSML (keep \t, \n, \r)
    if (c < 0x20 && c != '\t' && c != '\n' && c != '\r') continue;
    switch (c) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&apos;"; break;
      default: out.push_back(static_cast<char>(c)); break;
    }
  }
  return out;
}

std::optional<double> parse_http_date_utc(const std::string& date_str) {
  // Format: "Sat, 19 Dec 2026 14:30:05 GMT"
  static const char* kMonths[12] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
  char mon_str[8] = {};
  int day = 0, year = 0, hh = 0, mm = 0, ss = 0;
  auto comma = date_str.find(',');
  const char* p = (comma != std::string::npos) ? (date_str.c_str() + comma + 1) : date_str.c_str();
  if (std::sscanf(p, " %d %3s %d %d:%d:%d", &day, mon_str, &year, &hh, &mm, &ss) != 6) {
    return std::nullopt;
  }
  int month = -1;
  for (int i = 0; i < 12; ++i) {
    if (std::strncmp(mon_str, kMonths[i], 3) == 0) {
      month = i;
      break;
    }
  }
  if (month < 0) return std::nullopt;
  std::tm t{};
  t.tm_mday = day;
  t.tm_mon = month;
  t.tm_year = year - 1900;
  t.tm_hour = hh;
  t.tm_min = mm;
  t.tm_sec = ss;
#ifdef _WIN32
  std::time_t epoch = _mkgmtime(&t);
#else
  std::time_t epoch = timegm(&t);
#endif
  if (epoch < 0) return std::nullopt;
  return static_cast<double>(epoch);
}

struct HostPort {
  std::string host;
  int port = 0;
};

std::optional<HostPort> parse_proxy_host_port(std::string raw) {
  auto trim = [](std::string& s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '/')) s.pop_back();
  };
  trim(raw);
  if (raw.empty()) return std::nullopt;
  // Handle Windows multi-protocol proxy string: "http=127.0.0.1:7890;https=127.0.0.1:7890"
  if (raw.find('=') != std::string::npos) {
    std::stringstream ss(raw);
    std::string part;
    std::string chosen;
    while (std::getline(ss, part, ';')) {
      auto eq = part.find('=');
      if (eq == std::string::npos) continue;
      std::string k = part.substr(0, eq);
      std::string v = part.substr(eq + 1);
      if (k == "https" || k == "http") {
        chosen = v;
        if (k == "https") break;
      }
    }
    raw = chosen;
    trim(raw);
    if (raw.empty()) return std::nullopt;
  }
  auto scheme = raw.find("://");
  if (scheme != std::string::npos) {
    std::string proto = raw.substr(0, scheme);
    if (proto.find("socks") != std::string::npos) return std::nullopt;  // HTTP CONNECT proxy only
    raw = raw.substr(scheme + 3);
  }
  auto slash = raw.find('/');
  if (slash != std::string::npos) raw = raw.substr(0, slash);
  auto at = raw.rfind('@');
  if (at != std::string::npos) raw = raw.substr(at + 1);
  auto colon = raw.rfind(':');
  if (colon == std::string::npos) return std::nullopt;
  HostPort hp;
  hp.host = raw.substr(0, colon);
  try {
    hp.port = std::stoi(raw.substr(colon + 1));
  } catch (...) {
    return std::nullopt;
  }
  if (hp.host.empty() || hp.port <= 0 || hp.port > 65535) return std::nullopt;
  return hp;
}

bool set_socket_nonblocking(SocketFd fd, bool nonblocking) {
#ifdef _WIN32
  u_long mode = nonblocking ? 1UL : 0UL;
  return ioctlsocket(fd, FIONBIO, &mode) == 0;
#else
  int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0) return false;
  if (nonblocking) {
    flags |= O_NONBLOCK;
  } else {
    flags &= ~O_NONBLOCK;
  }
  return fcntl(fd, F_SETFL, flags) == 0;
#endif
}

void set_socket_timeouts_and_nodelay(SocketFd fd, int timeout_ms) {
  int nodelay = 1;
#ifdef _WIN32
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
  DWORD tv = static_cast<DWORD>(timeout_ms);
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

int poll_socket_events(SocketFd fd, bool want_write, int timeout_ms, short* out_revents = nullptr) {
#ifdef _WIN32
  WSAPOLLFD pfd{};
  pfd.fd = fd;
  pfd.events = want_write ? POLLWRNORM : POLLRDNORM;
  int r = WSAPoll(&pfd, 1, timeout_ms);
  if (out_revents) *out_revents = pfd.revents;
  return r;
#else
  pollfd pfd{};
  pfd.fd = fd;
  pfd.events = want_write ? POLLOUT : POLLIN;
  int r = poll(&pfd, 1, timeout_ms);
  if (out_revents) *out_revents = pfd.revents;
  return r;
#endif
}

bool wait_socket_readable(SocketFd fd, int timeout_ms) {
  short rev = 0;
  int r = poll_socket_events(fd, false, timeout_ms, &rev);
#ifdef _WIN32
  return r > 0 && (rev & (POLLRDNORM | POLLHUP | POLLERR));
#else
  return r > 0;
#endif
}

SocketFd tcp_connect(
    const std::string& host, int port, int timeout_ms, const std::atomic<bool>& cancel_flag) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  std::string port_s = std::to_string(port);
  if (getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
    return kInvalidSocket;
  }

  // Prefer IPv4 first so loopback proxies like localhost:7890 never stall on IPv6 ::1 refusal
  std::vector<addrinfo*> ordered;
  for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
    if (rp->ai_family == AF_INET) ordered.push_back(rp);
  }
  for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
    if (rp->ai_family != AF_INET) ordered.push_back(rp);
  }

  SocketFd fd = kInvalidSocket;
  for (addrinfo* rp : ordered) {
    if (cancel_flag.load()) break;
    fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (fd == kInvalidSocket) continue;

    set_socket_nonblocking(fd, true);
    int rc = connect(fd, rp->ai_addr, static_cast<int>(rp->ai_addrlen));
    bool connected = (rc == 0);
    if (!connected) {
#ifdef _WIN32
      int err = WSAGetLastError();
      bool in_progress = (err == WSAEWOULDBLOCK || err == WSAEINPROGRESS);
#else
      bool in_progress = (errno == EINPROGRESS);
#endif
      if (in_progress) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (!cancel_flag.load()) {
          auto now = std::chrono::steady_clock::now();
          if (now >= deadline) break;
          int rem = static_cast<int>(
              std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
          short rev = 0;
          int pr = poll_socket_events(fd, true, std::min(50, std::max(1, rem)), &rev);
          if (pr < 0) break;
          if (pr == 0) continue;
          int so_err = 0;
          socklen_t so_len = sizeof(so_err);
          getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &so_len);
          if (so_err == 0 && !(rev & (POLLERR | POLLHUP | POLLNVAL))) {
            connected = true;
          }
          break;
        }
      }
    }

    if (connected) {
      set_socket_nonblocking(fd, false);
      // Keep fast connect timeout separate from post-connect socket I/O timeout (8s) so blocking
      // SSL_read never spuriously fails during legitimate TLS/synthesis waits.
      set_socket_timeouts_and_nodelay(fd, std::max(timeout_ms, 8000));
      break;
    }
    close_socket_fd(fd);
    fd = kInvalidSocket;
  }
  freeaddrinfo(res);
  return fd;
}

bool send_all_raw(SocketFd fd, const void* data, size_t len) {
  const char* p = static_cast<const char*>(data);
  size_t sent = 0;
  while (sent < len) {
    int n = static_cast<int>(send(fd, p + sent, static_cast<int>(len - sent), 0));
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool recv_http_headers_raw(
    SocketFd fd, std::string& out_headers, const std::atomic<bool>& cancel_flag, int timeout_ms) {
  out_headers.clear();
  char ch = 0;
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (out_headers.size() < 16384) {
    if (cancel_flag.load()) return false;
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return false;
    int rem = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    if (!wait_socket_readable(fd, std::min(50, std::max(1, rem)))) continue;
    int n = static_cast<int>(recv(fd, &ch, 1, 0));
    if (n <= 0) return false;
    out_headers.push_back(ch);
    if (out_headers.size() >= 4 &&
        out_headers.compare(out_headers.size() - 4, 4, "\r\n\r\n") == 0) {
      return true;
    }
  }
  return false;
}

bool ssl_connect_timed(SSL* ssl, SocketFd fd, const std::atomic<bool>& cancel_flag, int timeout_ms) {
  set_socket_nonblocking(fd, true);
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  bool ok = false;
  while (!cancel_flag.load()) {
    int rc = SSL_connect(ssl);
    if (rc == 1) {
      ok = true;
      break;
    }
    int err = SSL_get_error(ssl, rc);
    if (err != SSL_ERROR_WANT_READ && err != SSL_ERROR_WANT_WRITE) {
      break;
    }
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) break;
    int rem = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    short rev = 0;
    int pr = poll_socket_events(
        fd, err == SSL_ERROR_WANT_WRITE, std::min(50, std::max(1, rem)), &rev);
    if (pr < 0 || (pr > 0 && (rev & (POLLERR | POLLNVAL)))) {
      break;
    }
  }
  set_socket_nonblocking(fd, false);
  return ok;
}

bool ssl_write_all(SSL* ssl, const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t sent = 0;
  while (sent < len) {
    int n = SSL_write(ssl, p + sent, static_cast<int>(len - sent));
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool ssl_read_exact(
    SSL* ssl, SocketFd fd, uint8_t* dst, size_t len, const std::atomic<bool>& cancel_flag,
    int max_wait_ms) {
  size_t got = 0;
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_wait_ms);
  while (got < len) {
    if (cancel_flag.load()) return false;
    if (SSL_pending(ssl) == 0) {
      auto now = std::chrono::steady_clock::now();
      if (now >= deadline) return false;
      int rem = static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
      if (!wait_socket_readable(fd, std::min(50, std::max(1, rem)))) {
        continue;
      }
    }
    int n = SSL_read(ssl, dst + got, static_cast<int>(len - got));
    if (n <= 0) return false;
    got += static_cast<size_t>(n);
  }
  return true;
}

bool ws_send_frame(SSL* ssl, uint8_t opcode, const uint8_t* payload, size_t len) {
  std::vector<uint8_t> frame;
  frame.reserve(len + 14);
  frame.push_back(static_cast<uint8_t>(0x80 | (opcode & 0x0F)));  // FIN=1
  if (len <= 125) {
    frame.push_back(static_cast<uint8_t>(0x80 | len));  // MASK=1
  } else if (len <= 65535) {
    frame.push_back(static_cast<uint8_t>(0x80 | 126));
    frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
    frame.push_back(static_cast<uint8_t>(len & 0xFF));
  } else {
    frame.push_back(static_cast<uint8_t>(0x80 | 127));
    for (int i = 7; i >= 0; --i) {
      frame.push_back(static_cast<uint8_t>((static_cast<uint64_t>(len) >> (i * 8)) & 0xFF));
    }
  }
  uint8_t mask[4];
  RAND_bytes(mask, 4);
  frame.insert(frame.end(), mask, mask + 4);
  size_t start = frame.size();
  frame.resize(start + len);
  for (size_t i = 0; i < len; ++i) {
    frame[start + i] = payload[i] ^ mask[i & 3];
  }
  return ssl_write_all(ssl, frame.data(), frame.size());
}

bool ws_send_text(SSL* ssl, const std::string& text) {
  return ws_send_frame(ssl, 0x1, reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

struct WsMessage {
  uint8_t opcode = 0;  // 1=text, 2=binary, 8=close
  std::vector<uint8_t> payload;
};

bool ws_recv_one_frame(
    SSL* ssl,
    SocketFd fd,
    uint8_t& out_op,
    bool& out_fin,
    std::vector<uint8_t>& out_chunk,
    const std::atomic<bool>& cancel_flag,
    int timeout_ms) {
  uint8_t hdr[2];
  if (!ssl_read_exact(ssl, fd, hdr, 2, cancel_flag, timeout_ms)) return false;
  out_fin = (hdr[0] & 0x80) != 0;
  out_op = hdr[0] & 0x0F;
  bool masked = (hdr[1] & 0x80) != 0;
  uint64_t plen = hdr[1] & 0x7F;
  if (plen == 126) {
    uint8_t ext[2];
    if (!ssl_read_exact(ssl, fd, ext, 2, cancel_flag, timeout_ms)) return false;
    plen = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
  } else if (plen == 127) {
    uint8_t ext[8];
    if (!ssl_read_exact(ssl, fd, ext, 8, cancel_flag, timeout_ms)) return false;
    plen = 0;
    for (int i = 0; i < 8; ++i) plen = (plen << 8) | ext[i];
  }
  uint8_t mask[4] = {};
  if (masked) {
    if (!ssl_read_exact(ssl, fd, mask, 4, cancel_flag, timeout_ms)) return false;
  }
  if (plen > 32ULL * 1024ULL * 1024ULL) return false;
  out_chunk.resize(static_cast<size_t>(plen));
  if (plen > 0) {
    if (!ssl_read_exact(ssl, fd, out_chunk.data(), static_cast<size_t>(plen), cancel_flag, timeout_ms)) {
      return false;
    }
    if (masked) {
      for (size_t i = 0; i < out_chunk.size(); ++i) out_chunk[i] ^= mask[i & 3];
    }
  }
  return true;
}

bool ws_recv_message(
    SSL* ssl, SocketFd fd, WsMessage& out, const std::atomic<bool>& cancel_flag, int timeout_ms) {
  out.opcode = 0;
  out.payload.clear();
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (true) {
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return false;
    int rem = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    uint8_t op = 0;
    bool fin = false;
    std::vector<uint8_t> chunk;
    if (!ws_recv_one_frame(ssl, fd, op, fin, chunk, cancel_flag, std::max(1, rem))) {
      return false;
    }
    if (op == 0x9) {  // PING -> PONG
      ws_send_frame(ssl, 0xA, chunk.data(), chunk.size());
      continue;
    }
    if (op == 0xA) {  // PONG -> ignore
      continue;
    }
    if (op == 0x8) {  // CLOSE
      out.opcode = 0x8;
      out.payload = std::move(chunk);
      return true;
    }
    if (op != 0x0) {
      out.opcode = op;
    }
    out.payload.insert(out.payload.end(), chunk.begin(), chunk.end());
    if (fin) return true;
  }
}

void decode_streaming_mp3(
    drmp3dec& dec,
    std::vector<uint8_t>& mp3_buf,
    bool flush_all,
    const std::function<void(const AudioChunk&)>& on_chunk,
    bool& emitted_any) {
  std::vector<float> pcm_accum;
  int sample_rate = 24000;
  float frame_pcm[DRMP3_MAX_SAMPLES_PER_FRAME];
  // 288B = 2 full 48kbps/24kHz MP3 frames of lookahead reserve -> decodes immediately on the first 720B packet!
  const size_t keep_reserve = flush_all ? 0 : 288;

  size_t pos = 0;
  while (mp3_buf.size() - pos > keep_reserve) {
    drmp3dec_frame_info info{};
    int samples = drmp3dec_decode_frame(
        &dec,
        mp3_buf.data() + pos,
        static_cast<int>(mp3_buf.size() - pos),
        frame_pcm,
        &info);
    if (info.frame_bytes <= 0) {
      break;
    }
    pos += static_cast<size_t>(info.frame_bytes);
    if (samples > 0) {
      sample_rate = info.sample_rate > 0 ? info.sample_rate : 24000;
      if (info.channels <= 1) {
        pcm_accum.insert(pcm_accum.end(), frame_pcm, frame_pcm + samples);
      } else {
        for (int i = 0; i < samples; ++i) {
          float s = 0.0f;
          for (int c = 0; c < info.channels; ++c) s += frame_pcm[i * info.channels + c];
          pcm_accum.push_back(s / static_cast<float>(info.channels));
        }
      }
    }
  }
  if (pos > 0) {
    mp3_buf.erase(mp3_buf.begin(), mp3_buf.begin() + static_cast<std::ptrdiff_t>(pos));
  }
  if (!pcm_accum.empty()) {
    emitted_any = true;
    on_chunk(AudioChunk{std::move(pcm_accum), sample_rate});
  }
}

bool contains_cjk(const std::string& text) {
  for (size_t i = 0; i + 2 < text.size(); ++i) {
    unsigned char b0 = static_cast<unsigned char>(text[i]);
    if (b0 >= 0xE4 && b0 <= 0xE9) return true;
  }
  return false;
}

bool contains_japanese_kana(const std::string& text) {
  // Hiragana U+3040..U+309F (E3 81 80 .. E3 82 9F), Katakana U+30A0..U+30FF (E3 82 A0 .. E3 83 BF)
  for (size_t i = 0; i + 2 < text.size(); ++i) {
    unsigned char b0 = static_cast<unsigned char>(text[i]);
    unsigned char b1 = static_cast<unsigned char>(text[i + 1]);
    if (b0 == 0xE3 && (b1 == 0x81 || b1 == 0x82 || b1 == 0x83)) return true;
  }
  return false;
}

bool contains_korean_hangul(const std::string& text) {
  // Hangul Syllables U+AC00..U+D7AF (EA B0 80 .. ED 9E AF)
  for (size_t i = 0; i + 2 < text.size(); ++i) {
    unsigned char b0 = static_cast<unsigned char>(text[i]);
    if (b0 >= 0xEA && b0 <= 0xED) return true;
  }
  return false;
}

bool contains_cantonese_markers(const std::string& text) {
  static constexpr std::array<const char*, 12> kYue = {
      "嘅", "咗", "喺", "咁", "唔", "係", "啲", "佢", "畀", "冇", "咩", "乜",
  };
  for (const char* m : kYue) {
    if (text.find(m) != std::string::npos) return true;
  }
  return false;
}

}  // namespace

std::string EdgeTtsBackend::generate_sec_ms_gec_v2(std::optional<double> unix_timestamp) {
  double ts = 0.0;
  if (unix_timestamp.has_value()) {
    ts = *unix_timestamp;
  } else {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    double sys_s = std::chrono::duration<double>(now).count();
    std::lock_guard<std::mutex> lock(g_clock_skew_mu);
    ts = sys_s + g_clock_skew_seconds;
  }
  double ticks = ts + static_cast<double>(kWinEpoch);
  ticks -= std::fmod(ticks, 300.0);
  if (ticks < 0.0) ticks = 0.0;
  int64_t ticks_100ns = static_cast<int64_t>(std::llround(ticks)) * 10000000LL;
  std::string str_to_hash = std::to_string(ticks_100ns) + kTrustedClientToken;

  auto digest = drm_sha256_digest(str_to_hash);
  auto [cs0, cs1] = drm_cs64_digest(str_to_hash, digest);
  uint8_t cs_bytes[8] = {
      static_cast<uint8_t>(cs0 & 0xFF),
      static_cast<uint8_t>((cs0 >> 8) & 0xFF),
      static_cast<uint8_t>((cs0 >> 16) & 0xFF),
      static_cast<uint8_t>((cs0 >> 24) & 0xFF),
      static_cast<uint8_t>(cs1 & 0xFF),
      static_cast<uint8_t>((cs1 >> 8) & 0xFF),
      static_cast<uint8_t>((cs1 >> 16) & 0xFF),
      static_cast<uint8_t>((cs1 >> 24) & 0xFF),
  };
  return hex_upper(cs_bytes, 8) + "-" + hex_upper(digest.data(), 32);
}

std::string EdgeTtsBackend::detect_system_proxy() {
  for (const char* env_name : {"HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY"}) {
    if (const char* val = std::getenv(env_name); val != nullptr && val[0] != '\0') {
      if (parse_proxy_host_port(val).has_value()) {
        return std::string(val);
      }
    }
  }
#ifdef _WIN32
  DWORD enabled = 0;
  DWORD sz = sizeof(enabled);
  if (RegGetValueA(HKEY_CURRENT_USER,
                   "Software\\Microsoft\\Windows\\CurrentVersion\\Internet Settings",
                   "ProxyEnable",
                   RRF_RT_REG_DWORD,
                   nullptr,
                   &enabled,
                   &sz) == ERROR_SUCCESS &&
      enabled != 0) {
    char buf[512] = {};
    DWORD bsz = sizeof(buf);
    if (RegGetValueA(HKEY_CURRENT_USER,
                     "Software\\Microsoft\\Windows\\CurrentVersion\\Internet Settings",
                     "ProxyServer",
                     RRF_RT_REG_SZ,
                     nullptr,
                     buf,
                     &bsz) == ERROR_SUCCESS &&
        buf[0] != '\0') {
      if (parse_proxy_host_port(buf).has_value()) {
        return std::string(buf);
      }
    }
  }
#endif
  return {};
}

struct WsConn {
  SocketFd fd = kInvalidSocket;
  SSL_CTX* ctx = nullptr;
  SSL* ssl = nullptr;
  std::chrono::steady_clock::time_point last_used{};
  std::chrono::steady_clock::time_point last_ping{};

  WsConn() = default;
  WsConn(const WsConn&) = delete;
  WsConn& operator=(const WsConn&) = delete;

  WsConn(WsConn&& o) noexcept
      : fd(o.fd), ctx(o.ctx), ssl(o.ssl), last_used(o.last_used), last_ping(o.last_ping) {
    o.fd = kInvalidSocket;
    o.ctx = nullptr;
    o.ssl = nullptr;
  }

  WsConn& operator=(WsConn&& o) noexcept {
    if (this != &o) {
      close(false);
      fd = o.fd;
      ctx = o.ctx;
      ssl = o.ssl;
      last_used = o.last_used;
      last_ping = o.last_ping;
      o.fd = kInvalidSocket;
      o.ctx = nullptr;
      o.ssl = nullptr;
    }
    return *this;
  }

  ~WsConn() { close(false); }

  bool valid() const { return fd != kInvalidSocket && ssl != nullptr; }

  void close(bool graceful_ssl_shutdown) {
    if (ssl) {
      if (graceful_ssl_shutdown) {
        // Best-effort non-blocking close_notify so teardown never stalls on dead peers
        if (fd != kInvalidSocket) set_socket_nonblocking(fd, true);
        SSL_shutdown(ssl);
      }
      SSL_free(ssl);
      ssl = nullptr;
    }
    if (ctx) {
      SSL_CTX_free(ctx);
      ctx = nullptr;
    }
    if (fd != kInvalidSocket) {
      close_socket_fd(fd);
      fd = kInvalidSocket;
    }
  }
};

// Non-blocking pre-send liveness probe:
// - Verifies idle age < 25s (Microsoft Edge-TTS hard-closes idle sockets around ~30s)
// - Runs 0ms WSAPoll/poll + non-blocking SSL_peek to detect peer FIN/RST/CLOSE instantly
//   while properly letting OpenSSL consume TLS 1.3 post-handshake NewSessionTicket records.
bool check_conn_healthy(WsConn& c, const std::atomic<bool>& cancel_flag) {
  if (!c.valid()) return false;
  auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - c.last_used)
                    .count();
  if (idle_s >= 25) return false;

  for (int iter = 0; iter < 4; ++iter) {
    if (cancel_flag.load()) return false;
    if (SSL_pending(c.ssl) == 0) {
      short rev = 0;
      int r = poll_socket_events(c.fd, false, 0, &rev);
      if (r < 0) return false;
      if (r == 0) return true;  // Clean idle socket: no FIN, no error, no stray bytes
      if (rev & (POLLHUP | POLLERR | POLLNVAL)) return false;
    }

    // Readable bytes on an idle socket: could be TLS 1.3 NewSessionTicket, server PING, CLOSE, or FIN/EOF
    set_socket_nonblocking(c.fd, true);
    uint8_t peek_b = 0;
    int n = SSL_peek(c.ssl, &peek_b, 1);
    int ssl_err = (n <= 0) ? SSL_get_error(c.ssl, n) : SSL_ERROR_NONE;
    set_socket_nonblocking(c.fd, false);

    if (n < 0 && (ssl_err == SSL_ERROR_WANT_READ || ssl_err == SSL_ERROR_WANT_WRITE)) {
      // OpenSSL processed a non-application TLS record (e.g. TLS 1.3 NewSessionTicket)
      return true;
    }
    if (n <= 0) {
      // Peer sent TLS close_notify, TCP FIN, or fatal SSL/socket error
      return false;
    }

    const uint8_t opcode = peek_b & 0x0F;
    if (opcode == 0x8) {
      return false;  // Peer sent WebSocket CLOSE frame
    }
    if (opcode == 0x9 || opcode == 0xA) {
      uint8_t op = 0;
      bool fin = false;
      std::vector<uint8_t> payload;
      if (!ws_recv_one_frame(c.ssl, c.fd, op, fin, payload, cancel_flag, 300)) {
        return false;
      }
      if (op == 0x9) {
        if (!ws_send_frame(c.ssl, 0xA, payload.data(), payload.size())) return false;
      }
      continue;
    }
    // Unexpected application frame on an idle socket -> discard to avoid stream corruption
    return false;
  }
  return false;
}

bool open_fresh_conn(
    WsConn& out,
    const std::string& proxy_url,
    const std::atomic<bool>& cancel_flag,
    const std::string& label) {
  out.close(false);
  if (cancel_flag.load()) return false;

  const auto proxy = parse_proxy_host_port(proxy_url);
  bool via_proxy = false;
  SocketFd nfd = kInvalidSocket;
  if (proxy.has_value()) {
    nfd = tcp_connect(proxy->host, proxy->port, 2500, cancel_flag);
    if (nfd != kInvalidSocket) {
      via_proxy = true;
    } else if (!cancel_flag.load()) {
      nfd = tcp_connect(kEdgeHost, kEdgePort, 4000, cancel_flag);
    }
  } else {
    nfd = tcp_connect(kEdgeHost, kEdgePort, 4000, cancel_flag);
  }
  if (nfd == kInvalidSocket) {
    if (!cancel_flag.load()) {
      std::cerr << "[EdgeTTS] TCP connect failed (" << label << ")\n";
    }
    return false;
  }

  if (via_proxy) {
    std::string connect_req =
        "CONNECT " + std::string(kEdgeHost) + ":" + std::to_string(kEdgePort) + " HTTP/1.1\r\n"
        "Host: " + std::string(kEdgeHost) + ":" + std::to_string(kEdgePort) + "\r\n"
        "Proxy-Connection: Keep-Alive\r\n\r\n";
    std::string proxy_resp;
    if (!send_all_raw(nfd, connect_req.data(), connect_req.size()) ||
        !recv_http_headers_raw(nfd, proxy_resp, cancel_flag, 3500) ||
        proxy_resp.find(" 200 ") == std::string::npos) {
      if (!cancel_flag.load()) {
        std::cerr << "[EdgeTTS] Proxy CONNECT failed: "
                  << proxy_resp.substr(0, proxy_resp.find("\r\n")) << "\n";
      }
      close_socket_fd(nfd);
      return false;
    }
  }

  SSL_CTX* nctx = SSL_CTX_new(TLS_client_method());
  if (!nctx) {
    close_socket_fd(nfd);
    return false;
  }
  SSL_CTX_set_default_verify_paths(nctx);
  SSL* nssl = SSL_new(nctx);
  SSL_set_fd(nssl, static_cast<int>(nfd));
  SSL_set_tlsext_host_name(nssl, kEdgeHost);

  if (!ssl_connect_timed(nssl, nfd, cancel_flag, 5000)) {
    if (!cancel_flag.load()) {
      std::cerr << "[EdgeTTS] SSL_connect failed (" << label << ")\n";
    }
    SSL_free(nssl);
    SSL_CTX_free(nctx);
    close_socket_fd(nfd);
    return false;
  }

  uint8_t ws_key_raw[16];
  RAND_bytes(ws_key_raw, 16);
  const std::string ws_key = base64_encode(ws_key_raw, 16);
  const std::string conn_id = random_hex(16, false);
  const std::string gec = EdgeTtsBackend::generate_sec_ms_gec_v2();
  const std::string muid = random_hex(16, true);

  std::ostringstream req;
  req << "GET /consumer/speech/synthesize/readaloud/edge/v1?TrustedClientToken=" << kTrustedClientToken
      << "&ConnectionId=" << conn_id
      << "&Sec-MS-GEC=" << gec
      << "&Sec-MS-GEC-Version=" << kSecMsGecVersion
      << " HTTP/1.1\r\n"
      << "Host: " << kEdgeHost << "\r\n"
      << "Upgrade: websocket\r\n"
      << "Connection: Upgrade\r\n"
      << "Sec-WebSocket-Key: " << ws_key << "\r\n"
      << "Sec-WebSocket-Version: 13\r\n"
      << "Pragma: no-cache\r\n"
      << "Cache-Control: no-cache\r\n"
      << "Origin: chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold\r\n"
      << "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
         "(KHTML, like Gecko) Chrome/" << kChromiumMajorVersion << ".0.0.0 Safari/537.36 "
         "Edg/" << kChromiumMajorVersion << ".0.0.0\r\n"
      << "Accept-Language: en-US,en;q=0.9\r\n"
      << "Cookie: muid=" << muid << ";\r\n\r\n";

  std::string req_str = req.str();
  if (!ssl_write_all(nssl, req_str.data(), req_str.size())) {
    SSL_free(nssl);
    SSL_CTX_free(nctx);
    close_socket_fd(nfd);
    return false;
  }

  std::string resp_hdr;
  bool hdr_ok = false;
  auto ws_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
  while (resp_hdr.size() < 16384) {
    auto now = std::chrono::steady_clock::now();
    if (now >= ws_deadline) break;
    int rem = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(ws_deadline - now).count());
    uint8_t ch = 0;
    if (!ssl_read_exact(nssl, nfd, &ch, 1, cancel_flag, std::max(1, rem))) break;
    resp_hdr.push_back(static_cast<char>(ch));
    if (resp_hdr.size() >= 4 &&
        resp_hdr.compare(resp_hdr.size() - 4, 4, "\r\n\r\n") == 0) {
      hdr_ok = true;
      break;
    }
  }

  if (!hdr_ok || resp_hdr.find(" 101 ") == std::string::npos) {
    if (hdr_ok && resp_hdr.find(" 403 ") != std::string::npos) {
      auto date_pos = resp_hdr.find("Date:");
      if (date_pos == std::string::npos) date_pos = resp_hdr.find("date:");
      if (date_pos != std::string::npos) {
        auto line_end = resp_hdr.find("\r\n", date_pos);
        std::string date_val = resp_hdr.substr(date_pos + 5, line_end - (date_pos + 5));
        if (auto srv_ts = parse_http_date_utc(date_val); srv_ts.has_value()) {
          double local_ts = std::chrono::duration<double>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();
          std::lock_guard<std::mutex> lock(g_clock_skew_mu);
          g_clock_skew_seconds = *srv_ts - local_ts;
        }
      }
    }
    if (!cancel_flag.load()) {
      std::cerr << "[EdgeTTS] WS upgrade failed (" << label << "): "
                << (hdr_ok ? resp_hdr.substr(0, resp_hdr.find("\r\n")) : "timeout") << "\n";
    }
    SSL_free(nssl);
    SSL_CTX_free(nctx);
    close_socket_fd(nfd);
    return false;
  }

  const std::string cfg_msg =
      "X-Timestamp:" + js_utc_date_string() + "\r\n"
      "Content-Type:application/json; charset=utf-8\r\n"
      "Path:speech.config\r\n\r\n"
      "{\"context\":{\"synthesis\":{\"audio\":{\"metadataoptions\":{"
      "\"sentenceBoundaryEnabled\":\"false\",\"wordBoundaryEnabled\":\"false\"},"
      "\"outputFormat\":\"audio-24khz-48kbitrate-mono-mp3\"}}}}\r\n";

  if (!ws_send_text(nssl, cfg_msg)) {
    SSL_free(nssl);
    SSL_CTX_free(nctx);
    close_socket_fd(nfd);
    return false;
  }

  auto now = std::chrono::steady_clock::now();
  out.fd = nfd;
  out.ctx = nctx;
  out.ssl = nssl;
  out.last_used = now;
  out.last_ping = now;
  return true;
}

struct EdgeTtsBackend::PersistentWs {
  static constexpr int kIdleExpireSec = 24;

  std::mutex mu;
  std::condition_variable cv;
  WsConn conn;
  bool in_use = false;
  bool opening_in_bg = false;
  bool warmup_pending = false;
  bool keeper_started = false;
  int bg_fail_streak = 0;
  std::chrono::steady_clock::time_point next_bg_retry_at{};
  std::atomic<bool> shutting_down{false};
  std::string proxy_url;
  std::thread keeper_thread;

  ~PersistentWs() {
    {
      std::lock_guard<std::mutex> lk(mu);
      shutting_down.store(true);
      warmup_pending = false;
    }
    cv.notify_all();
    if (keeper_thread.joinable()) keeper_thread.join();
    conn.close(false);
  }

  // Must be called with `mu` held
  void ensure_keeper_started_locked() {
    if (!keeper_started && !shutting_down.load()) {
      keeper_started = true;
      keeper_thread = std::thread([this]() { keeper_loop(); });
    }
  }

  // Polite on-demand pre-warm: only opens 1 socket when explicitly requested (user speech start,
  // post-barge-in cancel, or session init). Never loops opening empty idle sockets (avoids Bing WAF throttling!).
  void request_warmup() {
    if (shutting_down.load()) return;
    {
      std::lock_guard<std::mutex> lk(mu);
      warmup_pending = true;
      ensure_keeper_started_locked();
    }
    cv.notify_all();
  }

  void keeper_loop() {
    std::unique_lock<std::mutex> lk(mu);
    while (!shutting_down.load()) {
      cv.wait(lk, [&]() {
        return shutting_down.load() || (warmup_pending && !in_use);
      });
      if (shutting_down.load()) break;

      warmup_pending = false;

      // If an existing socket is already alive and < 24s old, keep it (never open a 2nd concurrent socket!)
      if (conn.valid()) {
        auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(
                          std::chrono::steady_clock::now() - conn.last_used)
                          .count();
        if (idle_s < kIdleExpireSec) {
          WsConn borrowed = std::move(conn);
          in_use = true;
          lk.unlock();
          bool alive = check_conn_healthy(borrowed, shutting_down);
          if (!alive) borrowed.close(false);
          lk.lock();
          if (alive && !shutting_down.load()) {
            conn = std::move(borrowed);
          }
          in_use = false;
          cv.notify_all();
          if (alive) continue;
        } else {
          WsConn stale = std::move(conn);
          lk.unlock();
          stale.close(false);
          lk.lock();
        }
      }

      if (shutting_down.load() || in_use || conn.valid()) continue;

      auto now = std::chrono::steady_clock::now();
      if (now < next_bg_retry_at) continue;

      opening_in_bg = true;
      const std::string p_url = proxy_url;
      lk.unlock();

      WsConn fresh;
      bool ok = open_fresh_conn(fresh, p_url, shutting_down, "warmup");

      lk.lock();
      opening_in_bg = false;
      WsConn discard;
      if (ok && !shutting_down.load()) {
        bg_fail_streak = 0;
        if (!in_use && !conn.valid()) {
          conn = std::move(fresh);
        } else {
          discard = std::move(fresh);
        }
      } else if (!ok && !shutting_down.load()) {
        bg_fail_streak = std::min(bg_fail_streak + 1, 5);
        int backoff_s = (bg_fail_streak == 1) ? 2 : (bg_fail_streak == 2 ? 5 : 15);
        next_bg_retry_at = std::chrono::steady_clock::now() + std::chrono::seconds(backoff_s);
      }
      cv.notify_all();
      if (discard.valid()) {
        lk.unlock();
        discard.close(false);
        lk.lock();
      }
    }
  }
};

EdgeTtsBackend::EdgeTtsBackend(
    std::string default_voice, std::string english_voice, std::string proxy_url)
    : ws_(std::make_unique<PersistentWs>()),
      default_voice_(std::move(default_voice)),
      english_voice_(std::move(english_voice)),
      proxy_url_(std::move(proxy_url)) {
  ensure_net_init();
  if (proxy_url_.empty()) {
    proxy_url_ = detect_system_proxy();
  }
  ws_->proxy_url = proxy_url_;
}

EdgeTtsBackend::~EdgeTtsBackend() = default;

void EdgeTtsBackend::warmup_async() {
  if (!ws_) return;
  ws_->request_warmup();
}

std::string EdgeTtsBackend::select_voice(
    const std::string& text, const std::string& preferred_lang) const {
  // Always ground voice selection in the actual script of the assistant's reply text
  // so a misclassified short-utterance user LID (e.g. "嗯嗯嗯" -> yue/ja) NEVER forces
  // Cantonese or Japanese pronunciation onto standard Mandarin Chinese replies!
  if (contains_japanese_kana(text)) return "ja-JP-NanamiNeural";
  if (contains_korean_hangul(text)) return "ko-KR-SunHiNeural";

  if (contains_cjk(text)) {
    std::string l = preferred_lang;
    std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (l == "yue" && contains_cantonese_markers(text)) {
      return "zh-HK-HiuGaaiNeural";
    }
    return default_voice_;
  }

  // No CJK/Kana/Hangul -> Latin/English text
  return english_voice_;
}

bool EdgeTtsBackend::synthesize_stream(
    const std::string& text,
    const std::string& preferred_lang,
    const std::atomic<bool>& cancel_flag,
    const std::function<void(const AudioChunk&)>& on_chunk) {
  if (text.empty() || cancel_flag.load() || !ws_ || ws_->shutting_down.load()) return false;
  const std::string voice = select_voice(text, preferred_lang);
  const std::string escaped = xml_escape(text);
  if (escaped.empty()) return false;

  // Borrow exclusive ownership of the persistent WSS without holding `ws_->mu` during network I/O.
  // If the background keeper is already mid-handshake opening a hot socket, wait cancellably for it!
  WsConn local_conn;
  {
    std::unique_lock<std::mutex> lk(ws_->mu);
    ws_->ensure_keeper_started_locked();

    while (ws_->in_use || (!ws_->conn.valid() && ws_->opening_in_bg)) {
      if (cancel_flag.load() || ws_->shutting_down.load()) return false;
      ws_->cv.wait_for(lk, std::chrono::milliseconds(25), [&]() {
        return cancel_flag.load() || ws_->shutting_down.load() ||
               (!ws_->in_use && (ws_->conn.valid() || !ws_->opening_in_bg));
      });
    }
    if (cancel_flag.load() || ws_->shutting_down.load()) return false;
    ws_->in_use = true;
    local_conn = std::move(ws_->conn);
  }

  // Ensure `in_use` is always released cleanly (and replacement warmup kicked on barge-in cancel)
  bool request_bg_rewarm = false;
  struct BorrowGuard {
    PersistentWs* ws;
    WsConn* conn;
    bool* rewarm;
    ~BorrowGuard() {
      bool need_close_leftover = false;
      WsConn leftover;
      {
        std::lock_guard<std::mutex> lk(ws->mu);
        if (conn->valid() && !ws->shutting_down.load()) {
          ws->conn = std::move(*conn);
        } else if (conn->valid()) {
          leftover = std::move(*conn);
          need_close_leftover = true;
        }
        if (*rewarm && !ws->conn.valid() && !ws->shutting_down.load()) {
          ws->warmup_pending = true;
        }
        ws->in_use = false;
      }
      ws->cv.notify_all();
      if (need_close_leftover) leftover.close(false);
    }
  } guard{ws_.get(), &local_conn, &request_bg_rewarm};

  for (int attempt = 0; attempt < 3; ++attempt) {
    if (cancel_flag.load() || ws_->shutting_down.load()) return false;
    if (attempt > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(150 * attempt));
    }

    bool reused = false;
    if (local_conn.valid()) {
      if (check_conn_healthy(local_conn, cancel_flag)) {
        reused = true;
      } else {
        local_conn.close(false);
      }
    }
    if (!reused) {
      if (!open_fresh_conn(local_conn, proxy_url_, cancel_flag, text)) {
        continue;
      }
    }

    const std::string ts = js_utc_date_string();
    const std::string ssml =
        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>"
        "<voice name='" + voice + "'>"
        "<prosody pitch='+0Hz' rate='+0%' volume='+0%'>" + escaped + "</prosody>"
        "</voice></speak>";

    const std::string ssml_msg =
        "X-RequestId:" + random_hex(16, false) + "\r\n"
        "Content-Type:application/ssml+xml\r\n"
        "X-Timestamp:" + ts + "Z\r\n"
        "Path:ssml\r\n\r\n" + ssml;

    if (!ws_send_text(local_conn.ssl, ssml_msg)) {
      std::cerr << "[EdgeTTS] attempt " << (attempt + 1) << " send SSML failed (reused=" << reused << ")\n";
      local_conn.close(false);
      continue;
    }

    // Stream incoming WebSocket messages and decode MP3 frames live!
    drmp3dec mp3_dec{};
    drmp3dec_init(&mp3_dec);
    std::vector<uint8_t> mp3_buf;
    mp3_buf.reserve(32768);
    bool emitted_any = false;
    bool got_any_msg = false;
    bool got_audio_bytes = false;
    bool turn_ended = false;
    bool ws_closed = false;
    bool recv_timed_out = false;

    // Fast zombie-socket failover ONLY while waiting for the very first server reply (`Path:turn.start`,
    // which arrives in ~200-400ms on a live socket). Once `got_any_msg` is true, we know Microsoft received
    // our SSML and is actively synthesizing, so give it a full 8s window without ever aborting prematurely!
    const auto attempt_t0 = std::chrono::steady_clock::now();
    const auto first_msg_deadline =
        attempt_t0 + std::chrono::milliseconds(reused ? 3000 : 6000);

    WsMessage msg;
    while (!cancel_flag.load()) {
      int recv_timeout_ms = 8000;
      if (!got_any_msg) {
        auto now = std::chrono::steady_clock::now();
        if (now >= first_msg_deadline) {
          recv_timed_out = true;
          break;
        }
        recv_timeout_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(first_msg_deadline - now).count());
        recv_timeout_ms = std::max(1, recv_timeout_ms);
      }
      if (!ws_recv_message(local_conn.ssl, local_conn.fd, msg, cancel_flag, recv_timeout_ms)) {
        if (!cancel_flag.load()) recv_timed_out = true;
        break;
      }
      got_any_msg = true;
      if (msg.opcode == 0x8) {
        ws_closed = true;
        break;
      }
      if (msg.opcode == 0x1) {  // TEXT
        std::string txt(reinterpret_cast<const char*>(msg.payload.data()), msg.payload.size());
        if (txt.find("Path:turn.end") != std::string::npos) {
          turn_ended = true;
          break;
        }
      } else if (msg.opcode == 0x2) {  // BINARY
        if (msg.payload.size() < 2) continue;
        size_t hdr_len = (static_cast<size_t>(msg.payload[0]) << 8) | msg.payload[1];
        if (2 + hdr_len > msg.payload.size()) continue;
        std::string hdrs(reinterpret_cast<const char*>(msg.payload.data() + 2), hdr_len);
        if (hdrs.find("Path:audio") == std::string::npos) continue;
        const size_t audio_off = 2 + hdr_len;
        if (audio_off < msg.payload.size()) {
          got_audio_bytes = true;
          mp3_buf.insert(mp3_buf.end(), msg.payload.begin() + static_cast<std::ptrdiff_t>(audio_off),
                         msg.payload.end());
          // First chunk: 1440B (2 packets -> ~192ms smooth PCM cushion so WebRTC NEVER starves!)
          // Subsequent chunks: 720B (decode EVERY single incoming packet immediately -> zero stutter!)
          const size_t trigger_bytes = emitted_any ? 720 : 1440;
          if (mp3_buf.size() >= trigger_bytes) {
            decode_streaming_mp3(mp3_dec, mp3_buf, false, on_chunk, emitted_any);
          }
        }
      }
    }

    if (!cancel_flag.load() && !mp3_buf.empty()) {
      decode_streaming_mp3(mp3_dec, mp3_buf, true, on_chunk, emitted_any);
    }

    if (cancel_flag.load()) {
      // Discard socket immediately on barge-in (no blocking SSL_shutdown!) and kick background re-warm!
      local_conn.close(false);
      request_bg_rewarm = true;
      return true;
    }

    if (turn_ended && !ws_closed) {
      // Keep warm persistent WebSocket alive for the next clause (~0ms handshake!)
      auto now = std::chrono::steady_clock::now();
      local_conn.last_used = now;
      local_conn.last_ping = now;
      if (emitted_any) return true;
    }

    // Connection dropped, timed out, or ended without audio -> log detailed reason, close fast, and retry fresh
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - attempt_t0)
                          .count();
    std::cerr << "[EdgeTTS] attempt " << (attempt + 1) << " failed (reused=" << reused
              << ", elapsed=" << elapsed_ms << "ms, got_msg=" << got_any_msg
              << ", closed=" << ws_closed << ", recv_err=" << recv_timed_out
              << ", got_audio=" << got_audio_bytes << ", emitted=" << emitted_any << ")\n";
    local_conn.close(false);
    if (emitted_any) {
      return true;
    }
  }
  std::cerr << "[EdgeTTS] All 3 attempts failed for clause: " << text << "\n";
  return false;
}

bool ToneTestTtsBackend::synthesize_stream(
    const std::string& text,
    const std::string& /*preferred_lang*/,
    const std::atomic<bool>& cancel_flag,
    const std::function<void(const AudioChunk&)>& on_chunk) {
  if (text.empty() || cancel_flag.load()) return false;
  // Synthesize gentle 440Hz tone proportional to text length (clamped 160ms..800ms)
  const double dur_sec = std::clamp(0.12 + 0.03 * static_cast<double>(text.size()), 0.16, 0.80);
  const size_t total = static_cast<size_t>(dur_sec * sample_rate_);
  const size_t chunk_sz = static_cast<size_t>(sample_rate_ / 10);  // 100ms chunks
  constexpr double kTwoPi = 6.28318530717958647692;
  for (size_t off = 0; off < total; off += chunk_sz) {
    if (cancel_flag.load()) return true;
    size_t n = std::min(chunk_sz, total - off);
    std::vector<float> pcm(n);
    for (size_t i = 0; i < n; ++i) {
      double t = static_cast<double>(off + i) / static_cast<double>(sample_rate_);
      pcm[i] = static_cast<float>(0.08 * std::sin(kTwoPi * 440.0 * t));
    }
    on_chunk(AudioChunk{std::move(pcm), sample_rate_});
  }
  return true;
}

}  // namespace rwkv_duplex
