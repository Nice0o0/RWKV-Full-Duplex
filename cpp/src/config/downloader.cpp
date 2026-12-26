#include "config/downloader.h"
#include "speech/edge_tts.h"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace rwkv_duplex {

namespace {

struct ParsedUrl {
  std::string scheme = "https";
  std::string host;
  int port = 443;
  std::string path = "/";
  bool valid = false;
};

ParsedUrl parse_url(const std::string& url) {
  ParsedUrl u;
  auto scheme_pos = url.find("://");
  if (scheme_pos == std::string::npos) return u;
  u.scheme = url.substr(0, scheme_pos);
  u.port = (u.scheme == "http") ? 80 : 443;
  size_t host_start = scheme_pos + 3;
  size_t path_start = url.find('/', host_start);
  std::string host_port = (path_start == std::string::npos)
                              ? url.substr(host_start)
                              : url.substr(host_start, path_start - host_start);
  u.path = (path_start == std::string::npos) ? "/" : url.substr(path_start);

  auto colon = host_port.rfind(':');
  if (colon != std::string::npos) {
    u.host = host_port.substr(0, colon);
    try {
      u.port = std::stoi(host_port.substr(colon + 1));
    } catch (...) {
      return u;
    }
  } else {
    u.host = host_port;
  }
  u.valid = !u.host.empty();
  return u;
}

std::pair<std::string, int> parse_proxy_hp(std::string raw) {
  auto trim = [](std::string& s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '/')) s.pop_back();
  };
  trim(raw);
  if (raw.empty()) return {"", 0};
  if (raw.find('=') != std::string::npos) {
    std::stringstream ss(raw);
    std::string part, chosen;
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
  }
  auto scheme = raw.find("://");
  if (scheme != std::string::npos) raw = raw.substr(scheme + 3);
  auto slash = raw.find('/');
  if (slash != std::string::npos) raw = raw.substr(0, slash);
  auto colon = raw.rfind(':');
  if (colon == std::string::npos) return {"", 0};
  try {
    return {raw.substr(0, colon), std::stoi(raw.substr(colon + 1))};
  } catch (...) {
    return {"", 0};
  }
}

}  // namespace

bool PluginDownloader::download_file(
    const std::string& initial_url,
    const std::filesystem::path& dst,
    const std::string& display_label,
    const std::string& proxy_url_in) {
  const std::string label = display_label.empty() ? dst.filename().string() : display_label;

  if (std::filesystem::exists(dst) && std::filesystem::file_size(dst) > 0) {
    double mb = static_cast<double>(std::filesystem::file_size(dst)) / (1024.0 * 1024.0);
    std::cout << "  [skip] " << label << " (" << std::fixed << std::setprecision(1) << mb << " MB)\n";
    return true;
  }

  std::filesystem::create_directories(dst.parent_path());
  auto part = dst;
  part += ".part";

  uint64_t existing = 0;
  if (std::filesystem::exists(part)) {
    existing = std::filesystem::file_size(part);
  }

  std::string proxy_raw = proxy_url_in.empty() ? EdgeTtsBackend::detect_system_proxy() : proxy_url_in;
  auto [proxy_host, proxy_port] = parse_proxy_hp(proxy_raw);

  // Automatic 5-attempt retry for transient proxy/TLS resets (with byte-range resume!)
  for (int attempt = 0; attempt < 5; ++attempt) {
    if (attempt > 0) {
      std::cout << "  [retry " << attempt << "/4] " << label << "...\n";
      std::this_thread::sleep_for(std::chrono::milliseconds(600 * attempt));
      existing = std::filesystem::exists(part) ? std::filesystem::file_size(part) : 0;
    }

    // Follow redirects manually (up to 6 hops, since HuggingFace redirects resolve/main -> Xet/CDN signed URLs)
    std::string cur_url = initial_url;
    bool retryable = false;
    for (int hop = 0; hop < 6; ++hop) {
      auto u = parse_url(cur_url);
      if (!u.valid) {
        std::cerr << "  [fail] Invalid URL: " << cur_url << "\n";
        return false;
      }

      httplib::Headers headers = {
          {"User-Agent", "RWKV-Full-Duplex-Cpp/1.0"},
          {"Accept", "*/*"},
      };
      if (existing > 0) {
        headers.emplace("Range", "bytes=" + std::to_string(existing) + "-");
      }

      std::ofstream out_file;
      uint64_t total_bytes = 0;
      uint64_t downloaded = existing;
      int last_pct = -1;
      int status_code = 0;
      std::string redirect_loc;

      auto on_response = [&](const httplib::Response& resp) -> bool {
        status_code = resp.status;
        if (status_code == 301 || status_code == 302 || status_code == 303 ||
            status_code == 307 || status_code == 308) {
          if (resp.has_header("Location")) {
            redirect_loc = resp.get_header_value("Location");
            if (!redirect_loc.empty() && redirect_loc[0] == '/') {
              const bool non_default_port =
                  (u.scheme == "https" && u.port != 443) || (u.scheme == "http" && u.port != 80);
              redirect_loc = u.scheme + "://" + u.host +
                             (non_default_port ? (":" + std::to_string(u.port)) : "") + redirect_loc;
            }
          }
          return false;  // Stop body read, follow redirect
        }
        if (status_code != 200 && status_code != 206) {
          return false;
        }
        uint64_t content_len = 0;
        if (resp.has_header("Content-Length")) {
          try {
            content_len = std::stoull(resp.get_header_value("Content-Length"));
          } catch (...) {
          }
        }
        if (status_code == 206) {
          out_file.open(part, std::ios::binary | std::ios::app);
          total_bytes = existing + content_len;
        } else {
          existing = 0;
          downloaded = 0;
          out_file.open(part, std::ios::binary | std::ios::trunc);
          total_bytes = content_len;
        }
        return out_file.is_open();
      };

      auto on_chunk = [&](const char* data, size_t len) -> bool {
        out_file.write(data, static_cast<std::streamsize>(len));
        if (!out_file) return false;
        downloaded += len;
        if (total_bytes > 0) {
          int pct = static_cast<int>((downloaded * 100ULL) / total_bytes);
          if (pct >= last_pct + 5 || downloaded == total_bytes) {
            last_pct = pct;
            std::cout << "\r  [get ] " << label << ": " << std::fixed << std::setprecision(1)
                      << (static_cast<double>(downloaded) / (1024.0 * 1024.0)) << " / "
                      << (static_cast<double>(total_bytes) / (1024.0 * 1024.0))
                      << " MB (" << pct << "%)" << std::flush;
          }
        }
        return true;
      };

      httplib::Result res;
      if (u.scheme == "https") {
        httplib::SSLClient cli(u.host, u.port);
        cli.set_url_encode(false);  // Preserve pre-signed S3/Xet query encoding on redirects
        cli.set_connection_timeout(15, 0);
        cli.set_read_timeout(120, 0);
        cli.enable_server_certificate_verification(false);
        if (!proxy_host.empty() && proxy_port > 0) {
          cli.set_proxy(proxy_host, proxy_port);
        }
        res = cli.Get(u.path, headers, on_response, on_chunk);
      } else {
        httplib::Client cli(u.host, u.port);
        cli.set_url_encode(false);
        cli.set_connection_timeout(15, 0);
        cli.set_read_timeout(120, 0);
        if (!proxy_host.empty() && proxy_port > 0) {
          cli.set_proxy(proxy_host, proxy_port);
        }
        res = cli.Get(u.path, headers, on_response, on_chunk);
      }

      if (out_file.is_open()) out_file.close();

      if (!redirect_loc.empty()) {
        cur_url = redirect_loc;
        continue;
      }

      if (status_code == 200 || status_code == 206) {
        const bool transport_ok = (res.error() == httplib::Error::Success);
        const bool size_ok = (total_bytes == 0) ? (downloaded > 0) : (downloaded >= total_bytes);
        if (!transport_ok || !size_ok) {
          std::cerr << "\n  [warn] Truncated download for " << label << " (" << downloaded << "/"
                    << total_bytes << " bytes, err=" << static_cast<int>(res.error())
                    << "); keeping .part for Range resume.\n";
          retryable = true;
          break;
        }
        std::cout << "\n";
        std::error_code ec;
        std::filesystem::rename(part, dst, ec);
        if (ec) {
          std::filesystem::copy_file(part, dst, std::filesystem::copy_options::overwrite_existing, ec);
          std::filesystem::remove(part, ec);
        }
        return std::filesystem::exists(dst) && std::filesystem::file_size(dst) > 0;
      }

      if (status_code == 0 || status_code >= 500 || status_code == 429) {
        retryable = true;
        break;
      }
      std::cerr << "\n  [fail] HTTP " << status_code << " downloading " << label
                << " (err=" << static_cast<int>(res.error()) << ")\n";
      return false;
    }

    if (!retryable) {
      std::cerr << "  [fail] Too many redirects downloading " << label << "\n";
      return false;
    }
  }

  std::cerr << "  [fail] All 5 attempts failed downloading " << label << "\n";
  return false;
}

bool PluginDownloader::download_l2_plugin(
    const std::filesystem::path& root_dir,
    const std::filesystem::path& bundle_dir,
    const std::string& hf_endpoint,
    const std::string& hf_repo,
    bool also_download_vad) {
  std::string base = hf_endpoint;
  if (base.empty()) {
    if (const char* env_ep = std::getenv("HF_ENDPOINT"); env_ep && env_ep[0] != '\0') {
      base = env_ep;
    } else {
      base = "https://huggingface.co";
    }
  }
  while (!base.empty() && base.back() == '/') base.pop_back();

  std::cout << "[download] Fetching 44MB Hot-Pluggable L2-Plugin + SenseVoice ONNX from "
            << base << "/" << hf_repo << "\n"
            << "           Target bundle: " << bundle_dir.string() << "\n";

  const std::vector<std::pair<std::string, std::filesystem::path>> files = {
      {"plugin_v1/summary.json", bundle_dir.parent_path() / "summary.json"},
      {"plugin_v1/audio_projector.npz", bundle_dir / "audio_projector.npz"},
      {"plugin_v1/ctrl_head.npz", bundle_dir / "ctrl_head.npz"},
      {"plugin_v1/ctrl_init_state.pth", bundle_dir / "ctrl_init_state.pth"},
      {"local_bundle/sensevoice_frontend.npz", bundle_dir / "sensevoice_frontend.npz"},
      {"local_bundle/sensevoice_encoder.onnx", bundle_dir / "sensevoice_encoder.onnx"},
      {"local_bundle/sensevoice_ctc.npz", bundle_dir / "sensevoice_ctc.npz"},
  };

  bool all_ok = true;
  for (const auto& [rel, dst] : files) {
    std::string url = base + "/" + hf_repo + "/resolve/main/" + rel;
    if (!download_file(url, dst, rel)) {
      all_ok = false;
    }
  }

  if (also_download_vad) {
    auto vad_dst = root_dir / "models" / "silero_vad.onnx";
    if (!std::filesystem::exists(vad_dst)) {
      std::cout << "[download] Fetching Silero VAD ONNX (2.2 MB)...\n";
      if (!download_file(
              "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
              vad_dst,
              "models/silero_vad.onnx")) {
        all_ok = false;
      }
    }
  }

  if (all_ok) {
    std::cout << "[download] All L2-Plugin runtime files ready!\n";
  }
  return all_ok;
}

bool PluginDownloader::download_tts_model(
    const std::filesystem::path& root_dir,
    const std::string& which_raw,
    const std::string& hf_endpoint) {
  std::string which = which_raw;
  std::transform(which.begin(), which.end(), which.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  if (which != "kokoro" && which != "matcha" && which != "all") {
    std::cerr << "[download] Unknown TTS model '" << which_raw
              << "'. Expected: kokoro | matcha | all\n";
    return false;
  }

  std::string base = hf_endpoint;
  if (base.empty()) {
    if (const char* env_ep = std::getenv("HF_ENDPOINT"); env_ep && env_ep[0] != '\0') {
      base = env_ep;
    } else {
      base = "https://huggingface.co";
    }
  }
  while (!base.empty() && base.back() == '/') base.pop_back();
  const bool prefer_cn_mirror = (base.find("hf-mirror") != std::string::npos);

  bool all_ok = true;

  if (which == "kokoro" || which == "all") {
    const auto dst_dir = root_dir / "models" / "kokoro-v1.1-zh";
    const std::string repo = "csukuangfj/kokoro-int8-multi-lang-v1_1";
    std::cout << "[download] Fetching Kokoro-v1.1-zh INT8 local TTS (~168 MB) from "
              << base << "/" << repo << "\n"
              << "           Target dir: " << dst_dir.string() << "\n";
    const std::vector<std::string> files = {
        "model.int8.onnx",
        "voices.bin",
        "tokens.txt",
        "lexicon-zh.txt",
        "lexicon-us-en.txt",
        "phone-zh.fst",
        "date-zh.fst",
        "number-zh.fst",
    };
    bool ok = true;
    for (const auto& rel : files) {
      std::string url = base + "/" + repo + "/resolve/main/" + rel;
      if (!download_file(url, dst_dir / rel, "kokoro/" + rel)) {
        ok = false;
      }
    }
    if (ok) {
      std::cout << "[download] Kokoro-v1.1-zh ready! Run with: rwkv-duplex --tts kokoro\n";
    } else {
      all_ok = false;
    }
  }

  if (which == "matcha" || which == "all") {
    const auto dst_dir = root_dir / "models" / "matcha-icefall-zh-en";
    const std::string repo = "csukuangfj/matcha-icefall-zh-en";
    std::cout << "[download] Fetching Matcha-icefall-zh-en + Vocos-16kHz local TTS (~125 MB) from "
              << base << "/" << repo << "\n"
              << "           Target dir: " << dst_dir.string() << "\n";
    const std::vector<std::string> files = {
        "model-steps-3.onnx",
        "lexicon.txt",
        "tokens.txt",
        "phone-zh.fst",
        "date-zh.fst",
        "number-zh.fst",
    };
    bool ok = true;
    for (const auto& rel : files) {
      std::string url = base + "/" + repo + "/resolve/main/" + rel;
      if (!download_file(url, dst_dir / rel, "matcha/" + rel)) {
        ok = false;
      }
    }

    // Also fetch Misaki US-English IPA lexicon (5.7 MB, 100% phoneme-compatible with matcha-icefall-zh-en)
    // so English words synthesize natively without GPL espeak-ng!
    if (!download_file(
            base + "/csukuangfj/kokoro-int8-multi-lang-v1_1/resolve/main/lexicon-us-en.txt",
            dst_dir / "lexicon-us-en.txt",
            "matcha/lexicon-us-en.txt")) {
      ok = false;
    }

    // Vocos-16kHz vocoder (51.4 MB): try ModelScope first when using China mirror, else GitHub with fallback
    const auto vocos_dst = dst_dir / "vocos-16khz-univ.onnx";
    const std::string vocos_gh =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-16khz-univ.onnx";
    const std::string vocos_ms =
        "https://modelscope.cn/models/dengcunqin/matcha_tts_zh_en_20251010/resolve/master/vocos-16khz-univ.onnx";
    bool vocos_ok = prefer_cn_mirror
                        ? (download_file(vocos_ms, vocos_dst, "matcha/vocos-16khz-univ.onnx") ||
                           download_file(vocos_gh, vocos_dst, "matcha/vocos-16khz-univ.onnx"))
                        : (download_file(vocos_gh, vocos_dst, "matcha/vocos-16khz-univ.onnx") ||
                           download_file(vocos_ms, vocos_dst, "matcha/vocos-16khz-univ.onnx"));
    if (!vocos_ok) ok = false;

    if (ok) {
      std::cout << "[download] Matcha-icefall-zh-en ready! Run with: rwkv-duplex --tts matcha\n";
    } else {
      all_ok = false;
    }
  }

  return all_ok;
}

}  // namespace rwkv_duplex
