#pragma once

#include <filesystem>
#include <string>

namespace rwkv_duplex {

// Zero-Python HTTPS resumable downloader for the 44MB Hot-Pluggable L2-Plugin + SenseVoice ONNX + Silero VAD.
// Supports HuggingFace Hub (`https://huggingface.co`), mirrors (`https://hf-mirror.com`), and system HTTP proxies.
class PluginDownloader {
 public:
  static constexpr const char* kDefaultHfRepo = "Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex";

  static bool download_file(
      const std::string& url,
      const std::filesystem::path& dst,
      const std::string& display_label = "",
      const std::string& proxy_url = "");

  static bool download_l2_plugin(
      const std::filesystem::path& root_dir,
      const std::filesystem::path& bundle_dir,
      const std::string& hf_endpoint = "",
      const std::string& hf_repo = kDefaultHfRepo,
      bool also_download_vad = true);
};

}  // namespace rwkv_duplex
