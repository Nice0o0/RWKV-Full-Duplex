#include "config/app_config.h"
#include "config/downloader.h"
#include "rwkv/rwkv_engine.h"
#include "server/http_server.h"

#include <csignal>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

#ifdef _WIN32
#include <windows.h>
#endif

using namespace rwkv_duplex;

namespace {

DuplexHttpServer* g_server_ptr = nullptr;

void signal_handler(int /*sig*/) {
  if (g_server_ptr) {
    std::cout << "\n[main] Shutting down RWKV-Full-Duplex...\n";
    g_server_ptr->stop();
  }
}

#ifdef _WIN32
LONG WINAPI unhandled_exception_logger(EXCEPTION_POINTERS* ep) {
  const DWORD code = (ep && ep->ExceptionRecord) ? ep->ExceptionRecord->ExceptionCode : 0;
  void* addr = (ep && ep->ExceptionRecord) ? ep->ExceptionRecord->ExceptionAddress : nullptr;
  char mod_path[MAX_PATH] = "unknown";
  uintptr_t rva = 0;
  HMODULE hmod = nullptr;
  if (addr && GetModuleHandleExA(
                  GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                  reinterpret_cast<LPCSTR>(addr), &hmod) &&
      hmod) {
    GetModuleFileNameA(hmod, mod_path, MAX_PATH);
    rva = reinterpret_cast<uintptr_t>(addr) - reinterpret_cast<uintptr_t>(hmod);
  }
  std::cerr << "\n[CRASH] Unhandled SEH exception 0x" << std::hex << code
            << " at " << addr << " (module=" << mod_path << " + 0x" << rva
            << ", tid=" << std::dec << GetCurrentThreadId() << ")\n"
            << std::flush;
  return EXCEPTION_EXECUTE_HANDLER;
}
#endif

#ifndef RWKV_DUPLEX_VERSION
#define RWKV_DUPLEX_VERSION "0.6.0"
#endif

void print_usage(const char* prog) {
  std::cout
      << "RWKV-Full-Duplex " << RWKV_DUPLEX_VERSION
      << " (Pure C++20 Zero-Python Real-Time WebRTC Server)\n\n"
      << "Usage:\n"
      << "  " << prog << " [options]\n\n"
      << "Options:\n"
      << "  --config <path>       YAML config profile (default: configs/phase2_plugin.yaml)\n"
      << "  --model <path>        Path to RWKV-7 model (.rwkvq or .pth; overrides YAML)\n"
      << "  --vocab <path>        Path to rwkv_vocab_v20230424.txt\n"
      << "  --bundle-dir <dir>    Path to Phase 2 L2 local_bundle directory\n"
      << "  --native-adapter <p>  Path to native_audio_adapter.npz (enables Zero-ASR Native Audio-In)\n"
      << "  --host <ip>           Bind host (default: 127.0.0.1)\n"
      << "  --port <port>         Bind port (default: 8765)\n"
      << "  --mock                Run with MockRWKVEngine (no GPU or weights required)\n"
      << "  --tts <backend>       TTS backend: auto | edge | kokoro | matcha | mock\n"
      << "  --tts-sid <id>        Speaker ID override for local Kokoro/Matcha TTS (-1 = auto)\n"
      << "  --tts-speed <float>   Speech rate for local Kokoro/Matcha TTS (default: 1.05)\n"
      << "  --download-plugin     Download 44MB L2-Plugin + SenseVoice ONNX + Silero VAD (Zero Python!)\n"
      << "  --download-tts <name> Download local offline TTS model: kokoro | matcha | all\n"
      << "  --hf-endpoint <url>   HuggingFace mirror URL (e.g. https://hf-mirror.com)\n"
      << "  --version, -v         Show version and exit\n"
      << "  --help, -h            Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  SetUnhandledExceptionFilter(unhandled_exception_logger);
#endif
  std::set_terminate([]() {
    std::cerr << "\n[CRASH] std::terminate() invoked!\n" << std::flush;
    std::abort();
  });

  std::string config_arg;
  std::string model_arg;
  std::string vocab_arg;
  std::string bundle_arg;
  std::string native_adapter_arg;
  std::string host_arg;
  int port_arg = -1;
  bool mock_mode = false;
  bool download_plugin = false;
  std::string download_tts;
  std::string tts_arg;
  int tts_sid_arg = -999;
  float tts_speed_arg = -1.0f;
  std::string hf_endpoint;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next_val = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << flag << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      print_usage(argv[0]);
      return 0;
    } else if (a == "--version" || a == "-v") {
      std::cout << "rwkv-duplex " << RWKV_DUPLEX_VERSION << "\n";
      return 0;
    } else if (a == "--config") {
      config_arg = next_val("--config");
    } else if (a == "--model") {
      model_arg = next_val("--model");
    } else if (a == "--vocab") {
      vocab_arg = next_val("--vocab");
    } else if (a == "--bundle-dir") {
      bundle_arg = next_val("--bundle-dir");
    } else if (a == "--native-adapter") {
      native_adapter_arg = next_val("--native-adapter");
    } else if (a == "--host") {
      host_arg = next_val("--host");
    } else if (a == "--port") {
      port_arg = std::stoi(next_val("--port"));
    } else if (a == "--mock") {
      mock_mode = true;
    } else if (a == "--tts") {
      tts_arg = next_val("--tts");
    } else if (a == "--tts-sid") {
      tts_sid_arg = std::stoi(next_val("--tts-sid"));
    } else if (a == "--tts-speed") {
      tts_speed_arg = std::stof(next_val("--tts-speed"));
    } else if (a == "--download-plugin") {
      download_plugin = true;
    } else if (a == "--download-tts") {
      download_tts = next_val("--download-tts");
    } else if (a == "--hf-endpoint") {
      hf_endpoint = next_val("--hf-endpoint");
    } else {
      std::cerr << "Unknown option: " << a << "\n";
      print_usage(argv[0]);
      return 2;
    }
  }

  try {
    // Resolve repository/portable bundle root relative to CWD or executable ancestors
    std::filesystem::path exe_dir = std::filesystem::weakly_canonical(argv[0]).parent_path();
    auto root = AppConfig::find_repo_root(std::filesystem::current_path());
    if (!std::filesystem::exists(root / "web")) {
      auto exe_root = AppConfig::find_repo_root(exe_dir);
      if (std::filesystem::exists(exe_root / "web") ||
          std::filesystem::exists(exe_root / "assets" / "rwkv_vocab_v20230424.txt")) {
        root = exe_root;
      }
    }

    std::filesystem::path yaml_path;
    if (!config_arg.empty()) {
      yaml_path = AppConfig::resolve_cli_path(config_arg, root);
      if (!std::filesystem::exists(yaml_path)) {
        std::cerr << "[main] Config file not found: " << yaml_path.string() << "\n";
        return 1;
      }
    } else {
      yaml_path = root / "configs" / "phase2_plugin.yaml";
      if (!std::filesystem::exists(yaml_path)) {
        yaml_path = root / "configs" / "default.yaml";
      }
    }

    auto cfg = AppConfig::load(yaml_path, true, root);

    if (mock_mode) {
      cfg.rwkv.backend = "mock";
    }
    if (!model_arg.empty()) {
      cfg.rwkv.model_path = AppConfig::resolve_cli_path(model_arg, root);
      cfg.model_path_overridden_by_shared_local = false;
    }
    if (!vocab_arg.empty()) {
      cfg.rwkv.vocab_path = AppConfig::resolve_cli_path(vocab_arg, root);
    }
    if (!bundle_arg.empty()) {
      cfg.duplex.phase2_bundle_dir = AppConfig::resolve_cli_path(bundle_arg, root).string();
    }
    if (!native_adapter_arg.empty()) {
      cfg.duplex.phase2_native_adapter_path = AppConfig::resolve_cli_path(native_adapter_arg, root).string();
    }
    if (!host_arg.empty()) {
      cfg.server.host = host_arg;
    }
    if (port_arg > 0) {
      cfg.server.port = port_arg;
    }
    if (!tts_arg.empty()) {
      cfg.speech.tts_backend = tts_arg;
    }
    if (tts_sid_arg != -999) {
      cfg.speech.local_tts_speaker_id = tts_sid_arg;
    }
    if (tts_speed_arg > 0.0f) {
      cfg.speech.local_tts_speed = tts_speed_arg;
    }

    if (download_plugin || !download_tts.empty()) {
      bool all_ok = true;
      if (download_plugin) {
        auto bundle_dir = AppConfig::resolve_path(cfg.duplex.phase2_bundle_dir, root);
        if (!PluginDownloader::download_l2_plugin(root, bundle_dir, hf_endpoint)) {
          std::cerr << "[main] Plugin download encountered errors.\n";
          all_ok = false;
        }
      }
      if (!download_tts.empty()) {
        if (!PluginDownloader::download_tts_model(root, download_tts, hf_endpoint)) {
          std::cerr << "[main] Local TTS model download encountered errors.\n";
          all_ok = false;
        }
      }
      if (!all_ok) return 1;
      if (model_arg.empty() && !mock_mode) {
        std::cout << "[main] Downloads ready! Start the server with:\n"
                  << "       rwkv-duplex --model <path/to/rwkv7-2.9b.rwkvq>"
                  << (!download_tts.empty() && download_tts != "all" ? (" --tts " + download_tts) : "")
                  << "\n";
        return 0;
      }
    }

    if (cfg.model_path_overridden_by_shared_local && cfg.rwkv.backend != "mock") {
      std::cerr << "[main] WARNING: configs/local.yaml overrode rwkv.model_path from "
                << yaml_path.filename().string() << " -> " << cfg.rwkv.model_path.string() << "\n"
                << "       To avoid cross-mode weight mismatches, pass --model <path> or store\n"
                << "       mode-specific model_path in configs/" << yaml_path.stem().string()
                << ".local.yaml.\n";
    }

    if (!native_adapter_arg.empty() && cfg.duplex.phase != 2) {
      std::cerr << "[main] --native-adapter requires duplex.phase == 2 "
                << "(e.g. --config configs/phase2_native_audio.yaml or default configs/phase2_plugin.yaml).\n";
      return 1;
    }

    if (cfg.rwkv.backend != "mock" && !std::filesystem::exists(cfg.rwkv.model_path)) {
      const std::string local_hint = "configs/" + yaml_path.stem().string() + ".local.yaml";
      std::cerr << "[main] RWKV model not found: " << cfg.rwkv.model_path.string() << "\n"
                << "       Pass --model <path/to/model.rwkvq>, configure " << local_hint << ",\n"
                << "       or run with --mock to test the WebRTC UI without a GPU.\n";
      return 1;
    }

    if (!vocab_arg.empty() && !std::filesystem::exists(cfg.rwkv.vocab_path)) {
      std::cerr << "[main] RWKV vocabulary file not found: " << cfg.rwkv.vocab_path.string() << "\n";
      return 1;
    }

    if (cfg.rwkv.backend != "mock" && !cfg.duplex.phase2_native_adapter_path.empty()) {
      const auto adapter_path = AppConfig::resolve_path(cfg.duplex.phase2_native_adapter_path, root);
      if (!std::filesystem::exists(adapter_path)) {
        std::cerr << "[main] Native audio adapter not found: " << adapter_path.string() << "\n"
                  << "       Pass --native-adapter <path/to/native_audio_adapter.npz>, set RWKV_NATIVE_ADAPTER_PATH,\n"
                  << "       or download native_audio_v2/native_audio_adapter.npz into checkpoints/g1n-2.9b-native-audio/.\n";
        return 1;
      }
    }

    std::cout << "[main] Config: "
              << (std::filesystem::exists(yaml_path) ? yaml_path.string() : "(built-in defaults)") << "\n";
    if (cfg.rwkv.backend != "mock") {
      std::cout << "[main] Model:  " << cfg.rwkv.model_path.string() << "\n";
    }
    if (!cfg.duplex.phase2_native_adapter_path.empty()) {
      std::cout << "[main] Native Audio-In adapter: "
                << AppConfig::resolve_path(cfg.duplex.phase2_native_adapter_path, root).string() << "\n";
    }
    std::cout << "[main] Loading RWKV backend (" << cfg.rwkv.backend << ")...\n" << std::flush;
    auto engine = RwkvEngine::create(cfg.rwkv);

    DuplexHttpServer server(cfg, std::move(engine));
    g_server_ptr = &server;
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    bool ok = server.run();
    g_server_ptr = nullptr;
    return ok ? 0 : 1;
  } catch (const std::exception& exc) {
    std::cerr << "[FATAL] " << exc.what() << "\n";
    return 1;
  }
}
