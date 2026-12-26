#include "server/http_server.h"
#include "speech/sherpa_tts.h"

#include "httplib.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>

namespace rwkv_duplex {

namespace {

std::string generate_session_id() {
  static constexpr char kHex[] = "0123456789abcdef";
  std::mt19937_64 rng{std::random_device{}()};
  uint64_t v = rng();
  std::string out(12, '0');
  for (int i = 0; i < 12; ++i) {
    out[i] = kHex[(v >> (i * 4)) & 0xF];
  }
  return out;
}

std::string read_file_bytes(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

struct DuplexHttpServer::Impl {
  httplib::Server svr;
};

DuplexHttpServer::DuplexHttpServer(const AppConfig& config, std::unique_ptr<RwkvEngine> engine)
    : cfg_(config), engine_(std::move(engine)), impl_(std::make_unique<Impl>()) {
  phase2_assets_ = SharedPhase2Assets::discover(cfg_);
  if (cfg_.duplex.phase == 2) {
    if (phase2_assets_.available) {
      std::cout << "[server] Phase 2 L2 bundle ready: "
                << phase2_assets_.encoder_onnx.parent_path().string()
                << " (native_audio_in=" << (std::filesystem::exists(phase2_assets_.native_adapter_npz) ? "yes" : "no")
                << ", plugin_head=" << (phase2_assets_.ctrl_head ? "yes" : "no")
                << ", state_tuning=" << (std::filesystem::exists(phase2_assets_.ctrl_init_state_pth) ? "yes" : "no")
                << ")\n";
    } else {
      std::cerr << "[server] Phase 2 bundle not found at '" << cfg_.duplex.phase2_bundle_dir
                << "'; running in Phase 1 mode. (Use --download-plugin to fetch the 44MB L2-Plugin)\n";
      if (!cfg_.duplex.phase2_native_adapter_path.empty()) {
        std::cerr << "[server] WARNING: Native Audio-In is disabled until SenseVoice ONNX + L2-Plugin "
                  << "are downloaded (--download-plugin or --bundle-dir).\n";
      }
    }
  }

  // Validate & preload TTS backend once at startup (keeps local Kokoro/Matcha ONNX cached for 0ms session start)
  try {
    tts_anchor_ = create_tts_backend(cfg_.speech, cfg_.root_dir);
  } catch (const std::exception& exc) {
    std::cerr << "[server] Configured TTS '" << cfg_.speech.tts_backend
              << "' unavailable at startup (" << exc.what()
              << "); falling back to Edge-TTS.\n";
    cfg_.speech.tts_backend = "edge";
    tts_anchor_ = create_tts_backend(cfg_.speech, cfg_.root_dir);
  }
  if (tts_anchor_) {
    active_tts_name_ = tts_anchor_->name();
    if (active_tts_name_.find("Matcha") != std::string::npos) {
      active_tts_mode_ = "matcha";
      tts_anchor_->warmup_async();
    } else if (active_tts_name_.find("Kokoro") != std::string::npos) {
      active_tts_mode_ = "kokoro";
      tts_anchor_->warmup_async();
    } else if (active_tts_name_.find("ToneTest") != std::string::npos) {
      active_tts_mode_ = "mock";
      tts_anchor_.reset();
    } else {
      active_tts_mode_ = "edge";
      // Edge-TTS sessions each manage their own per-call persistent WSS; no idle anchor socket needed
      tts_anchor_.reset();
    }
  }
}

DuplexHttpServer::~DuplexHttpServer() {
  stop();
  tts_anchor_.reset();
  SherpaLocalTtsBackend::clear_cache();
}

void DuplexHttpServer::cleanup_closed_sessions() {
  std::vector<std::shared_ptr<WebRtcSession>> dead;
  {
    std::lock_guard<std::mutex> lk(sessions_mu_);
    for (auto it = sessions_.begin(); it != sessions_.end();) {
      if (!it->second || it->second->is_closed()) {
        dead.push_back(it->second);
        it = sessions_.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (auto& s : dead) {
    if (s) s->close();
  }
}

bool DuplexHttpServer::run() {
  auto& svr = impl_->svr;
  const auto web_dir = cfg_.root_dir / "web";

  if (std::filesystem::exists(web_dir)) {
    svr.set_mount_point("/static", web_dir.string());
  }

  svr.Get("/", [web_dir](const httplib::Request&, httplib::Response& res) {
    auto index_html = web_dir / "index.html";
    if (!std::filesystem::exists(index_html)) {
      res.status = 404;
      res.set_content("web/index.html not found", "text/plain; charset=utf-8");
      return;
    }
    res.set_content(read_file_bytes(index_html), "text/html; charset=utf-8");
  });

  auto build_tts_options = [this]() -> nlohmann::json {
    const auto kokoro_dir = AppConfig::resolve_path(cfg_.speech.kokoro_model_dir, cfg_.root_dir);
    const auto matcha_dir = AppConfig::resolve_path(cfg_.speech.matcha_model_dir, cfg_.root_dir);
    const bool has_matcha = SherpaLocalTtsBackend::is_model_available(
        SherpaTtsKind::Matcha, matcha_dir, cfg_.root_dir);
    const bool has_kokoro = SherpaLocalTtsBackend::is_model_available(
        SherpaTtsKind::Kokoro, kokoro_dir, cfg_.root_dir);
    return nlohmann::json::array({
        {{"id", "matcha"}, {"label", "Matcha-zh-en (本地 · 极速 ~50ms)"}, {"available", has_matcha}},
        {{"id", "kokoro"}, {"label", "Kokoro-v1.1-zh (本地 · 24kHz)"}, {"available", has_kokoro}},
        {{"id", "edge"}, {"label", "Edge-TTS (云端 · 音质佳)"}, {"available", true}},
    });
  };

  svr.Get("/api/health", [this, build_tts_options](const httplib::Request&, httplib::Response& res) {
    cleanup_closed_sessions();
    auto info = engine_->info();
    auto vram = engine_->vram_info_mb();
    size_t active_n = 0;
    {
      std::lock_guard<std::mutex> lk(sessions_mu_);
      active_n = sessions_.size();
    }
    std::string tts_mode, tts_name;
    {
      std::lock_guard<std::mutex> lk(cfg_mu_);
      tts_mode = active_tts_mode_;
      tts_name = active_tts_name_;
    }
    auto round1 = [](double v) { return std::round(v * 10.0) / 10.0; };
    nlohmann::json j = {
        {"status", "ok"},
        {"runtime", "cpp20-zero-python"},
        {"backend", engine_->name()},
        {"tts_backend", tts_mode},
        {"tts_name", tts_name},
        {"tts_options", build_tts_options()},
        {"num_layers", info.num_layers},
        {"hidden_size", info.hidden_size},
        {"vocab_size", info.vocab_size},
        {"state_bytes", info.total_state_bytes},
        {"active_sessions", active_n},
        {"vram_used_mb", vram ? nlohmann::json(round1(vram->first)) : nlohmann::json(nullptr)},
        {"vram_total_mb", vram ? nlohmann::json(round1(vram->second)) : nlohmann::json(nullptr)},
    };
    res.set_content(j.dump(), "application/json");
  });

  svr.Post("/api/tts", [this, build_tts_options](const httplib::Request& req, httplib::Response& res) {
    try {
      auto body = nlohmann::json::parse(req.body);
      std::string mode = body.at("tts_backend").get<std::string>();
      SpeechConfig sc;
      {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        sc = cfg_.speech;
      }
      sc.tts_backend = mode;
      auto created = create_tts_backend(sc, cfg_.root_dir);
      std::string name = created ? created->name() : mode;
      {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        cfg_.speech.tts_backend = mode;
        active_tts_mode_ = mode;
        active_tts_name_ = name;
        if (name.find("Local ONNX") != std::string::npos) {
          tts_anchor_ = std::move(created);
          tts_anchor_->warmup_async();
        } else {
          tts_anchor_.reset();
        }
      }
      nlohmann::json out = {
          {"ok", true},
          {"tts_backend", mode},
          {"tts_name", name},
          {"tts_options", build_tts_options()},
      };
      res.set_content(out.dump(), "application/json");
    } catch (const std::exception& exc) {
      res.status = 400;
      nlohmann::json err = {{"ok", false}, {"detail", exc.what()}};
      res.set_content(err.dump(), "application/json");
    }
  });

  svr.Post("/api/offer", [this](const httplib::Request& req, httplib::Response& res) {
    cleanup_closed_sessions();
    try {
      auto body = nlohmann::json::parse(req.body);
      std::string sdp = body.at("sdp").get<std::string>();
      std::string type = body.value("type", "offer");
      std::string sid = generate_session_id();

      AppConfig session_cfg;
      {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        session_cfg = cfg_;
      }
      if (body.contains("tts_backend") && body["tts_backend"].is_string()) {
        std::string req_tts = body["tts_backend"].get<std::string>();
        if (!req_tts.empty()) {
          session_cfg.speech.tts_backend = req_tts;
        }
      }

      auto session = std::make_shared<WebRtcSession>(sid, session_cfg, *engine_, phase2_assets_);
      {
        std::lock_guard<std::mutex> lk(sessions_mu_);
        sessions_[sid] = session;
      }

      try {
        auto ans = session->accept_offer(sdp, type);
        nlohmann::json out = {
            {"session_id", ans.session_id},
            {"sdp", ans.sdp},
            {"type", ans.type},
        };
        res.set_content(out.dump(), "application/json");
      } catch (...) {
        {
          std::lock_guard<std::mutex> lk(sessions_mu_);
          sessions_.erase(sid);
        }
        session->close();
        throw;
      }
    } catch (const std::exception& exc) {
      std::cerr << "[server] /api/offer error: " << exc.what() << "\n";
      res.status = 500;
      nlohmann::json err = {{"detail", exc.what()}};
      res.set_content(err.dump(), "application/json");
    }
  });

  svr.Delete(R"(/api/sessions/([A-Za-z0-9_-]+))", [this](const httplib::Request& req, httplib::Response& res) {
    std::string sid = req.matches[1];
    std::shared_ptr<WebRtcSession> sess;
    {
      std::lock_guard<std::mutex> lk(sessions_mu_);
      auto it = sessions_.find(sid);
      if (it != sessions_.end()) {
        sess = it->second;
        sessions_.erase(it);
      }
    }
    if (sess) {
      sess->close();
      res.set_content(R"({"closed":true})", "application/json");
    } else {
      res.set_content(R"({"closed":false})", "application/json");
    }
  });

  auto info = engine_->info();
  std::cout << "\n==========================================================\n"
            << " RWKV-Full-Duplex (Pure C++20 Zero-Python WebRTC Server)\n"
            << "==========================================================\n"
            << " Backend : " << engine_->name() << " (L=" << info.num_layers
            << ", C=" << info.hidden_size << ", State="
            << std::fixed << (static_cast<double>(info.total_state_bytes) / (1024.0 * 1024.0)) << " MB/slot)\n"
            << " TTS     : " << (active_tts_name_.empty() ? cfg_.speech.tts_backend : active_tts_name_) << "\n"
            << " Web UI  : http://" << cfg_.server.host << ":" << cfg_.server.port << "/\n"
            << " Health  : http://" << cfg_.server.host << ":" << cfg_.server.port << "/api/health\n"
            << "==========================================================\n"
            << std::flush;

  bool ok = svr.listen(cfg_.server.host, cfg_.server.port);
  stop();
  return ok;
}

void DuplexHttpServer::stop() {
  if (stopping_.exchange(true)) return;
  if (impl_) {
    impl_->svr.stop();
  }
  std::vector<std::shared_ptr<WebRtcSession>> all;
  {
    std::lock_guard<std::mutex> lk(sessions_mu_);
    for (auto& kv : sessions_) all.push_back(kv.second);
    sessions_.clear();
  }
  for (auto& s : all) {
    if (s) s->close();
  }
}

}  // namespace rwkv_duplex
