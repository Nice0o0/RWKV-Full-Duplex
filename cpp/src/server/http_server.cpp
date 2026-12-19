#include "server/http_server.h"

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
                << " (plugin_head=" << (phase2_assets_.ctrl_head ? "yes" : "no")
                << ", state_tuning=" << (std::filesystem::exists(phase2_assets_.ctrl_init_state_pth) ? "yes" : "no")
                << ")\n";
    } else {
      std::cout << "[server] Phase 2 bundle not found at '" << cfg_.duplex.phase2_bundle_dir
                << "'; running in Phase 1 mode. (Use --download-plugin to fetch the 44MB L2-Plugin)\n";
    }
  }
}

DuplexHttpServer::~DuplexHttpServer() {
  stop();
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

  svr.Get("/api/health", [this](const httplib::Request&, httplib::Response& res) {
    auto info = engine_->info();
    auto vram = engine_->vram_info_mb();
    size_t active_n = 0;
    {
      std::lock_guard<std::mutex> lk(sessions_mu_);
      active_n = sessions_.size();
    }
    auto round1 = [](double v) { return std::round(v * 10.0) / 10.0; };
    nlohmann::json j = {
        {"status", "ok"},
        {"runtime", "cpp20-zero-python"},
        {"backend", engine_->name()},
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

  svr.Post("/api/offer", [this](const httplib::Request& req, httplib::Response& res) {
    cleanup_closed_sessions();
    try {
      auto body = nlohmann::json::parse(req.body);
      std::string sdp = body.at("sdp").get<std::string>();
      std::string type = body.value("type", "offer");
      std::string sid = generate_session_id();

      auto session = std::make_shared<WebRtcSession>(sid, cfg_, *engine_, phase2_assets_);
      {
        std::lock_guard<std::mutex> lk(sessions_mu_);
        sessions_[sid] = session;
      }

      auto ans = session->accept_offer(sdp, type);
      nlohmann::json out = {
          {"session_id", ans.session_id},
          {"sdp", ans.sdp},
          {"type", ans.type},
      };
      res.set_content(out.dump(), "application/json");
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
