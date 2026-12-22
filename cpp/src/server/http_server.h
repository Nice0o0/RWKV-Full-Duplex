#pragma once

#include "config/app_config.h"
#include "rwkv/rwkv_engine.h"
#include "server/webrtc_session.h"
#include "speech/tts_interface.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace rwkv_duplex {

// Cross-platform HTTP server hosting unchanged `web/` UI + `/api/health`, `/api/offer`, `/api/sessions/{id}`.
class DuplexHttpServer {
 public:
  DuplexHttpServer(const AppConfig& config, std::unique_ptr<RwkvEngine> engine);
  ~DuplexHttpServer();

  // Blocks until stop() is called (or listen fails). Returns true on clean shutdown.
  bool run();
  void stop();

 private:
  void cleanup_closed_sessions();

  std::mutex cfg_mu_;
  AppConfig cfg_;
  std::unique_ptr<RwkvEngine> engine_;
  SharedPhase2Assets phase2_assets_;
  std::unique_ptr<TtsBackend> tts_anchor_;
  std::string active_tts_mode_;
  std::string active_tts_name_;

  std::mutex sessions_mu_;
  std::unordered_map<std::string, std::shared_ptr<WebRtcSession>> sessions_;

  std::atomic<bool> stopping_{false};
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rwkv_duplex
