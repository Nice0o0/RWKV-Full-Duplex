#include "config/app_config.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <regex>

namespace rwkv_duplex {

namespace {

std::string get_env(const std::string& name) {
#ifdef _WIN32
  char* buf = nullptr;
  size_t len = 0;
  if (_dupenv_s(&buf, &len, name.c_str()) == 0 && buf != nullptr) {
    std::string val(buf);
    std::free(buf);
    return val;
  }
  return {};
#else
  const char* v = std::getenv(name.c_str());
  return v ? std::string(v) : std::string();
#endif
}

YAML::Node merge_yaml(const YAML::Node& base, const YAML::Node& over) {
  if (!over || !over.IsDefined() || over.IsNull()) return YAML::Clone(base);
  if (!base || !base.IsMap() || !over.IsMap()) return YAML::Clone(over);
  YAML::Node out = YAML::Clone(base);
  for (const auto& kv : over) {
    const std::string key = kv.first.as<std::string>();
    if (out[key] && out[key].IsMap() && kv.second.IsMap()) {
      out[key] = merge_yaml(out[key], kv.second);
    } else {
      out[key] = YAML::Clone(kv.second);
    }
  }
  return out;
}

template <typename T>
void read_opt(const YAML::Node& node, const char* key, T& dst) {
  if (node && node.IsMap() && node[key] && !node[key].IsNull()) {
    dst = node[key].as<T>();
  }
}

void read_str_env(const YAML::Node& node, const char* key, std::string& dst) {
  if (node && node.IsMap() && node[key] && !node[key].IsNull()) {
    dst = AppConfig::expand_env_vars(node[key].as<std::string>());
  }
}

std::string expand_tilde(const std::string& s) {
  if (s.empty() || s[0] != '~') return s;
  if (s.size() > 1 && s[1] != '/' && s[1] != '\\') return s;
#ifdef _WIN32
  std::string home = get_env("USERPROFILE");
  if (home.empty()) {
    const std::string drive = get_env("HOMEDRIVE");
    const std::string hpath = get_env("HOMEPATH");
    if (!drive.empty() && !hpath.empty()) home = drive + hpath;
  }
  if (home.empty()) home = get_env("HOME");
#else
  std::string home = get_env("HOME");
#endif
  if (home.empty()) return s;
  return home + s.substr(1);
}

std::string normalize_slashes(std::string s) {
  std::replace(s.begin(), s.end(), '\\', '/');
  return s;
}

std::string to_lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

bool is_default_model_placeholder(const std::string& norm) {
  const std::string lower = to_lower_ascii(norm);
  return lower.empty() || lower == "auto" ||
         norm == "models/rwkv7-2.9b-w8a16.rwkvq" ||
         norm == "checkpoints/g1n-2.9b-l2/rwkv7-g1n-2.9b-l2-w8a16.rwkvq" ||
         norm == "checkpoints/g1n-2.9b-native-audio/rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq";
}

}  // namespace

std::filesystem::path AppConfig::find_repo_root(const std::filesystem::path& start) {
  auto cur = std::filesystem::absolute(start);
  for (int i = 0; i < 6; ++i) {
    if (std::filesystem::exists(cur / "assets" / "rwkv_vocab_v20230424.txt") ||
        std::filesystem::exists(cur / "web" / "index.html")) {
      return cur;
    }
    if (!cur.has_parent_path() || cur.parent_path() == cur) break;
    cur = cur.parent_path();
  }
  return std::filesystem::current_path();
}

std::string AppConfig::expand_env_vars(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (size_t i = 0; i < raw.size();) {
    if (i + 1 < raw.size() && raw[i] == '$' && raw[i + 1] == '{') {
      const auto close = raw.find('}', i + 2);
      if (close != std::string::npos) {
        const std::string inner = raw.substr(i + 2, close - (i + 2));
        const auto sep = inner.find(":-");
        const std::string var = sep == std::string::npos ? inner : inner.substr(0, sep);
        const std::string def = sep == std::string::npos ? "" : inner.substr(sep + 2);
        const std::string val = get_env(var);
        out += val.empty() ? def : val;
        i = close + 1;
        continue;
      }
    }
    out.push_back(raw[i++]);
  }
  return expand_tilde(out);
}

std::filesystem::path AppConfig::resolve_path(const std::string& raw, const std::filesystem::path& root) {
  const std::string cleaned = expand_env_vars(raw);
  if (cleaned.empty()) return {};
  std::filesystem::path p(cleaned);
  if (p.is_absolute()) return p;
  return root / p;
}

std::filesystem::path AppConfig::resolve_cli_path(const std::string& raw, const std::filesystem::path& root) {
  const std::string cleaned = expand_env_vars(raw);
  std::filesystem::path p(cleaned);
  if (cleaned.empty() || p.is_absolute()) return p;
  const auto cwd_cand = (std::filesystem::current_path() / p).lexically_normal();
  if (std::filesystem::exists(cwd_cand)) return cwd_cand;
  const auto root_cand = (root / p).lexically_normal();
  if (std::filesystem::exists(root_cand)) return root_cand;
  return cwd_cand;
}

std::filesystem::path AppConfig::resolve_model_path(
    const std::string& configured,
    int phase,
    const std::filesystem::path& root,
    bool native_audio_mode) {
  const std::string env_m = get_env("RWKV_MODEL_PATH");
  const std::string chosen = !env_m.empty() ? expand_env_vars(env_m) : expand_env_vars(configured);
  const std::string norm = normalize_slashes(chosen);
  const std::string norm_lower = to_lower_ascii(norm);

  std::filesystem::path fallback_path = root / "models" / "rwkv7-2.9b-w8a16.rwkvq";
  if (!chosen.empty() && norm_lower != "auto") {
    auto p = !env_m.empty() ? resolve_cli_path(chosen, root) : resolve_path(chosen, root);
    if (std::filesystem::exists(p)) return p;
    // Fail loudly when an explicit env var or non-default custom path does not exist
    if (!env_m.empty() || !is_default_model_placeholder(norm)) {
      return p;
    }
    fallback_path = p;
  }

  // Profile-scoped auto-discovery for default placeholders / "auto"
  const bool is_native_placeholder =
      native_audio_mode || norm.rfind("checkpoints/g1n-2.9b-native-audio/", 0) == 0;
  const bool is_l2_placeholder = norm.rfind("checkpoints/g1n-2.9b-l2/", 0) == 0;
  const bool is_models_placeholder = norm == "models/rwkv7-2.9b-w8a16.rwkvq";

  std::vector<std::filesystem::path> dirs;
  if (is_native_placeholder) {
    dirs = {root / "checkpoints" / "g1n-2.9b-native-audio"};
  } else if (is_l2_placeholder) {
    dirs = {root / "checkpoints" / "g1n-2.9b-l2"};
  } else if (is_models_placeholder) {
    dirs = {root / "models"};
  } else if (phase == 2) {
    dirs = {root / "models", root / "checkpoints" / "g1n-2.9b-l2"};
  } else {
    dirs = {root / "models"};
  }

  struct Candidate {
    size_t dir_rank;
    int ext_rank;  // 0 = .rwkvq, 1 = .pth
    int ver_rank;  // 0 = v2*, 1 = other (native audio prefers v2 over v1)
    std::string name;
    std::filesystem::path path;
  };
  std::vector<Candidate> candidates;
  for (size_t di = 0; di < dirs.size(); ++di) {
    const auto& d = dirs[di];
    if (!std::filesystem::exists(d) || !std::filesystem::is_directory(d)) continue;
    for (const auto& ent : std::filesystem::directory_iterator(d)) {
      std::error_code ec;
      if (!ent.is_regular_file(ec)) continue;
      if (ent.file_size(ec) < 100ull * 1024ull * 1024ull || ec) continue;
      const std::string ext = to_lower_ascii(ent.path().extension().string());
      if (ext != ".rwkvq" && ext != ".pth") continue;
      const std::string fname = ent.path().filename().string();
      const std::string fname_lower = to_lower_ascii(fname);
      const int ver_rank = (is_native_placeholder && fname_lower.find("v2") != std::string::npos) ? 0 : 1;
      candidates.push_back({di, ext == ".rwkvq" ? 0 : 1, ver_rank, fname, ent.path()});
    }
  }
  if (!candidates.empty()) {
    std::sort(candidates.begin(), candidates.end(), [&](const Candidate& a, const Candidate& b) {
      if (a.dir_rank != b.dir_rank) return a.dir_rank < b.dir_rank;
      if (a.ext_rank != b.ext_rank) return a.ext_rank < b.ext_rank;
      if (a.ver_rank != b.ver_rank) return a.ver_rank < b.ver_rank;
      return is_native_placeholder ? (a.name > b.name) : (a.name < b.name);
    });
    return candidates.front().path;
  }
  return fallback_path;
}

AppConfig AppConfig::load(
    const std::filesystem::path& yaml_path,
    bool load_local_overrides,
    const std::filesystem::path& root_override) {
  AppConfig cfg;
  cfg.root_dir = root_override.empty() ? find_repo_root() : root_override;
  std::filesystem::path resolved_cfg = yaml_path;
  if (!resolved_cfg.is_absolute() && !std::filesystem::exists(resolved_cfg)) {
    resolved_cfg = cfg.root_dir / yaml_path;
  }
  cfg.config_path = resolved_cfg;

  YAML::Node merged(YAML::NodeType::Map);
  std::string base_model_expanded;
  if (std::filesystem::exists(resolved_cfg)) {
    merged = YAML::LoadFile(resolved_cfg.string());
    if (auto rn = merged["rwkv"]; rn && rn.IsMap() && rn["model_path"] && !rn["model_path"].IsNull()) {
      base_model_expanded = expand_env_vars(rn["model_path"].as<std::string>());
    }
  }

  bool shared_local_set_model = false;
  bool profile_local_set_model = false;
  if (load_local_overrides) {
    const auto shared_local = cfg.root_dir / "configs" / "local.yaml";
    std::error_code ec;
    const bool same_as_base =
        std::filesystem::exists(resolved_cfg, ec) &&
        std::filesystem::exists(shared_local, ec) &&
        std::filesystem::equivalent(shared_local, resolved_cfg, ec);
    if (std::filesystem::exists(shared_local) && !same_as_base) {
      auto shared_node = YAML::LoadFile(shared_local.string());
      if (auto rn = shared_node["rwkv"]; rn && rn.IsMap() && rn["model_path"] && !rn["model_path"].IsNull()) {
        if (!rn["model_path"].as<std::string>().empty()) {
          shared_local_set_model = true;
        }
      }
      merged = merge_yaml(merged, shared_node);
    }

    const std::string cfg_fname = resolved_cfg.filename().string();
    const bool is_local_yaml =
        cfg_fname.size() >= 11 && cfg_fname.compare(cfg_fname.size() - 11, 11, ".local.yaml") == 0;
    if (!is_local_yaml) {
      const auto profile_local = resolved_cfg.parent_path() / (resolved_cfg.stem().string() + ".local.yaml");
      if (std::filesystem::exists(profile_local)) {
        auto profile_node = YAML::LoadFile(profile_local.string());
        if (auto rn = profile_node["rwkv"]; rn && rn.IsMap() && rn["model_path"] && !rn["model_path"].IsNull()) {
          if (!rn["model_path"].as<std::string>().empty()) {
            profile_local_set_model = true;
          }
        }
        merged = merge_yaml(merged, profile_node);
      }
    }
  }

  const std::string base_model_norm = normalize_slashes(base_model_expanded);
  if (shared_local_set_model && !profile_local_set_model && get_env("RWKV_MODEL_PATH").empty() &&
      base_model_norm.rfind("checkpoints/", 0) == 0) {
    cfg.model_path_overridden_by_shared_local = true;
  }

  // duplex (parsed before rwkv so phase & phase2_native_adapter_path inform model discovery)
  if (auto n = merged["duplex"]) {
    read_opt(n, "phase", cfg.duplex.phase);
    read_opt(n, "timeslice_ms", cfg.duplex.timeslice_ms);
    read_opt(n, "ring_buffer_capacity", cfg.duplex.ring_buffer_capacity);
    read_opt(n, "snapshot_interval_chars", cfg.duplex.snapshot_interval_chars);
    read_str_env(n, "phase2_bundle_dir", cfg.duplex.phase2_bundle_dir);
    const std::string env_b = get_env("RWKV_PHASE2_BUNDLE_DIR");
    if (!env_b.empty()) cfg.duplex.phase2_bundle_dir = resolve_cli_path(env_b, cfg.root_dir).string();
    read_str_env(n, "phase2_native_adapter_path", cfg.duplex.phase2_native_adapter_path);
    const std::string env_na = get_env("RWKV_NATIVE_ADAPTER_PATH");
    if (!env_na.empty()) cfg.duplex.phase2_native_adapter_path = resolve_cli_path(env_na, cfg.root_dir).string();
    read_str_env(n, "phase2_mode", cfg.duplex.phase2_mode);
    read_str_env(n, "phase2_asr_language", cfg.duplex.phase2_asr_language);
    read_opt(n, "phase2_use_rich_tags", cfg.duplex.phase2_use_rich_tags);
    read_opt(n, "phase2_response_threshold", cfg.duplex.phase2_response_threshold);
    read_opt(n, "phase2_max_tokens_per_slice", cfg.duplex.phase2_max_tokens_per_slice);
    read_str_env(n, "system_prompt", cfg.duplex.system_prompt);

    if (auto p = n["pid_gate"]) {
      read_opt(p, "enabled", cfg.duplex.pid_gate.enabled);
      read_opt(p, "silence_freeze_ms", cfg.duplex.pid_gate.silence_freeze_ms);
      read_opt(p, "pre_roll_ms", cfg.duplex.pid_gate.pre_roll_ms);
    }
    if (auto t = n["turn_taking"]) {
      read_opt(t, "vad_speech_threshold", cfg.duplex.turn_taking.vad_speech_threshold);
      read_opt(t, "barge_in_vad_threshold", cfg.duplex.turn_taking.barge_in_vad_threshold);
      read_opt(t, "rms_speech_threshold", cfg.duplex.turn_taking.rms_speech_threshold);
      read_opt(t, "nearfield_rms_threshold", cfg.duplex.turn_taking.nearfield_rms_threshold);
      read_opt(t, "end_of_turn_silence_ms", cfg.duplex.turn_taking.end_of_turn_silence_ms);
      read_opt(t, "browser_endpoint_silence_ms", cfg.duplex.turn_taking.browser_endpoint_silence_ms);
      read_opt(t, "browser_partial_timeout_ms", cfg.duplex.turn_taking.browser_partial_timeout_ms);
      read_opt(t, "max_listening_ms", cfg.duplex.turn_taking.max_listening_ms);
      read_opt(t, "barge_in_min_speech_ms", cfg.duplex.turn_taking.barge_in_min_speech_ms);
      read_opt(t, "barge_in_confirm_ms", cfg.duplex.turn_taking.barge_in_confirm_ms);
      read_opt(t, "playback_jitter_compensation_ms", cfg.duplex.turn_taking.playback_jitter_compensation_ms);
    }
  } else {
    const std::string env_b = get_env("RWKV_PHASE2_BUNDLE_DIR");
    if (!env_b.empty()) cfg.duplex.phase2_bundle_dir = resolve_cli_path(env_b, cfg.root_dir).string();
    const std::string env_na = get_env("RWKV_NATIVE_ADAPTER_PATH");
    if (!env_na.empty()) cfg.duplex.phase2_native_adapter_path = resolve_cli_path(env_na, cfg.root_dir).string();
  }

  // rwkv
  if (auto n = merged["rwkv"]) {
    read_str_env(n, "backend", cfg.rwkv.backend);
    std::string m_str, v_str;
    read_str_env(n, "model_path", m_str);
    read_str_env(n, "vocab_path", v_str);
    read_str_env(n, "tune_cache", cfg.rwkv.tune_cache);
    read_str_env(n, "tune_cache_dir", cfg.rwkv.tune_cache_dir);
    read_opt(n, "use_wkv32", cfg.rwkv.use_wkv32);
    read_opt(n, "chunk_load", cfg.rwkv.chunk_load);
    read_str_env(n, "cmix_sparse", cfg.rwkv.cmix_sparse);
    read_opt(n, "cuda_graph", cfg.rwkv.cuda_graph);
    read_opt(n, "prefill_chunk_size", cfg.rwkv.prefill_chunk_size);

    const bool native_audio_mode = !cfg.duplex.phase2_native_adapter_path.empty();
    cfg.rwkv.model_path = resolve_model_path(m_str, cfg.duplex.phase, cfg.root_dir, native_audio_mode);
    const std::string env_v = get_env("RWKV_VOCAB_PATH");
    cfg.rwkv.vocab_path = !env_v.empty()
                              ? resolve_cli_path(env_v, cfg.root_dir)
                              : resolve_path(v_str.empty() ? "assets/rwkv_vocab_v20230424.txt" : v_str, cfg.root_dir);
    if (!cfg.rwkv.tune_cache_dir.empty()) {
      auto tcd = resolve_path(cfg.rwkv.tune_cache_dir, cfg.root_dir);
      std::filesystem::create_directories(tcd);
      cfg.rwkv.tune_cache_dir = tcd.string();
    }
  } else {
    const bool native_audio_mode = !cfg.duplex.phase2_native_adapter_path.empty();
    cfg.rwkv.model_path = resolve_model_path("", cfg.duplex.phase, cfg.root_dir, native_audio_mode);
    const std::string env_v = get_env("RWKV_VOCAB_PATH");
    cfg.rwkv.vocab_path = !env_v.empty()
                              ? resolve_cli_path(env_v, cfg.root_dir)
                              : resolve_path("assets/rwkv_vocab_v20230424.txt", cfg.root_dir);
  }

  // sampling
  if (auto n = merged["sampling"]) {
    read_opt(n, "temperature", cfg.sampling.temperature);
    read_opt(n, "top_k", cfg.sampling.top_k);
    read_opt(n, "top_p", cfg.sampling.top_p);
    read_opt(n, "alpha_presence", cfg.sampling.alpha_presence);
    read_opt(n, "alpha_frequency", cfg.sampling.alpha_frequency);
    read_opt(n, "alpha_decay", cfg.sampling.alpha_decay);
    read_opt(n, "max_tokens_per_turn", cfg.sampling.max_tokens_per_turn);
    if (n["stop_tokens"] && n["stop_tokens"].IsSequence()) {
      cfg.sampling.stop_tokens = n["stop_tokens"].as<std::vector<int>>();
    }
  }

  // speech
  if (auto n = merged["speech"]) {
    read_opt(n, "sample_rate_in", cfg.speech.sample_rate_in);
    read_opt(n, "sample_rate_out", cfg.speech.sample_rate_out);
    read_str_env(n, "vad_backend", cfg.speech.vad_backend);
    read_str_env(n, "silero_onnx_path", cfg.speech.silero_onnx_path);
    read_str_env(n, "tts_backend", cfg.speech.tts_backend);
    read_str_env(n, "kokoro_model_dir", cfg.speech.kokoro_model_dir);
    read_str_env(n, "matcha_model_dir", cfg.speech.matcha_model_dir);
    read_opt(n, "local_tts_speaker_id", cfg.speech.local_tts_speaker_id);
    read_opt(n, "local_tts_speed", cfg.speech.local_tts_speed);
    read_opt(n, "local_tts_threads", cfg.speech.local_tts_threads);
    read_str_env(n, "edge_tts_voice", cfg.speech.edge_tts_voice);
    read_str_env(n, "edge_tts_voice_en", cfg.speech.edge_tts_voice_en);
  }

  // server
  if (auto n = merged["server"]) {
    read_str_env(n, "host", cfg.server.host);
    read_opt(n, "port", cfg.server.port);
  }
  return cfg;
}

}  // namespace rwkv_duplex
