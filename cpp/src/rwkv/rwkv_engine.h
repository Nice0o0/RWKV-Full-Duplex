#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace rwkv_duplex {

struct RwkvModelInfo {
  int vocab_size = 65536;
  int hidden_size = 2560;
  int num_layers = 32;
  bool use_wkv32 = false;
  uint64_t shift_bytes = 0;
  uint64_t wkv_bytes = 0;
  uint64_t elapsed_bytes = 0;
  uint64_t total_state_bytes = 0;
};

struct SamplingParams {
  double temperature = 0.6;
  int top_k = 20;
  double top_p = 0.5;
  double alpha_presence = 0.25;
  double alpha_frequency = 0.1;
  double alpha_decay = 0.996;
  int max_tokens_per_turn = 256;
  std::vector<int> stop_tokens = {0};
};

struct RwkvEngineConfig {
  std::string backend = "native";  // "native" | "mock"
  std::filesystem::path model_path;
  std::filesystem::path vocab_path;
  std::string tune_cache;
  std::string tune_cache_dir;
  bool use_wkv32 = false;
  bool chunk_load = false;
  std::string cmix_sparse = "no-fc";
  bool cuda_graph = true;
  bool retune = false;
  int prefill_chunk_size = 128;
};

// Opaque handle representing one active RWKV-7 recurrent state (+ device logits & penalties)
struct RwkvState {
  virtual ~RwkvState() = default;
};

// Opaque handle representing a Pinned CPU RAM ring buffer (64 slots, 0 extra GPU VRAM)
struct RwkvRingPool {
  virtual ~RwkvRingPool() = default;
  virtual int capacity() const = 0;
  virtual uint64_t bytes_per_slot() const = 0;
  virtual double capture(int slot_idx, const RwkvState& src) = 0;
  virtual double restore(int slot_idx, RwkvState& dst, bool restore_penalties = true) = 0;
};

// Direct C++20 abstraction over RWKV-Infer4CUDA (`rwkv::backend`) and `--mock` backend
class RwkvEngine {
 public:
  static std::unique_ptr<RwkvEngine> create(const RwkvEngineConfig& cfg);

  virtual ~RwkvEngine() = default;
  virtual std::string name() const = 0;
  virtual RwkvModelInfo info() const = 0;
  virtual std::optional<std::pair<double, double>> vram_info_mb() const = 0;  // (used_mb, total_mb)

  virtual std::vector<int> encode(const std::string& utf8_text) const = 0;
  virtual std::string decode(const std::vector<int>& token_ids) const = 0;

  virtual std::unique_ptr<RwkvState> create_state() const = 0;
  virtual std::unique_ptr<RwkvState> load_state_pth(const std::filesystem::path& pth_path) const = 0;
  virtual void reset_state(RwkvState& state) const = 0;
  virtual void reset_sampler(RwkvState& state) const = 0;
  virtual void decay_sampler(RwkvState& state, float factor = 0.70f,
                             const std::vector<int>& boost_tokens = {}, float boost_amount = 0.0f) const = 0;
  virtual void copy_state_d2d(const RwkvState& src, RwkvState& dst) const = 0;
  virtual int get_elapsed(const RwkvState& state) const = 0;

  virtual void forward_prefill(RwkvState& state, const std::vector<int>& tokens, int chunk_size = 128) const = 0;
  virtual void forward_decode(RwkvState& state, int token_id) const = 0;
  virtual void forward_embeds_f16(
      RwkvState& state, const uint16_t* embeds_f16, int seq_len, bool apply_ln0 = true) const = 0;
  virtual std::vector<float> forward_embeds_hidden_f16(
      RwkvState& state, const uint16_t* embeds_f16, int seq_len, bool apply_ln0 = true) const = 0;
  virtual std::vector<uint16_t> lookup_raw_embeds_f16(const std::vector<int>& token_ids) const = 0;
  virtual std::vector<float> get_token_logits_f32(
      const RwkvState& state, const std::vector<int>& token_ids) const = 0;
  virtual int sample(RwkvState& state, const SamplingParams& params) const = 0;

  virtual std::unique_ptr<RwkvRingPool> create_ring_pool(int capacity) const = 0;
};

}  // namespace rwkv_duplex
