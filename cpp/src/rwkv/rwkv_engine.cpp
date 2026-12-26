#include "rwkv/rwkv_engine.h"

#include "audio/npz_reader.h"

#if defined(RWKV_USE_LIGHTNING) || \
    (!defined(RWKV_USE_INFER4CUDA) && defined(__has_include) && \
     __has_include("rwkv/runtime/rwkv_server_backend.hpp"))
#  define RWKV_DUPLEX_BACKEND_LIGHTNING 1
#  include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#  include "rwkv/inference/rwkv_sampler.hpp"
#  include "rwkv/inference/rwkv_tokenizer.hpp"
#  include "rwkv/runtime/rwkv_server_backend.hpp"
#else
#  define RWKV_DUPLEX_BACKEND_LIGHTNING 0
#  if defined(__has_include) && __has_include("rwkv/runtime/gpu_runtime.hpp")
#    include "rwkv/runtime/gpu_runtime.hpp"
#  else
#    include <cuda_fp16.h>
#    include <cuda_runtime.h>
#  endif
#  include "rwkv/inference/sampler.hpp"
#  include "rwkv/inference/tokenizer.hpp"
#  include "rwkv/runtime/model_backend.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace rwkv_duplex {

namespace {

void require_cuda(cudaError_t err, const char* ctx) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(ctx) + ": " + cudaGetErrorString(err));
  }
}

uint64_t align_up_64(uint64_t n) {
  return (n + 63u) & ~uint64_t(63u);
}

void set_env_var(const char* key, const char* val) {
#ifdef _WIN32
  _putenv_s(key, val);
#else
  setenv(key, val, 1);
#endif
}

using PenaltyElem = std::remove_pointer_t<decltype(rwkv7_server::SamplerPenaltyState::penalties.p)>;
static_assert(sizeof(half) == sizeof(uint16_t), "GPU half must be 16-bit IEEE 754");

inline float half_to_f32_host(half h) {
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return fp16_to_fp32(bits);
}

inline half f32_to_half_host(float f) {
  uint16_t bits = fp32_to_fp16(f);
  half h{};
  std::memcpy(&h, &bits, sizeof(bits));
  return h;
}

struct NativeRwkvState final : public RwkvState {
  rwkv7_server::GenerationState gen_state;
  rwkv7_server::DeviceLogits logits;
  rwkv7_server::SamplerPenaltyState penalties;
  rwkv7_fast_v4::DeviceBuffer<half> embed_staging;
  rwkv7_fast_v4::DeviceBuffer<half> hidden_staging;
  std::vector<float> host_logits_scratch;
  bool has_logits = false;
};

struct PinnedSlot {
  bool valid = false;
  bool has_logits = false;
  bool wkv32 = false;
  bool advanced = false;
  uint8_t* shift_host = nullptr;
  uint8_t* wkv_host = nullptr;
  int32_t* elapsed_host = nullptr;
  float* logits_host = nullptr;
  PenaltyElem* penalties_host = nullptr;
};

class NativeRingPool final : public RwkvRingPool {
 public:
  NativeRingPool(const RwkvModelInfo& info, int cap)
      : capacity_(cap),
        use_wkv32_(info.use_wkv32),
        shift_bytes_(info.shift_bytes),
        wkv_bytes_(info.wkv_bytes),
        elapsed_bytes_(info.elapsed_bytes),
        logits_bytes_(static_cast<uint64_t>(info.vocab_size) * sizeof(float)),
        penalties_bytes_(static_cast<uint64_t>(info.vocab_size) * sizeof(PenaltyElem)) {
    const uint64_t off_shift = 0;
    const uint64_t off_wkv = align_up_64(off_shift + shift_bytes_);
    const uint64_t off_elapsed = align_up_64(off_wkv + wkv_bytes_);
    const uint64_t off_logits = align_up_64(off_elapsed + elapsed_bytes_);
    const uint64_t off_penalties = align_up_64(off_logits + logits_bytes_);
    slot_stride_ = align_up_64(off_penalties + penalties_bytes_);

    const uint64_t total = slot_stride_ * static_cast<uint64_t>(capacity_);
    require_cuda(
        cudaHostAlloc(reinterpret_cast<void**>(&pinned_arena_), static_cast<size_t>(total), cudaHostAllocDefault),
        "cudaHostAlloc ring buffer");
    require_cuda(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "create copy stream");
    require_cuda(cudaEventCreateWithFlags(&order_event_, cudaEventDisableTiming), "create order event");

    slots_.resize(static_cast<size_t>(capacity_));
    for (int i = 0; i < capacity_; ++i) {
      uint8_t* base = pinned_arena_ + static_cast<uint64_t>(i) * slot_stride_;
      auto& s = slots_[static_cast<size_t>(i)];
      s.shift_host = base + off_shift;
      s.wkv_host = base + off_wkv;
      s.elapsed_host = reinterpret_cast<int32_t*>(base + off_elapsed);
      s.logits_host = reinterpret_cast<float*>(base + off_logits);
      s.penalties_host = reinterpret_cast<PenaltyElem*>(base + off_penalties);
    }
  }

  ~NativeRingPool() override {
    if (copy_stream_) {
      (void)cudaStreamSynchronize(copy_stream_);
      (void)cudaStreamDestroy(copy_stream_);
    }
    if (order_event_) (void)cudaEventDestroy(order_event_);
    if (pinned_arena_) (void)cudaFreeHost(pinned_arena_);
  }

  int capacity() const override { return capacity_; }
  uint64_t bytes_per_slot() const override { return slot_stride_; }

  double capture(int slot_idx, const RwkvState& src_base) override {
    const auto& src = dynamic_cast<const NativeRwkvState&>(src_base);
    auto& slot = slots_.at(static_cast<size_t>(slot_idx));
    const auto t0 = std::chrono::steady_clock::now();

    require_cuda(cudaEventRecord(order_event_, nullptr), "record compute event");
    require_cuda(cudaStreamWaitEvent(copy_stream_, order_event_, 0), "wait compute event");

    const auto& gs = src.gen_state;
    require_cuda(cudaMemcpyAsync(slot.shift_host, gs.shift.p, static_cast<size_t>(shift_bytes_),
                                 cudaMemcpyDeviceToHost, copy_stream_), "capture shift");
    if (use_wkv32_) {
      require_cuda(cudaMemcpyAsync(slot.wkv_host, gs.wkv_state32.p, static_cast<size_t>(wkv_bytes_),
                                   cudaMemcpyDeviceToHost, copy_stream_), "capture wkv32");
    } else {
      require_cuda(cudaMemcpyAsync(slot.wkv_host, gs.wkv_state.p, static_cast<size_t>(wkv_bytes_),
                                   cudaMemcpyDeviceToHost, copy_stream_), "capture wkv16");
    }
    require_cuda(cudaMemcpyAsync(slot.elapsed_host, gs.elapsed.p, static_cast<size_t>(elapsed_bytes_),
                                 cudaMemcpyDeviceToHost, copy_stream_), "capture elapsed");
    if (src.has_logits && src.logits.values.p) {
      require_cuda(cudaMemcpyAsync(slot.logits_host, src.logits.values.p, static_cast<size_t>(logits_bytes_),
                                   cudaMemcpyDeviceToHost, copy_stream_), "capture logits");
    }
    if (src.penalties.penalties.p) {
      require_cuda(cudaMemcpyAsync(slot.penalties_host, src.penalties.penalties.p, static_cast<size_t>(penalties_bytes_),
                                   cudaMemcpyDeviceToHost, copy_stream_), "capture penalties");
    }
    require_cuda(cudaStreamSynchronize(copy_stream_), "sync capture");

    slot.valid = true;
    slot.has_logits = src.has_logits;
    slot.wkv32 = gs.wkv32;
    slot.advanced = gs.advanced;

    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  double restore(int slot_idx, RwkvState& dst_base, bool restore_penalties) override {
    auto& dst = dynamic_cast<NativeRwkvState&>(dst_base);
    const auto& slot = slots_.at(static_cast<size_t>(slot_idx));
    if (!slot.valid) throw std::runtime_error("Cannot restore uninitialized ring buffer slot");

    const auto t0 = std::chrono::steady_clock::now();
    require_cuda(cudaEventRecord(order_event_, nullptr), "record pre-restore");
    require_cuda(cudaStreamWaitEvent(copy_stream_, order_event_, 0), "wait pre-restore");

    auto& gs = dst.gen_state;
    require_cuda(cudaMemcpyAsync(gs.shift.p, slot.shift_host, static_cast<size_t>(shift_bytes_),
                                 cudaMemcpyHostToDevice, copy_stream_), "restore shift");
    if (use_wkv32_) {
      require_cuda(cudaMemcpyAsync(gs.wkv_state32.p, slot.wkv_host, static_cast<size_t>(wkv_bytes_),
                                   cudaMemcpyHostToDevice, copy_stream_), "restore wkv32");
    } else {
      require_cuda(cudaMemcpyAsync(gs.wkv_state.p, slot.wkv_host, static_cast<size_t>(wkv_bytes_),
                                   cudaMemcpyHostToDevice, copy_stream_), "restore wkv16");
    }
    require_cuda(cudaMemcpyAsync(gs.elapsed.p, slot.elapsed_host, static_cast<size_t>(elapsed_bytes_),
                                 cudaMemcpyHostToDevice, copy_stream_), "restore elapsed");
    if (slot.has_logits && dst.logits.values.p) {
      require_cuda(cudaMemcpyAsync(dst.logits.values.p, slot.logits_host, static_cast<size_t>(logits_bytes_),
                                   cudaMemcpyHostToDevice, copy_stream_), "restore logits");
    }
    if (dst.penalties.penalties.p) {
      if (restore_penalties) {
        require_cuda(cudaMemcpyAsync(dst.penalties.penalties.p, slot.penalties_host,
                                     static_cast<size_t>(penalties_bytes_),
                                     cudaMemcpyHostToDevice, copy_stream_), "restore penalties");
      } else {
        require_cuda(cudaMemsetAsync(dst.penalties.penalties.p, 0, static_cast<size_t>(penalties_bytes_),
                                     copy_stream_), "zero penalties");
      }
    }
    require_cuda(cudaStreamSynchronize(copy_stream_), "sync restore");

    dst.has_logits = slot.has_logits;
    gs.wkv32 = slot.wkv32;
    gs.advanced = slot.advanced;

    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

 private:
  int capacity_;
  bool use_wkv32_;
  uint64_t shift_bytes_;
  uint64_t wkv_bytes_;
  uint64_t elapsed_bytes_;
  uint64_t logits_bytes_;
  uint64_t penalties_bytes_;
  uint64_t slot_stride_ = 0;
  uint8_t* pinned_arena_ = nullptr;
  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t order_event_ = nullptr;
  std::vector<PinnedSlot> slots_;
};

class NativeRwkvEngine final : public RwkvEngine {
 public:
  explicit NativeRwkvEngine(const RwkvEngineConfig& cfg) {
#ifdef RWKV_USE_HIP
    set_env_var("RWKV_HIP_DECODE_GRAPH", cfg.cuda_graph ? "1" : "0");
#else
    set_env_var("RWKV_CUDA_GRAPH", cfg.cuda_graph ? "1" : "0");
#endif
    if (!std::filesystem::exists(cfg.model_path)) {
      throw std::runtime_error("RWKV model not found: " + cfg.model_path.string());
    }
    if (!std::filesystem::exists(cfg.vocab_path)) {
      throw std::runtime_error("RWKV vocab not found: " + cfg.vocab_path.string());
    }
    tokenizer_ = std::make_shared<rwkv7_server::TrieTokenizer>();
    if (tokenizer_->load(cfg.vocab_path.string()) != rwkv7_server::kTokenizerSuccess) {
      throw std::runtime_error("Failed to load RWKV vocab: " + cfg.vocab_path.string());
    }

    const std::string sparse = cfg.cmix_sparse.empty() ? "no-fc" : cfg.cmix_sparse;
    model_ = std::make_shared<rwkv7_server::ModelBackend>(
        cfg.model_path.string(),
        cfg.use_wkv32,
        cfg.chunk_load,
        sparse,
        cfg.tune_cache,
        cfg.retune,
        cfg.tune_cache_dir);

    auto probe = model_->create_state(1);
    info_.vocab_size = model_->vocab_size();
    info_.hidden_size = model_->hidden_size();
    info_.num_layers = model_->num_layers();
    info_.use_wkv32 = cfg.use_wkv32;
    info_.shift_bytes = probe.shift.n * sizeof(half);
    info_.wkv_bytes = cfg.use_wkv32 ? probe.wkv_state32.n * sizeof(float) : probe.wkv_state.n * sizeof(half);
    info_.elapsed_bytes = probe.elapsed.n * sizeof(int32_t);
    info_.total_state_bytes = info_.shift_bytes + info_.wkv_bytes + info_.elapsed_bytes;
#if defined(RWKV_USE_HIP)
    name_ = "RWKV-Lightning-HIP (" + cfg.model_path.filename().string() + ")";
#elif RWKV_DUPLEX_BACKEND_LIGHTNING
    name_ = "RWKV-Lightning-CUDA (" + cfg.model_path.filename().string() + ")";
#else
    name_ = "RWKV-Infer4CUDA (" + cfg.model_path.filename().string() + ")";
#endif
  }

  std::string name() const override { return name_; }
  RwkvModelInfo info() const override { return info_; }

  std::optional<std::pair<double, double>> vram_info_mb() const override {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return std::nullopt;
    const double mb = 1024.0 * 1024.0;
    return std::make_pair(static_cast<double>(total_b - free_b) / mb, static_cast<double>(total_b) / mb);
  }

  std::vector<int> encode(const std::string& utf8_text) const override {
    return tokenizer_->encode(utf8_text);
  }

  std::string decode(const std::vector<int>& token_ids) const override {
    return tokenizer_->decode(token_ids);
  }

  std::unique_ptr<RwkvState> create_state() const override {
    auto st = std::make_unique<NativeRwkvState>();
    st->gen_state = model_->create_state(1);
    init_state_buffers(*st);
    return st;
  }

  std::unique_ptr<RwkvState> load_state_pth(const std::filesystem::path& pth_path) const override {
    auto st = std::make_unique<NativeRwkvState>();
    st->gen_state = model_->load_state_from_pth(pth_path.string(), 1);
    init_state_buffers(*st);
    return st;
  }

  void reset_state(RwkvState& st_base) const override {
    auto& st = dynamic_cast<NativeRwkvState&>(st_base);
    st.gen_state = model_->create_state(1);
    st.penalties.penalties.zero("reset penalties");
    st.logits.values.zero("reset logits");
    st.has_logits = false;
    require_cuda(cudaStreamSynchronize(nullptr), "sync reset_state");
  }

  void reset_sampler(RwkvState& st_base) const override {
    auto& st = dynamic_cast<NativeRwkvState&>(st_base);
    st.penalties.penalties.zero("reset penalties");
    require_cuda(cudaStreamSynchronize(nullptr), "sync reset_sampler");
  }

  template <typename Elem>
  static void decay_penalties_impl(Elem* device_ptr, size_t n, float clamped_factor,
                                   const std::vector<int>& boost_tokens, float boost_amount) {
    if constexpr (std::is_same_v<Elem, float>) {
      // Legacy RWKV-Infer4CUDA (< 0.1.1) & older rwkv_lightning_cuda: single FP32 penalty count per token
      std::vector<float> buf(n, 0.0f);
      require_cuda(cudaMemcpy(buf.data(), device_ptr, n * sizeof(float), cudaMemcpyDeviceToHost),
                   "decay penalties D2H");
      for (float& v : buf) {
        if (v != 0.0f) {
          v *= clamped_factor;
          if (!std::isfinite(v) || std::abs(v) < 1e-4f) v = 0.0f;
        }
      }
      if (boost_amount > 0.0f) {
        for (int tid : boost_tokens) {
          if (tid > 0 && static_cast<size_t>(tid) < n) {
            buf[static_cast<size_t>(tid)] += boost_amount;
          }
        }
      }
      require_cuda(cudaMemcpy(device_ptr, buf.data(), n * sizeof(float), cudaMemcpyHostToDevice),
                   "decay penalties H2D");
    } else {
      // RWKV-Infer4CUDA >= 0.1.1 & rwkv_lightning_cuda (Albatross-aligned):
      // TokenHistory { half presence; half count; }
      std::vector<Elem> buf(n);
      require_cuda(cudaMemcpy(buf.data(), device_ptr, n * sizeof(Elem), cudaMemcpyDeviceToHost),
                   "decay token history D2H");
      const half zero_h = f32_to_half_host(0.0f);
      for (auto& h : buf) {
        float pres = half_to_f32_host(h.presence);
        float cnt = half_to_f32_host(h.count);
        if (pres != 0.0f) {
          pres *= clamped_factor;
          h.presence = (!std::isfinite(pres) || std::abs(pres) < 1e-3f) ? zero_h : f32_to_half_host(pres);
        }
        if (cnt != 0.0f) {
          cnt *= clamped_factor;
          h.count = (!std::isfinite(cnt) || std::abs(cnt) < 1e-3f) ? zero_h : f32_to_half_host(cnt);
        }
      }
      if (boost_amount > 0.0f) {
        for (int tid : boost_tokens) {
          if (tid > 0 && static_cast<size_t>(tid) < n) {
            auto& h = buf[static_cast<size_t>(tid)];
            float cnt = half_to_f32_host(h.count);
            if (!std::isfinite(cnt)) cnt = 0.0f;
            cnt = std::min(cnt + boost_amount, 200.0f);
            h.count = f32_to_half_host(cnt);
          }
        }
      }
      require_cuda(cudaMemcpy(device_ptr, buf.data(), n * sizeof(Elem), cudaMemcpyHostToDevice),
                   "decay token history H2D");
    }
  }

  void decay_sampler(RwkvState& st_base, float factor,
                     const std::vector<int>& boost_tokens, float boost_amount) const override {
    auto& st = dynamic_cast<NativeRwkvState&>(st_base);
    if (!st.penalties.penalties.p || st.penalties.penalties.n == 0) return;
    decay_penalties_impl(
        st.penalties.penalties.p,
        st.penalties.penalties.n,
        std::clamp(factor, 0.0f, 1.0f),
        boost_tokens,
        boost_amount);
  }

  void copy_state_d2d(const RwkvState& src_base, RwkvState& dst_base) const override {
    const auto& src = dynamic_cast<const NativeRwkvState&>(src_base);
    auto& dst = dynamic_cast<NativeRwkvState&>(dst_base);
    model_->copy_state_slice(src.gen_state, 0, dst.gen_state, 0, 1);
    if (src.has_logits && src.logits.values.p && dst.logits.values.p) {
      model_->copy_logits_slice(src.logits, 0, dst.logits, 0, 1);
      dst.has_logits = true;
    } else {
      dst.has_logits = false;
    }
    rwkv7_server::copy_sampler_row(src.penalties, 0, dst.penalties, 0);
  }

  int get_elapsed(const RwkvState& st_base) const override {
    const auto& st = dynamic_cast<const NativeRwkvState&>(st_base);
    int32_t val = 0;
    if (st.gen_state.elapsed.p && st.gen_state.elapsed.n > 0) {
      require_cuda(cudaMemcpy(&val, st.gen_state.elapsed.p, sizeof(int32_t), cudaMemcpyDeviceToHost), "elapsed D2H");
    }
    return static_cast<int>(val);
  }

  void forward_prefill(RwkvState& st_base, const std::vector<int>& tokens, int chunk_size) const override {
    if (tokens.empty()) return;
    auto& st = dynamic_cast<NativeRwkvState&>(st_base);
    const int step = chunk_size > 0 ? chunk_size : 128;
    for (size_t off = 0; off < tokens.size(); off += static_cast<size_t>(step)) {
      const size_t n = std::min(static_cast<size_t>(step), tokens.size() - off);
      std::vector<int64_t> chunk(n);
      for (size_t i = 0; i < n; ++i) chunk[i] = static_cast<int64_t>(tokens[off + i]);
      if (n == 1) {
        model_->forward_decode(chunk, st.gen_state, st.logits);
      } else {
        model_->forward_prefill({std::move(chunk)}, st.gen_state, st.logits);
      }
    }
    st.has_logits = true;
  }

  void forward_decode(RwkvState& st_base, int token_id) const override {
    auto& st = dynamic_cast<NativeRwkvState&>(st_base);
    model_->forward_decode({static_cast<int64_t>(token_id)}, st.gen_state, st.logits);
    st.has_logits = true;
  }

  void forward_embeds_f16(
      RwkvState& st_base, const uint16_t* embeds_f16, int seq_len, bool apply_ln0) const override {
    if (seq_len <= 0) return;
    auto& st = dynamic_cast<NativeRwkvState&>(st_base);
    const size_t elems = static_cast<size_t>(seq_len) * static_cast<size_t>(info_.hidden_size);
    st.embed_staging.resize(elems, "embed staging");
    require_cuda(cudaMemcpy(st.embed_staging.p, embeds_f16, elems * sizeof(uint16_t), cudaMemcpyHostToDevice),
                 "embeds H2D");
    model_->forward_embeds(st.embed_staging.p, 1, seq_len, apply_ln0, st.gen_state, st.logits, nullptr, nullptr);
    st.has_logits = true;
  }

  std::vector<float> forward_embeds_hidden_f16(
      RwkvState& st_base, const uint16_t* embeds_f16, int seq_len, bool apply_ln0) const override {
    if (seq_len <= 0) return {};
    auto& st = dynamic_cast<NativeRwkvState&>(st_base);
    const size_t hidden = static_cast<size_t>(info_.hidden_size);
    const size_t elems = static_cast<size_t>(seq_len) * hidden;
    st.embed_staging.resize(elems, "embed staging");
    st.hidden_staging.resize(hidden, "hidden staging");
    require_cuda(cudaMemcpy(st.embed_staging.p, embeds_f16, elems * sizeof(uint16_t), cudaMemcpyHostToDevice),
                 "embeds H2D");
    model_->forward_embeds(st.embed_staging.p, 1, seq_len, apply_ln0, st.gen_state, st.logits,
                           st.hidden_staging.p, nullptr);
    std::vector<uint16_t> h16(hidden);
    require_cuda(cudaMemcpy(h16.data(), st.hidden_staging.p, hidden * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                 "hidden D2H");
    st.has_logits = true;

    std::vector<float> out(hidden);
    for (size_t i = 0; i < hidden; ++i) out[i] = fp16_to_fp32(h16[i]);
    return out;
  }

  std::vector<uint16_t> lookup_raw_embeds_f16(const std::vector<int>& token_ids) const override {
    const half* raw_emb = model_->raw_embedding_table_gpu();
    const size_t hidden = static_cast<size_t>(info_.hidden_size);
    std::vector<uint16_t> out(token_ids.size() * hidden);
    for (size_t i = 0; i < token_ids.size(); ++i) {
      const int tok = token_ids[i];
      if (tok < 0 || tok >= info_.vocab_size) throw std::runtime_error("token_id out of range");
      require_cuda(cudaMemcpy(out.data() + i * hidden, raw_emb + static_cast<size_t>(tok) * hidden,
                              hidden * sizeof(half), cudaMemcpyDeviceToHost), "raw emb D2H");
    }
    return out;
  }

  std::vector<float> get_token_logits_f32(
      const RwkvState& st_base, const std::vector<int>& token_ids) const override {
    const auto& st = dynamic_cast<const NativeRwkvState&>(st_base);
    if (!st.has_logits) throw std::runtime_error("logits unavailable");
    std::vector<float> out(token_ids.size());
    for (size_t i = 0; i < token_ids.size(); ++i) {
      require_cuda(cudaMemcpy(&out[i], st.logits.values.p + token_ids[i], sizeof(float), cudaMemcpyDeviceToHost),
                   "token logit D2H");
    }
    return out;
  }

  int sample(RwkvState& st_base, const SamplingParams& params) const override {
    auto& st = dynamic_cast<NativeRwkvState&>(st_base);
    if (!st.has_logits) throw std::runtime_error("cannot sample without logits");
    if (params.temperature <= 0.0 && params.alpha_presence == 0.0 && params.alpha_frequency == 0.0) {
      st.host_logits_scratch.resize(static_cast<size_t>(info_.vocab_size));
      require_cuda(cudaMemcpy(st.host_logits_scratch.data(), st.logits.values.p,
                              static_cast<size_t>(info_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost),
                   "greedy logits D2H");
      int best = 0;
      float best_v = -std::numeric_limits<float>::infinity();
      for (int i = 0; i < info_.vocab_size; ++i) {
        if (st.host_logits_scratch[static_cast<size_t>(i)] > best_v) {
          best_v = st.host_logits_scratch[static_cast<size_t>(i)];
          best = i;
        }
      }
      return best;
    }
    rwkv7_server::GenerateOptions opts;
    opts.temperature = std::clamp(params.temperature > 0.0 ? params.temperature : 0.001, 0.001, 1000.0);
    opts.top_k = params.temperature <= 0.0 ? 1 : std::max(1, params.top_k);
    opts.top_p = params.top_p;
    opts.alpha_presence = params.alpha_presence;
    opts.alpha_frequency = params.alpha_frequency;
    opts.alpha_decay = params.alpha_decay;
    return rwkv7_server::sample_repetition_temperature_topk_topp(st.logits, st.penalties, opts);
  }

  std::unique_ptr<RwkvRingPool> create_ring_pool(int capacity) const override {
    return std::make_unique<NativeRingPool>(info_, capacity);
  }

 private:
  void init_state_buffers(NativeRwkvState& st) const {
    const int vocab = model_->vocab_size();
    st.penalties = rwkv7_server::make_sampler_penalties(vocab, 1);
    st.logits.rows = 1;
    st.logits.vocab_size = vocab;
    st.logits.values.resize(static_cast<size_t>(vocab), "alloc logits");
    st.logits.values.zero("zero logits");
    st.has_logits = false;
  }

  std::shared_ptr<rwkv7_server::ModelBackend> model_;
  std::shared_ptr<rwkv7_server::TrieTokenizer> tokenizer_;
  RwkvModelInfo info_;
  std::string name_;
};

// Lightweight CPU Mock engine for `--mock` UI preview & unit tests without GPU
struct MockRwkvState final : public RwkvState {
  int elapsed = 0;
  int sample_step = 0;
  std::vector<float> hidden;
};

class MockRingPool final : public RwkvRingPool {
 public:
  explicit MockRingPool(int cap) : cap_(cap), slots_(static_cast<size_t>(cap)) {}
  int capacity() const override { return cap_; }
  uint64_t bytes_per_slot() const override { return 4096; }
  double capture(int idx, const RwkvState& src) override {
    const auto& s = dynamic_cast<const MockRwkvState&>(src);
    slots_.at(static_cast<size_t>(idx)) = s;
    return 0.05;
  }
  double restore(int idx, RwkvState& dst, bool) override {
    dynamic_cast<MockRwkvState&>(dst) = slots_.at(static_cast<size_t>(idx));
    return 0.05;
  }

 private:
  int cap_;
  std::vector<MockRwkvState> slots_;
};

class MockRwkvEngine final : public RwkvEngine {
 public:
  MockRwkvEngine() {
    info_.vocab_size = 65536;
    info_.hidden_size = 256;
    info_.num_layers = 4;
    info_.total_state_bytes = 4096;
  }
  std::string name() const override { return "MockRWKVBackend (CPU)"; }
  RwkvModelInfo info() const override { return info_; }
  std::optional<std::pair<double, double>> vram_info_mb() const override { return std::nullopt; }
  std::vector<int> encode(const std::string& utf8_text) const override {
    std::vector<int> ids;
    for (unsigned char c : utf8_text) ids.push_back(static_cast<int>(c) + 1);
    return ids;
  }
  std::string decode(const std::vector<int>& ids) const override {
    std::string out;
    for (int id : ids) {
      if (id > 0 && id <= 256) out.push_back(static_cast<char>(id - 1));
    }
    return out;
  }
  std::unique_ptr<RwkvState> create_state() const override {
    auto s = std::make_unique<MockRwkvState>();
    s->hidden.assign(static_cast<size_t>(info_.hidden_size), 0.0f);
    return s;
  }
  std::unique_ptr<RwkvState> load_state_pth(const std::filesystem::path&) const override {
    return create_state();
  }
  void reset_state(RwkvState& st) const override {
    auto& s = dynamic_cast<MockRwkvState&>(st);
    s.elapsed = 0;
    s.sample_step = 0;
    std::fill(s.hidden.begin(), s.hidden.end(), 0.0f);
  }
  void reset_sampler(RwkvState& st) const override {
    dynamic_cast<MockRwkvState&>(st).sample_step = 0;
  }
  void decay_sampler(RwkvState& st, float /*factor*/,
                     const std::vector<int>& /*boost_tokens*/, float /*boost_amount*/) const override {
    dynamic_cast<MockRwkvState&>(st).sample_step = 0;
  }
  void copy_state_d2d(const RwkvState& src, RwkvState& dst) const override {
    dynamic_cast<MockRwkvState&>(dst) = dynamic_cast<const MockRwkvState&>(src);
  }
  int get_elapsed(const RwkvState& st) const override {
    return dynamic_cast<const MockRwkvState&>(st).elapsed;
  }
  void forward_prefill(RwkvState& st, const std::vector<int>& tokens, int) const override {
    dynamic_cast<MockRwkvState&>(st).elapsed += static_cast<int>(tokens.size());
  }
  void forward_decode(RwkvState& st, int) const override {
    dynamic_cast<MockRwkvState&>(st).elapsed += 1;
  }
  void forward_embeds_f16(RwkvState& st, const uint16_t*, int seq_len, bool) const override {
    dynamic_cast<MockRwkvState&>(st).elapsed += seq_len;
  }
  std::vector<float> forward_embeds_hidden_f16(
      RwkvState& st, const uint16_t*, int seq_len, bool) const override {
    auto& s = dynamic_cast<MockRwkvState&>(st);
    s.elapsed += seq_len;
    return s.hidden;
  }
  std::vector<uint16_t> lookup_raw_embeds_f16(const std::vector<int>& ids) const override {
    return std::vector<uint16_t>(ids.size() * static_cast<size_t>(info_.hidden_size), 0);
  }
  std::vector<float> get_token_logits_f32(const RwkvState&, const std::vector<int>& ids) const override {
    return std::vector<float>(ids.size(), 0.0f);
  }
  int sample(RwkvState& st, const SamplingParams&) const override {
    auto& s = dynamic_cast<MockRwkvState&>(st);
    const std::string reply = "OK, mock C++20 reply.";
    if (s.sample_step >= static_cast<int>(reply.size())) return 0;
    return static_cast<unsigned char>(reply[static_cast<size_t>(s.sample_step++)]) + 1;
  }
  std::unique_ptr<RwkvRingPool> create_ring_pool(int capacity) const override {
    return std::make_unique<MockRingPool>(capacity);
  }

 private:
  RwkvModelInfo info_;
};

}  // namespace

std::unique_ptr<RwkvEngine> RwkvEngine::create(const RwkvEngineConfig& cfg) {
  if (cfg.backend == "mock") {
    return std::make_unique<MockRwkvEngine>();
  }
  return std::make_unique<NativeRwkvEngine>(cfg);
}

}  // namespace rwkv_duplex
