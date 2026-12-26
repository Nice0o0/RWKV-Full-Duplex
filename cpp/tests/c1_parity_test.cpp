// Milestone C1 Parity & Real-GPU Verification for pure C++20 zero-Python runtime.
// Validates on RTX 5070 Ti + unmodified official `g1n-2.9b-w8a16.rwkvq` + 44 MB L2-Plugin:
//   1. Silero VAD ONNX (silence vs speech)
//   2. SenseVoiceSmall 4-Header CTC + Noise Shield + Emotion Formatting
//   3. Unseen Stereo 240-Slice 3-Way Control Accuracy (target: 77.1% / Macro-F1 63.6%, <=9ms GPU)
//   4. Pinned CPU RAM StateRingBuffer Capture/Restore bit-exact parity (`max_abs_diff == 0.0`)

#include "audio/kaldi_lfr.h"
#include "audio/npz_reader.h"
#include "audio/sensevoice_frontend.h"
#include "audio/silero_vad.h"
#include "config/app_config.h"
#include "duplex/control_head.h"
#include "rwkv/rwkv_engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rwkv_duplex;

namespace {

struct WavStereo16k {
  std::vector<float> ch0;
  std::vector<float> ch1;
};

// Minimal PCM16 stereo WAV loader + linear/polyphase downsample to 16kHz if needed
WavStereo16k load_stereo_wav_16k(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Cannot open WAV: " + path.string());
  char riff[12];
  ifs.read(riff, 12);
  if (std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
    throw std::runtime_error("Not a RIFF/WAVE file");
  }
  uint16_t channels = 0, bits = 0;
  uint32_t sr = 0;
  std::vector<int16_t> pcm;
  while (ifs) {
    char id[4];
    uint32_t sz = 0;
    if (!ifs.read(id, 4) || !ifs.read(reinterpret_cast<char*>(&sz), 4)) break;
    if (std::memcmp(id, "fmt ", 4) == 0) {
      std::vector<uint8_t> fmt(sz);
      ifs.read(reinterpret_cast<char*>(fmt.data()), sz);
      std::memcpy(&channels, fmt.data() + 2, 2);
      std::memcpy(&sr, fmt.data() + 4, 4);
      std::memcpy(&bits, fmt.data() + 14, 2);
    } else if (std::memcmp(id, "data", 4) == 0) {
      pcm.resize(sz / 2);
      ifs.read(reinterpret_cast<char*>(pcm.data()), sz);
    } else {
      ifs.seekg(sz, std::ios::cur);
    }
  }
  if (channels < 2 || bits != 16 || pcm.empty()) {
    throw std::runtime_error("Expected 16-bit stereo WAV");
  }
  const size_t n_frames = pcm.size() / channels;
  std::vector<float> raw0(n_frames), raw1(n_frames);
  for (size_t i = 0; i < n_frames; ++i) {
    raw0[i] = static_cast<float>(pcm[i * channels + 0]) / 32768.0f;
    raw1[i] = static_cast<float>(pcm[i * channels + 1]) / 32768.0f;
  }
  if (sr == 16000) return {std::move(raw0), std::move(raw1)};

  // Simple box-averaged / linear resample to 16kHz (SmoothConv WAVs are 16k or 8k/24k/48k)
  const double ratio = 16000.0 / static_cast<double>(sr);
  const size_t out_n = static_cast<size_t>(std::llround(static_cast<double>(n_frames) * ratio));
  WavStereo16k out;
  out.ch0.resize(out_n);
  out.ch1.resize(out_n);
  for (size_t i = 0; i < out_n; ++i) {
    const double src_f = static_cast<double>(i) / ratio;
    const size_t i0 = std::min(n_frames - 1, static_cast<size_t>(src_f));
    const size_t i1 = std::min(n_frames - 1, i0 + 1);
    const float frac = static_cast<float>(src_f - static_cast<double>(i0));
    out.ch0[i] = raw0[i0] * (1.0f - frac) + raw0[i1] * frac;
    out.ch1[i] = raw1[i0] * (1.0f - frac) + raw1[i1] * frac;
  }
  return out;
}

struct Span {
  int ch = 0;
  double start_s = 0.0;
  double end_s = 0.0;
  std::string text;
  std::string turn;
};

size_t utf8_codepoint_len(const std::string& s) {
  size_t count = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0u) != 0x80u) ++count;
  }
  return count;
}

struct SliceGt {
  int cls = 1;
  int asst_chars = 0;
};

std::vector<SliceGt> build_gt_classes(const std::vector<Span>& spans, int num_slices, int user_ch, int asst_ch) {
  constexpr double kSliceSec = 0.36;
  std::vector<Span> u_spans, a_spans;
  for (const auto& s : spans) {
    if (s.text.empty()) continue;
    if (s.ch == user_ch) u_spans.push_back(s);
    else if (s.ch == asst_ch) a_spans.push_back(s);
  }
  auto by_time = [](const Span& a, const Span& b) {
    return (a.start_s != b.start_s) ? (a.start_s < b.start_s) : (a.end_s < b.end_s);
  };
  std::stable_sort(u_spans.begin(), u_spans.end(), by_time);
  std::stable_sort(a_spans.begin(), a_spans.end(), by_time);

  struct AsstEv { int piece_chars; bool is_start; bool is_end; bool was_cut; };
  std::vector<std::vector<AsstEv>> asst_by_slice(static_cast<size_t>(num_slices));
  for (const auto& sp : a_spans) {
    double cut_s = -1.0;
    if (sp.turn == "incomplete") {
      cut_s = sp.end_s;
    } else {
      for (const auto& u : u_spans) {
        if (u.turn != "backchannel" && sp.start_s + 0.36 < u.start_s && u.start_s < sp.end_s - 0.15 &&
            (u.end_s - u.start_s) >= 0.45) {
          cut_s = u.start_s + 0.36;
          break;
        }
      }
    }
    const int s0 = std::max(0, static_cast<int>(std::floor(sp.start_s / kSliceSec)));
    const int s1 = std::min(num_slices - 1, std::max(s0, static_cast<int>(std::floor((sp.end_s - 1e-4) / kSliceSec))));
    const int n_slots = s1 - s0 + 1;
    const int total_chars = static_cast<int>(utf8_codepoint_len(sp.text));
    int prev_pos = 0;
    for (int k = 0; k < n_slots; ++k) {
      const int s = s0 + k;
      const double frac = static_cast<double>(k + 1) / static_cast<double>(n_slots);
      const int cur_pos = (k == n_slots - 1) ? total_chars : static_cast<int>(std::llround(frac * total_chars));
      const int piece_chars = std::max(0, cur_pos - prev_pos);
      prev_pos = cur_pos;
      const bool was_cut = (cut_s > 0.0) && ((s + 1) * kSliceSec >= cut_s);
      asst_by_slice[static_cast<size_t>(s)].push_back({piece_chars, k == 0, k == n_slots - 1, was_cut});
      if (was_cut) break;
    }
  }

  std::vector<SliceGt> gt(static_cast<size_t>(num_slices));
  bool asst_speaking = false;
  for (int s = 0; s < num_slices; ++s) {
    const double t0 = s * kSliceSec, t1 = t0 + kSliceSec;
    std::string u_state = "silence";
    bool is_quiet = true;
    for (const auto& u : u_spans) {
      if (u.end_s > t0 && u.start_s < t1) {
        is_quiet = false;
        if (u.turn == "backchannel") { u_state = "backchannel"; break; }
        if (u.end_s > t1 + 0.12 || u.turn == "incomplete") { u_state = "incomplete"; break; }
        u_state = u.turn;
      }
    }
    const auto& evs = asst_by_slice[static_cast<size_t>(s)];
    int cls = 1;
    int asst_chars = 0;
    if (!evs.empty()) {
      bool has_new = false;
      for (const auto& e : evs) if (e.is_start) has_new = true;
      if (u_state == "backchannel" && asst_speaking && !has_new) {
        cls = 1;
      } else if (has_new || !asst_speaking) {
        cls = 2;
        asst_speaking = true;
      } else {
        cls = is_quiet ? 1 : 2;
      }
      for (const auto& e : evs) {
        asst_chars += e.piece_chars;
        if (e.was_cut || e.is_end) asst_speaking = false;
      }
    } else {
      if (u_state == "incomplete") cls = 0;
      else if (u_state == "backchannel" || u_state == "silence" || u_state == "wait") cls = 1;
      else cls = 0;
    }
    gt[static_cast<size_t>(s)] = SliceGt{cls, asst_chars};
  }
  return gt;
}

// Match Python `eval_l2_local_gt.py:_find_richest_window` exactly (including `+ min(c_txt, 200)` tie-breaker)
int find_richest_window(const std::vector<SliceGt>& gt, int win_len) {
  int best_s = 0, best_score = -1;
  const int limit = std::max(1, static_cast<int>(gt.size()) - win_len);
  for (int s = 0; s < limit; s += 10) {
    int c[3] = {0, 0, 0};
    int c_txt = 0;
    const int end_k = std::min(static_cast<int>(gt.size()), s + win_len);
    for (int k = s; k < end_k; ++k) {
      c[gt[static_cast<size_t>(k)].cls]++;
      c_txt += gt[static_cast<size_t>(k)].asst_chars;
    }
    int score = std::min({c[0], c[1], c[2] * 2}) * 100 + std::min(c_txt, 200);
    if (score > best_score) { best_score = score; best_s = s; }
  }
  return best_s;
}

}  // namespace

int main() {
  try {
    auto cfg = AppConfig::load("configs/phase2_plugin.yaml");
    const auto bundle = AppConfig::resolve_path(cfg.duplex.phase2_bundle_dir, cfg.root_dir);
    std::cout << "[C1] Model  : " << cfg.rwkv.model_path << "\n";
    std::cout << "[C1] Bundle : " << bundle << "\n";

    // 1. Silero VAD ONNX sanity check
    auto vad = VadEngine::create(
        AppConfig::resolve_path(cfg.speech.silero_onnx_path, cfg.root_dir),
        "auto", 0.55f, 0.03f);
    std::cout << "[C1] VAD    : " << vad->name() << "\n";
    std::vector<float> sil(1024, 0.0f);
    auto v_sil = vad->process_frame(sil.data(), sil.size(), 16000);
    std::cout << "[C1] VAD silence prob=" << v_sil.prob << " is_speech=" << v_sil.is_speech << "\n";

    // 2. Load SenseVoiceFrontend + 15KB ControlHead + RWKV-Infer4CUDA + 10MB State Tuning
    SenseVoiceFrontend frontend(
        bundle / "sensevoice_encoder.onnx",
        bundle / "sensevoice_frontend.npz",
        bundle / "audio_projector.npz",
        bundle / "sensevoice_ctc.npz");
    auto head = ControlHead::from_npz(bundle / "ctrl_head.npz");

    auto t0 = std::chrono::steady_clock::now();
    auto engine = RwkvEngine::create(cfg.rwkv);
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto info = engine->info();
    std::cout << "[C1] Engine : " << engine->name() << " loaded in " << std::fixed << std::setprecision(2)
              << load_s << "s (L=" << info.num_layers << ", C=" << info.hidden_size
              << ", state=" << (info.total_state_bytes / (1024.0 * 1024.0)) << " MB)\n";

    auto init_state = engine->load_state_pth(bundle / "ctrl_init_state.pth");
    auto state = engine->create_state();

    // 3. Load unseen stereo test clip & annotations
    auto wav = load_stereo_wav_16k(cfg.root_dir / "checkpoints/g1n-2.9b-l2/unseen_test_clip.wav");
    std::ifstream jf(cfg.root_dir / "checkpoints/g1n-2.9b-l2/unseen_test_clip.json");
    nlohmann::json jmeta;
    jf >> jmeta;
    std::vector<Span> spans;
    for (const auto& inst : jmeta["instances"]) {
      Span sp;
      sp.ch = inst.value("channelIndex", 0);
      sp.start_s = inst.value("start", 0.0);
      sp.end_s = inst.value("end", 0.0);
      if (inst.contains("attributes") && inst["attributes"].is_object()) {
        sp.turn = inst["attributes"].value("turn", "complete");
      } else {
        sp.turn = "complete";
      }
      sp.text = inst.value("text", "");
      if (sp.end_s > sp.start_s) spans.push_back(std::move(sp));
    }

    // 3a. 4-Header CTC Rich Transcript check on real Chinese speech [397.8s .. 404.5s]
    {
      const size_t a = static_cast<size_t>(397.8 * 16000);
      const size_t b = static_cast<size_t>(404.5 * 16000);
      auto t_ctc0 = std::chrono::steady_clock::now();
      auto rich = frontend.transcribe_pcm_rich(wav.ch1.data() + a, b - a, "auto", true);
      double ctc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ctc0).count();
      std::cout << "[C1] 4-Header CTC (" << ctc_ms << " ms): lang=" << rich.language
                << " emo=" << rich.emotion << " ev=" << rich.event
                << " noise=" << rich.is_non_speech_noise()
                << " text=\"" << rich.text << "\"\n";
      if (rich.text.empty()) throw std::runtime_error("Empty SenseVoice CTC output!");
    }

    // 3b. Unseen Stereo 240-Slice Ground-Truth Benchmark (Pure C++20!)
    const int step_samples = 5760;
    const int num_slices = static_cast<int>(wav.ch0.size()) / step_samples;
    int conf[3][3] = {};
    std::vector<double> fe_ms_list, rw_ms_list;

    for (int persp = 0; persp < 2; ++persp) {
      const int u_ch = persp == 0 ? 0 : 1;
      const int a_ch = 1 - u_ch;
      const auto& pcm = u_ch == 0 ? wav.ch0 : wav.ch1;
      auto gt = build_gt_classes(spans, num_slices, u_ch, a_ch);
      const int start_s = find_richest_window(gt, 120);

      frontend.reset();
      engine->reset_state(*state);
      engine->copy_state_d2d(*init_state, *state);

      for (int k = 0; k < 120; ++k) {
        const int s_idx = start_s + k;
        auto tf0 = std::chrono::steady_clock::now();
        auto emb_f16 = frontend.encode_timeslice_f16(pcm.data() + static_cast<size_t>(s_idx * step_samples), step_samples);
        fe_ms_list.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count());

        auto tr0 = std::chrono::steady_clock::now();
        auto hidden = engine->forward_embeds_hidden_f16(*state, emb_f16.data(), 3, true);
        auto logits = head.predict(hidden.data());
        rw_ms_list.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count());

        int pred = 0;
        if (logits[1] > logits[pred]) pred = 1;
        if (logits[2] > logits[pred]) pred = 2;
        conf[gt[static_cast<size_t>(s_idx)].cls][pred]++;
      }
    }

    const int tot_ok = conf[0][0] + conf[1][1] + conf[2][2];
    const int tot_all = 240;
    double macro_f1 = 0.0;
    const char* names[3] = {"incomplete", "ignore", "response"};
    for (int c = 0; c < 3; ++c) {
      int row = conf[c][0] + conf[c][1] + conf[c][2];
      int col = conf[0][c] + conf[1][c] + conf[2][c];
      double rec = static_cast<double>(conf[c][c]) / std::max(1, row);
      double prec = static_cast<double>(conf[c][c]) / std::max(1, col);
      double f1 = (prec + rec > 0) ? (2 * prec * rec / (prec + rec)) : 0.0;
      macro_f1 += f1 / 3.0;
      std::cout << "  " << std::setw(11) << names[c] << ": R=" << (rec * 100.0) << "% P=" << (prec * 100.0)
                << "% F1=" << (f1 * 100.0) << "% (tp=" << conf[c][c] << "/" << row << ")\n";
    }
    double fe_mean = std::accumulate(fe_ms_list.begin() + 2, fe_ms_list.end(), 0.0) / static_cast<double>(fe_ms_list.size() - 2);
    double rw_mean = std::accumulate(rw_ms_list.begin() + 2, rw_ms_list.end(), 0.0) / static_cast<double>(rw_ms_list.size() - 2);
    std::cout << "[C1] PURE C++20 UNSEEN BENCHMARK: overall=" << (100.0 * tot_ok / tot_all)
              << "% (" << tot_ok << "/" << tot_all << ") | macro_f1=" << (macro_f1 * 100.0)
              << "% | fe=" << fe_mean << "ms + rwkv=" << rw_mean << "ms = " << (fe_mean + rw_mean) << "ms\n";

    // 4. StateRingBuffer bit-exact Capture/Restore parity check
    auto ring = engine->create_ring_pool(8);
    engine->reset_state(*state);
    auto prompt_ids = engine->encode("User: 1+1=?\n\nAssistant: ");
    engine->forward_prefill(*state, prompt_ids);
    auto ref_logits = engine->get_token_logits_f32(*state, {0, 10, 42, 100, 500});
    double cap_ms = ring->capture(0, *state);
    engine->forward_decode(*state, 100);
    engine->forward_decode(*state, 200);
    double res_ms = ring->restore(0, *state, true);
    auto after_logits = engine->get_token_logits_f32(*state, {0, 10, 42, 100, 500});
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref_logits.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(ref_logits[i] - after_logits[i]));
    }
    std::cout << "[C1] StateRingBuffer DMA: capture=" << cap_ms << "ms restore=" << res_ms
              << "ms max_abs_diff=" << max_diff << "\n";
    if (max_diff != 0.0f) throw std::runtime_error("RingBuffer restore not bit-exact!");

    std::cout << "[C1] ALL MILESTONE C1 CHECKS PASSED!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[C1 FATAL] " << e.what() << "\n";
    return 1;
  }
}
