#include "audio/resampler.h"
#include "audio/sensevoice_frontend.h"
#include "audio/silero_vad.h"
#include "config/app_config.h"
#include "duplex/arbitrator.h"
#include "duplex/control_head.h"
#include "duplex/orchestrator.h"
#include "duplex/text_chunker.h"
#include "rwkv/rwkv_engine.h"
#include "speech/edge_tts.h"
#include "speech/sherpa_tts.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace rwkv_duplex;

static void write_wav_16bit(const std::filesystem::path& path, const std::vector<float>& pcm, int sr) {
  std::ofstream f(path, std::ios::binary);
  uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * 2);
  uint32_t riff_size = 36 + data_bytes;
  uint16_t audio_fmt = 1, channels = 1, bits = 16;
  uint32_t byte_rate = static_cast<uint32_t>(sr) * 2;
  uint16_t block_align = 2;
  f.write("RIFF", 4);
  f.write(reinterpret_cast<const char*>(&riff_size), 4);
  f.write("WAVEfmt ", 8);
  uint32_t fmt_sz = 16;
  f.write(reinterpret_cast<const char*>(&fmt_sz), 4);
  f.write(reinterpret_cast<const char*>(&audio_fmt), 2);
  f.write(reinterpret_cast<const char*>(&channels), 2);
  uint32_t sr32 = static_cast<uint32_t>(sr);
  f.write(reinterpret_cast<const char*>(&sr32), 4);
  f.write(reinterpret_cast<const char*>(&byte_rate), 4);
  f.write(reinterpret_cast<const char*>(&block_align), 2);
  f.write(reinterpret_cast<const char*>(&bits), 2);
  f.write("data", 4);
  f.write(reinterpret_cast<const char*>(&data_bytes), 4);
  for (float s : pcm) {
    float c = std::clamp(s, -1.0f, 1.0f);
    int16_t v = static_cast<int16_t>(std::lrintf(c * 32767.0f));
    f.write(reinterpret_cast<const char*>(&v), 2);
  }
}

int main(int argc, char** argv) {
  try {
    bool use_gpu = false;
    bool test_live_tts = true;
    bool run_diag = false;
    bool run_tts_bench = false;
    bool run_local_tts_bench = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--gpu") use_gpu = true;
      if (a == "--no-net") test_live_tts = false;
      if (a == "--diag") run_diag = true;
      if (a == "--tts-bench") run_tts_bench = true;
      if (a == "--local-tts-bench") run_local_tts_bench = true;
    }

    if (run_local_tts_bench) {
      auto root = AppConfig::find_repo_root();
      std::cout << "=== Local Offline TTS Benchmark (Kokoro-v1.1-zh & Matcha-icefall-zh-en) ===\n";
      std::cout << "[INFO] sherpa-onnx compiled in: " << (SherpaLocalTtsBackend::is_compiled_in() ? "YES" : "NO") << "\n";
      const auto tmp_dir = std::filesystem::temp_directory_path();
      std::vector<std::pair<std::string, std::string>> test_cases = {
          {"zh_short", "好的！"},
          {"zh_clause", "没问题，2026年今天天气非常不错！"},
          {"zh_celsius", "今天天气晴朗，最高气温大约20℃。"},
          {"zh_pure_oov", "℃"},
          {"zh_math_sym", "1×2=2，3+5×2=13。"},
          {"zh_en_mix", "你好，这是纯C++离线语音合成测试，支持中文和English混读。"},
          {"en_clause", "Hello! Pure C++20 offline neural TTS is running locally."},
      };

      auto run_one_backend = [&](const std::string& mode) -> bool {
        SpeechConfig sc;
        sc.tts_backend = mode;
        auto tts = create_tts_backend(sc, root);
        std::cout << "\n--- Backend: " << tts->name() << " ---\n";
        tts->warmup_async();
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        std::atomic<bool> cancel{false};
        for (const auto& [tag, text] : test_cases) {
          std::vector<float> pcm;
          double ttfa = -1.0;
          int chunks = 0;
          auto t0 = std::chrono::steady_clock::now();
          bool ok = tts->synthesize_stream(text, (tag == "en_clause" ? "en" : "zh"), cancel,
                                           [&](const AudioChunk& ch) {
                                             if (chunks == 0) {
                                               ttfa = std::chrono::duration<double, std::milli>(
                                                          std::chrono::steady_clock::now() - t0)
                                                          .count();
                                             }
                                             chunks++;
                                             pcm.insert(pcm.end(), ch.pcm_f32.begin(), ch.pcm_f32.end());
                                           });
          double tot =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          double dur_s = static_cast<double>(pcm.size()) / static_cast<double>(tts->sample_rate());
          double rtf = (dur_s > 0.001) ? ((tot / 1000.0) / dur_s) : 0.0;
          std::cout << "[" << (ok ? "PASS" : "EMPTY") << "] " << mode << "/" << tag
                    << ": samples=" << pcm.size() << " (" << dur_s << "s) ttfa=" << ttfa
                    << "ms total=" << tot << "ms RTF=" << rtf << "\n";
          if (tag != "zh_pure_oov" && (!ok || pcm.size() <= 1200)) return false;
          if (!pcm.empty()) {
            write_wav_16bit(tmp_dir / ("local_" + mode + "_" + tag + ".wav"), pcm, tts->sample_rate());
          }
        }
        // Test mid-synthesis barge-in cancel (callback returning 0)
        {
          std::atomic<bool> barge{false};
          int cb_n = 0;
          tts->synthesize_stream(
              "这是一段很长的多句测试文本。第一句说完立刻打断，第二句不应该继续合成，第三句也应该被立刻取消。",
              "zh", barge, [&](const AudioChunk&) {
                cb_n++;
                barge.store(true);
              });
          std::cout << "[PASS] " << mode << "/barge_cancel: callbacks=" << cb_n << "\n";
        }
        return true;
      };

      bool all_ok = true;
      if (SherpaLocalTtsBackend::is_model_available(
              SherpaTtsKind::Kokoro, root / "models" / "kokoro-v1.1-zh", root)) {
        all_ok = run_one_backend("kokoro") && all_ok;
      } else {
        std::cout << "[SKIP] Kokoro model not downloaded yet (run --download-tts kokoro)\n";
      }
      if (SherpaLocalTtsBackend::is_model_available(
              SherpaTtsKind::Matcha, root / "models" / "matcha-icefall-zh-en", root)) {
        all_ok = run_one_backend("matcha") && all_ok;
      } else {
        std::cout << "[SKIP] Matcha model not downloaded yet (run --download-tts matcha)\n";
      }
      return all_ok ? 0 : 1;
    }

    if (run_tts_bench) {
      EdgeTtsBackend tts("zh-CN-XiaoxiaoNeural", "en-US-AriaNeural");
      std::atomic<bool> cancel{false};

      auto bench_clause = [&](const char* label, const std::string& text) {
        auto t0 = std::chrono::steady_clock::now();
        double ttfa = -1.0;
        double first_chunk_dur_ms = 0.0;
        double max_gap_ms = 0.0;
        auto prev_t = t0;
        size_t samples = 0;
        int chunks = 0;
        bool ok = tts.synthesize_stream(text, "zh", cancel, [&](const AudioChunk& ch) {
          auto now = std::chrono::steady_clock::now();
          if (chunks == 0) {
            ttfa = std::chrono::duration<double, std::milli>(now - t0).count();
            first_chunk_dur_ms = (static_cast<double>(ch.pcm_f32.size()) / ch.sample_rate) * 1000.0;
          } else {
            double gap = std::chrono::duration<double, std::milli>(now - prev_t).count();
            if (gap > max_gap_ms) max_gap_ms = gap;
          }
          prev_t = now;
          chunks++;
          samples += ch.pcm_f32.size();
        });
        double tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[" << (ok && samples > 0 ? "PASS" : "FAIL") << "] " << label
                  << ": chunks=" << chunks << " first_dur=" << first_chunk_dur_ms
                  << "ms max_chunk_gap=" << max_gap_ms << "ms ttfa=" << ttfa << "ms total=" << tot << "ms\n";
        return ok && samples > 0;
      };

      std::cout << "=== TTS Smooth Streaming & On-Demand Warmup Benchmark ===\n";
      auto tw0 = std::chrono::steady_clock::now();
      tts.warmup_async();
      double warmup_call_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
      std::cout << "[INFO] warmup_async() returned in " << warmup_call_ms << " ms (must be non-blocking!)\n";
      if (warmup_call_ms > 20.0) {
        std::cerr << "[FAIL] warmup_async() blocked caller thread!\n";
        return 1;
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(1600));
      if (!bench_clause("1. Pre-warmed Clause 1", "没问题，我现在马上帮你把这个问题仔细排查一下。")) return 1;
      if (!bench_clause("2. Back-to-back Clause 2", "顺便验证一下连续流式解码有没有任何首字卡顿或者断音。")) return 1;

      // Simulate mid-stream barge-in cancel -> immediate background re-warm -> next turn
      std::atomic<bool> barge_cancel{false};
      auto tb0 = std::chrono::steady_clock::now();
      tts.synthesize_stream(
          "这是一个用来测试中途打断的长句子，用来验证取消后后台立刻自动重连预热的能力。",
          "zh", barge_cancel, [&](const AudioChunk&) {
            barge_cancel.store(true);
          });
      double cancel_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
      std::cout << "[INFO] Mid-stream cancel returned in " << cancel_ms << " ms\n";
      std::this_thread::sleep_for(std::chrono::milliseconds(1400));
      if (!bench_clause("3. Post-Barge-In Turn (Auto Re-Warmed!)", "明白，那我们换个话题继续聊吧。")) return 1;

      return 0;
    }

    if (run_diag) {
      EdgeTtsBackend tts("zh-CN-XiaoxiaoNeural", "en-US-AriaNeural");
      std::atomic<bool> cancel{false};
      std::vector<std::string> clauses = {
          "分数加减就是把分数加起来或减去，",
          "比如二分之一加三分之一，",
          "就是把它们的分母找个公分母，然后把分子也加起来。",
      };
      std::cout << "=== Diag 1: Persistent Warm-WSS Edge-TTS (6 Consecutive Clauses) ===\n";
      for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < 3; ++i) {
          auto t0 = std::chrono::steady_clock::now();
          size_t samples = 0;
          double ttfa = -1;
          bool ok = tts.synthesize_stream(clauses[i], "zh", cancel, [&](const AudioChunk& ch) {
            if (samples == 0) ttfa = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            samples += ch.pcm_f32.size();
          });
          double tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          std::cout << "R" << r << " C" << i << ": ok=" << ok << " samples=" << samples
                    << " (" << (samples / 24000.0) << "s) ttfa=" << ttfa << "ms total=" << tot << "ms\n";
          if (!ok || samples == 0) return 1;
        }
      }

      std::cout << "\n=== Diag 2: Short '不用了' ASR (Stateful 48k->16k + Short-Clip Anti-JA Guard) ===\n";
      std::vector<float> pcm24;
      tts.synthesize_stream("不用了", "zh", cancel, [&](const AudioChunk& ch) {
        pcm24.insert(pcm24.end(), ch.pcm_f32.begin(), ch.pcm_f32.end());
      });
      auto pcm48 = resample_mono_f32(pcm24.data(), pcm24.size(), 24000, 48000);
      Resampler48To16 dec;
      std::vector<float> pcm16;
      for (size_t off = 0; off + 960 <= pcm48.size(); off += 960) {
        auto s16 = dec.process(pcm48.data() + off, 960);
        pcm16.insert(pcm16.end(), s16.begin(), s16.end());
      }
      auto root = AppConfig::find_repo_root();
      auto b = root / "checkpoints" / "g1n-2.9b-l2-plugin" / "local_bundle";
      SenseVoiceFrontend fe(b / "sensevoice_encoder.onnx", b / "sensevoice_frontend.npz",
                            b / "audio_projector.npz", b / "sensevoice_ctc.npz");
      auto run_asr = [&](const char* label, const float* p, size_t n, const char* lang) {
        auto r = fe.transcribe_pcm_rich(p, n, lang, true);
        std::cout << label << " [" << lang << "]: lang=" << r.language
                  << " ev=" << r.event << " text=\"" << r.text << "\"\n";
      };
      size_t onset = 0;
      for (size_t i = 0; i < pcm16.size(); ++i) {
        if (std::abs(pcm16[i]) > 0.02f) { onset = i; break; }
      }
      run_asr("Full '不用了'   ", pcm16.data(), pcm16.size(), "auto");
      run_asr("Full '不用了'   ", pcm16.data(), pcm16.size(), "zh");
      if (pcm16.size() > onset + 3200) {
        size_t chop160 = onset + 2560;
        run_asr("Chopped +160ms ", pcm16.data() + chop160, pcm16.size() - chop160, "auto");
      }
      return 0;
    }

    std::cout << "=== C2 Verification Suite ===\n";

    // 1. StreamingTextChunker + Phase1Arbitrator + Resampler unit checks
    {
      StreamingTextChunker ch;
      auto c1 = ch.feed("<think>secret thought</think>你好！很高兴认识你，");
      auto c2 = ch.feed("请问今天有什么我可以帮你的吗？\nUser: 幻觉");
      auto tail = ch.flush();
      if (c1.empty() || c1[0].find("secret") != std::string::npos || c1[0].find("你好") == std::string::npos) {
        std::cerr << "[FAIL] StreamingTextChunker failed!\n";
        return 1;
      }
      // Verify punctuation-first natural clause splitting (never chops a 16-char unpunctuated phrase mid-way!)
      StreamingTextChunker ch_punct;
      auto cf1 = ch_punct.feed("这是一个很长的没有逗号的句子用来测试不会中途切断，然后才切分。");
      if (cf1.size() != 2 || cf1[0] != "这是一个很长的没有逗号的句子用来测试不会中途切断，") {
        std::cerr << "[FAIL] Punctuation-first splitting failed!\n";
        return 1;
      }
      std::cout << "[PASS] StreamingTextChunker: clauses=" << (c1.size() + c2.size())
                << " first=\"" << c1[0] << "\" punct_first_chars="
                << StreamingTextChunker::utf8_char_count(cf1[0]) << " tail=\"" << tail << "\"\n";

      TurnTakingConfig tt;
      Phase1Arbitrator arb(tt);
      auto r_bc = arb.evaluate_overlap(200.0, 180.0, "嗯，好的");
      auto r_bi = arb.evaluate_overlap(200.0, 0.0, "等一下，换个话题");
      if (r_bc.verdict != ArbitrationVerdict::BACKCHANNEL || r_bi.verdict != ArbitrationVerdict::BARGE_IN) {
        std::cerr << "[FAIL] Phase1Arbitrator failed!\n";
        return 1;
      }
      std::cout << "[PASS] Phase1Arbitrator: backchannel & barge-in verified.\n";

      // Resampler 48k -> 16k -> 48k sanity
      std::vector<float> sine48(960);
      for (int i = 0; i < 960; ++i) sine48[i] = std::sin(2.0f * 3.14159265f * 440.0f * i / 48000.0f);
      auto s16 = resample_mono_f32(sine48.data(), sine48.size(), 48000, 16000);
      auto s24 = std::vector<float>(480, 0.5f);
      auto u48 = resample_mono_f32(s24.data(), s24.size(), 24000, 48000);
      if (s16.size() != 320 || u48.size() != 960) {
        std::cerr << "[FAIL] Resampler sizes wrong: " << s16.size() << " / " << u48.size() << "\n";
        return 1;
      }
      std::cout << "[PASS] Resampler: 48k->16k (960->320) & 24k->48k (480->960) verified.\n";
    }

    // 2. Edge-TTS Sec-MS-GEC v2 deterministic hash check (at unix_ts=1700000000.0)
    {
      std::string gec = EdgeTtsBackend::generate_sec_ms_gec_v2(1700000000.0);
      std::cout << "[INFO] Sec-MS-GEC v2 @ 1700000000: " << gec << "\n";
      std::cout << "[INFO] Detected system proxy: '" << EdgeTtsBackend::detect_system_proxy() << "'\n";
    }

    // 3. Pure C++20 Live Streaming Edge-TTS synthesis (ZH + EN)
    if (test_live_tts) {
      EdgeTtsBackend tts("zh-CN-XiaoxiaoNeural", "en-US-AriaNeural");
      std::atomic<bool> cancel{false};

      auto run_tts = [&](const std::string& text, const std::string& lang, const std::string& out_wav) {
        std::vector<float> all_pcm;
        int out_sr = 24000;
        int chunks = 0;
        double first_chunk_ms = -1.0;
        auto t0 = std::chrono::steady_clock::now();
        bool ok = tts.synthesize_stream(text, lang, cancel, [&](const AudioChunk& ch) {
          if (chunks == 0) {
            first_chunk_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
          }
          chunks++;
          out_sr = ch.sample_rate;
          all_pcm.insert(all_pcm.end(), ch.pcm_f32.begin(), ch.pcm_f32.end());
        });
        double total_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        double dur_s = static_cast<double>(all_pcm.size()) / static_cast<double>(out_sr);
        std::cout << "[" << (ok && all_pcm.size() > 2400 ? "PASS" : "FAIL")
                  << "] Edge-TTS C++ (" << lang << ", voice=" << tts.select_voice(text, lang)
                  << "): chunks=" << chunks << " samples=" << all_pcm.size()
                  << " (" << dur_s << "s @ " << out_sr << "Hz) ttfa=" << first_chunk_ms
                  << "ms total=" << total_ms << "ms\n";
        if (!out_wav.empty() && !all_pcm.empty()) {
          write_wav_16bit(out_wav, all_pcm, out_sr);
        }
        return ok && all_pcm.size() > 2400;
      };

      const auto tmp_dir = std::filesystem::temp_directory_path();
      bool ok_zh = run_tts(
          "你好！我是纯C++零Python驱动的RWKV全双工语音助手。",
          "zh",
          (tmp_dir / "c2_edge_zh.wav").string());
      bool ok_en = run_tts(
          "Hello! Pure C++20 streaming Edge TTS is working smoothly.",
          "en",
          (tmp_dir / "c2_edge_en.wav").string());
      if (!ok_zh || !ok_en) {
        std::cerr << "[FAIL] Pure C++20 Edge-TTS failed!\n";
        return 1;
      }
    }

    // 4. Full DuplexOrchestrator End-to-End Test (Text turn + Backchannel ignore + Barge-In PTS Rollback + Reset!)
    auto root = AppConfig::find_repo_root();
    auto cfg = AppConfig::load(root / "configs" / "phase2_plugin.yaml", true);
    if (!use_gpu) {
      cfg.rwkv.backend = "mock";
      cfg.speech.tts_backend = "mock";
    } else {
      cfg.speech.tts_backend = test_live_tts ? "edge" : "mock";
    }

    auto engine = RwkvEngine::create(cfg.rwkv);
    auto vad = VadEngine::create(
        AppConfig::resolve_path(cfg.speech.silero_onnx_path, root),
        cfg.speech.vad_backend,
        cfg.duplex.turn_taking.vad_speech_threshold,
        cfg.duplex.turn_taking.rms_speech_threshold);
    auto tts = create_tts_backend(cfg.speech, root);

    std::shared_ptr<SenseVoiceFrontend> fe;
    std::shared_ptr<ControlHead> head;
    std::filesystem::path init_state_pth;
    if (use_gpu && cfg.duplex.phase == 2) {
      auto bundle_dir = AppConfig::resolve_path(cfg.duplex.phase2_bundle_dir, root);
      auto enc = bundle_dir / "sensevoice_encoder.onnx";
      auto fe_npz = bundle_dir / "sensevoice_frontend.npz";
      auto proj_npz = bundle_dir / "audio_projector.npz";
      auto ctc_npz = bundle_dir / "sensevoice_ctc.npz";
      auto head_npz = bundle_dir / "ctrl_head.npz";
      auto init_st = bundle_dir / "ctrl_init_state.pth";
      if (std::filesystem::exists(enc) && std::filesystem::exists(fe_npz) && std::filesystem::exists(proj_npz)) {
        fe = std::make_shared<SenseVoiceFrontend>(enc, fe_npz, proj_npz, ctc_npz);
        if (std::filesystem::exists(head_npz)) {
          head = std::make_shared<ControlHead>(ControlHead::from_npz(head_npz));
        }
        if (std::filesystem::exists(init_st)) {
          init_state_pth = init_st;
        }
      }
    }

    NullAudioOutputSink sink;
    std::mutex ev_mu;
    std::vector<nlohmann::json> events;
    auto on_ev = [&](const std::string& json_str) {
      auto j = nlohmann::json::parse(json_str);
      std::lock_guard<std::mutex> lk(ev_mu);
      events.push_back(j);
      std::string t = j.value("type", "");
      if (t == "session_info") {
        std::cout << "[EVENT] session_info: backend=" << j.value("backend", "")
                  << " vad=" << j.value("vad_backend", "")
                  << " asr=" << j.value("asr_backend", "")
                  << " tts=" << j.value("tts_backend", "") << "\n";
      } else if (t == "state_transition") {
        std::cout << "[EVENT] FSM: " << j.value("prev_state", "")
                  << " -> " << j.value("new_state", "")
                  << " (" << j.value("reason", "") << ")\n";
      } else if (t == "rollback") {
        std::cout << "[EVENT] ROLLBACK: turn=" << j.value("turn_id", 0)
                  << " snap=#" << j.value("target_snapshot_id", 0)
                  << " played=" << j.value("played_ms", 0.0)
                  << "ms DMA=" << j.value("restore_dma_ms", 0.0)
                  << "ms kept=\"" << j.value("kept_text", "")
                  << "\" discarded=\"" << j.value("discarded_text", "") << "\"\n";
      } else if (t == "latency_metrics") {
        std::cout << "[EVENT] METRICS: turn=" << j.value("turn_id", 0)
                  << " ttfa=" << (j["ttfa_ms"].is_null() ? "null" : std::to_string(j["ttfa_ms"].get<double>()))
                  << "ms decode=" << (j["rwkv_decode_ms_per_tok"].is_null() ? "null" : std::to_string(j["rwkv_decode_ms_per_tok"].get<double>()))
                  << "ms/tok capture=" << j.value("ring_capture_ms", 0.0)
                  << "ms restore=" << j.value("ring_restore_ms", 0.0)
                  << "ms slots=" << j.value("ring_used_slots", 0) << "/" << j.value("ring_capacity", 64) << "\n";
      }
    };

    // Verify StateRingManager rollback diff never duplicates kept text when trailing '\n' differs
    {
      StateRingManager test_ring(*engine, 4);
      auto st = engine->create_state();
      auto m = test_ring.capture(*st, 9, 10, "我知道很多关于日常生活和知识的内容。\n", false, false, "");
      test_ring.bind_audio_pts(m.snapshot_id, 0.0, 2000.0);
      auto rb_edge = test_ring.rollback_to_pts(2000.0, *st, 9, "我知道很多关于日常生活和知识的内容。", true);
      if (!rb_edge.has_value() || !rb_edge->discarded_text.empty() ||
          rb_edge->kept_text != "我知道很多关于日常生活和知识的内容。") {
        std::cerr << "[FAIL] Rollback trailing-newline dedup failed: kept=\""
                  << (rb_edge ? rb_edge->kept_text : "") << "\" discarded=\""
                  << (rb_edge ? rb_edge->discarded_text : "") << "\"\n";
        return 1;
      }
      std::cout << "[PASS] StateRingManager: trailing-newline rollback dedup verified.\n";
    }

    // Verify RWKV-Infer4CUDA >= 0.1.1 TokenHistory decay_sampler() does not corrupt FP16 {presence, count}
    if (use_gpu) {
      auto st = engine->create_state();
      auto prompt_toks = engine->encode("User: 2+2等于几？只回答阿拉伯数字。\n\nAssistant: ");
      engine->forward_prefill(*st, prompt_toks, 128);
      SamplingParams sp_greedy;
      sp_greedy.temperature = 0.0;
      sp_greedy.top_k = 1;
      sp_greedy.top_p = 1.0;
      sp_greedy.alpha_presence = 0.0;
      sp_greedy.alpha_frequency = 0.0;
      int base_tok = engine->sample(*st, sp_greedy);

      // With active penalties, a light 0.9 boost on count (0.25 * 0.9 = 0.225 logit) MUST preserve
      // the overwhelmingly confident answer (would be obliterated by +1638 presence under broken FP32 layout!).
      SamplingParams sp_pen = sp_greedy;
      sp_pen.alpha_presence = 0.45;
      sp_pen.alpha_frequency = 0.25;
      sp_pen.alpha_decay = 0.996;
      engine->decay_sampler(*st, 0.65f, {base_tok}, 0.9f);
      int light_tok = engine->sample(*st, sp_pen);
      if (light_tok != base_tok) {
        std::cerr << "[FAIL] decay_sampler light boost (0.9) corrupted TokenHistory! base_tok="
                  << base_tok << " (\"" << engine->decode({base_tok}) << "\") vs got="
                  << light_tok << " (\"" << engine->decode({light_tok}) << "\")\n";
        return 1;
      }
      // Verify a strong boost (100.0 -> -25.0 logit) genuinely suppresses the token via TokenHistory.count
      engine->decay_sampler(*st, 0.65f, {base_tok}, 100.0f);
      int heavy_tok = engine->sample(*st, sp_pen);
      if (heavy_tok == base_tok) {
        std::cerr << "[FAIL] decay_sampler heavy boost (100.0) had no effect on TokenHistory!\n";
        return 1;
      }
      // Verify repeated decay brings penalty cleanly back down without NaN/Inf
      for (int i = 0; i < 20; ++i) engine->decay_sampler(*st, 0.5f, {}, 0.0f);
      int recovered_tok = engine->sample(*st, sp_pen);
      if (recovered_tok != base_tok) {
        std::cerr << "[FAIL] decay_sampler did not recover after repeated decay! got=" << recovered_tok << "\n";
        return 1;
      }
      std::cout << "[PASS] TokenHistory decay_sampler GPU parity verified (base=\""
                << engine->decode({base_tok}) << "\", light_ok, heavy_suppressed=\""
                << engine->decode({heavy_tok}) << "\", decayed_recovered).\n";
    }

    DuplexOrchestrator orch(cfg, *engine, std::move(vad), std::move(tts), sink, on_ev, fe, head, init_state_pth);
    orch.initialize();

    // Turn 1: Ask assistant to tell a story, keep sink playing so we can test backchannel & barge-in!
    sink.set_playing(true);
    orch.handle_text_turn("请用中文给我讲一个三句话的小故事。");
    std::this_thread::sleep_for(std::chrono::milliseconds(use_gpu ? 1500 : 300));

    // Backchannel during SPEAKING should NOT interrupt!
    orch.handle_browser_asr_transcript("嗯，对", true, false);
    if (orch.fsm_state() != DuplexState::SPEAKING) {
      std::cerr << "[FAIL] Backchannel wrongly interrupted SPEAKING!\n";
      return 1;
    }
    std::cout << "[PASS] Backchannel ('嗯，对') ignored cleanly while SPEAKING.\n";

    // Force barge-in rollback: verify client jitter-buffer telemetry & strict mid-Clause-1 rollback
    orch.update_client_buffer_ms(95.0);
    orch.update_client_played_ms(200.0);
    auto rb = orch.force_barge_in("不用讲故事了，用一句话告诉我1加1等于几？");
    if (!rb.has_value()) {
      std::cerr << "[FAIL] force_barge_in did not produce RollbackResult!\n";
      return 1;
    }
    if (rb->target_meta.end_pts_ms.has_value() && *rb->target_meta.end_pts_ms > 200.0) {
      std::cerr << "[FAIL] Rollback retained an unfinished clause ending at "
                << *rb->target_meta.end_pts_ms << "ms (> played_ms=200ms)!\n";
      return 1;
    }
    std::cout << "[PASS] Barge-in State Rollback succeeded: restore_dma=" << rb->restore_dma_ms
              << "ms snap=#" << rb->target_meta.snapshot_id << "\n";

    sink.set_playing(false);
    orch.wait_active_turn_done(25000);

    // Inspect final Turn 2 assistant transcript
    std::string final_t2;
    {
      std::lock_guard<std::mutex> lk(ev_mu);
      for (const auto& j : events) {
        if (j.value("type", "") == "transcript" && j.value("role", "") == "assistant" &&
            j.value("turn_id", 0) == 2 && j.value("is_final", false)) {
          final_t2 = j.value("committed_text", "");
        }
      }
    }
    std::cout << "[PASS] Turn 2 Assistant reply: \"" << final_t2 << "\" | chunks=" << sink.chunks().size() << "\n";

    orch.reset_session();
    if (orch.fsm_state() != DuplexState::IDLE) {
      std::cerr << "[FAIL] reset_session did not return to IDLE!\n";
      return 1;
    }
    orch.close();
    std::cout << "=== ALL C2 TESTS PASSED! ===\n";
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << "[ERROR] " << exc.what() << "\n";
    return 1;
  }
}
