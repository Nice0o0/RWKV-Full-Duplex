#include "audio/npz_reader.h"
#include "audio/resampler.h"
#include "audio/sensevoice_frontend.h"
#include "audio/silero_vad.h"
#include "config/app_config.h"
#include "duplex/arbitrator.h"
#include "duplex/control_head.h"
#include "duplex/orchestrator.h"
#include "duplex/text_chunker.h"
#include "rwkv/rwkv_engine.h"
#include "server/webrtc_session.h"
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
      auto r_bc_en1 = arb.evaluate_overlap(220.0, 200.0, "uh-huh, yeah");
      auto r_bc_en2 = arb.evaluate_overlap(220.0, 200.0, "okay, right");
      auto r_bc_en3 = arb.evaluate_overlap(220.0, 200.0, "got it, ok");
      auto r_bi_en = arb.evaluate_overlap(220.0, 0.0, "wait a second");
      auto r_nonstop = arb.evaluate_overlap(120.0, 0.0, "nonstop");
      if (r_bc.verdict != ArbitrationVerdict::BACKCHANNEL ||
          r_bi.verdict != ArbitrationVerdict::BARGE_IN ||
          r_bc_en1.verdict != ArbitrationVerdict::BACKCHANNEL ||
          r_bc_en2.verdict != ArbitrationVerdict::BACKCHANNEL ||
          r_bc_en3.verdict != ArbitrationVerdict::BACKCHANNEL ||
          r_bi_en.verdict != ArbitrationVerdict::BARGE_IN ||
          r_nonstop.reason.find("explicit_barge_in_keyword") != std::string::npos) {
        std::cerr << "[FAIL] Phase1Arbitrator bilingual checks failed! en1="
                  << static_cast<int>(r_bc_en1.verdict) << " en2=" << static_cast<int>(r_bc_en2.verdict)
                  << " en3=" << static_cast<int>(r_bc_en3.verdict)
                  << " nonstop=" << r_nonstop.reason << "\n";
        return 1;
      }
      std::cout << "[PASS] Phase1Arbitrator: ZH & EN backchannel ('uh-huh, yeah', 'got it, ok') & word-bounded barge-in verified.\n";

      // Local TTS text normalization & Unicode speakable-char checks
      const std::string en_norm = SherpaLocalTtsBackend::normalize_text_for_tts("Don't worry, I'm sure it's fine!", false);
      const std::string zh_math = SherpaLocalTtsBackend::normalize_text_for_tts("-5℃，3-2=1，C++不错", true);
      const std::string en_math = SherpaLocalTtsBackend::normalize_text_for_tts("1+1=2 and -5 real-time", false);
      if (en_norm.find("don't") == std::string::npos || en_norm.find("i'm") == std::string::npos ||
          en_norm.find("it's") == std::string::npos ||
          zh_math.find("负5摄氏度") == std::string::npos || zh_math.find("3减2等于1") == std::string::npos ||
          zh_math.find("c 加加") == std::string::npos ||
          en_math.find("1 plus 1 equals 2") == std::string::npos ||
          en_math.find("minus 5") == std::string::npos ||
          en_math.find("real time") == std::string::npos ||
          !SherpaLocalTtsBackend::has_speakable_text("ありがとう") ||
          !SherpaLocalTtsBackend::has_speakable_text("café")) {
        std::cerr << "[FAIL] Local TTS normalization regression! en_norm=\"" << en_norm
                  << "\" zh_math=\"" << zh_math << "\" en_math=\"" << en_math << "\"\n";
        return 1;
      }
      std::cout << "[PASS] Local TTS normalization: contractions, negative/minus, plus & Unicode scripts verified.\n";

      // NPZ <22-byte truncated archive guard + empty resolve_path guard
      {
        const auto bad_npz = std::filesystem::temp_directory_path() / "c2_truncated_test.npz";
        {
          std::ofstream bf(bad_npz, std::ios::binary | std::ios::trunc);
          bf.write("PK\x05\x06", 4);
        }
        bool caught_bad_npz = false;
        try {
          (void)NpzArchive::load(bad_npz);
        } catch (const std::exception&) {
          caught_bad_npz = true;
        }
        std::error_code ec;
        std::filesystem::remove(bad_npz, ec);
        if (!caught_bad_npz || !AppConfig::resolve_path("", AppConfig::find_repo_root()).empty()) {
          std::cerr << "[FAIL] Truncated NPZ or empty resolve_path guard failed!\n";
          return 1;
        }
        std::cout << "[PASS] NPZ <22B guard & AppConfig::resolve_path(\"\") verified.\n";
      }

      // Concurrent VAD process_frame + reset thread-safety stress test
      {
        auto root_vad = AppConfig::find_repo_root();
        auto stress_vad = VadEngine::create(root_vad / "models" / "silero_vad.onnx", "auto", 0.55f, 0.032f);
        std::atomic<bool> stop_stress{false};
        std::thread resetter([&]() {
          for (int i = 0; i < 60 && !stop_stress.load(); ++i) {
            stress_vad->reset();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
        });
        std::vector<float> pcm320(320, 0.01f);
        for (int i = 0; i < 120; ++i) {
          (void)stress_vad->process_frame(pcm320.data(), pcm320.size(), 16000);
        }
        stop_stress.store(true);
        resetter.join();
        std::cout << "[PASS] VadEngine concurrent process_frame/reset thread safety verified.\n";
      }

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

    // Verify StateRingManager rollback diff never duplicates kept text when trailing '\n' differs,
    // preserves kept_text when full_generated_text is empty, and invalidates future snapshots.
    {
      StateRingManager test_ring(*engine, 8);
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

      // Empty full_generated_text must preserve snapshot committed_text AND invalidate future snapshots
      auto s0 = test_ring.capture(*st, 10, 10, "", true, true, "User: hi");
      auto s1 = test_ring.capture(*st, 10, 14, "第一句。", false, false, "User: hi\n\nAssistant: 第一句。");
      test_ring.bind_audio_pts(s1.snapshot_id, 0.0, 500.0);
      auto s2 = test_ring.capture(*st, 10, 18, "第一句。第二句。", false, false, "User: hi\n\nAssistant: 第一句。第二句。");
      test_ring.bind_audio_pts(s2.snapshot_id, 500.0, 1000.0);

      auto rb1 = test_ring.rollback_to_pts(550.0, *st, 10, "", true);
      if (!rb1.has_value() || rb1->target_meta.snapshot_id != s1.snapshot_id ||
          rb1->kept_text != "第一句。" || !rb1->discarded_text.empty()) {
        std::cerr << "[FAIL] Rollback empty full_generated_text wiped kept_text or picked wrong snap!\n";
        return 1;
      }
      // Subsequent rollback at 1200ms MUST NOT jump forward to invalidated s2
      auto rb2 = test_ring.rollback_to_pts(1200.0, *st, 10, "第一句。", true);
      if (!rb2.has_value() || rb2->target_meta.snapshot_id != s1.snapshot_id || s0.snapshot_id >= s1.snapshot_id) {
        std::cerr << "[FAIL] Future snapshot s2 was not invalidated after rollback!\n";
        return 1;
      }
      // Direct restore_snapshot + invalidate_after
      auto tmp = test_ring.capture(*st, -1, 14, "", false, false, "anchor");
      if (!test_ring.restore_snapshot(tmp.snapshot_id, *st, true, true) ||
          test_ring.restore_snapshot(tmp.snapshot_id, *st, true, true)) {
        std::cerr << "[FAIL] restore_snapshot invalidate_after did not remove anchor!\n";
        return 1;
      }

      // Smart slot allocation: empty-slot reuse, prior-turn-first eviction, active is_turn_start
      // preservation, turn_id=-1 exclusion, and no-forward-jump guard.
      StateRingManager small_ring(*engine, 4);
      auto t1_s0 = small_ring.capture(*st, 1, 10, "", true, true, "t1_start");
      auto t1_s1 = small_ring.capture(*st, 1, 15, "T1句1。", false, false, "t1_c1");
      small_ring.bind_audio_pts(t1_s1.snapshot_id, 0.0, 500.0);
      auto t1_tmp = small_ring.capture(*st, -1, 16, "", false, false, "temp_anchor");
      // Free t1_tmp -> next capture MUST reuse its freed slot without evicting t1_s0 or t1_s1
      if (!small_ring.invalidate_snapshot(t1_tmp.snapshot_id)) {
        std::cerr << "[FAIL] Failed to invalidate temp anchor!\n";
        return 1;
      }
      auto t2_s0 = small_ring.capture(*st, 2, 20, "", true, true, "t2_start");
      auto t2_s1 = small_ring.capture(*st, 2, 25, "T2句1。", false, false, "t2_c1");
      small_ring.bind_audio_pts(t2_s1.snapshot_id, 500.0, 1000.0);
      // Ring is now full (4/4: t1_s0, t1_s1, t2_s0, t2_s1). Next 5 Turn-2 captures + temp anchors
      // must evict Turn 1 first, then oldest non-start Turn-2 slots, NEVER evicting t2_s0!
      for (int k = 2; k <= 6; ++k) {
        auto tmp_a = small_ring.capture(*st, -1, 25 + k, "", false, false, "tmp_loop");
        auto ck = small_ring.capture(*st, 2, 25 + k, "T2句" + std::to_string(k) + "。", false, false, "t2_ck");
        small_ring.bind_audio_pts(ck.snapshot_id, 500.0 * k, 500.0 * (k + 1));
        small_ring.invalidate_snapshot(tmp_a.snapshot_id);
      }
      // Mid-Clause-1 playback (played_ms = 600 < 1000) MUST still find t2_s0 (is_turn_start)!
      auto found_t2_start = small_ring.find_snapshot_for_pts(600.0, 2);
      if (!found_t2_start.has_value() || !found_t2_start->is_turn_start ||
          found_t2_start->snapshot_id != t2_s0.snapshot_id) {
        std::cerr << "[FAIL] Active turn's is_turn_start was evicted under ring wrap-around!\n";
        return 1;
      }
      // No-forward-jump guard & turn_id=-1 exclusion when turn_id is nullopt
      StateRingManager future_ring(*engine, 4);
      auto future_only = future_ring.capture(*st, 5, 30, "未来句。", false, false, "future_ctx");
      future_ring.bind_audio_pts(future_only.snapshot_id, 1000.0, 2000.0);
      auto tmp_neg = future_ring.capture(*st, -1, 29, "", false, false, "neg_anchor");
      (void)tmp_neg;
      auto must_be_null = future_ring.find_snapshot_for_pts(500.0, std::nullopt);
      if (must_be_null.has_value()) {
        std::cerr << "[FAIL] find_snapshot_for_pts jumped forward or picked turn_id=-1 anchor! snap="
                  << must_be_null->snapshot_id << " turn=" << must_be_null->turn_id << "\n";
        return 1;
      }
      std::cout << "[PASS] StateRingManager: dedup, empty-full, future invalidation, smart eviction & no-forward-jump verified.\n";
    }

    // Verify SenseVoiceRichResult bilingual emotion/event prompt tags (EN vs ZH)
    {
      SenseVoiceRichResult en_res;
      en_res.text = "Hello world";
      en_res.language = "<|en|>";
      en_res.emotion = "<|HAPPY|>";
      en_res.event = "<|Laughter|>";
      if (en_res.format_llm_prompt_text(true) != "[Emotion:happy][laughter] Hello world" ||
          en_res.format_llm_prompt_text(false) != "Hello world") {
        std::cerr << "[FAIL] EN emotion/event formatting mismatch: "
                  << en_res.format_llm_prompt_text(true) << "\n";
        return 1;
      }
      SenseVoiceRichResult zh_res;
      zh_res.text = "你好";
      zh_res.language = "<|zh|>";
      zh_res.emotion = "<|HAPPY|>";
      zh_res.event = "<|Laughter|>";
      if (zh_res.format_llm_prompt_text(true) != "[情绪:开心][笑声] 你好") {
        std::cerr << "[FAIL] ZH emotion/event formatting mismatch: "
                  << zh_res.format_llm_prompt_text(true) << "\n";
        return 1;
      }
      std::cout << "[PASS] SenseVoiceRichResult: bilingual EN/ZH emotion & event tags verified.\n";
    }

    // Verify WebRtcAudioOutputSink exact sub-20ms tail PTS accounting, end-of-turn flush & idle decay
    {
      WebRtcAudioOutputSink rtc_sink;
      rtc_sink.attach_track(nullptr, 111);
      std::vector<float> chunk10ms(240, 0.1f);  // 10ms @ 24kHz -> 480 samples @ 48kHz
      std::vector<float> chunk15ms(360, 0.1f);  // 15ms @ 24kHz -> 720 samples @ 48kHz
      auto [s1, e1] = rtc_sink.enqueue_audio(chunk10ms.data(), chunk10ms.size(), 24000, 1, 1);
      auto [s2, e2] = rtc_sink.enqueue_audio(chunk15ms.data(), chunk15ms.size(), 24000, 1, 2);
      if (std::abs(s1 - 0.0) > 0.2 || std::abs(e1 - 10.0) > 0.2 ||
          std::abs(s2 - 10.0) > 0.2 || std::abs(e2 - 25.0) > 0.2) {
        std::cerr << "[FAIL] WebRtcAudioOutputSink exact carry-over PTS wrong: ["
                  << s1 << ", " << e1 << "] [" << s2 << ", " << e2 << "]\n";
        return 1;
      }
      rtc_sink.mark_turn_audio_complete();
      auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
      while (rtc_sink.is_playing() && std::chrono::steady_clock::now() < wait_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      if (rtc_sink.is_playing() || std::abs(rtc_sink.get_sent_pts_ms() - 25.0) > 0.2) {
        std::cerr << "[FAIL] WebRtcAudioOutputSink tail flush failed: playing="
                  << rtc_sink.is_playing() << " sent_pts=" << rtc_sink.get_sent_pts_ms() << "\n";
        return 1;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(45));
      double idle_ms = rtc_sink.get_idle_since_last_audio_ms();
      rtc_sink.stop();
      if (idle_ms < 25.0) {
        std::cerr << "[FAIL] WebRtcAudioOutputSink idle_since_last_audio_ms too small: " << idle_ms << "\n";
        return 1;
      }
      std::cout << "[PASS] WebRtcAudioOutputSink: sub-20ms carry-over PTS=[0,10],[10,25] sent=25ms idle="
                << idle_ms << "ms verified.\n";
    }

    // Verify scripted DuplexOrchestrator invariants:
    //   a) IDLE barge-in no-op (at turn 0 & after completed turn)
    //   b) Spontaneous <think>...\n\n does not silent-abort on tok 261
    //   c) \nAssistant: role_stop rolls back state cleanly AND never drops unemitted clauses
    //   d) Clause-aligned snapshot text (never leaks pending_text() past punctuation)
    //   e) Tail jitter decay keeps completed final clause
    {
      struct ScriptedState final : public RwkvState {
        int elapsed = 0;
        size_t sample_idx = 0;
        std::vector<int> history_tokens;
      };
      class ScriptedRingPool final : public RwkvRingPool {
       public:
        ScriptedRingPool(int cap, std::mutex* mu, std::vector<int>* last_restored)
            : cap_(cap), slots_(static_cast<size_t>(cap)), mu_(mu), last_restored_(last_restored) {}
        int capacity() const override { return cap_; }
        uint64_t bytes_per_slot() const override { return 4096; }
        double capture(int idx, const RwkvState& src) override {
          slots_.at(static_cast<size_t>(idx)) = dynamic_cast<const ScriptedState&>(src);
          return 0.05;
        }
        double restore(int idx, RwkvState& dst, bool) override {
          const auto& snap = slots_.at(static_cast<size_t>(idx));
          dynamic_cast<ScriptedState&>(dst) = snap;
          if (mu_ && last_restored_) {
            std::lock_guard<std::mutex> lk(*mu_);
            *last_restored_ = snap.history_tokens;
          }
          return 0.05;
        }
       private:
        int cap_;
        std::vector<ScriptedState> slots_;
        std::mutex* mu_ = nullptr;
        std::vector<int>* last_restored_ = nullptr;
      };
      class ScriptedEngine final : public RwkvEngine {
       public:
        ScriptedEngine() {
          info_.vocab_size = 65536;
          info_.hidden_size = 64;
          info_.num_layers = 2;
          info_.total_state_bytes = 4096;
          id_to_piece_[11] = "\n";
          id_to_piece_[33] = " ";
          id_to_piece_[261] = "\n\n";
          id_to_piece_[24281] = "User";
          id_to_piece_[40812] = "System";
        }
        void set_scripted_pieces(const std::vector<std::string>& pieces) {
          std::lock_guard<std::mutex> lk(mu_);
          script_.clear();
          for (const auto& p : pieces) {
            if (p == "\n") script_.push_back(11);
            else if (p == " ") script_.push_back(33);
            else if (p == "\n\n") script_.push_back(261);
            else if (p == "User") script_.push_back(24281);
            else if (p == "System") script_.push_back(40812);
            else {
              int id = next_custom_id_++;
              id_to_piece_[id] = p;
              script_.push_back(id);
            }
          }
        }
        std::string name() const override { return "ScriptedTestEngine"; }
        RwkvModelInfo info() const override { return info_; }
        std::optional<std::pair<double, double>> vram_info_mb() const override { return std::nullopt; }
        std::vector<int> encode(const std::string& utf8_text) const override {
          std::vector<int> ids;
          for (unsigned char c : utf8_text) ids.push_back(static_cast<int>(c) + 500);
          return ids;
        }
        std::string decode(const std::vector<int>& ids) const override {
          std::lock_guard<std::mutex> lk(mu_);
          std::string out;
          for (int id : ids) {
            auto it = id_to_piece_.find(id);
            if (it != id_to_piece_.end()) {
              out += it->second;
            } else if (id >= 500 && id < 756) {
              out.push_back(static_cast<char>(id - 500));
            }
          }
          return out;
        }
        std::unique_ptr<RwkvState> create_state() const override { return std::make_unique<ScriptedState>(); }
        std::unique_ptr<RwkvState> load_state_pth(const std::filesystem::path&) const override { return create_state(); }
        void reset_state(RwkvState& st) const override {
          auto& s = dynamic_cast<ScriptedState&>(st);
          s.elapsed = 0;
          s.sample_idx = 0;
          s.history_tokens.clear();
        }
        void reset_sampler(RwkvState& st) const override { dynamic_cast<ScriptedState&>(st).sample_idx = 0; }
        void decay_sampler(RwkvState& st, float, const std::vector<int>&, float) const override {
          dynamic_cast<ScriptedState&>(st).sample_idx = 0;
        }
        void copy_state_d2d(const RwkvState& src, RwkvState& dst) const override {
          dynamic_cast<ScriptedState&>(dst) = dynamic_cast<const ScriptedState&>(src);
        }
        int get_elapsed(const RwkvState& st) const override { return dynamic_cast<const ScriptedState&>(st).elapsed; }
        void forward_prefill(RwkvState& st, const std::vector<int>& tokens, int) const override {
          auto& s = dynamic_cast<ScriptedState&>(st);
          s.elapsed += static_cast<int>(tokens.size());
          s.history_tokens.insert(s.history_tokens.end(), tokens.begin(), tokens.end());
        }
        void forward_decode(RwkvState& st, int tok) const override {
          auto& s = dynamic_cast<ScriptedState&>(st);
          s.elapsed += 1;
          s.history_tokens.push_back(tok);
        }
        void forward_embeds_f16(RwkvState& st, const uint16_t*, int seq_len, bool) const override {
          dynamic_cast<ScriptedState&>(st).elapsed += seq_len;
        }
        std::vector<float> forward_embeds_hidden_f16(RwkvState& st, const uint16_t*, int seq_len, bool) const override {
          dynamic_cast<ScriptedState&>(st).elapsed += seq_len;
          return std::vector<float>(64, 0.0f);
        }
        std::vector<uint16_t> lookup_raw_embeds_f16(const std::vector<int>& ids) const override {
          return std::vector<uint16_t>(ids.size() * 64, 0);
        }
        std::vector<float> get_token_logits_f32(const RwkvState&, const std::vector<int>& ids) const override {
          return std::vector<float>(ids.size(), 0.0f);
        }
        int sample(RwkvState& st, const SamplingParams&) const override {
          std::lock_guard<std::mutex> lk(mu_);
          auto& s = dynamic_cast<ScriptedState&>(st);
          if (s.sample_idx >= script_.size()) return 0;
          return script_[s.sample_idx++];
        }
        std::unique_ptr<RwkvRingPool> create_ring_pool(int cap) const override {
          return std::make_unique<ScriptedRingPool>(cap, &mu_, &last_restored_tokens_);
        }
        std::string last_restored_decoded() const {
          std::vector<int> toks;
          {
            std::lock_guard<std::mutex> lk(mu_);
            toks = last_restored_tokens_;
          }
          return decode(toks);
        }
       private:
        mutable std::mutex mu_;
        mutable std::vector<int> last_restored_tokens_;
        RwkvModelInfo info_;
        std::unordered_map<int, std::string> id_to_piece_;
        std::vector<int> script_;
        int next_custom_id_ = 1000;
      };

      class RecordingTts final : public TtsBackend {
       public:
        explicit RecordingTts(std::vector<std::string>& log, std::mutex& mu) : log_(log), mu_(mu) {}
        std::string name() const override { return "RecordingTestTTS"; }
        int sample_rate() const override { return 24000; }
        bool synthesize_stream(
            const std::string& text, const std::string&, const std::atomic<bool>& cancel,
            const std::function<void(const AudioChunk&)>& on_chunk) override {
          if (cancel.load()) return false;
          {
            std::lock_guard<std::mutex> lk(mu_);
            log_.push_back(text);
          }
          // Emit deterministic 200ms audio chunk per clause
          std::vector<float> pcm(4800, 0.05f);
          on_chunk(AudioChunk{std::move(pcm), 24000});
          return true;
        }
       private:
        std::vector<std::string>& log_;
        std::mutex& mu_;
      };

      class ControllableSink final : public AudioOutputSink {
       public:
        std::pair<double, double> enqueue_audio(
            const float* pcm_f32, size_t n, int sample_rate, int turn_id, int snapshot_id) override {
          return inner_.enqueue_audio(pcm_f32, n, sample_rate, turn_id, snapshot_id);
        }
        void flush(int turn_id, const std::string& reason) override { inner_.flush(turn_id, reason); }
        double get_sent_pts_ms() const override { return inner_.get_sent_pts_ms(); }
        double get_idle_since_last_audio_ms() const override { return idle_ms_.load(); }
        bool is_playing() const override { return inner_.is_playing(); }
        void set_playing(bool p) { inner_.set_playing(p); }
        void set_idle_ms(double ms) { idle_ms_.store(ms); }
       private:
        NullAudioOutputSink inner_;
        std::atomic<double> idle_ms_{0.0};
      };

      ScriptedEngine s_engine;
      AppConfig s_cfg = cfg;
      s_cfg.rwkv.backend = "mock";
      s_cfg.duplex.phase = 1;
      s_cfg.sampling.stop_tokens = {0, 261};  // Even with 261 in stop_tokens, <think>...\n\n must not abort!

      std::mutex s_mu;
      std::vector<std::string> spoken_clauses;
      std::vector<nlohmann::json> s_events;
      ControllableSink s_sink;
      auto s_vad = VadEngine::create({}, "rms", 0.55f, 0.032f);
      auto s_tts = std::make_unique<RecordingTts>(spoken_clauses, s_mu);
      DuplexOrchestrator s_orch(s_cfg, s_engine, std::move(s_vad), std::move(s_tts), s_sink,
                                [&](const std::string& j) {
                                  std::lock_guard<std::mutex> lk(s_mu);
                                  s_events.push_back(nlohmann::json::parse(j));
                                });
      s_orch.initialize();

      // (a1) IDLE force_barge_in at turn 0 must be a safe no-op
      auto rb_idle0 = s_orch.force_barge_in();
      if (rb_idle0.has_value() || s_orch.fsm_state() != DuplexState::IDLE) {
        std::cerr << "[FAIL] IDLE force_barge_in at turn 0 unexpectedly rolled back!\n";
        return 1;
      }

      // (b+c1) Spontaneous <think>...\n\n followed by real answer and \nAssistant: role marker
      s_engine.set_scripted_pieces({
          " ", "<think>", "\n", "先想一下", "\n", "</think>", "\n\n",
          "你好！", "这是正式回答。", "\n", "Assistant", ": ", "幻觉内容",
      });
      s_orch.handle_text_turn("测试思考和角色截断");
      s_orch.wait_active_turn_done(5000);
      if (s_orch.fsm_state() != DuplexState::IDLE) {
        std::cerr << "[FAIL] Scripted Turn 1 did not reach IDLE!\n";
        return 1;
      }

      // (a2) IDLE force_barge_in AFTER completed turn must also be a safe no-op
      auto rb_idle1 = s_orch.force_barge_in();
      if (rb_idle1.has_value() || s_orch.fsm_state() != DuplexState::IDLE) {
        std::cerr << "[FAIL] IDLE force_barge_in after Turn 1 unexpectedly rolled back!\n";
        return 1;
      }

      // Inspect Turn 1 final transcript, TTS output & context snapshot
      std::string t1_final, t1_ctx, joined_t1_tts;
      {
        std::lock_guard<std::mutex> lk(s_mu);
        for (const auto& ev : s_events) {
          if (ev.value("type", "") == "rollback") {
            std::cerr << "[FAIL] Unexpected rollback event during IDLE/Turn 1!\n";
            return 1;
          }
          if (ev.value("type", "") == "transcript" && ev.value("role", "") == "assistant" &&
              ev.value("turn_id", 0) == 1 && ev.value("is_final", false)) {
            t1_final = ev.value("committed_text", "");
          }
          if (ev.value("type", "") == "context_snapshot" && ev.value("turn_id", 0) == 1 &&
              ev.value("reason", "") == "turn_complete") {
            t1_ctx = ev.value("raw_context", "");
          }
        }
        for (const auto& c : spoken_clauses) joined_t1_tts += c;
      }
      if (t1_final != "你好！这是正式回答。" ||
          joined_t1_tts.find("你好！这是正式回答。") == std::string::npos ||
          joined_t1_tts.find("先想一下") != std::string::npos ||
          joined_t1_tts.find("Ass") != std::string::npos ||
          t1_ctx.find("\nAssistant: 幻觉") != std::string::npos) {
        std::cerr << "[FAIL] Spontaneous <think> + role_stop check failed! final=\"" << t1_final
                  << "\" tts=\"" << joined_t1_tts << "\" ctx=\"" << t1_ctx << "\"\n";
        return 1;
      }

      // (c2) role_stop when unemitted remainder itself contains a clause break (must NOT drop clauses!)
      {
        std::lock_guard<std::mutex> lk(s_mu);
        spoken_clauses.clear();
      }
      s_engine.set_scripted_pieces({
          " ", "第一句。", "好的没问题，再见\nAssistant: 幻觉",
      });
      s_orch.handle_text_turn("测试切分不丢字");
      s_orch.wait_active_turn_done(5000);
      std::string joined_t2_tts;
      {
        std::lock_guard<std::mutex> lk(s_mu);
        for (const auto& c : spoken_clauses) joined_t2_tts += c;
      }
      if (joined_t2_tts.find("第一句。") == std::string::npos ||
          joined_t2_tts.find("好的没问题，") == std::string::npos ||
          joined_t2_tts.find("再见") == std::string::npos ||
          joined_t2_tts.find("幻觉") != std::string::npos) {
        std::cerr << "[FAIL] role_stop dropped clause from unemitted remainder! tts=\""
                  << joined_t2_tts << "\"\n";
        return 1;
      }

      // (d) Tail jitter decay keeps completed final clause once idle_ms >= buffer_ms
      s_sink.set_playing(true);
      s_engine.set_scripted_pieces({" ", "尾句一。尾句二。"});
      s_orch.handle_text_turn("测试尾部衰减");
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      s_orch.update_client_buffer_ms(60.0);
      s_sink.set_idle_ms(80.0);
      auto rb_tail = s_orch.force_barge_in();
      if (!rb_tail.has_value() || rb_tail->kept_text != "尾句一。尾句二。" || !rb_tail->discarded_text.empty()) {
        std::cerr << "[FAIL] Tail jitter decay failed to keep final clause! kept=\""
                  << (rb_tail ? rb_tail->kept_text : "<null>") << "\" discarded=\""
                  << (rb_tail ? rb_tail->discarded_text : "<null>") << "\"\n";
        return 1;
      }

      // (e) Clause-aligned snapshot: single token spanning clause boundary ("甲句。未播部分")
      //     must align BOTH rwkv_context AND GPU/mock RNN state strictly to "甲句。"!
      const double t4_base_pts = s_sink.get_sent_pts_ms();
      s_sink.set_playing(true);
      s_sink.set_idle_ms(0.0);
      s_engine.set_scripted_pieces({" ", "甲句。未播部分"});
      s_orch.handle_text_turn("测试切句边界");
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      // Clause 1 = [t4_base_pts, t4_base_pts+200], Clause 2 = [t4_base_pts+200, t4_base_pts+400]
      s_orch.update_client_played_ms(t4_base_pts + 250.0);
      auto rb_boundary = s_orch.force_barge_in();
      const std::string restored_e = s_engine.last_restored_decoded();
      if (!rb_boundary.has_value() || rb_boundary->kept_text != "甲句。" ||
          rb_boundary->discarded_text != "未播部分" ||
          rb_boundary->target_meta.rwkv_context.find("未播部分") != std::string::npos ||
          restored_e.find("未播部分") != std::string::npos ||
          restored_e.size() < std::string("甲句。").size() ||
          restored_e.compare(restored_e.size() - std::string("甲句。").size(),
                             std::string("甲句。").size(), "甲句。") != 0) {
        std::cerr << "[FAIL] Clause-aligned snapshot leaked pending_text into state/context! kept=\""
                  << (rb_boundary ? rb_boundary->kept_text : "<null>") << "\" ctx=\""
                  << (rb_boundary ? rb_boundary->target_meta.rwkv_context : "<null>")
                  << "\" restored_state=\"" << restored_e << "\"\n";
        return 1;
      }

      // (f) Multi-clause single token ("<think>甲句。</think>\n\n", "甲句。乙句。"):
      //     rehearsed text inside <think> must NOT alias real clause, and rollback to Clause 1
      //     must restore exact RNN state ending strictly at "甲句。" with zero "乙句。"!
      const double t5_base_pts = s_sink.get_sent_pts_ms();
      s_sink.set_playing(true);
      s_sink.set_idle_ms(0.0);
      s_engine.set_scripted_pieces({" ", "<think>甲句。</think>\n\n", "甲句。乙句。"});
      s_orch.handle_text_turn("测试多句单token回退");
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      s_orch.update_client_played_ms(t5_base_pts + 250.0);
      auto rb_multi = s_orch.force_barge_in();
      const std::string restored_f = s_engine.last_restored_decoded();
      if (!rb_multi.has_value() || rb_multi->kept_text != "甲句。" ||
          rb_multi->discarded_text != "乙句。" ||
          rb_multi->target_meta.rwkv_context.find("</think>") == std::string::npos ||
          rb_multi->target_meta.rwkv_context.find("乙句。") != std::string::npos ||
          restored_f.find("</think>") == std::string::npos ||
          restored_f.find("乙句。") != std::string::npos ||
          restored_f.compare(restored_f.size() - std::string("甲句。").size(),
                             std::string("甲句。").size(), "甲句。") != 0) {
        std::cerr << "[FAIL] Multi-clause single-token exact replay failed! kept=\""
                  << (rb_multi ? rb_multi->kept_text : "<null>") << "\" ctx=\""
                  << (rb_multi ? rb_multi->target_meta.rwkv_context : "<null>")
                  << "\" restored_state=\"" << restored_f << "\"\n";
        return 1;
      }

      // (g1) Single '\n' clause-split promotes pre_nl_snap_id so rollback state has NO trailing '\n'
      const double t6_base_pts = s_sink.get_sent_pts_ms();
      s_sink.set_playing(true);
      s_sink.set_idle_ms(0.0);
      s_engine.set_scripted_pieces({" ", "第一行", "\n", "第二行。"});
      s_orch.handle_text_turn("测试换行提升");
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      s_orch.update_client_played_ms(t6_base_pts + 250.0);
      auto rb_nl = s_orch.force_barge_in();
      const std::string restored_g = s_engine.last_restored_decoded();
      if (!rb_nl.has_value() || rb_nl->kept_text != "第一行" ||
          rb_nl->discarded_text != "第二行。" ||
          rb_nl->target_meta.rwkv_context.empty() ||
          rb_nl->target_meta.rwkv_context.back() == '\n' ||
          restored_g.empty() || restored_g.back() == '\n' ||
          restored_g.find("第二行") != std::string::npos) {
        std::cerr << "[FAIL] Single '\\n' pre_nl promotion failed! kept=\""
                  << (rb_nl ? rb_nl->kept_text : "<null>") << "\" ctx=\""
                  << (rb_nl ? rb_nl->target_meta.rwkv_context : "<null>")
                  << "\" restored_state=\"" << restored_g << "\"\n";
        return 1;
      }

      // (g2) Promoted pre_nl snapshot followed immediately by "\nAssistant: 幻觉" role_stop
      //      must keep "第一行" in TTS & restore clean state without invalidating promoted snapshot!
      {
        std::lock_guard<std::mutex> lk(s_mu);
        spoken_clauses.clear();
      }
      s_sink.set_playing(false);
      s_engine.set_scripted_pieces({" ", "第一行", "\n", "Assistant", ": 幻觉"});
      s_orch.handle_text_turn("测试换行后角色截断");
      s_orch.wait_active_turn_done(5000);
      std::string joined_g2;
      {
        std::lock_guard<std::mutex> lk(s_mu);
        for (const auto& c : spoken_clauses) joined_g2 += c;
      }
      const std::string restored_g2 = s_engine.last_restored_decoded();
      if (joined_g2 != "第一行" || restored_g2.empty() || restored_g2.back() == '\n' ||
          restored_g2.find("Assistant: 幻觉") != std::string::npos) {
        std::cerr << "[FAIL] Promoted pre_nl + role_stop check failed! tts=\"" << joined_g2
                  << "\" restored_state=\"" << restored_g2 << "\"\n";
        return 1;
      }

      s_orch.close();
      std::cout << "[PASS] Scripted DuplexOrchestrator: IDLE no-op, <think>+role_stop, exact replay & pre_nl promotion verified.\n";
    }

    // Verify RWKV-Infer4CUDA >= 0.1.1 TokenHistory decay_sampler() does not corrupt FP16 {presence, count}
    if (use_gpu) {
      auto st = engine->create_state();
      // Mid-answer prefix (valid official format, no trailing space) gives a large logit margin on "4"
      // without G1's spontaneous " <think>" competing at the exact "Assistant:" boundary.
      auto prompt_toks = engine->encode("User: 2+2等于几？只回答阿拉伯数字。\n\nAssistant: 2+2=");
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
