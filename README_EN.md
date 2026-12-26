# RWKV-Full-Duplex

[English](README_EN.md) | [简体中文](README.md)

[![Release](https://img.shields.io/github/v/release/Nice0o0/RWKV-Full-Duplex?include_prereleases&label=Releases)](https://github.com/Nice0o0/RWKV-Full-Duplex/releases)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Weights%20%26%20Plugins-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)
[![Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%2B%20CUDA%2012.9-00599C)](https://github.com/Nice0o0/RWKV-Infer4CUDA)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Real-time full-duplex voice interaction system powered by **RWKV-7 ("Goose")** and **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** for a single consumer NVIDIA GPU.

Built around a **pure C++20 zero-Python standalone runtime**, it defaults to the **Zero-ASR Native Audio-In modality (`Native Audio-In v2.1.1`)** — projecting continuous speech embeddings directly into RWKV-7 2.9B via a `52 MB` `NativeAudioAdapter` alongside a **44 MB 360 ms turn-taking control branch** and browser-native WebRTC (AEC/NS/AGC) for simultaneous listening and speaking, backchannel filtering, non-speech noise shielding, and **1 ms clause-exact rolling state rollback** via a Pinned CPU RAM State Ring Buffer. It also supports attaching the 44 MB controller to any unmodified official RWKV-7 2.9B in the optional `L2-Plugin` mode.

> **Open Weights on Hugging Face**: 🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**  
> Includes **`native_audio_v2/` (recommended default — Native Audio v2.1.1: online frozen-G1n KL self-distilled `52 MB` adapter + `2.99 GiB` W8A16 model + `90 MB` standalone LoRA; earlier `native_audio_v1/` archived)**, **`plugin_v1/` (44 MB 360 ms turn-control branch, also drop-in compatible with any unmodified official RWKV-7 2.9B in `L2-Plugin` mode)**, **`local_bundle/` (zero-PyTorch SenseVoice frontend)**, plus ready-to-run merged L2 LoRA W8A16 (`3.06 GB`), BF16 (`5.62 GB`), and standalone LoRA (`90 MB`). See the full inventory in **[Deployment & Weights Guide](docs/DEPLOYMENT_GUIDE_EN.md)**.

---

## Architecture & Capabilities

- **Pure C++20 Zero-Python Engine**: statically links unmodified `RWKV-Infer4CUDA` (0 upstream edits) and bundles CUDA / cuBLAS / ONNX Runtime / `sherpa-onnx` / WebRTC dependencies — extract and run with only an NVIDIA GPU driver (RTX 20–50, ~5.0–5.3 GB VRAM).
- **Zero-ASR Native Audio-In v2.1.1 (`Native Audio-In`, Recommended Default)**: feeds continuous speech embeddings directly into RWKV-7 `inputs_embeds` via a `52 MB` C++20 Eigen3 `NativeAudioAdapter` (`14–18 ms` CPU, `cos = 1.000000` vs PyTorch) with zero ASR text bottleneck in the chat state. Trained with online frozen-G1n KL self-distillation plus short-mic & barge-in topic-pivot polish, achieving **`0.86%` AISHELL CER**, **`6.48%` LibriSpeech Val WER**, **`100%` short-mic (24/24) & topic-pivot (16/16) accuracy**, and pure-text validation loss `0.6434` (vs `0.6994` on the frozen official base).
- **44 MB 360 ms Turn-Control Branch (also usable standalone as `L2-Plugin`)**: allocates a single isolated `10.31 MiB` `l2_ctrl_state_` on the same 2.9B GPU weights, running a 3-embed pass per 360 ms slice via a `34 MB` rich-context projector + `10 MB` State Tuning + external `15 KB` linear head (**zero vocabulary changes**; **79.58% / Macro-F1 69.32% / 7.30 ms** GPU step on `Native Audio v2.1.1`), paired with same-frame CTC noise shielding and `Phase1Arbitrator` for backchannel filtering and barge-in confirmation. The same 44 MB plugin can also attach to any unmodified official RWKV-7 2.9B (`G1n` / `G1m`) for CTC-based `L2-Plugin` mode.
- **1 ms Clause-Exact Rolling State Rollback & Live-Switchable TTS**: keeps 64 full RWKV-7 snapshots in Pinned CPU RAM (`10.81 MiB`/slot including state + logits + sampler penalties; synchronous DMA Capture **0.81 ms** / Restore **0.82–0.84 ms**) with smart slot eviction, active `is_turn_start` protection, pre-newline zero-copy promotion, and exact clause-boundary replay aligned with 100 ms browser `pc.getStats()` jitter-buffer `playback_ack`; defaults to offline **Matcha-zh-en** (41–113 ms CPU, graceful fallback to **Edge-TTS** if omitted), hot-swappable live with **Kokoro-v1.1-zh** (103 voices) and **Edge-TTS**.
- **Real-Time WebRTC Console**: follows OS Light/Dark theme by default, offers instant **ZH / EN** UI language switching, playback-synced three-state subtitles, a live **RWKV Raw Context Inspector**, and mid-call hot-switchable **Noise Suppression (NS/AGC)** and **Echo Cancellation (AEC)** raw-audio toggles.

### System Overview (Native Audio-In v2.1.1)

One **RWKV-7 2.9B Native Audio v2.1.1 (W8A16, 2,924 MiB)** model on a dedicated GPU actor thread serves two isolated FP16 recurrent states (`l2_ctrl_state_` and main chat `state_`, **10.31 MiB** pure state each; **10.81 MiB** per Ring Buffer slot with logits + penalties; plus read-only `l2_ctrl_init_state_` for per-turn D2D reset). On the CPU side, a **single shared `SenseVoiceSmall INT8 ONNX`** encoder feeds two strictly decoupled paths:
- **Left · 4-Stage Barge-In & Turn-Control Funnel**: decides end-of-turn vs. backchannel/noise ignore vs. real barge-in;
- **Right · Zero-ASR Main Chat Acoustic Path**: `NativeAudioAdapter` **never participates in barge-in arbitration** — it runs only after EOT or short-burst barge-in is confirmed, feeding continuous acoustic embeddings directly into `state_` (CTC is never fed to the chat LLM).

```mermaid
flowchart TB
    Mic["Browser WebRTC Mic Uplink (48 kHz Opus)<br/>Live NS/AGC & AEC Toggles"]
    VAD["Stage 1 · Silero VAD + Near-Field RMS Gate<br/>PID Silence Freeze (S_t = S_t-1) + 240ms Pre-roll"]
    SV["Shared CPU SenseVoiceSmall INT8 ONNX (0 VRAM)<br/>Kaldi LFR + 4-Prompt [auto, emo, event, withitn]"]

    Mic -->|"libopus decode + resample (16 kHz / 20ms PCM)"| VAD
    VAD -->|"Valid Speech Frames & 240ms Pre-roll"| SV

    subgraph Ctrl["Barge-In & Turn-Control Funnel (No NativeAudioAdapter)"]
        CtrlProj["360ms Control Projection (34MB CausalAudioProjector)<br/>1.8s Lookback + [emo, event] -> 3x2560 FP16"]
        CtrlState["Stage 2 · Isolated Control State l2_ctrl_state_ (10.31 MiB)<br/>Shares Same 2.9B GPU Weights (~7.3 ms) + 15KB ctrl_head"]
        Ctc["Stage 3 · Zero-Extra-Encode 25MB SenseVoiceCtcDecoder (Not Fed to LLM)<br/>Noise Shield (Cough/BGM) / Overlap & Short-Burst Text / UI Caption & LID"]
        Arb["Stage 4 · DuplexOrchestrator FSM + Phase1Arbitrator Verdict<br/>Backchannel / Noise -> Ignore & Keep Playing (state_ Untouched)<br/>Barge-In Keyword / Sustained Overlap / 2x Slices -> Confirm BARGE_IN"]

        CtrlProj -->|"3 Embeds"| CtrlState
        CtrlState -->|"Incomplete / Ignore / Response"| Arb
        Ctc -.->|"Noise Shield / Backchannel & Short-Burst Check / Caption"| Arb
    end

    subgraph NativePath["Zero-ASR Main Chat Acoustic Path (Not in Arbitration)"]
        Adp["52MB NativeAudioAdapter (C++20 Eigen3 · 14–18 ms)<br/>4-Header + Stride-2 Conv1d + 2x ResBlock + MLP<br/>Outputs [4+ceil(T/2), 2560] FP16 Continuous Embeddings"]
    end

    SV -->|"360ms Sliding Window (LISTENING / SPEAKING Overlap)"| CtrlProj
    SV -.->|"Reuse Same enc_full"| Ctc
    SV -->|"EOT Utterance / Short-Barge-In enc_full [4+T, 512]"| Adp

    ChatState["RWKV-7 2.9B Native Audio v2.1.1 Main State state_ (10.31 MiB · Dedicated GPU Actor)<br/>User Prefix + forward_embeds_f16 (pre-ln0) -> Capture is_turn_start<br/>Assistant Streaming Decode (4.5–6.8 ms/tok) + StreamingTextChunker"]

    Arb -->|"EOT / Short Barge-In Confirmed -> Start Turn"| ChatState
    Adp -->|"Zero-ASR Continuous Embeddings (pre-ln0)"| ChatState

    subgraph OutLoop["Streaming TTS & Millisecond Rolling Rollback Loop"]
        TTS["Live-Switchable TTS: Matcha (Default) / Kokoro / Edge-TTS<br/>PrefetchSlot -> WebRtcAudioOutputSink (48 kHz Opus)"]
        Ring["StateRingManager (0 VRAM · 64-Slot Pinned CPU RAM · 10.81 MiB/slot)<br/>Smart Eviction & is_turn_start Guard · Pre-NL Promote / Exact Boundary Replay"]
        TTS -.->|"bind_audio_pts(start, end)"| Ring
    end

    ChatState -->|"PrefetchSlot Clauses"| TTS
    ChatState -->|"Clause-Aligned Sync DMA Capture (~0.81 ms)"| Ring
    Arb -.->|"Confirmed Barge-In -> Cancel TTS & FLUSH_AUDIO"| TTS
    Arb -.->|"rollback_to_pts(effective_played_ms) (~0.82 ms)"| Ring
    Ring -.->|"DMA Restore Exact Clause Snapshot into state_ (Zero-Recompute Next Turn)"| ChatState

    Spk["Browser WebRTC Remote Playback + 3-State Subtitles<br/>100ms pc.getStats() playback_ack Calibrates effective_played_ms"]
    TTS -->|"48 kHz Opus Downlink Audio"| Spk
```

### Comparison of L2 Audio Modes

| Dimension | **Native Audio-In v2.1.1 (Recommended Default · Zero-ASR)** | **L2-Plugin (Optional · Frozen Official Backbone)** | **L2-Hybrid (Merged LoRA)** |
| :--- | :--- | :--- | :--- |
| **Backbone Weights** | v2.1.1 online KL self-distilled merged LoRA model (`2.99 GiB`) | Unmodified official 2.9B (read-only frozen) | Merged LoRA `r=32` + trailing vocab control rows |
| **Chat Audio Input** | `52 MB` `NativeAudioAdapter` continuous embeddings (CTC not fed to LLM) | SenseVoice 4-header CTC text + emotion/event shield | SenseVoice 4-header CTC (or `L2-Pure` research mode) |
| **Turn Controller** | Reuses 44 MB control branch (`l2_ctrl_state_` + external `15 KB ctrl_head`, zero vocab changes, **~7.3 ms** GPU) | Same 44 MB plugin (1 pass, 3 embeds, **~8.8–9.1 ms** GPU) | LoRA + vocab control rows (5 embeds + 1 control decode = 2 passes / 6 steps, **~14 ms** GPU) |
| **Best For** | **Default choice**: end-to-end Zero-ASR speech chat (`0.86%` AISHELL CER, zero text-IQ regression) | Preserving unmodified official 2.9B weights & cross-version drop-in | Legacy all-in-one HF weights without external backbone |

> See full layered topology, FSM details & ablations in **[docs/ARCHITECTURE_EN.md](docs/ARCHITECTURE_EN.md)**; Native Audio-In v2.1.1 online self-distillation & benchmarks in **[docs/NATIVE_AUDIO_V2_PLAN.md](docs/NATIVE_AUDIO_V2_PLAN.md)**; earlier 360h handover in **[docs/NATIVE_AUDIO_HANDOVER.md](docs/NATIVE_AUDIO_HANDOVER.md)**.

---

## Quick Start

### Option 1: Download Prebuilt Binary (Recommended — Zero Python, Zero CUDA Toolkit)

Download the portable NVIDIA CUDA archive from **[GitHub Releases](https://github.com/Nice0o0/RWKV-Full-Duplex/releases)** (only an NVIDIA GPU driver required; supports RTX 20 through RTX 50):
- **Windows x64 (NVIDIA CUDA)**: `rwkv-duplex-win-x64.zip`
- **Linux x64 (NVIDIA CUDA, glibc 2.35+)**: `rwkv-duplex-linux-x64.tar.gz`

> **AMD ROCm / HIP (Linux / Windows WSL2)**: due to cross-version ROCm ABI and per-`gfx` GPU architecture differences, prebuilt ROCm tarballs are not shipped. Clone with `--recursive` (pinned `third_party/rwkv_lightning_cuda` submodule) and build locally against your host ROCm via `-DRWKV_GPU_BACKEND=HIP` or `Dockerfile.rocm` (see **[docs/DEPLOYMENT_GUIDE_EN.md](docs/DEPLOYMENT_GUIDE_EN.md)**).

Extract and launch the default **Native Audio-In v2.1.1** mode:

```powershell
# 1. Download the 44 MB 360ms turn-control branch + SenseVoice ONNX + Silero VAD (optional mirror: --hf-endpoint https://hf-mirror.com)
.\rwkv-duplex.exe --download-plugin

# 2. Download default local offline TTS weights (Matcha + Vocos ~125 MB; auto-falls back to Edge-TTS if omitted; also supports kokoro ~168 MB / all)
.\rwkv-duplex.exe --download-tts matcha

# 3. Download rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq and native_audio_adapter.npz from HF `native_audio_v2/`
#    into checkpoints\g1n-2.9b-native-audio\ (or any directory passed via --model / --native-adapter)

# 4. Launch Native Audio-In server (defaults to Matcha; pass --tts matcha|kokoro|edge or switch live in the Web UI)
.\rwkv-duplex.exe --config configs/phase2_native_audio.yaml `
  --model checkpoints/g1n-2.9b-native-audio/rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq `
  --native-adapter checkpoints/g1n-2.9b-native-audio/native_audio_adapter.npz

# 5. Open http://127.0.0.1:8765 in Chrome / Edge and click "Start WebRTC Call" (toggle NS/AGC or AEC live in the status bar)
```

```bash
# Linux x64 (Default Native Audio-In v2.1.1 mode)
tar -xzf rwkv-duplex-linux-x64.tar.gz && cd rwkv-duplex-linux-x64
./rwkv-duplex --download-plugin
./rwkv-duplex --download-tts matcha   # optional offline neural TTS
./rwkv-duplex --config configs/phase2_native_audio.yaml \
  --model /path/to/rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq \
  --native-adapter /path/to/native_audio_adapter.npz
```

> To run the optional **`L2-Plugin`** mode on any unmodified official RWKV-7 2.9B backbone, run `./rwkv-duplex --config configs/phase2_plugin.yaml --model /path/to/g1n-2.9b-w8a16.rwkvq`.

### Option 2: Linux Docker

```bash
# Place Native Audio weights in ./checkpoints/g1n-2.9b-native-audio (or official 2.9B in ./models), then launch CUDA Runtime
docker compose up --build

# On AMD ROCm GPUs, build the zero-Python HIP Runtime image with Dockerfile.rocm
docker build -f Dockerfile.rocm -t rwkv-duplex-rocm .
```

> - **No-GPU Preview**: run `rwkv-duplex --mock` to explore the WebRTC UI, FSM, and live context inspector.
> - **YAML Configuration / All 5 Modes / Build from Source / Python Dev**: drop weights into each mode's auto-discovery directory, or copy `configs/local.example.yaml` to `configs/local.yaml` / `configs/phase2_native_audio.local.yaml` to customize paths, prompts, sampling, and voices. Full guide in **[docs/DEPLOYMENT_GUIDE_EN.md](docs/DEPLOYMENT_GUIDE_EN.md)**.

---

## Operating Modes

| Mode | Config | Runtime | Required Weights | Best For |
| :--- | :--- | :---: | :--- | :--- |
| **Native Audio-In v2.1.1 (Recommended Default · Zero-ASR)** | `configs/phase2_native_audio.yaml` | C++20 | `native_audio_v2/` (2.99 GiB + 52 MB adapter) + `plugin_v1/` (44 MB controller) + `SenseVoice` | **Default mode**: zero ASR text input to chat LLM, bilingual continuous audio QA, paired with 360 ms turn control |
| **L2-Plugin (Optional · Frozen Official Backbone)** | `configs/phase2_plugin.yaml` | C++20 / Python | Any official 2.9B + `plugin_v1/` (44 MB) + `SenseVoice` | Unmodified official backbone, cross-version drop-in, 4-header emotion/noise shield |
| **L2-Hybrid** | `configs/phase2_l2.yaml` | C++20 / Python | HF `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` (3.06 GB) + `local_bundle/` | Legacy all-in-one HF merged weights with no external official backbone |
| **L2-Pure** | `configs/phase2_l2.yaml` (`pure_l2`) | Python | Same as `L2-Hybrid` | ASR-free end-to-end audio research & alignment evaluation |
| **Phase 1 Base** | `configs/default.yaml` | C++20 / Python | Any official RWKV-7 1.5B / 2.9B | Lightweight baseline (Python supports local Zipformer; C++20 uses Browser ASR / text input) |

> Step-by-step setup & launch instructions for all five modes live in **[docs/DEPLOYMENT_GUIDE_EN.md](docs/DEPLOYMENT_GUIDE_EN.md)**.

---

## Verified Benchmarks

Measured on **RTX 5070 Ti Laptop GPU (12 GB, `sm_120`)** with zero local PyTorch; plugin trained on Colab L4 (450 SmoothConv stereo clips, 35.6h dual-perspective, 1200 steps).

### 1. System End-to-End Performance

| Metric | Measured Result | Notes |
| :--- | :--- | :--- |
| **Weight VRAM / Total VRAM** | **2,924 MiB / ~5.0–5.3 GB** | Includes GPU embeddings (320 MiB) and `10.31 MiB` working states (`L2-Plugin` no longer allocates duplicate `raw_emb_f16`) |
| **360 ms Time-Slice Latency** | **101.0 – 101.8 ms** | CPU INT8 SenseVoice ~92 ms + GPU 8.8–9.1 ms (3.5× real-time margin) |
| **RWKV-7 2.9B Decode Speed** | **4.61 – 6.82 ms/tok** (~150–217 tok/s) | `RWKV_CUDA_GRAPH=1` (text decode/prefill) + official `User:/Assistant:` clean RNN state format |
| **Local Offline TTS (Matcha / Kokoro)** | **Matcha 41 – 113 ms** (`RTF 0.033`, 0 VRAM) | Pure Apache-2.0 `sherpa-onnx v2.0.4`; also supports Kokoro-v1.1-zh (103 voices) & live UI hot-swap |
| **Cloud Edge-TTS TTFA (Warm WSS)** | **238 – 343 ms** | On-demand async warmup + smooth punctuation-first streaming, 0 retries |
| **State Ring Buffer DMA** | **Capture 0.81–0.84 ms / Restore 0.84–1.05 ms** | 64 slots in Pinned CPU RAM (`10.81 MiB`/slot); restored logits buffer diff `0.0` (≤ 1 FP16 ULP after subsequent prefill, identical argmax) |
| **Long-Silence Freeze (`PIDSilenceGate`)** | **100% recall after 60 s** (3,000 frames skipped) | Runtime hard gate freezes recurrent state (`S_t = S_{t-1}`, `tests/test_native_rwkv_gpu.py`) |
| **Idle-Decay Regularization (`L_PID`)** | **100% recall after 10.8 s & 21.6 s** | `L2-Hybrid` actively fed 30 / 60 silence-noise slices without freezing (`scripts/eval_l2_local_gt.py`) |

### 2. 360 ms Turn-Control Unseen Stereo Eval & Cross-Backbone Transfer (`unseen_test_clip.wav`)

| Configuration | Overall Acc | Macro-F1 | `incomplete` | `ignore` | GPU Step |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **C++20 Runtime + `Native Audio v2.1.1` (Default) + 44 MB Controller** | **79.6%** (`191/240`) | **69.3%** | R 87.9% / F1 86.6% | R 93.9% / F1 85.3% | **7.30 ms** |
| **C++20 Runtime + official `g1n-2.9b` + 44 MB Plugin** | **78.8%** (`189/240`) | **67.1%** | R 90.5% / F1 88.4% | R 91.4% / F1 83.7% | **9.11 ms** |
| **Python Bridge + official `g1n-2.9b` + 44 MB Plugin** | **77.1%** | **63.6%** | R 90.9% / F1 84.9% | R 89.9% / F1 86.4% | **8.83 ms** |
| Ablation: without State Tuning (zero state) | 64.2% | 59.2% | — | — | 8.83 ms |
| **Zero-Shot Transfer**: official `g1m-2.9b` + same plugin | **77.1%** | **63.6%** | R 90.9% / F1 84.9% | R 89.9% / F1 86.4% | **8.93 ms** |

> Note: The historical `78.8%` vs `77.1%` gap on `unseen_test_clip.wav` stemmed from linear vs. polyphase resampling and a missing `c_txt` window tie-breaker in earlier `c1_parity_test.cpp` (window selection has since been aligned with `eval_l2_local_gt.py`).

---

## Repository Layout

```text
RWKV-Full-Duplex/
├── cpp/                     # Pure C++20 zero-Python cross-platform server (rwkv-duplex)
├── third_party/             # Git submodule: Alic-Li/rwkv_lightning_cuda (for AMD ROCm/HIP & optional Lightning CUDA source builds)
├── web/                     # Browser WebRTC voice UI, three-state subtitles & RWKV raw context viewer
├── configs/                 # phase2_native_audio.yaml (recommended default) / phase2_plugin.yaml / phase2_l2.yaml / default.yaml
├── assets/                  # Bundled RWKV World vocabulary (rwkv_vocab_v20230424.txt)
├── scripts/                 # Windows/Linux packaging scripts, Colab trainers, benchmarks & setup helpers
├── native/                  # C++/CUDA/HIP C ABI bridge for the optional Python dev runtime
├── src/rwkv_duplex/         # Python dev runtime & Colab training pipeline
├── docs/                    # Architecture, deployment/config guide & Phase 2 training guide (EN/ZH)
├── .github/workflows/       # GitHub Actions automated Windows & Linux CUDA C++20 Release workflow
├── Dockerfile               # Multi-stage zero-Python Linux CUDA Runtime image
├── Dockerfile.rocm          # Multi-stage zero-Python Linux AMD ROCm/HIP local source-build image
└── docker-compose.yml       # One-command Linux GPU Docker compose config
```

---

## Documentation & License

- **Deployment, Weights & YAML Configuration Guide** (HF weight inventory / all 4 modes / YAML overrides / source build / Python dev): **[docs/DEPLOYMENT_GUIDE_EN.md](docs/DEPLOYMENT_GUIDE_EN.md)**
- **Architecture & L2 Implementation Details** (L2-Plugin vs. L2-Hybrid / State Ring Buffer / 4-Header Shield / C++20 Runtime): **[docs/ARCHITECTURE_EN.md](docs/ARCHITECTURE_EN.md)**
- **Phase 2 Cloud Training & Quantization Guide** (Colab L4 plugin training / 3-stage LoRA / quantization): **[docs/PHASE2_L2_GUIDE_EN.md](docs/PHASE2_L2_GUIDE_EN.md)**
- **Native Audio-In v2.1.1 Online Self-Distillation & Experiment Log** (GPU CTC cleaning / frozen-G1n KL distillation / short-mic & topic-pivot polish / checkpoints): **[docs/NATIVE_AUDIO_V2_PLAN.md](docs/NATIVE_AUDIO_V2_PLAN.md)**
- **Native Audio-In (Zero-ASR) Base Pipeline & Handover Guide** (360h dataset / `NativeAudioAdapter` / C++20 Eigen3 verification): **[docs/NATIVE_AUDIO_HANDOVER.md](docs/NATIVE_AUDIO_HANDOVER.md)**
- **Inference Engine & Weights**: **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** (default NVIDIA CUDA release backend) · **[rwkv_lightning_cuda](https://github.com/Alic-Li/rwkv_lightning_cuda)** (bundled submodule for AMD ROCm/HIP & optional CUDA source builds) · **[Hugging Face Weights](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**
- **License**: Released under the **[Apache License 2.0](LICENSE)**.
