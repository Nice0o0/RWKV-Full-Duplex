# RWKV-Full-Duplex

[English](README_EN.md) | [简体中文](README.md)

[![Release](https://img.shields.io/github/v/release/Nice0o0/RWKV-Full-Duplex?include_prereleases&label=Releases)](https://github.com/Nice0o0/RWKV-Full-Duplex/releases)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Weights%20%26%20Plugins-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)
[![Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%2B%20CUDA%2012.9-00599C)](https://github.com/Nice0o0/RWKV-Infer4CUDA)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Real-time full-duplex voice interaction system powered by **RWKV-7 ("Goose")** and **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** for a single consumer NVIDIA GPU.

Built around a **pure C++20 zero-Python standalone runtime** and a **44 MB hot-pluggable L2 control plugin**, it connects to any browser over WebRTC (preserving native AEC/NS/AGC) for simultaneous listening and speaking, backchannel filtering, non-speech noise shielding, empathetic cue perception, and **1 ms bit-exact state rollback** via a Pinned CPU RAM State Ring Buffer. It also includes an **experimental Zero-ASR Native Audio-In modality (`Native Audio-In`)** that projects continuous speech embeddings directly into RWKV-7 2.9B via a `52 MB` `NativeAudioAdapter`.

> **Open Weights on Hugging Face**: 🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**  
> Includes **`plugin_v1/` (44 MB hot-pluggable plugin for any unmodified official RWKV-7 2.9B — recommended default)**, **`native_audio_v2/` (recommended Native Audio v2.1.1: online frozen-G1n KL self-distilled `52 MB` adapter + `2.99 GiB` W8A16 model + `90 MB` standalone LoRA; earlier `native_audio_v1/` archived)**, **`local_bundle/` (zero-PyTorch SenseVoice frontend)**, plus ready-to-run merged L2 LoRA W8A16 (`3.06 GB`), BF16 (`5.62 GB`), and standalone LoRA (`90 MB`). See the full inventory in **[Deployment & Weights Guide](docs/DEPLOYMENT_GUIDE_EN.md)**.

---

## Architecture & Capabilities

- **Pure C++20 Zero-Python Engine**: statically links unmodified `RWKV-Infer4CUDA` (0 upstream edits) and bundles CUDA / cuBLAS / ONNX Runtime / `sherpa-onnx` / WebRTC dependencies — extract and run with only an NVIDIA GPU driver (RTX 20–50, ~5.0–5.3 GB VRAM).
- **44 MB Hot-Pluggable Turn-Taking (`L2-Plugin`, Default)**: leaves official RWKV-7 2.9B weights unmodified, running a single 3-embed GPU pass per 360 ms slice via a `34 MB` rich-context projector (`[emo_vec, event_vec]` 1024d residual) + `10 MB` State Tuning + `15 KB` linear control head (**8.8–9.1 ms** GPU step, verified zero-shot transfer across `G1n` / `G1m`), paired with an utterance/overlap SenseVoice 4-prompt CTC pass (one encoder pass yielding text + `[lang, emotion, event, itn]` tags) for cough/BGM shielding, backchannel filtering, and empathy cue injection.
- **Zero-ASR Native Audio-In v2.1.1 (`Native Audio-In`)**: feeds continuous speech embeddings directly into RWKV-7 `inputs_embeds` via a `52 MB` C++20 Eigen3 `NativeAudioAdapter` (`14–18 ms` CPU, `cos = 1.000000` vs PyTorch). Trained with online frozen-G1n KL self-distillation plus short-mic & barge-in topic-pivot polish, achieving **`0.86%` AISHELL CER**, **`6.48%` LibriSpeech Val WER**, **`100%` short-mic (24/24) & topic-pivot (16/16) accuracy**, and pure-text validation loss `0.6434` (vs `0.6994` on the frozen official base).
- **1 ms Bit-Exact State Rollback & Live-Switchable TTS**: keeps 64 full RWKV-7 snapshots in Pinned CPU RAM (`10.81 MiB`/slot including state + logits + sampler penalties; synchronous DMA Capture **0.81 ms** / Restore **0.84 ms**), captured per TTS clause and aligned with 100 ms browser `pc.getStats()` jitter-buffer `playback_ack`; defaults to offline **Matcha-zh-en** (41–113 ms CPU, graceful fallback to **Edge-TTS** if omitted), hot-swappable live with **Kokoro-v1.1-zh** (103 voices) and **Edge-TTS**.
- **Real-Time WebRTC Console**: follows OS Light/Dark theme by default, offers instant **ZH / EN** UI language switching, playback-synced three-state subtitles, a live **RWKV Raw Context Inspector**, and mid-call hot-switchable **Noise Suppression (NS/AGC)** and **Echo Cancellation (AEC)** raw-audio toggles.

### System Overview

One RWKV-7 2.9B W8A16 model on a dedicated GPU actor thread serves two isolated working recurrent states (**10.31 MiB** pure FP16 RWKV-7 state; **10.81 MiB** per Ring Buffer slot with logits + penalties; `L2-Plugin` also keeps one read-only `l2_ctrl_init_state_` on GPU for per-turn D2D reset):

```mermaid
flowchart TB
    Mic["Browser WebRTC Audio Track<br/>48 kHz Opus · Live NS/AGC & AEC Toggles"] -->|"libopus decode + resample<br/>16 kHz / 20ms PCM"| VAD["Silero VAD + Near-Field RMS Gate<br/>+ PID Silence Freeze + 240ms Pre-roll"]

    VAD -->|"360ms Sliding Window<br/>(1.8s Lookback)"| CtrlEnc["SenseVoiceSmall CPU INT8 (4-Prompt)<br/>[emo_vec, event_vec] + 34MB Projector -> 3x2560"]
    CtrlEnc -->|"GPU: forward_embeds_hidden_f16<br/>(1 pass, 3 embeds · 8.8–9.1 ms)"| CtrlBrain["Isolated Control State l2_ctrl_state_ (10.31 MiB)<br/>10MB State Tuning + 15KB ctrl_head"]
    CtrlBrain -->|"3-Way Logits (Incomplete / Ignore / Response)<br/>+ Overlap Check (CTC + Lexicon Arbitrator)"| Orch["DuplexOrchestrator<br/>FSM + Backchannel / Noise Shield + Barge-In"]

    VAD -->|"Utterance / Overlap Buffer (16 kHz)"| UttEnc["SenseVoiceSmall 4-Prompt ONNX<br/>Shared Features enc_full [4+T, 512]"]
    UttEnc -->|"Default L2-Plugin"| CtcPath["25MB SenseVoiceCtcDecoder<br/>Text + Lang / Emotion / Noise Shield"]
    UttEnc -->|"Native Audio-In v2.1.1"| AdpPath["52MB NativeAudioAdapter (Eigen3)<br/>[4+ceil(T/2), 2560] Continuous Embeddings<br/>(Same CTC reused for UI caption & shield only)"]

    CtcPath --> Orch
    AdpPath --> Orch

    Orch -->|"Text prefill or<br/>forward_embeds_f16"| Chat["RWKV-7 2.9B Main State state_ (10.31 MiB)<br/>Streaming Decode + StreamingTextChunker"]
    Chat -->|"Per-clause sync DMA capture (0.81 ms)"| Ring["StateRingManager<br/>64-Slot Pinned CPU RAM Ring (10.81 MiB/slot)"]
    Chat -->|"PrefetchSlot Clauses"| TTS["Live-Switchable TTS: Matcha (Default) / Kokoro / Edge-TTS<br/>24kHz PCM -> WebRtcAudioOutputSink (48kHz Opus)"]
    TTS -.->|"bind_audio_pts(start, end)<br/>+ client jitter-buffer playback_ack"| Ring
    Orch -.->|"Confirmed Barge-In -> FLUSH_AUDIO<br/>rollback_to_pts(played_ms) (~0.84 ms)"| Ring
    Ring -.->|"DMA Restore Snapshot into state_"| Chat
```

### Comparison of L2 Audio Modes

| Dimension | **L2-Plugin (Recommended Default)** | **Native Audio-In v2.1.1 (Zero-ASR)** | **L2-Hybrid (Merged LoRA)** |
| :--- | :--- | :--- | :--- |
| **Backbone Weights** | Unmodified official 2.9B (read-only frozen) | v2.1.1 online KL self-distilled merged LoRA model | Merged LoRA `r=32` + trailing vocab control rows |
| **Chat Audio Input** | SenseVoice 4-header CTC + emotion/event shield | `52 MB` `NativeAudioAdapter` continuous embeddings | SenseVoice 4-header CTC (or `L2-Pure` research mode) |
| **Turn Controller** | `44 MB` plugin (1 pass, 3 embeds → `d_hidden_out` + `15 KB ctrl_head`, **~9 ms** GPU) | Reuses the same `44 MB` `L2-Plugin` (**~9 ms** GPU) | LoRA + vocab control rows (5 embeds + 1 control decode = 2 passes / 6 steps, **~14 ms** GPU) |
| **Best For** | **Production default**: preserves exact official backbone behavior, cross-version drop-in | End-to-end Zero-ASR speech chat (`0.86%` AISHELL CER) | All-in-one HF weights without external backbone |

> See full layered topology, FSM details & ablations in **[docs/ARCHITECTURE_EN.md](docs/ARCHITECTURE_EN.md)**; Native Audio-In v2.1.1 online self-distillation & benchmarks in **[docs/NATIVE_AUDIO_V2_PLAN.md](docs/NATIVE_AUDIO_V2_PLAN.md)**; earlier 360h handover in **[docs/NATIVE_AUDIO_HANDOVER.md](docs/NATIVE_AUDIO_HANDOVER.md)**.

---

## Quick Start

### Option 1: Download Prebuilt Binary (Recommended — Zero Python, Zero CUDA Toolkit)

Download the portable archive from **[GitHub Releases](https://github.com/Nice0o0/RWKV-Full-Duplex/releases)** (only an NVIDIA GPU driver required; supports RTX 20 through RTX 50):
- **Windows x64**: `rwkv-duplex-win-x64.zip`
- **Linux x64** (glibc 2.35+): `rwkv-duplex-linux-x64.tar.gz`

Extract and run in 3 steps:

```powershell
# 1. Download the 44 MB L2-Plugin + SenseVoice frontend (optional mirror: --hf-endpoint https://hf-mirror.com)
.\rwkv-duplex.exe --download-plugin

# 2. Download default local offline TTS weights (Matcha + Vocos ~125 MB; auto-falls back to Edge-TTS if omitted; also supports kokoro ~168 MB / all)
.\rwkv-duplex.exe --download-tts matcha

# 3. Launch with any official RWKV-7 2.9B .rwkvq (defaults to Matcha; pass --tts matcha|kokoro|edge or switch live in the Web UI)
.\rwkv-duplex.exe --model models\g1n-2.9b-w8a16.rwkvq

# 4. Open http://127.0.0.1:8765 in Chrome / Edge and click "Start WebRTC Call" (toggle NS/AGC or AEC live in the status bar)
```

```bash
# Linux x64
tar -xzf rwkv-duplex-linux-x64.tar.gz && cd rwkv-duplex-linux-x64
./rwkv-duplex --download-plugin
./rwkv-duplex --download-tts matcha   # optional offline neural TTS
./rwkv-duplex --model /path/to/g1n-2.9b-w8a16.rwkvq
```

### Option 2: Linux Docker

```bash
# Place an official RWKV-7 .rwkvq in ./models, then launch the zero-Python CUDA Runtime image
docker compose up --build
```

> - **No-GPU Preview**: run `rwkv-duplex --mock` to explore the WebRTC UI, FSM, and live context inspector.
> - **YAML Configuration / All 5 Modes / Build from Source / Python Dev**: drop weights into `models/` for zero-config auto-discovery, or copy `configs/local.example.yaml` to `configs/local.yaml` to customize paths, prompts, sampling, and voices. Full guide in **[docs/DEPLOYMENT_GUIDE_EN.md](docs/DEPLOYMENT_GUIDE_EN.md)**.

---

## Operating Modes

| Mode | Config | Runtime | Required Weights | Best For |
| :--- | :--- | :---: | :--- | :--- |
| **L2-Plugin (Default)** | `configs/phase2_plugin.yaml` | C++20 / Python | Any official 2.9B + `plugin_v1/` (44 MB) + `SenseVoice` | **Production default**: unmodified official backbone, cross-version drop-in, noise/emotion shield |
| **Native Audio-In (Zero-ASR)** | `configs/phase2_native_audio.yaml` | C++20 | Native-Audio 2.9B W8A16 + `native_audio_adapter.npz` (52 MB) + `plugin_v1/` | **Direct audio embeddings**: zero ASR text input to chat LLM, bilingual audio QA, paired with 44 MB L2-Plugin |
| **L2-Hybrid** | `configs/phase2_l2.yaml` | C++20 / Python | HF `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` (3.06 GB) + `local_bundle/` | All-in-one HF merged weights with no external official backbone |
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

### 2. L2-Plugin Unseen Stereo Eval & Cross-Version Transfer (`unseen_test_clip.wav`)

| Configuration (Unmodified Official Backbones) | Overall Acc | Macro-F1 | `incomplete` | `ignore` | GPU Step |
| :--- | ---: | ---: | ---: | ---: | ---: |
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
├── web/                     # Browser WebRTC voice UI, three-state subtitles & RWKV raw context viewer
├── configs/                 # phase2_plugin.yaml (default) / phase2_native_audio.yaml / phase2_l2.yaml / default.yaml
├── assets/                  # Bundled RWKV World vocabulary (rwkv_vocab_v20230424.txt)
├── scripts/                 # Windows/Linux packaging scripts, Colab trainers, benchmarks & setup helpers
├── native/                  # C++/CUDA C ABI bridge for the optional Python dev runtime
├── src/rwkv_duplex/         # Python dev runtime & Colab training pipeline
├── docs/                    # Architecture, deployment/config guide & Phase 2 training guide (EN/ZH)
├── .github/workflows/       # GitHub Actions automated Windows & Linux C++20 Release workflow
├── Dockerfile               # Multi-stage zero-Python Linux CUDA Runtime image
└── docker-compose.yml       # One-command Linux GPU Docker compose config
```

---

## Documentation & License

- **Deployment, Weights & YAML Configuration Guide** (HF weight inventory / all 4 modes / YAML overrides / source build / Python dev): **[docs/DEPLOYMENT_GUIDE_EN.md](docs/DEPLOYMENT_GUIDE_EN.md)**
- **Architecture & L2 Implementation Details** (L2-Plugin vs. L2-Hybrid / State Ring Buffer / 4-Header Shield / C++20 Runtime): **[docs/ARCHITECTURE_EN.md](docs/ARCHITECTURE_EN.md)**
- **Phase 2 Cloud Training & Quantization Guide** (Colab L4 plugin training / 3-stage LoRA / quantization): **[docs/PHASE2_L2_GUIDE_EN.md](docs/PHASE2_L2_GUIDE_EN.md)**
- **Native Audio-In v2.1.1 Online Self-Distillation & Experiment Log** (GPU CTC cleaning / frozen-G1n KL distillation / short-mic & topic-pivot polish / checkpoints): **[docs/NATIVE_AUDIO_V2_PLAN.md](docs/NATIVE_AUDIO_V2_PLAN.md)**
- **Native Audio-In (Zero-ASR) Base Pipeline & Handover Guide** (360h dataset / `NativeAudioAdapter` / C++20 Eigen3 verification): **[docs/NATIVE_AUDIO_HANDOVER.md](docs/NATIVE_AUDIO_HANDOVER.md)**
- **Inference Engine & Weights**: **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** · **[Hugging Face Weights](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**
- **License**: Released under the **[Apache License 2.0](LICENSE)**.
