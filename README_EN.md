# RWKV-Full-Duplex

[English](README_EN.md) | [简体中文](README.md)

[![Release](https://img.shields.io/github/v/release/Nice0o0/RWKV-Full-Duplex?include_prereleases&label=Releases)](https://github.com/Nice0o0/RWKV-Full-Duplex/releases)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Weights%20%26%2044MB%20Plugin-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)
[![Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%2B%20CUDA%2012.9-00599C)](https://github.com/Nice0o0/RWKV-Infer4CUDA)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Real-time full-duplex voice interaction system powered by **RWKV-7 ("Goose")** and **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** for a single consumer NVIDIA GPU.

Built around a **pure C++20 zero-Python standalone runtime** and a **44 MB hot-pluggable L2 control plugin**, it connects to any browser over WebRTC (preserving native AEC/NS/AGC) for simultaneous listening and speaking, backchannel filtering, non-speech noise shielding, empathetic cue perception, and **1 ms bit-exact state rollback** via a Pinned CPU RAM State Ring Buffer. It also includes an **experimental Zero-ASR Native Audio-In modality (`Native Audio-In`)** that projects continuous speech embeddings directly into RWKV-7 2.9B via a `52 MB` `NativeAudioAdapter`.

> **Open Weights on Hugging Face**: 🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**  
> Includes **`plugin_v1/` (44 MB hot-pluggable plugin for any official RWKV-7 2.9B with 0% text degradation — recommended default)**, **`native_audio_v2/` (recommended Native Audio v2.1.1: online frozen-G1n KL self-distilled `52 MB` adapter + `2.99 GiB` W8A16 model + `90 MB` standalone LoRA; earlier `native_audio_v1/` archived)**, **`local_bundle/` (zero-PyTorch SenseVoice frontend)**, plus ready-to-run merged L2 LoRA W8A16 (`3.06 GB`), BF16 (`5.62 GB`), and standalone LoRA (`90 MB`). See the full inventory in **[Deployment & Weights Guide](docs/DEPLOYMENT_GUIDE_EN.md)**.

---

## Architecture & Capabilities

- **Pure C++20 Zero-Python Runtime & Multi-Backend Live-Switchable TTS**: statically links unmodified `RWKV-Infer4CUDA` (0 upstream edits) and bundles CUDA / cuBLAS / ONNX Runtime / `sherpa-onnx` / WebRTC libraries; implements bidirectional 48 kHz Opus audio (`libdatachannel` + `libopus`) preserving browser-native AEC/NS/AGC, defaulting to pure Apache-2.0 **local offline neural TTS** (**Matcha-icefall-zh-en** at 41–113 ms on CPU with built-in symbol/acronym normalization and Windows SEH protection, falling back gracefully to cloud **Edge-TTS** when local weights are not downloaded), alongside **Kokoro-v1.1-zh** (103 speakers) and **smooth streaming Edge-TTS** (**238 – 343 ms** warm TTFA, ZH/EN/YUE/JA/KO routing) — all hot-swappable directly from the Web UI top bar.
- **44 MB Hot-Pluggable L2 Control Plugin (`[L2-Plugin]`)**: keeps the official RWKV-7 2.9B backbone 100% frozen, using a `34 MB` rich-context projector + `10 MB` RWKV-7 State Tuning initial state (`+12.9%` ablation lift) + `15 KB` linear control head (bypassing the 65536-vocab `lm_head`, **8.8 – 9.1 ms** GPU step) with zero-shot cross-version drop-in transfer (`G1n` → `G1m` with 0.00% drop).
- **SenseVoice 4-Header Rich Perception & Noise Shield**: extracts `[lang, emotion, event, itn]` from the same CPU INT8 pass with zero extra VRAM, blocking false triggers from cough/sneeze/breath/BGM/applause, injecting non-neutral empathy cues silently into the RWKV-7 state, and pairing continuous 240 ms pre-roll, decaying cross-turn repetition penalties, and mutex-guarded audio history for long-session stability.
- **Native Audio-In Modality v2.1.1 (`[NativeAudio + L2-Plugin]`, Zero-ASR)**: adds a `13.65M`-param (`52 MB`) pure C++20 Eigen3 `NativeAudioAdapter` (`14–18 ms` CPU, `cos = 1.000000` parity vs PyTorch) that feeds SenseVoice 4-prompt continuous speech embeddings (8.33 Hz) straight into RWKV-7 2.9B `inputs_embeds` with zero ASR text input. Trained via zero-extra-VRAM online frozen-G1n KL self-distillation plus short real-mic and 2-turn barge-in topic-pivot polish, v2.1.1 achieves **`0.86%` `AISHELL-1` Test CER**, **`6.48%` `LibriSpeech` Val WER**, **`100%` (24/24) short-mic reliability**, **`100%` (16/16) barge-in topic-pivot accuracy**, and **`-0.0561` pure-text `text_iq_drift`** (zero text IQ degradation) while cooperating with the 44 MB L2-Plugin controller and `< 1 ms` rollback.
- **Zero-VRAM State Ring Buffer & Web Console**: retains 64 full RWKV-7 snapshots in `cudaHostAlloc` pinned host RAM (Capture **0.81 ms** / Restore **0.84–1.05 ms**, bit-exact `max_abs_diff == 0.0`) for playback-PTS rollback on barge-in; the Web UI defaults to following OS Light/Dark theme (with manual toggle), provides playback-synced three-state subtitles and a rollback-synced **RWKV Raw Context Inspector**, and exposes live hot-switchable **Noise Suppression (NS/AGC)** and **Echo Cancellation (AEC)** toggles for raw audio capture.

### L2-Plugin vs. L2-Hybrid Architecture Diagrams

Both L2 modes share **one RWKV-7 2.9B W8A16 model with two isolated 10.81 MB states** (`_l2_ctrl_state` runs the 360 ms acoustic turn-taking loop; `_state` handles isolated SenseVoice 4-header CTC chat with `< 1 ms` rollback):

#### L2-Plugin Architecture (44 MB Hot-Pluggable Plugin + 100% Frozen Official 2.9B — Recommended Default)

```mermaid
flowchart LR
    Mic["Browser WebRTC<br/>Mic<br/>(AEC 16kHz)"] --> VAD["Silero VAD +<br/>Near-field Gate +<br/>PID Gate"]
    VAD -->|"360ms Sliding Window<br/>(1.80s Lookback)"| SV["SenseVoiceSmall<br/>ONNX (CPU INT8)<br/>+ 4-Prompt"]
    SV -->|"6x512 Speech +<br/>[emo, event] 1024d"| Proj["Rich<br/>CausalProjector<br/>(34MB) -> 3x2560"]
    Proj -->|"3-step<br/>forward_embeds_hidden_f16<br/>(8.8-9.1ms)"| Ctrl["Frozen Official 2.9B +<br/>10MB State Tuning<br/>(_l2_ctrl_state)"]
    Ctrl -->|"post-ln_out -><br/>15KB ctrl_head<br/>(3-way logits)"| Orch["DuplexOrchestrator"]
    VAD -->|"Utterance<br/>PCM Buffer"| Rich["Shared SenseVoice ONNX<br/>+ 4-Prompt + 25MB CTC<br/>Text / Lang / Emotion Shield"]
    Rich --> Orch
    Orch -->|"Shared Official 2.9B<br/>Main State _state<br/>(0% text loss)"| Chat["RWKV-7 2.9B<br/>Streaming +<br/>StateRingBuffer<br/>(0.8ms DMA)"]
    Chat -->|"Multilingual<br/>Voice Routing"| TTS["Edge-TTS / Matcha /<br/>Kokoro (Local Offline)<br/>(ZH/EN/JA/KO/YUE)<br/>-> WebRTC 48kHz"]
    Ctrl -.->|"Substantive Barge-in -> 1ms Rollback"| Chat
```

#### L2-Hybrid Architecture (Merged LoRA L2 2.9B Vocab Control Head + Dual-State Fusion)

```mermaid
flowchart LR
    Mic["Browser WebRTC<br/>Mic<br/>(AEC 16kHz)"] --> VAD["Silero VAD +<br/>Near-field Gate +<br/>PID Gate"]
    VAD -->|"360ms Sliding Window<br/>(1.80s Lookback)"| SV["SenseVoiceSmall<br/>ONNX (CPU INT8)<br/>Acoustic Only (No 4-Prompt)"]
    SV -->|"6x512<br/>Acoustic Frames"| Proj["CausalProjector<br/>(32MB) -><br/>3x2560"]
    Proj -->|"5-step (a_start+3+a_end)<br/>forward_embeds_f16<br/>(~14ms)"| Ctrl["Merged LoRA<br/>L2 2.9B Control State<br/>(_l2_ctrl_state)"]
    Ctrl -->|"LM Head Vocab IDs<br/>(65532/65533/65534)<br/>+ Step Control Token"| Orch["DuplexOrchestrator"]
    VAD -->|"Utterance<br/>PCM Buffer"| Rich["Shared SenseVoice ONNX<br/>+ 4-Prompt + 25MB CTC<br/>Text / Lang / Emotion Shield"]
    Rich --> Orch
    Orch -->|"Shared Merged 2.9B<br/>Main State _state<br/>(Isolated from Ctrl)"| Chat["RWKV-7 2.9B<br/>Streaming +<br/>StateRingBuffer<br/>(0.8ms DMA)"]
    Chat -->|"Multilingual<br/>Voice Routing"| TTS["Edge-TTS / Matcha /<br/>Kokoro (Local Offline)<br/>(ZH/EN/JA/KO/YUE)<br/>-> WebRTC 48kHz"]
    Ctrl -.->|"Substantive Barge-in -> 1ms Rollback"| Chat
```

| Key Difference | **L2-Plugin (Recommended Default)** | **L2-Hybrid (Merged LoRA)** |
| :--- | :--- | :--- |
| **Backbone Edits & Text Loss** | **Zero edits / 0.00% loss** (frozen official 2.9B) | Merged LoRA `r=32` + 6 trailing vocab control rows |
| **Controller & Readout** | **10 MB State Tuning** + **15 KB `ctrl_head`** (skips `lm_head`, **8.8–9.1 ms**) | LoRA weights + full 65536-vocab `lm_head` readout (**~14 ms**) |
| **Projector Input** | `6×512` acoustic + **`[emo_vec, event_vec]` 1024d** residual | `6×512` acoustic frames only |
| **Transfer & Packaging** | **Zero-shot cross-version drop-in** (official 2.9B + 44 MB plugin) | Tied to base; HF ships **3.06 GB all-in-one** (supports `L2-Pure`) |

#### Native Audio-In + L2-Plugin Architecture (Zero-ASR Continuous Audio Embeddings)

```mermaid
flowchart LR
    Mic["Browser WebRTC<br/>Mic<br/>(AEC 16kHz)"] --> VAD["Silero VAD +<br/>Near-field Gate +<br/>PID Gate"]
    VAD -->|"360ms Sliding Window"| CtrlSV["SenseVoiceSmall<br/>+ Rich Projector<br/>(34MB)"]
    CtrlSV -->|"3-step hidden -> 15KB<br/>ctrl_head (9ms)"| Ctrl["L2-Plugin<br/>Control State<br/>(_l2_ctrl_state)"]
    VAD -->|"EOT / Barge-in Utterance"| UtSV["SenseVoiceSmall<br/>4-Prompt Encoder<br/>[4+T, 512]"]
    UtSV -->|"Continuous Embeddings"| Adp["NativeAudioAdapter<br/>(52MB Eigen3, ~15ms)<br/>-> [4+ceil(T/2), 2560]"]
    UtSV -.->|"Zero-cost reuse<br/>UI caption & shield only"| Ctc["25MB CTC Caption<br/>(Not fed to RWKV)"]
    Ctrl --> Orch["DuplexOrchestrator"]
    Adp -->|"forward_embeds_f16<br/>(Zero-ASR Audio-In)"| Chat["RWKV-7 2.9B<br/>Native-Audio W8A16<br/>+ StateRingBuffer"]
    Orch <--> Chat
    Chat --> TTS["Edge-TTS / Matcha /<br/>Kokoro (Local Offline)<br/>-> WebRTC 48kHz"]
    Ctrl -.->|"Substantive Barge-in -> 1ms Rollback"| Chat
```

> See full design rationale & ablations in **[docs/ARCHITECTURE_EN.md](docs/ARCHITECTURE_EN.md)**; Native Audio-In v2.1.1 online frozen-G1n KL self-distillation & benchmarks live in **[docs/NATIVE_AUDIO_V2_PLAN.md](docs/NATIVE_AUDIO_V2_PLAN.md)**, and the 360h feature pipeline & C++20 handover live in **[docs/NATIVE_AUDIO_HANDOVER.md](docs/NATIVE_AUDIO_HANDOVER.md)**.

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

# 2. Download default local offline TTS weights (Matcha ~95 MB; auto-falls back to Edge-TTS if omitted; also supports kokoro / all)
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
> - **YAML Configuration / All 4 Modes / Build from Source / Python Dev**: drop weights into `models/` for zero-config auto-discovery, or copy `configs/local.example.yaml` to `configs/local.yaml` to customize paths, prompts, sampling, and voices. Full guide in **[docs/DEPLOYMENT_GUIDE_EN.md](docs/DEPLOYMENT_GUIDE_EN.md)**.

---

## Operating Modes

| Mode | Config | Runtime | Required Weights | Best For |
| :--- | :--- | :---: | :--- | :--- |
| **L2-Plugin (Default)** | `configs/phase2_plugin.yaml` | C++20 / Python | Any official 2.9B + `plugin_v1/` (44 MB) + `SenseVoice` | **Production default**: 0% text loss, cross-version drop-in, noise/emotion shield |
| **Native Audio-In (Zero-ASR)** | `configs/phase2_native_audio.yaml` | C++20 | Native-Audio 2.9B W8A16 + `native_audio_adapter.npz` (52 MB) + `plugin_v1/` | **Direct audio embeddings**: zero ASR text input to chat LLM, bilingual audio QA, paired with 44 MB L2-Plugin |
| **L2-Hybrid** | `configs/phase2_l2.yaml` | C++20 / Python | HF `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` (3.06 GB) + `local_bundle/` | All-in-one HF merged weights with no external official backbone |
| **L2-Pure** | `configs/phase2_l2.yaml` (`pure_l2`) | Python | Same as `L2-Hybrid` | ASR-free end-to-end audio research & alignment evaluation |
| **Phase 1 Base** | `configs/default.yaml` | C++20 / Python | Any official RWKV-7 1.5B / 2.9B | Lightweight baseline without Phase 2 audio bundle |

> Step-by-step setup & launch instructions for all four modes live in **[docs/DEPLOYMENT_GUIDE_EN.md](docs/DEPLOYMENT_GUIDE_EN.md)**.

---

## Verified Benchmarks

Measured on **RTX 5070 Ti Laptop GPU (12 GB, `sm_120`)** with zero local PyTorch; plugin trained on Colab L4 (450 SmoothConv stereo clips, 35.6h dual-perspective, 1200 steps).

### 1. System End-to-End Performance

| Metric | Measured Result | Notes |
| :--- | :--- | :--- |
| **Weight VRAM / Total VRAM** | **2,924 MiB / ~5.3 GB** | Includes GPU embeddings (320 MiB) and 10.81 MB/slot states |
| **360 ms Time-Slice Latency** | **101.0 – 101.8 ms** | CPU INT8 SenseVoice ~92 ms + GPU 8.8–9.1 ms (3.5× real-time margin) |
| **RWKV-7 2.9B Decode Speed** | **4.61 – 6.82 ms/tok** (~150–217 tok/s) | `RWKV_CUDA_GRAPH=1` + official `User:/Assistant:` clean RNN state format |
| **Local Offline TTS (Matcha / Kokoro)** | **Matcha 41 – 113 ms** (`RTF 0.033`, 0 VRAM) | Pure Apache-2.0 `sherpa-onnx v2.0.4`; also supports Kokoro-v1.1-zh (103 voices) & live UI hot-swap |
| **Cloud Edge-TTS TTFA (Warm WSS)** | **238 – 343 ms** | On-demand async warmup + smooth punctuation-first streaming, 0 retries |
| **State Ring Buffer DMA** | **Capture 0.81–0.84 ms / Restore 0.84–1.05 ms** | 64 slots in Pinned CPU RAM, bit-exact (`max_abs_diff == 0.0`) |
| **Long-Silence Recall (`L_PID`)** | **100% recall after 10.8 s & 21.6 s** | Frozen `L2-Plugin` backbone has 0.00% intelligence degradation |

### 2. L2-Plugin Unseen Stereo Eval & Cross-Version Transfer (`unseen_test_clip.wav`)

| Configuration (Unmodified Official Backbones) | Overall Acc | Macro-F1 | `incomplete` | `ignore` | GPU Step | Text Loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **C++20 Runtime + official `g1n-2.9b` + 44 MB Plugin** | **78.8%** (`189/240`) | **67.1%** | R 90.5% / F1 88.4% | R 91.4% / F1 83.7% | **9.11 ms** | **0.00%** |
| **Python Bridge + official `g1n-2.9b` + 44 MB Plugin** | **77.1%** | **63.6%** | R 90.9% / F1 84.9% | R 89.9% / F1 86.4% | **8.83 ms** | **0.00%** |
| Ablation: without State Tuning (zero state) | 64.2% | 59.2% | — | — | 8.83 ms | 0.00% |
| **Zero-Shot Transfer**: official `g1m-2.9b` + same plugin | **77.1%** | **63.6%** | R 90.9% / F1 84.9% | R 89.9% / F1 86.4% | **8.93 ms** | **0.00%** |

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
