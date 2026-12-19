# RWKV-Full-Duplex

[English](README_EN.md) | [简体中文](README.md)

Real-time full-duplex voice interaction system powered by **RWKV-7 ("Goose")** and **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** for a single consumer NVIDIA GPU (**NEW Pure C++20 Zero-Python Standalone Binary** + browser WebRTC native AEC + **44 MB Hot-Pluggable L2 Control Plugin / L2-Hybrid** + **SenseVoice 4-Header Rich Emotion/Event/Language Perception**).

> **Pre-trained Weights & 44 MB Hot-Pluggable Plugin on Hugging Face**: 🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**  
> Includes the new **`plugin_v1/` (44 MB total — plugs directly onto ANY unmodified official RWKV-7 2.9B `.rwkvq` with 0% text intelligence degradation)** alongside merged W8A16 `.rwkvq`, unquantized BF16 `.pth`, standalone LoRA `l2_delta.npz`, and the complete zero-PyTorch `local_bundle/` audio frontend.

---

## Key Features

- **NEW · Pure C++20 Zero-Python Cross-Platform Runtime (`cpp/` -> `rwkv-duplex.exe` / `rwkv-duplex`, `cpp20` branch)**
  - **Zero Python, Zero PyTorch, Zero CUDA Toolkit, Zero pip/Conda for end users**: requires only an NVIDIA GPU driver. Portable bundles ship all CUDA/cuBLAS/ONNX Runtime/WebRTC shared libraries (verified under stripped `PATH=C:\Windows\System32;C:\Windows`).
  - **100% Browser-Native WebRTC AEC / NS / AGC Preserved**: bidirectional 48kHz Opus media + JSON DataChannel built on `libdatachannel` + `libopus` + `cpp-httplib`, with 1ms high-res Windows timer pacing, continuous zero-padding-free frame buffering, Clash/VPN `198.18.0.0/15` ICE candidate filtering, and stateful 15-tap FIR `Resampler48To16`.
  - **Built-In Warm Persistent-WSS Edge-TTS & Zero-Python Downloader**: native `Sec-MS-GEC v2` (CS64 + salted SHA-256) + warm persistent OpenSSL WSS + background `warmup_async()` + streaming `dr_mp3` float decoding (**`272 – 372 ms` warm TTFA**, 0% dropped clauses, script-grounded ZH/EN/YUE/JA/KO voice routing) and resumable `rwkv-duplex --download-plugin` HTTPS fetcher.
  - **Full-Duplex Conversation Robustness**: continuous 240ms rolling pre-roll across all states (no clipped initial consonants), short-clip anti-Japanese hallucination guard, 800ms hard silence EOT failsafe, cross-turn decayed repetition penalties (`decay_sampler`), **1:1 playback-synced karaoke subtitles**, and a **Live RWKV Raw Context Inspector** (`System / User / Assistant / [情绪:...]` synced atomically with rollback + fullscreen modal).
  - **Direct Static Link to Unmodified `RWKV-Infer4CUDA`** (**0 upstream edits**, conflict-free sync) with 100% compatibility for existing Hugging Face weights (`.rwkvq` / `.pth` / `.onnx` / `.npz` — zero re-export).
- **NEW · 44 MB Hot-Pluggable L2 Control Plugin (`[L2-Plugin]`, Recommended Default)**
  - **100% frozen official RWKV-7 2.9B backbone** (zero LoRA, zero vocab changes, zero `.pth` merging, **zero upstream `RWKV-Infer4CUDA` edits**). Attaching just **`44.06 MB`** turns any unmodified official RWKV-7 2.9B `.rwkvq` into a native full-duplex turn-taking controller:
    1. `audio_projector.npz` (`34.04 MB`): causal stride-2 conv + SenseVoice `[emo_vec, event_vec]` `1024d` rich-context residual fusion;
    2. `ctrl_init_state.pth` (`10.01 MB` BF16): **RWKV-7 State Tuning** initial recurrent state (**`+12.9%`** unseen accuracy lift in ablation; **`cos = 0.99994`** bit-level parity between Colab BF16 `FLA` and local W8A16 `RWKV-Infer4CUDA`);
    3. `ctrl_head.npz` (**`15 KB`**): `Linear(2560 → 3)` directly on post-`ln_out` hidden state (`d_hidden_out`), cutting GPU per-slice latency nearly 2× to **`8.83 ms`**.
  - **Zero-Shot Cross-Version Transfer**: the 44 MB plugin trained on `G1n` transfers to an unseen official **`g1m-2.9b-w8a16.rwkvq`** with **0.00% accuracy drop** (`77.1% / 63.6%` identical!), enabling drop-in upgrades to future official `G1o / G1p` 2.9B releases without retraining.
- **NEW · SenseVoice 4-Header Rich Perception (Zero Extra Encoder Latency)**
  - Extracts `[lang, emotion, event, itn]` headers from the exact same `SenseVoiceSmall` ONNX + CTC forward pass:
    - **Non-Speech Noise Shield**: blocks false triggers/interruptions from `<|Cough|>`, `<|Sneeze|>`, `<|Breath|>`, `<|BGM|>`, `<|Applause|>`, and empty `<|Laughter|>`;
    - **Stealth Empathy Cue Injection**: injects non-neutral emotion/event cues (e.g. `[情绪:生气]`, `[情绪:开心]`, `[笑声]`, `[哭泣]`) into the RWKV-7 state while keeping user UI bubbles completely clean;
    - **Multilingual Auto Voice Routing**: automatically switches `Edge-TTS` voice across ZH / EN / YUE / JA / KO based on detected language.
- **Native C++/CUDA Inference Bridge (`native/rwkv_duplex_bridge.dll` / `.so`)**
  - Clean C ABI over upstream `RWKV-Infer4CUDA` (**0 upstream lines modified**), supporting **W8A16 `.rwkvq`** (2.9B weights in **2.92 GB VRAM**), `RWKV_CUDA_GRAPH=1`, State Tuning `.pth` loading, and `forward_embeds_hidden_f16`.
  - **Zero PyTorch dependency at inference time**: runs end-to-end on a single RTX 5070 Ti Laptop GPU (12 GB VRAM) using **~5.3 GB total VRAM**.
- **Zero-VRAM Pinned CPU RAM State Ring Buffer & Playback-PTS Rollback**
  - CUDA `cudaHostAlloc` pinned host memory retains 64 full RWKV-7 snapshots (`10.81 MB/slot`, 0 extra GPU VRAM) with **0.82 ms** capture / **0.89–1.06 ms** restore (`max_abs_diff == 0.0`), rolling back atomically to the exact word the user actually heard upon barge-in.
- **Dual PID (Placeholder Idling Decay) Protection**
  - Engineering `PIDSilenceGate` freezes `S_t = S_{t-1}` during silence with 160 ms pre-roll; training-time `L_PID` preserves **100% exact recall (`936418`) after 21.6 s (60 slices) of continuous silence**.
- **Browser WebRTC Live Console (`web/`)**
  - Enforces browser-native AEC/NS/AGC with live FSM status, PID freeze toggle, near-field bystander RMS slider, playback-PTS-synced Committed / Speculative / Rolled-Back three-state transcripts, **Live RWKV Raw Context Inspector (rollback-synced + fullscreen modal + 1-click copy)**, and real-time latency & VRAM telemetry.

---

## Operating Modes

| Mode | Config | Backbone Requirement | Perception & Arbitration | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 2 L2-Plugin** (Recommended) | `configs/phase2_plugin.yaml` | **Any unmodified official RWKV-7 2.9B `.rwkvq`** | 44 MB hot-pluggable plugin (rich-ctx Projector + 10 MB State Tuning + 15 KB `ctrl_head`, `8.83 ms`) + local SenseVoice 4-header CTC | **Default production mode**: 0% text degradation, cross-version drop-in, cough/emotion perception, full 2.9B intelligence |
| **Phase 2 L2-Hybrid** | `configs/phase2_l2.yaml` (`phase2_mode: "hybrid"`) | Merged LoRA L2 2.9B `.rwkvq` | L2 vocab control head (`_l2_ctrl_state`) + local offline `SenseVoiceSmall` CTC | Dual-state hybrid using merged L2 weights |
| **Phase 2 L2-Pure** | `configs/phase2_l2.yaml` (`phase2_mode: "pure_l2"`) | Merged LoRA L2 2.9B `.rwkvq` | 360ms raw audio → SenseVoice ONNX + Projector → single-stream RWKV-7 (zero ASR) | Pure end-to-end L2 research & audio-semantic alignment eval |
| **Phase 1 Engineering Base** | `configs/default.yaml` (`phase: 1`) | Any official RWKV-7 1.5B / 2.9B | Silero VAD + streaming Zipformer / Browser ASR + lightweight arbitrator | Lightweight baseline without Phase 2 audio bundle |

### L2-Plugin Real-Time Dataflow

```mermaid
flowchart LR
    Mic["Browser WebRTC Mic (AEC 16kHz)"] --> VAD["Silero VAD + Near-field Gate + PID Gate"]
    VAD -->|"360ms Slice (1.80s Lookback)"| SV["SenseVoiceSmall ONNX (CPU INT8)"]
    SV -->|"6x512 Speech + [emo, event] 1024d"| Proj["NumPy CausalProjector (34MB) -> 3x2560"]
    Proj -->|"3-embed forward_embeds_hidden_f16 (8.8ms)"| Ctrl["Frozen Official 2.9B + 10MB State Tuning (_l2_ctrl_state)"]
    Ctrl -->|"post-ln_out -> 15KB ctrl_head"| Orch["DuplexOrchestrator"]
    SV -->|"4-Prompt + 25MB NumPy CTC"| Rich["Transcript + Lang + Emotion/Noise Shield (70-145ms)"]
    Rich --> Orch
    Orch -->|"Shared Official 2.9B Main State _state (0% loss)"| Chat["RWKV-7 2.9B Streaming + StateRingBuffer (0.8ms DMA)"]
    Chat -->|"Multilingual Voice Routing"| TTS["Kokoro / Edge-TTS (ZH/EN/JA/KO/YUE) -> WebRTC 48kHz"]
    Ctrl -.->|"Substantive Barge-in -> 1ms Rollback"| Chat
```

---

## Verified Benchmarks (RTX 5070 Ti Laptop 12 GB + Colab L4 Training)

### 1. Hot-Pluggable L2-Plugin Unseen Stereo Eval & Cross-Version Transfer (`unseen_test_clip.wav`, Zero PyTorch)

Training: single-stage frozen 2.9B on Colab L4, 450 SmoothConv dual-channel clips (`35.6h` dual-perspective / `340,524` slices, `1200` steps, `~6.98 CU`).

| Configuration (100% Unmodified Official Backbones) | Overall Acc | Macro-F1 | `incomplete` (Speech/Barge-in) | `ignore` (Silence/Backchannel) | GPU Slice Latency | Text Degradation |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pure C++20 Zero-Python (AVX2 + official `g1n-2.9b-w8a16.rwkvq` + 44 MB Plugin)** | **78.8%** (`189/240`) | **67.1%** | **R 90.5% / F1 88.4%** | **R 91.4% / F1 83.7%** | **`9.11 ms`** (`fe 92.7ms`) | **0.00%** |
| **Python + C Bridge (official `g1n-2.9b-w8a16.rwkvq` + 44 MB Plugin)** | **77.1%** | **63.6%** | **R 90.9% / F1 84.9%** | **R 89.9% / F1 86.4%** | **`8.83 ms`** | **0.00%** |
| Ablation: Same plugin **WITHOUT State Tuning (zero state)** | 64.2% | 59.2% | — | — | `8.83 ms` | 0.00% |
| **Zero-Shot Cross-Version**: Unseen official **`g1m-2.9b-w8a16.rwkvq`** + same 44 MB Plugin | **77.1%** | **63.6%** | **R 90.9% / F1 84.9%** | **R 89.9% / F1 86.4%** | **`8.93 ms`** | **0.00%** |

> End-to-end numerical parity: Colab BF16 `FLA` vs. local RTX 5070 Ti W8A16 `RWKV-Infer4CUDA` loading `ctrl_init_state.pth` achieves **`cos = 0.99988 – 0.99994`**, with live multi-turn barge-in rolling back in **`1.4 ms`**.

### 2. Merged Three-Stage LoRA L2 Baseline (Colab L4, SmoothConv 39.32h Dual-Perspective)

| Stage / Run | Training Data | Val CE Loss | `<\|incomplete\|>` | `<\|ignore\|>` | `<\|response\|>` | `<\|interrupted\|>` | 3-Way Control Acc |
| :--- | :--- |---:|---:|---:|---:|---:|---:|
| Full Stage 2.1 (Frozen Backbone, 300 steps) | 39.32h | 2.3048 | 92.5% | 88.0% | 50.9% | 86.7% | 86.1% |
| Full Stage 2.2 (LoRA `r=32`, 600 steps) | 39.32h | 1.6078 | 96.8% | 89.5% | 67.9% | 88.0% | 90.4% |
| **Full Stage 2.3 (`+L_PID`, 300 steps)** | 39.32h | **1.5580** | **96.7%** | **88.9%** | **70.1%** | **82.7%** | **90.3%** |

### 3. Local RTX 5070 Ti (12 GB, `sm_120`) System Benchmarks (Zero PyTorch)

| Benchmark | Measured Result | Notes |
| :--- | :--- | :--- |
| **Weight VRAM / Total GPU VRAM** | **2,924 MiB weights / ~5.3 GB total** | Includes GPU embeddings (320 MiB) and 10.8 MB/slot states |
| **360ms Time-Slice Total Latency** | **101.0 ms (L2-Plugin) / 100–103 ms (L2-Hybrid)** | CPU INT8 SenseVoice `~92 ms` + GPU **`8.83 ms`** (**3.5× real-time margin**) |
| **Local SenseVoice 4-Header Rich CTC** | **70 – 145 ms (CPU)** | Outputs text + language + emotion + acoustic event, 0 MB extra VRAM |
| **Pure C++20 Warm-WSS Edge-TTS TTFA** | **`272 – 372 ms` (warm)** | Background `warmup_async()`, 100% clause reliability, 0ms inter-clause gap |
| **RWKV-7 2.9B Streaming Decode (C++20)** | **`5.46 – 6.82 ms/tok` (~150–183 tok/s)** | `RWKV_CUDA_GRAPH=1` + cross-turn decayed repetition penalty |
| **State Ring Buffer Capture / Restore DMA** | **0.81–0.84 ms / 0.84–1.05 ms** | 64 slots in Pinned CPU RAM, bit-exact rollback (`max_abs_diff == 0.0`) |
| **`L_PID` Long-Silence Memory Recall** | **100% recall (`936418`) after 10.8s & 21.6s** | Frozen `L2-Plugin` backbone suffers 0.00% intelligence degradation |

---

## Repository Layout

```text
RWKV-Full-Duplex/
├── assets/
│   └── rwkv_vocab_v20230424.txt      # Bundled RWKV World vocabulary (ready out of the box)
├── configs/
│   ├── phase2_plugin.yaml            # ★ Portable 44 MB Hot-Pluggable L2-Plugin config (recommended, any official 2.9B)
│   ├── phase2_l2.yaml                # Portable merged-LoRA L2-Hybrid / L2-Pure config
│   ├── default.yaml                  # Portable Phase 1 config (supports ${ENV:-default})
│   └── local.example.yaml            # Machine-local override template (copy to local.yaml, gitignored)
├── cpp/                              # ★ Pure C++20 Zero-Python Cross-Platform Server (rwkv-duplex.exe / rwkv-duplex)
│   ├── CMakeLists.txt                # Links unmodified RWKV-Infer4CUDA + ORT + Eigen3 + libdatachannel + libopus
│   └── src/
│       ├── audio/                    # npz_reader / kaldi_lfr / resampler / sensevoice_frontend (4-header CTC + rich proj) / silero_vad
│       ├── config/                   # app_config (yaml-cpp) / downloader (zero-Python resumable HTTPS fetcher)
│       ├── duplex/                   # fsm / pid_gate / text_chunker / arbitrator / control_head / state_ring_manager / orchestrator
│       ├── rwkv/                     # rwkv_engine (direct ModelBackend + Pinned RAM RingPool)
│       ├── speech/                   # edge_tts (pure C++ Sec-MS-GEC v2 + OpenSSL WSS + streaming dr_mp3)
│       ├── server/                   # webrtc_session (libdatachannel + libopus) / http_server (cpp-httplib)
│       └── main.cpp                  # Zero-Python CLI (--download-plugin / --model / --mock / --host / --port)
├── Dockerfile                        # Multi-stage zero-Python Linux CUDA Runtime image (~400 MB)
├── docker-compose.yml                # One-command Linux GPU Docker launch (host network for low-latency WebRTC)
├── docs/
│   ├── ARCHITECTURE.md / _EN.md      # System architecture, rich-tag shield, hot-pluggable plugin & GPU baselines
│   └── PHASE2_L2_GUIDE.md / _EN.md   # Hot-pluggable plugin training / 3-stage LoRA / quantize & deployment guide
├── native/                           # Cross-platform C++/CUDA bridge linking RWKV-Infer4CUDA (0 upstream edits)
│   ├── CMakeLists.txt
│   ├── rwkv_duplex_bridge.h          # Exposes forward_embeds_hidden_host_f16 & load_state_pth C ABI
│   └── rwkv_duplex_bridge.cpp
├── scripts/
│   ├── setup.py                      # Cross-platform setup wizard, preflight doctor (--check) & HF downloader (plugin/w8a16/lora/fp16)
│   ├── run_server.ps1 / run_server.sh# Windows / Linux launchers
│   ├── colab_l2_plugin_job.py        # ★ Colab L4 single-stage 44 MB hot-pluggable plugin trainer (State Tuning + rich ctx)
│   ├── eval_l2_plugin_local.py       # ★ Local GPU unseen benchmark, State Tuning ablation & cross-version transfer eval
│   ├── colab_l2_job.py               # Colab L4/A100 3-stage LoRA L2 training runner
│   ├── merge_l2_delta_to_pth.py      # Zero-PyTorch memmap merger for LoRA delta -> BlinkDL .pth
│   ├── extract_sensevoice_ctc.py     # Zero-PyTorch HTTP Range extractor for 25 MB SenseVoiceSmall CTC head
│   ├── download_speech_models.py     # Optional Silero VAD / Sherpa Zipformer / Kokoro TTS downloader
│   ├── test_l2_local_gpu.py          # Local GPU 360ms latency & L_PID silence recall benchmark
│   ├── eval_l2_local_gt.py           # Merged LoRA unseen stereo ground-truth accuracy eval
│   └── test_hybrid_l2_e2e.py         # End-to-end live voice multi-turn verification
├── src/rwkv_duplex/
│   ├── config.py                     # Portable Pydantic config with env expansion & model auto-discovery
│   ├── core/                         # NativeRWKVBackend / L2TimeSliceEngine / NumpyControlHead / StateRingBuffer / PIDGate / Orchestrator
│   ├── perception/                   # Silero VAD / Sherpa ASR / KaldiLfr + ONNX SenseVoice + Rich Projector + 4-Header CTC
│   ├── protocol/                     # Shared 360ms TimeSlice protocol & DataChannel events
│   ├── speech/                       # StreamingTextChunker / Kokoro / Multilingual Edge-TTS / ToneTestTTS
│   ├── server/                       # FastAPI signaling & aiortc interruptible WebRTC audio track + plugin auto-load
│   └── training/                     # SmoothConv rich-ctx pipeline / CausalAudioProjector / L_PID / train_l2_plugin / train_l2
├── tests/                            # 35 unit + real-GPU tests (all passing)
├── web/                              # Browser WebRTC real-time voice & telemetry dashboard
└── pyproject.toml
```

---

## Option 1 · Pure C++20 Zero-Python Quickstart (Recommended — Windows & Linux)

> **End users need ZERO Python, ZERO PyTorch, ZERO CUDA Toolkit, and ZERO Visual Studio** — only an NVIDIA GPU driver.

### 1. Run Portable Bundle or Docker (End Users)

- **Windows Portable Bundle** (or package locally via `.\scripts\package_cpp_win.ps1 -Zip`):
  ```powershell
  # 1. Fetch the 44 MB L2-Plugin + SenseVoice ONNX with zero Python (mirror supported via --hf-endpoint)
  .\rwkv-duplex.exe --download-plugin

  # 2. Launch the full-duplex WebRTC server with any unmodified official RWKV-7 2.9B .rwkvq
  .\rwkv-duplex.exe --model D:\models\g1n-2.9b-w8a16.rwkvq
  # Or double-click start_duplex.bat, then open http://127.0.0.1:8765 in Chrome / Edge!

  # (No GPU? Preview the WebRTC UI & FSM right away with --mock)
  .\rwkv-duplex.exe --mock
  ```
- **Linux Docker (Zero-Python CUDA Runtime Image)**:
  ```bash
  docker compose up --build
  # Open http://127.0.0.1:8765 (mount weights in ./models and plugin in ./checkpoints)
  ```

### 2. Build Pure C++20 Server from Source (Developers)

Clone unmodified [RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA) (**0 edits**) and download the prebuilt [ONNX Runtime C++ SDK](https://github.com/microsoft/onnxruntime/releases):

```powershell
# Windows (VS 2022 + vcpkg: eigen3, libdatachannel[core,srtp,ws], opus, nlohmann-json, yaml-cpp, openssl, zlib)
cmake -S cpp -B cpp/build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_TOOLCHAIN_FILE=G:/vcpkg/scripts/buildsystems/vcpkg.cmake `
  -DRWKV_INFER_ROOT=G:/RWKV-Infra/RWKV-Infer4CUDA `
  -DONNXRUNTIME_ROOT=G:/RWKV-Infra/deps/onnxruntime-win-x64-1.20.1
cmake --build cpp/build --config Release --target rwkv-duplex -j 8

# Package self-contained portable folder/ZIP (bundles cudart/cublas/onnxruntime/datachannel/opus DLLs)
.\scripts\package_cpp_win.ps1 -Zip
```

```bash
# Linux (Ubuntu 22.04/24.04)
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA \
  -DONNXRUNTIME_ROOT=/opt/onnxruntime
cmake --build cpp/build --target rwkv-duplex -j"$(nproc)"
bash scripts/package_cpp_linux.sh
```

---

## Option 2 · Python Developer & Colab Training Setup (Optional)

> **Want to preview the WebRTC UI & FSM right away without a GPU or model weights?**
> After installing Python dependencies, simply run `python -m rwkv_duplex.server.app --mock` and open `http://127.0.0.1:8765`.

### Step 1: Clone and Install Python Dependencies (Zero PyTorch)

```bash
git clone https://github.com/Nice0o0/RWKV-Full-Duplex.git
cd RWKV-Full-Duplex
python -m venv .venv

# Windows
.\.venv\Scripts\pip.exe install -e ".[dev,speech]"
# Linux
./.venv/bin/pip install -e ".[dev,speech]"
```

### Step 2: Build the Native C++/CUDA Bridge Library

Clone [RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA) (**zero upstream edits required**) and build `native/` (`dll_path: "auto"` automatically locates the compiled `.dll` or `.so`):

```bash
# Linux (builds native/build/librwkv_duplex_bridge.so)
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release \
  -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA
cmake --build native/build --parallel

# Windows (builds native/build/Release/rwkv_duplex_bridge.dll)
cmake -S native -B native/build -G "Visual Studio 17 2022" -A x64 \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake \
  -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA
cmake --build native/build --config Release --parallel
```

### Step 3: Download the 44 MB Hot-Pluggable Plugin & Point to Any Official RWKV-7 2.9B

- **Option A · 44 MB Hot-Pluggable L2-Plugin (Recommended — uses ANY official RWKV-7 2.9B `.rwkvq`)**
  ```bash
  # 1. Download the 44 MB plugin + SenseVoice ONNX/CTC (~284 MB total; optional --hf-endpoint https://hf-mirror.com)
  python scripts/setup.py --config configs/phase2_plugin.yaml --download-l2 --l2-variant plugin

  # 2. Point to your local official RWKV-7 2.9B W8A16 (.rwkvq), or simply drop it into models/ for auto-discovery:
  python scripts/setup.py --config configs/phase2_plugin.yaml --model /path/to/g1n-2.9b-w8a16.rwkvq
  ```
- **Option B · Merged LoRA L2 W8A16 Weights (~3.3 GB all-in-one)**
  ```bash
  python scripts/setup.py --config configs/phase2_l2.yaml --download-l2
  # Standalone LoRA (90 MB) + audio frontend: --l2-variant lora
  # Full unquantized BF16 .pth (5.49 GB): --l2-variant fp16
  ```
- **Preflight Check & Env / CLI Overrides**
  ```bash
  python scripts/setup.py --check --config configs/phase2_plugin.yaml
  # Supported env vars: RWKV_MODEL_PATH, RWKV_VOCAB_PATH, RWKV_BRIDGE_LIB, RWKV_TUNE_CACHE, RWKV_TUNE_CACHE_DIR, RWKV_PHASE2_BUNDLE_DIR
  ```

### Step 4: Start the WebRTC Full-Duplex Server

```bash
# Windows
.\scripts\run_server.ps1 -Config configs/phase2_plugin.yaml  # ★ Phase 2 44 MB Hot-Pluggable Plugin (Recommended)
.\scripts\run_server.ps1 -Config configs/phase2_l2.yaml      # Phase 2 Merged LoRA L2-Hybrid
.\scripts\run_server.ps1                                     # Phase 1 Engineering Base
.\scripts\run_server.ps1 -Mock                               # No-GPU UI Demo

# Linux
./scripts/run_server.sh --config configs/phase2_plugin.yaml
./scripts/run_server.sh --config configs/phase2_l2.yaml
./scripts/run_server.sh --mock
```

Open `http://127.0.0.1:8765` in your browser and click **Start WebRTC Call (AEC)** (header displays `[L2-Plugin]`).

### Step 5: Run Tests & GPU Benchmarks

```bash
# 30 offline unit tests (or run `pytest tests/` for all 35 tests including real-GPU parity suite)
pytest -q tests/test_l2_runtime.py tests/test_l2_training_pipeline.py tests/test_protocol_and_fsm.py tests/test_orchestrator_mock.py

# Local GPU 44 MB plugin unseen benchmark + State Tuning ablation + unmodified text intelligence check
python scripts/eval_l2_plugin_local.py \
  --model /path/to/g1n-2.9b-w8a16.rwkvq \
  --plugin-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle \
  --sensevoice-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle
```

---

## Documentation

- Full Colab L4 single-stage plugin training (`train_l2_plugin.py`), 3-stage LoRA fine-tuning, and quantization guide: **[docs/PHASE2_L2_GUIDE_EN.md](docs/PHASE2_L2_GUIDE_EN.md)**.
- System design, 4-header rich-tag noise shield, State Tuning `[K,V] ↔ [V,K]` parity, and real-GPU baselines: **[docs/ARCHITECTURE_EN.md](docs/ARCHITECTURE_EN.md)**.
