# RWKV-Full-Duplex

[English](README_EN.md) | [简体中文](README.md)

Real-time full-duplex voice interaction system powered by **RWKV-7 ("Goose")** and **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** for a single consumer NVIDIA GPU (**zero-PyTorch local inference** + browser WebRTC native AEC + **Phase 2 L2 native turn-taking brain & L2-Hybrid architecture**).

> **Pre-trained Weights on Hugging Face**: 🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)** (includes ready-to-run W8A16 `.rwkvq`, unquantized BF16 `.pth`, standalone LoRA `l2_delta.npz`, and the complete zero-PyTorch `local_bundle/` audio frontend).

---

## Key Features

- **Native C++/CUDA Inference Bridge (`native/rwkv_duplex_bridge.dll` / `.so`)**
  - Connects directly to `rwkv::backend` in `RWKV-Infer4CUDA` via a clean C ABI, supporting **W8A16 `.rwkvq`** quantized checkpoints (RWKV-7 2.9B weights use only **2.92 GB VRAM**), `RWKV_CUDA_GRAPH=1`, State Tuning `.pth` loading, and Phase 2 continuous audio embedding injection (`forward_embeds_f16` / `lookup_raw_embeds_f16`).
  - **Zero PyTorch dependency at inference time**: runs end-to-end on a single RTX 5070 Ti Laptop GPU (12 GB VRAM) using **~5.3 GB total VRAM**.
- **Phase 2 L2 Native 360ms Turn-Taking Brain + L2-Hybrid Dual-State Fusion**
  - Three-stage fine-tuning on real dual-channel Chinese full-duplex conversations (**SmoothConv, 39.32h dual-perspective**): Stage 2.1 audio-projector alignment → Stage 2.2 LoRA `r=32` duplex turn-taking → Stage 2.3 `L_PID` silence-state stability regularization.
  - **L2-Hybrid Dual-State Mode (Recommended Default)**: allocates a single extra **10.81 MB** control state (`_l2_ctrl_state`) sharing the exact same 2.9B W8A16 weights to perform native 360ms `<|incomplete|> / <|ignore|> / <|response|>` turn-taking & barge-in arbitration; reuses the already-loaded `SenseVoiceSmall` ONNX encoder plus a **25.3 MB pure-NumPy CTC head** for offline Chinese/English real-time transcription (70–145 ms CPU, 0 MB extra VRAM), while the main state (`_state`) delivers full un-degraded 2.9B conversational intelligence.
  - Also supports `phase2_mode: "pure_l2"` for pure end-to-end audio-embedding streaming (zero ASR), ready for future large-scale audio-semantic pre-alignment checkpoints.
- **Zero-VRAM Pinned CPU RAM State Ring Buffer & Playback-PTS State Rollback**
  - Uses CUDA `cudaHostAlloc` pinned host memory and a dedicated non-blocking copy stream to retain 64 full RWKV-7 state snapshots (`10.81 MB/slot`, zero extra GPU VRAM). Capture takes **0.82 ms** and Restore takes **0.89–1.06 ms**, with bit-exact parity (`max_abs_diff == 0.0`).
  - Snapshots are anchored to outbound audio Presentation Timestamps (PTS) and client-reported `client_played_ms`, rolling back atomically to the last syllable the user actually heard upon barge-in.
- **Dual PID (Placeholder Idling Decay) Protection**
  - Engineering `PIDSilenceGate` freezes `S_t = S_{t-1}` during silence with a 160 ms pre-roll buffer to prevent clipped initial syllables; training-time `L_PID` regularization keeps recurrent memory intact even under continuous noise/silence injection (**100% exact digit recall after 21.6 seconds / 60 silence slices**).
- **Browser WebRTC Live Console**
  - Enforces browser-native AEC/NS/AGC, featuring a live FSM indicator, PID freeze toggle, near-field bystander RMS gate slider, Committed / Speculative / Rolled-Back three-state transcripts, one-click backchannel/barge-in testing, and real-time latency & VRAM telemetry.

---

## Operating Modes

| Mode | Configuration | Perception & Arbitration | Response Generation | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 2 L2-Hybrid** (Recommended) | `configs/phase2_l2.yaml` (`phase2_mode: "hybrid"`) | L2 native 360ms control head (`_l2_ctrl_state`) + local offline `SenseVoiceSmall` CTC ASR | Same 2.9B backbone main state + `StateRingBuffer` exact rollback | Best out-of-the-box experience: native L2 turn-taking/barge-in + live captions + full 2.9B intelligence |
| **Phase 2 L2-Pure** | `configs/phase2_l2.yaml` (`phase2_mode: "pure_l2"`) | 360ms raw audio → SenseVoice ONNX + NumPy Projector → single-stream RWKV-7 | Direct control & text generation from audio embeddings (zero ASR) | Pure end-to-end L2 research and evaluating large-scale audio-semantic alignment |
| **Phase 1 Engineering Base** | `configs/default.yaml` (`phase: 1`) | Silero VAD + streaming Zipformer / Browser ASR + lightweight arbitrator | RWKV-7 2.9B + `StateRingBuffer` rollback | Lightweight baseline without L2 weights |

### L2-Hybrid Real-Time Dataflow

```mermaid
flowchart LR
    Mic["Browser WebRTC Mic (AEC 16kHz)"] --> VAD["Silero VAD + Near-field Gate + PID Gate"]
    VAD -->|"360ms Slice (with 160ms Pre-roll)"| SV["SenseVoiceSmall ONNX (CPU INT8)"]
    SV -->|"512d Feats -> NumPy CausalProjector"| Ctrl["RWKV-7 Control State _l2_ctrl_state (10.8MB)"]
    Ctrl -->|"<|incomplete|> / <|ignore|> / <|response|>"| Orch["DuplexOrchestrator"]
    SV -->|"4-Prompt + 25MB NumPy CTC Head"| ASR["Local Offline ZH/EN Captions (70-145ms)"]
    ASR --> Orch
    Orch -->|"Main Chat State _state (Shared 2.9B W8A16)"| Chat["RWKV-7 2.9B Streaming + StateRingBuffer (0.8ms DMA)"]
    Chat -->|"Clause Chunker"| TTS["Kokoro / Edge-TTS -> WebRTC 48kHz Audio"]
    Ctrl -.->|"Substantive Barge-in -> 1ms Rollback"| Chat
```

---

## Verified Benchmarks (RTX 5070 Ti Laptop 12 GB + Colab L4 Training)

### 1. Phase 2 L2 Three-Stage Training Progression (Colab L4, SmoothConv 39.32h Dual-Perspective)

| Stage / Run | Training Data | Val CE Loss | `<\|incomplete\|>` | `<\|ignore\|>` | `<\|response\|>` | `<\|interrupted\|>` | 3-Way Control Acc |
| :--- | :--- |---:|---:|---:|---:|---:|---:|
| v1 Fast Validation (100 clips) | 8.0h (729 windows) | 2.0125 | 91.1% | 82.0% | 67.2% | 70.7% | 83.6% |
| Full Stage 2.1 (Frozen Backbone, 300 steps) | 39.32h (3,435 windows) | 2.3048 | 92.5% | 88.0% | 50.9% | 86.7% | 86.1% |
| Full Stage 2.2 (LoRA `r=32`, 600 steps) | 39.32h | 1.6078 | 96.8% | 89.5% | 67.9% | 88.0% | 90.4% |
| **Full Stage 2.3 (`+L_PID`, 300 steps)** | 39.32h | **1.5580** | **96.7%** | **88.9%** | **70.1%** | **82.7%** | **90.3%** |

### 2. Local RTX 5070 Ti (12 GB, `sm_120`) End-to-End Quantized Benchmarks (Zero PyTorch)

Stack: `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` (2.99 GB) + INT8 `sensevoice_encoder.onnx` (214 MB) + `audio_projector.npz` (32 MB) + `sensevoice_ctc.npz` (25 MB)

| Benchmark | Measured Result | Notes |
| :--- | :--- | :--- |
| **Weight VRAM / Total GPU VRAM** | **2,924 MiB weights / ~5.32 GB total** | Includes GPU embeddings (320 MiB) and 10.8 MB/slot states |
| **360ms Time-Slice Total Latency** | **100.2 – 102.8 ms** (budget: 360 ms) | CPU INT8 SenseVoice `~84 ms` + GPU RWKV step `15.0 – 19.1 ms` (**3.5× real-time margin**) |
| **Unseen Stereo 3-Way Control Accuracy (Quantized)** | **85.4%** (205 / 240 slices) | `<\|incomplete\|> 99.0%`, `<\|ignore\|> 78.8%`, `<\|response\|> 69.0%` |
| **Local SenseVoice CTC Offline ASR Latency** | **70 – 145 ms (CPU)** | Reuses loaded ONNX encoder, 0 MB extra VRAM, with punctuation & ITN |
| **L2-Hybrid Multi-Turn Live Voice TTFA** | **80.7 – 89.2 ms** | 0 phantom turns during 2s idle silence (even with PID gate disabled) |
| **State Ring Buffer Capture / Restore DMA** | **0.82 ms / 0.89–1.06 ms** | 64 slots in Pinned CPU RAM, bit-exact rollback (`max_abs_diff == 0.0`) |
| **`L_PID` Long-Silence Memory Recall** | **100% recall (`936418`) after 10.8s & 21.6s** | Intact base arithmetic, QA, and Python coding (zero catastrophic forgetting) |

---

## Repository Layout

```text
RWKV-Full-Duplex/
├── assets/
│   └── rwkv_vocab_v20230424.txt      # Bundled RWKV World vocabulary (ready out of the box)
├── configs/
│   ├── default.yaml                  # Portable Phase 1 config (supports ${ENV:-default})
│   ├── phase2_l2.yaml                # Portable Phase 2 L2-Hybrid / L2-Pure config
│   └── local.example.yaml            # Machine-local override template (copy to local.yaml, gitignored)
├── docs/
│   ├── ARCHITECTURE.md / _EN.md      # System architecture, two-phase protocol & GPU baselines
│   └── PHASE2_L2_GUIDE.md / _EN.md   # Phase 2 L2 training, zero-PyTorch merge/quantize & deployment guide
├── native/                           # Cross-platform C++/CUDA bridge linking RWKV-Infer4CUDA
│   ├── CMakeLists.txt
│   ├── rwkv_duplex_bridge.h
│   └── rwkv_duplex_bridge.cpp
├── scripts/
│   ├── setup.py                      # Cross-platform setup wizard, preflight doctor (--check) & HF downloader
│   ├── run_server.ps1                # Windows launcher (-Config / -Model / -Mock)
│   ├── run_server.sh                 # Linux launcher
│   ├── extract_sensevoice_ctc.py     # Zero-PyTorch HTTP Range extractor for 25 MB SenseVoiceSmall CTC head
│   ├── download_speech_models.py     # Optional Silero VAD / Sherpa Zipformer / Kokoro TTS downloader
│   ├── colab_l2_job.py               # Colab L4/A100 end-to-end feature extraction + 3-stage L2 training
│   ├── merge_l2_delta_to_pth.py      # Zero-PyTorch memmap merger for LoRA delta -> BlinkDL .pth
│   ├── test_l2_local_gpu.py          # Local GPU 360ms latency & L_PID silence recall benchmark
│   ├── eval_l2_local_gt.py           # Unseen stereo ground-truth control accuracy & intelligence eval
│   └── test_hybrid_l2_e2e.py         # End-to-end live voice multi-turn verification for L2-Hybrid
├── src/rwkv_duplex/
│   ├── config.py                     # Portable Pydantic config with env expansion & model auto-discovery
│   ├── core/                         # NativeRWKVBackend / L2TimeSliceEngine / StateRingBuffer / PIDGate / Orchestrator
│   ├── perception/                   # Silero VAD / Sherpa ASR / KaldiLfr + ONNX SenseVoice + NumPy Projector + CTC
│   ├── protocol/                     # Shared 360ms TimeSlice protocol (65530..65535) & DataChannel events
│   ├── speech/                       # StreamingTextChunker / Kokoro / Edge-TTS / ToneTestTTS
│   ├── server/                       # FastAPI signaling & aiortc interruptible WebRTC audio track
│   └── training/                     # SmoothConv pipeline / CausalAudioProjector / L_PID / train_l2 / ONNX export
├── tests/                            # 24 unit tests + real-GPU verification suite
├── web/                              # Browser WebRTC real-time voice & telemetry dashboard
└── pyproject.toml
```

---

## Clone-and-Run Quickstart (Windows & Linux)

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

Clone [RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA) and build `native/` (`dll_path: "auto"` automatically locates the compiled `.dll` or `.so`):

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

### Step 3: Download Weights & Configure Paths (Zero YAML Editing Required)

Summary of required vs. optional assets (**missing optional assets gracefully fall back automatically**):

| Asset | Default Discovery Location | Required? | How to Obtain / Fallback |
| :--- | :--- | :---: | :--- |
| **RWKV-7 L2 Weights** (`.rwkvq` recommended, or `.pth`) | `checkpoints/g1n-2.9b-l2/` or `models/` (auto-discovered) | **Required** | One-command HF download: `python scripts/setup.py --config configs/phase2_l2.yaml --download-l2` (or `--l2-variant lora` for standalone LoRA) |
| **RWKV World Vocab** | `assets/rwkv_vocab_v20230424.txt` | **Bundled** | Included directly in this repository |
| **Phase 2 Audio Bundle + CTC Head** (`local_bundle/`) | `checkpoints/g1n-2.9b-l2/local_bundle/` or `models/l2_bundle/` | Phase 2 Required | Downloaded automatically alongside `--download-l2` (`sensevoice_encoder.onnx`, `audio_projector.npz`, `sensevoice_frontend.npz`, `sensevoice_ctc.npz`) |
| **Silero VAD / Zipformer / Kokoro TTS** | `models/` | Optional | `python scripts/setup.py --download-vad` (or `--download-speech`); falls back to `RMS-VAD` + `Edge-TTS` + Browser ASR |

**Three zero-friction ways to point to your weights (without editing tracked YAML files):**

- **Option A · One-Command Hugging Face Download (Recommended)**
  ```bash
  # Downloads W8A16 model (2.99 GB) + complete local_bundle & CTC head (~3.3 GB total) into checkpoints/g1n-2.9b-l2/
  python scripts/setup.py --config configs/phase2_l2.yaml --download-l2

  # Optional HF mirror: --hf-endpoint https://hf-mirror.com
  # Standalone LoRA (90 MB) + audio frontend (~378 MB): --l2-variant lora
  # Full unquantized BF16 .pth (5.49 GB): --l2-variant fp16
  ```
- **Option B · Zero-Config Auto-Discovery (If you already have a `.rwkvq` or `.pth`)**
  Simply drop any RWKV-7 `.rwkvq` or `.pth` file into `models/` (or Phase 2 artifacts into `checkpoints/g1n-2.9b-l2/`). The server auto-detects it on startup, preferring `.rwkvq`.
- **Option C · External Drive / Custom Path via `setup.py`, CLI Flags, or Env Vars**
  ```bash
  # Saves machine-local overrides into gitignored configs/<profile>.local.yaml & runs preflight doctor
  python scripts/setup.py --model /path/to/rwkv7-2.9b-w8a16.rwkvq
  python scripts/setup.py --check --config configs/phase2_l2.yaml

  # Or override directly via CLI flags / environment variables:
  python -m rwkv_duplex.server.app --config configs/phase2_l2.yaml --model /path/to/model.rwkvq
  # Supported env vars: RWKV_MODEL_PATH, RWKV_VOCAB_PATH, RWKV_BRIDGE_LIB, RWKV_TUNE_CACHE, RWKV_TUNE_CACHE_DIR, RWKV_PHASE2_BUNDLE_DIR
  ```

### Step 4: Start the WebRTC Full-Duplex Server

```bash
# Windows
.\scripts\run_server.ps1 -Config configs/phase2_l2.yaml   # Phase 2 L2-Hybrid (Recommended)
.\scripts\run_server.ps1                                   # Phase 1
.\scripts\run_server.ps1 -Mock                             # No-GPU UI Demo

# Linux
./scripts/run_server.sh --config configs/phase2_l2.yaml
./scripts/run_server.sh --config configs/default.yaml
./scripts/run_server.sh --mock
```

Open `http://127.0.0.1:8765` in your browser and click **Start WebRTC Call (AEC)** to talk directly.

### Step 5: Run Tests & GPU Benchmarks

```bash
# 24 offline unit tests (FSM / rollback / protocol / portable config / L2 runtime / Hybrid orchestrator)
pytest -q tests/test_l2_runtime.py tests/test_l2_training_pipeline.py tests/test_protocol_and_fsm.py tests/test_orchestrator_mock.py

# Local GPU 360ms latency & L_PID silence recall benchmark
python scripts/test_l2_local_gpu.py \
  --model checkpoints/g1n-2.9b-l2/rwkv7-g1n-2.9b-l2-w8a16.rwkvq \
  --bundle-dir checkpoints/g1n-2.9b-l2/local_bundle

# End-to-end L2-Hybrid live voice multi-turn verification
python scripts/test_hybrid_l2_e2e.py
```

---

## Training & Roadmap

For complete Colab L4/A100 training recipes, zero-PyTorch LoRA merging (`merge_l2_delta_to_pth.py`), and W8A16 quantization instructions, see **[docs/PHASE2_L2_GUIDE_EN.md](docs/PHASE2_L2_GUIDE_EN.md)**. For the full system design and mathematical derivations, see **[docs/ARCHITECTURE_EN.md](docs/ARCHITECTURE_EN.md)**.

### Known Boundaries & Next Steps
- **Current 40h SmoothConv Checkpoint Scope**: 40 hours of casual dual-channel dialogue reliably trains the **L2 native turn-taking & barge-in brain** (99% speech-in-progress detection, 85–90% 3-way control accuracy, 21.6s silence recall), but is not yet sufficient for zero-ASR open-domain long-form reasoning in `pure_l2` mode. Therefore, **L2-Hybrid** is the default production mode.
- **Path to Pure-L2 Open-Domain Speech QA**: Adding a **Stage 2.1b Audio-Semantic Alignment** stage (150h–500h Chinese ASR transcription + spoken QA instruction pairs) followed by downsampled SmoothConv duplex fine-tuning drops directly into the existing `pure_l2` zero-PyTorch runtime without any code changes.
