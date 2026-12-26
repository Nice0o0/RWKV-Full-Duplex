# Deployment, Open Weights & YAML Configuration Guide

[English](DEPLOYMENT_GUIDE_EN.md) | [简体中文](DEPLOYMENT_GUIDE.md)

This guide covers the **Hugging Face open weight inventory**, **step-by-step instructions for all five operating modes**, **portable YAML configuration & overrides**, **building the C++20 runtime from source**, and **setting up the optional Python dev environment**.

---

## 1. Hugging Face Open Weight Inventory

All pre-trained assets are hosted at 🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)** — download only the files needed for your chosen mode:

| HF Path | Size | Contents & Purpose | Compatible Modes |
| :--- | ---: | :--- | :--- |
| `native_audio_v2/` | **52.10 MB** + **2.99 GiB** + **90.18 MB** | **Recommended Default · Native Audio v2.1.1**: `native_audio_adapter.npz` (52.10 MB pure C++20 Eigen3 zero-ASR adapter) + `rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq` (2.99 GiB online frozen-G1n KL self-distilled W8A16 model) + `native_audio_lora_delta.npz` (90.18 MB standalone LoRA delta) + `metrics.json` | **`Native Audio-In`** (recommended default Zero-ASR mode) |
| `plugin_v1/` | **44.06 MB** (inference) | `audio_projector.npz` (34.04 MB rich-ctx projector) + `ctrl_init_state.pth` (10.01 MB State Tuning state) + `ctrl_head.npz` (15.5 KB external 3-way head, zero vocab changes); also includes PyTorch `audio_projector.pt` (34.04 MB) & `summary.json` | **`Native Audio-In`** (required for 360ms turn control) / **`L2-Plugin`** (attaches to any official 2.9B) |
| `native_audio_v1/` | **52.10 MB** + **2.99 GiB** | Earlier archived baseline: `native_audio_adapter.npz` (52.10 MB) + `rwkv7-g1n-2.9b-native-audio-w8a16.rwkvq` (2.99 GiB `40/60 WiSE-FT` quantized model) | **`Native Audio-In`** (v1 archived) |
| `local_bundle/` | **271.8 MB** | `sensevoice_encoder.onnx` (214.48 MB CPU INT8) + `sensevoice_ctc.npz` (25.33 MB 4-header CTC) + `sensevoice_frontend.npz` (6.3 KB); plus `audio_projector.npz` (32.03 MB) for merged LoRA weights | **`Native Audio-In`** & **`L2-Plugin`** (uses SenseVoice 3 files) / **`L2-Hybrid`** & **`L2-Pure`** (uses all 4) |
| `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` | **3.06 GB** | Ready-to-run 3-stage merged LoRA L2 2.9B W8A16 weights (no external official backbone needed) | **`L2-Hybrid`** / **`L2-Pure`** |
| `rwkv7_l2_duplex_merged.pth` | **5.62 GB** | Unquantized BF16 merged LoRA weights (for custom re-quantization or continued fine-tuning) | **`L2-Hybrid`** / **`L2-Pure`** / Fine-tuning |
| `l2_delta.npz` + `audio_projector.pt` | **90.25 MB** + **16.02 MB** | Standalone LoRA delta & PyTorch projector (merge into official `.pth` with `scripts/merge_l2_delta_to_pth.py`) | Custom merge / Research |

### Official Backbone & Bundled / Optional Files

| File / Directory | Default Location | Required | How to Obtain / Fallback |
| :--- | :--- | :---: | :--- |
| **Official RWKV-7 Weights** (`.rwkvq` recommended, or `.pth`) | `models/` (auto-discovered, `.rwkvq` preferred) | **`L2-Plugin` / `Phase 1`** | Download official `.pth` from BlinkDL Hugging Face; quantize to W8A16 `.rwkvq` via `rwkv_quantize` in `RWKV-Infer4CUDA` |
| **RWKV World Vocabulary** | `assets/rwkv_vocab_v20230424.txt` | **Bundled** | Included in repo and portable release archives |
| **Silero VAD ONNX** (2.2 MB) | `models/silero_vad.onnx` | Optional | Fetched automatically by `rwkv-duplex --download-plugin`; falls back to RMS energy VAD if absent |
| **Local Offline TTS Models** (Matcha + Vocos ~125 MB / Kokoro ~168 MB) | `models/matcha-icefall-zh-en/`, `models/kokoro-v1.1-zh/` | Recommended (Optional) | Fetched by `rwkv-duplex --download-tts matcha\|kokoro\|all`; Matcha is the default backend with automatic graceful fallback to cloud Edge-TTS if not downloaded, and is live-switchable in the Web UI |

---

## 2. Running All Five Operating Modes

### Mode 1: `Native Audio-In v2.1.1` (Recommended Default · Zero-ASR Continuous Audio Embeddings — C++20)

Feeds `NativeAudioAdapter` continuous acoustic embeddings directly into RWKV-7 2.9B `inputs_embeds` (zero ASR text input to the chat LLM) while keeping the 44 MB 360 ms turn-control branch and `< 1 ms` clause-exact DMA rollback active.

1. **Prerequisite**: fetch SenseVoice ONNX + the 44 MB turn-control branch + Silero VAD via `./rwkv-duplex --download-plugin` (and optionally `--download-tts matcha`).
2. **Download weights**: fetch `rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq` and `native_audio_adapter.npz` from Hugging Face `native_audio_v2/` (place them in **any directory** — YAML edits are not required).
3. **Launch (pick either option)**:

```bash
# Option 1 (Recommended): pass explicit model & adapter paths on the CLI
# Note: --config configs/phase2_native_audio.yaml loads the training-aligned system_prompt (no [emotion:...] tag instructions) and sampling preset
./rwkv-duplex --config configs/phase2_native_audio.yaml \
  --model /path/to/rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq \
  --native-adapter /path/to/native_audio_adapter.npz

# Option 2: place both files under checkpoints/g1n-2.9b-native-audio/ to use the YAML defaults with no extra flags
# (Auto-discovers .rwkvq/.pth in that directory for both v2.1.1 and archived v1 filenames, preferring v2; never falls back to models/)
./rwkv-duplex --config configs/phase2_native_audio.yaml
```

> - **Can `--config` be omitted?** Yes. Running `./rwkv-duplex --model <...> --native-adapter <...>` directly also enables `Native Audio-In` (when `--config` is omitted, the C++ CLI currently loads `configs/phase2_plugin.yaml` as base profile), though passing `--config configs/phase2_native_audio.yaml` is recommended for the aligned prompt and sampling parameters.
> - **Strict path validation**: startup verifies that both the model and `native_audio_adapter.npz` exist and exits immediately on missing files (no silent fallback to CTC mode). Placing `native_audio_adapter.npz` inside `local_bundle/` is also auto-detected when `phase2_native_adapter_path` is unset.
> - **Coexisting with `configs/local.yaml`**: if a global `configs/local.yaml` sets `rwkv.model_path` for another mode, it overrides Option 2's model path (startup logs a warning). Pass `--model` or move mode-specific `rwkv.model_path` entries into `configs/<profile>.local.yaml`.
> - See **[docs/NATIVE_AUDIO_V2_PLAN.md](NATIVE_AUDIO_V2_PLAN.md)** for v2.1.1 online frozen-G1n KL self-distillation & benchmarks, and **[docs/NATIVE_AUDIO_HANDOVER.md](NATIVE_AUDIO_HANDOVER.md)** for zero-PyTorch merge/quantization and `c3_native_audio_test` verification.

### Mode 2: `L2-Plugin` (Optional · Unmodified Official 2.9B Backbone — C++20 & Python)

Attaches the 44 MB plugin to any unmodified official RWKV-7 2.9B backbone (read-only official weights, cross-version compatible, CTC text chat input):

```bash
# C++20 portable or source build (optional mirror: --hf-endpoint https://hf-mirror.com)
./rwkv-duplex --download-plugin
./rwkv-duplex --config configs/phase2_plugin.yaml --model /path/to/g1n-2.9b-w8a16.rwkvq

# Python dev runtime
python scripts/setup.py --config configs/phase2_plugin.yaml --download-l2 --l2-variant plugin
./scripts/run_server.sh --config configs/phase2_plugin.yaml
```

> `[L2-Plugin]` activates automatically whenever `ctrl_head.npz` and `ctrl_init_state.pth` are present in `bundle_dir`.

### Mode 3: `L2-Hybrid` (Legacy Merged LoRA — C++20 & Python)

1. **Download weights**:
   - One-command Python fetch (~3.3 GB for `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` + `local_bundle/`):
     ```bash
     python scripts/setup.py --config configs/phase2_l2.yaml --download-l2
     # Standalone LoRA (90 MB): --l2-variant lora
     # Unquantized BF16 (5.62 GB): --l2-variant fp16
     ```
   - Or manually download from [Hugging Face](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex/tree/main):
     - `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` → place in `checkpoints/g1n-2.9b-l2/`
     - All 4 files in `local_bundle/` → place in `checkpoints/g1n-2.9b-l2/local_bundle/`
2. **Launch**:
   ```bash
   # C++20 (automatically uses LoRA vocab control IDs when ctrl_head.npz is absent)
   ./rwkv-duplex --config configs/phase2_l2.yaml

   # Python
   ./scripts/run_server.sh --config configs/phase2_l2.yaml
   ```

### Mode 4: `L2-Pure` (End-to-End ASR-Free Research Mode — Python)

Reuse the `L2-Hybrid` checkpoint and `local_bundle/`, then create or edit `configs/phase2_l2.local.yaml`:

```yaml
duplex:
  phase2_mode: "pure_l2"
```

Launch with `./scripts/run_server.sh --config configs/phase2_l2.yaml` (or `.\scripts\run_server.ps1 -Config configs/phase2_l2.yaml` on Windows).

### Mode 5: `Phase 1` Engineering Base (No Phase 2 Bundle Required — C++20 & Python)

Works with any official RWKV-7 1.5B / 2.9B model:

```bash
./rwkv-duplex --config configs/default.yaml --model /path/to/rwkv7-2.9b-w8a16.rwkvq
```

---

## 3. Portable YAML Configuration & Override Precedence

Both the C++20 and Python runtimes share the same YAML schema — **no need to edit Git-tracked YAML files**. Startup always loads one base YAML profile (`configs/phase2_plugin.yaml` when `--config` is omitted) and layers overrides on top; model, vocab, bundle, and adapter paths can be passed **directly on the CLI**, stored in `.local.yaml`, or placed in the mode's auto-discovery directory.

Resolution priority (highest to lowest):
**CLI flags > Environment variables > `configs/<profile>.local.yaml` > `configs/local.yaml` > Base YAML profile** (default: `configs/phase2_plugin.yaml`).

### Method A · Zero-Config Auto-Discovery (Isolated Per Mode)
When no custom path is provided via CLI / env / `.local.yaml` (i.e. using a default placeholder or `"auto"`), startup scans **only the directory belonging to the active mode** and prefers `.rwkvq` (never silently mixing incompatible weights across modes; explicit non-existent custom paths fail immediately):

- **`L2-Plugin` / `Phase 1`**: scans `models/`
- **`L2-Hybrid` / `L2-Pure`**: scans `checkpoints/g1n-2.9b-l2/`
- **`Native Audio-In`**: scans `checkpoints/g1n-2.9b-native-audio/` (prefers `.rwkvq` and `v2` over `v1`)

### Method B · Persistent `.local.yaml` Overrides (Recommended)
Copy `configs/local.example.yaml` to:
- `configs/local.yaml` (**applies to all profiles** — best for machine-wide settings like `tune_cache_dir`, `speech` TTS settings, `server` host/port, and `turn_taking` thresholds);
- `configs/<profile>.local.yaml` (e.g. `configs/phase2_plugin.local.yaml`, `configs/phase2_native_audio.local.yaml`, `configs/phase2_l2.local.yaml` — **applies only to that profile**, ideal for mode-specific `rwkv.model_path` and `duplex.phase2_native_adapter_path` so switching modes never collides; all `.local.yaml` files are gitignored).

Specify only the keys you want to override:

```yaml
# configs/local.yaml (machine-wide example)
rwkv:
  tune_cache_dir: "cache/tune"
sampling:
  temperature: 0.72
  top_k: 30
  top_p: 0.72
  alpha_presence: 0.45
  alpha_frequency: 0.25
duplex:
  system_prompt: "You are a concise, natural real-time full-duplex voice assistant."
  turn_taking:
    nearfield_rms_threshold: 0.018
    end_of_turn_silence_ms: 480
speech:
  tts_backend: "matcha"             # matcha | kokoro | edge | auto | mock (auto-falls back to edge if local weights missing; live-switchable in Web UI)
  matcha_model_dir: "models/matcha-icefall-zh-en"
  kokoro_model_dir: "models/kokoro-v1.1-zh"
  local_tts_speaker_id: -1          # -1 = auto (Kokoro: 3=zf_001 ZH, 0=af_maple EN; Matcha: 0)
  local_tts_speed: 1.05
  local_tts_threads: 4
  edge_tts_voice: "zh-CN-XiaoxiaoNeural"
  edge_tts_voice_en: "en-US-AriaNeural"
server:
  host: "127.0.0.1"
  port: 8765
```

```yaml
# configs/phase2_plugin.local.yaml (profile-specific weight override; does not collide with phase2_native_audio.local.yaml)
rwkv:
  model_path: "/path/to/g1n-2.9b-w8a16.rwkvq"
```

### Method C · CLI Flags & Environment Variables

CLI flags have the highest precedence. Relative CLI paths resolve against the **current working directory (CWD)** first (falling back to the app/repo root if absent in CWD) and expand `~`. Missing explicit `--config`, `--model`, or `--native-adapter` paths fail loudly before loading weights onto the GPU.

- **C++20 CLI Flags**:
  - `--config <yaml>`: base YAML profile (default: `configs/phase2_plugin.yaml`; selects mode, prompt, and sampling defaults)
  - `--model <path>`: override RWKV-7 checkpoint path directly (`.rwkvq` / `.pth`, no YAML edit needed)
  - `--vocab <path>`: override vocabulary file path
  - `--bundle-dir <dir>`: override Phase 2 plugin / `local_bundle` directory
  - `--native-adapter <path>`: enable Zero-ASR Native Audio-In directly with a `native_audio_adapter.npz` file (no YAML edit needed)
  - `--host <ip>` / `--port <port>`: bind host and port (default: `127.0.0.1:8765`)
  - `--tts <backend>`: override TTS backend (`edge` / `matcha` / `kokoro` / `auto` / `mock`)
  - `--tts-sid <id>` / `--tts-speed <float>`: override local offline TTS speaker ID and speed
  - `--mock`: launch with `MockRwkvEngine` (preview UI & FSM with no GPU)
  - `--download-plugin`: zero-Python resumable downloader for the 44 MB plugin + SenseVoice ONNX + Silero VAD
  - `--download-tts <name>`: zero-Python resumable downloader for local offline TTS (`matcha` / `kokoro` / `all`)
  - `--hf-endpoint <url>`: custom Hugging Face mirror (e.g. `https://hf-mirror.com`)
- **Supported Environment Variables**:
  - `RWKV_MODEL_PATH`, `RWKV_VOCAB_PATH`, `RWKV_PHASE2_BUNDLE_DIR`, `RWKV_NATIVE_ADAPTER_PATH`, `RWKV_TUNE_CACHE`, `RWKV_TUNE_CACHE_DIR`, `RWKV_BRIDGE_LIB` (Python bridge), `HF_ENDPOINT`, `HTTPS_PROXY`

---

## 4. Building the C++20 Runtime from Source

- **NVIDIA CUDA (Default)**: uses unmodified **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** (`-DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA`); pass `-DRWKV_USE_LIGHTNING=ON` to build against the bundled `third_party/rwkv_lightning_cuda` submodule instead.
- **AMD ROCm / HIP (Local Source Build on Linux / WSL2)**: the repository pins unmodified **[Alic-Li/rwkv_lightning_cuda](https://github.com/Alic-Li/rwkv_lightning_cuda)** as a Git submodule at `third_party/rwkv_lightning_cuda`. Clone with `--recursive` (or run `git submodule update --init --recursive`) and pass `-DRWKV_GPU_BACKEND=HIP` to compile natively for your host ROCm version and GPU `gfx` architecture.

Download the prebuilt **[ONNX Runtime C++ SDK 1.20.1](https://github.com/microsoft/onnxruntime/releases)**, and optionally the pure Apache-2.0 **[sherpa-onnx v2.0.4](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4)** C API shared SDK to enable local offline Matcha / Kokoro TTS (omit `-DSHERPA_ONNX_ROOT` to build with Edge-TTS only).

### Windows (Visual Studio 2022 + vcpkg + CUDA 12.x/13.x)

Install vcpkg ports (`x64-windows`): `eigen3`, `libdatachannel[core,srtp,ws]`, `opus`, `nlohmann-json`, `yaml-cpp`, `jsoncpp`, `sqlite3`, `openssl`, `zlib`.

```powershell
# Default: RWKV-Infer4CUDA
cmake -S cpp -B cpp/build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_TOOLCHAIN_FILE=/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake `
  -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA `
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-win-x64-1.20.1 `
  -DSHERPA_ONNX_ROOT=/path/to/sherpa-onnx-v2.0.4-win-x64-shared-MD-Release-lib
cmake --build cpp/build --config Release --target rwkv-duplex -j 8

# (Optional) Build with rwkv_lightning_cuda submodule (CUDA):
#   add -DRWKV_USE_LIGHTNING=ON -DCMAKE_CXX_FLAGS="/Zc:preprocessor /EHsc /utf-8" -DCMAKE_CUDA_FLAGS="-Xcompiler=/Zc:preprocessor"

# Package self-contained portable ZIP (zero Python / zero CUDA Toolkit required on target)
.\scripts\package_cpp_win.ps1 -SherpaOnnxRoot /path/to/sherpa-onnx-v2.0.4-win-x64-shared-MD-Release-lib -Zip
```

### Linux (NVIDIA CUDA · Ubuntu 22.04 / 24.04, CMake >= 3.24)

```bash
# Default: RWKV-Infer4CUDA (optional: pass -DRWKV_USE_LIGHTNING=ON for the rwkv_lightning_cuda submodule)
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA \
  -DONNXRUNTIME_ROOT=/opt/onnxruntime \
  -DSHERPA_ONNX_ROOT=/opt/sherpa-onnx
cmake --build cpp/build --target rwkv-duplex -j"$(nproc)"

# Package self-contained tar.gz archive with $ORIGIN/lib RPATH
SHERPA_ONNX_ROOT=/opt/sherpa-onnx bash scripts/package_cpp_linux.sh
```

### Linux / WSL2 (AMD ROCm / HIP · Local Source Build)

Because ROCm shared-library ABIs vary across releases and AMD GPUs differ by `gfx` target, building locally against your installed ROCm SDK is recommended (set `CMAKE_HIP_ARCHITECTURES` to your GPU target, e.g., `gfx1100` for RX 7900/W7900, `gfx90a` for MI250, `gfx942` for MI300X):

```bash
# Initialize third_party/rwkv_lightning_cuda submodule
git submodule update --init --recursive

cmake -S cpp -B cpp/build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_HIP_ARCHITECTURES="gfx1100" \
  -DRWKV_GPU_BACKEND=HIP \
  -DONNXRUNTIME_ROOT=/opt/onnxruntime \
  -DSHERPA_ONNX_ROOT=/opt/sherpa-onnx
cmake --build cpp/build-hip --target rwkv-duplex -j"$(nproc)"
```

> Windows AMD users can build and run inside **WSL2 (Ubuntu 22.04 + AMD ROCm for WSL2)** using the steps above, then open `http://127.0.0.1:8765` in their native Windows browser for full-duplex WebRTC audio.

### Linux Docker

```bash
# NVIDIA CUDA (default RWKV-Infer4CUDA; pass --build-arg RWKV_USE_LIGHTNING=ON to use rwkv_lightning_cuda submodule)
docker compose up --build

# AMD ROCm / HIP (build locally for your target gfx architecture & ROCm version)
docker build -f Dockerfile.rocm --build-arg HIP_ARCHS="gfx1100" -t rwkv-duplex-rocm .
# Open http://127.0.0.1:8765
```

---

## 5. Python Development & Testing Setup (Optional)

For researchers modifying training scripts, running local evaluations, or prototyping in Python (zero local PyTorch required for inference):

```bash
# 1. Clone and install dependencies (use --recursive for AMD ROCm / rwkv_lightning_cuda submodule)
git clone --recursive https://github.com/Nice0o0/RWKV-Full-Duplex.git && cd RWKV-Full-Duplex
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev,speech]"   # Linux: ./.venv/bin/pip install -e ".[dev,speech]"

# 2. Build the native C++/CUDA/HIP bridge library (auto-discovered via dll_path: "auto")
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA
# Optional Lightning CUDA: -DRWKV_USE_LIGHTNING=ON
# For AMD ROCm: -DRWKV_GPU_BACKEND=HIP -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
cmake --build native/build --config Release --parallel

# 3. Download plugin / weights, configure path & run preflight check
python scripts/setup.py --config configs/phase2_plugin.yaml --download-l2 --l2-variant plugin
python scripts/setup.py --config configs/phase2_plugin.yaml --model /path/to/g1n-2.9b-w8a16.rwkvq
python scripts/setup.py --check --config configs/phase2_plugin.yaml

# 4. Launch server (supports -Mock / --mock without GPU)
.\scripts\run_server.ps1 -Config configs/phase2_plugin.yaml
# Linux: ./scripts/run_server.sh --config configs/phase2_plugin.yaml

# 5. Run unit tests & local GPU plugin benchmark
pytest -q tests/test_l2_runtime.py tests/test_l2_training_pipeline.py tests/test_protocol_and_fsm.py tests/test_orchestrator_mock.py
python scripts/eval_l2_plugin_local.py \
  --model /path/to/g1n-2.9b-w8a16.rwkvq \
  --plugin-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle \
  --sensevoice-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle
```

For Colab single-stage plugin training and 3-stage LoRA fine-tuning, see **[PHASE2_L2_GUIDE_EN.md](PHASE2_L2_GUIDE_EN.md)**.

---

## 6. Automated Versioning & Releases (`VERSION`-Driven)

Releases and commit tags are driven automatically by the root `VERSION` file:
- Normal commits to `main` without changing `VERSION` run a fast version check and skip redundant CUDA builds and duplicate releases;
- To cut a release, bump the semantic version in `VERSION` (e.g. `0.7.0`) and push to `main` — GitHub Actions automatically builds **Windows x64 CUDA** and **Linux x64 CUDA** packages (using `RWKV-Infer4CUDA` by default; optional `lightning` via `workflow_dispatch`), verifies `rwkv-duplex --version`, tags that exact commit as `v0.7.0`, and publishes the GitHub Release. For AMD ROCm/HIP, build locally from source per Section 4.
