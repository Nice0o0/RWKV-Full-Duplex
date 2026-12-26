# 部署、开源权重与 YAML 配置手册

[简体中文](DEPLOYMENT_GUIDE.md) | [English](DEPLOYMENT_GUIDE_EN.md)

本手册汇总 **HuggingFace 开源权重清单**、**五种运行模式启用步骤**、**YAML 配置与覆盖规则**、**C++20 源码编译** 以及 **Python 开发环境搭建**。

---

## 1. HuggingFace 开源权重清单

预训练权重统一托管于 🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**，按目标运行模式按需下载即可（无需全量拉取）：

| HF 路径 | 体积 | 包含内容与用途 | 适用模式 |
| :--- | ---: | :--- | :--- |
| `native_audio_v2/` | **52.10 MB** + **2.99 GiB** + **90.18 MB** | **默认推荐 · 原生音频 v2.1.1**：`native_audio_adapter.npz`（52.10 MB，纯 C++20 Eigen3 零-ASR 适配器）+ `rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq`（2.99 GiB，在线冻结 G1n KL 自蒸馏量化整模型）+ `native_audio_lora_delta.npz`（90.18 MB 独立 LoRA 增量）+ `metrics.json` | **`Native Audio-In`**（默认推荐零-ASR 模式） |
| `plugin_v1/` | **44.06 MB**（推理必需） | `audio_projector.npz`（34.04 MB，富上下文投影器）+ `ctrl_init_state.pth`（10.01 MB，State Tuning 初始状态）+ `ctrl_head.npz`（15.5 KB，3 路控制头，不增改词表）；另附研究用 `audio_projector.pt`（34.04 MB）与 `summary.json` | **`Native Audio-In`**（360ms 实时控场支路必需） / **`L2-Plugin`**（挂载任意官方原版 2.9B） |
| `native_audio_v1/` | **52.10 MB** + **2.99 GiB** | 早期归档基线：`native_audio_adapter.npz`（52.10 MB）+ `rwkv7-g1n-2.9b-native-audio-w8a16.rwkvq`（2.99 GiB，`40/60 WiSE-FT` 融合量化整模型） | **`Native Audio-In`**（v1 归档兼容） |
| `local_bundle/` | **271.8 MB** | `sensevoice_encoder.onnx`（214.48 MB，CPU INT8）+ `sensevoice_ctc.npz`（25.33 MB，四头 CTC）+ `sensevoice_frontend.npz`（6.3 KB）；另含 `audio_projector.npz`（32.03 MB，供 LoRA 合并版使用） | **`Native Audio-In`** & **`L2-Plugin`**（用 SenseVoice 三件套） / **`L2-Hybrid`** & **`L2-Pure`**（用全部 4 件） |
| `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` | **3.06 GB** | 三阶段 LoRA 合并后的完整 L2 2.9B W8A16 量化权重（开箱直跑，无需自备官方底座） | **`L2-Hybrid`** / **`L2-Pure`** |
| `rwkv7_l2_duplex_merged.pth` | **5.62 GB** | 未量化 BF16 LoRA 合并版完整权重（支持自行重定量化或继续微调） | **`L2-Hybrid`** / **`L2-Pure`** / 二次微调 |
| `l2_delta.npz` + `audio_projector.pt` | **90.25 MB** + **16.02 MB** | 独立 LoRA 低秩增量与 PyTorch 投影器（可配合 `scripts/merge_l2_delta_to_pth.py` 零 PyTorch 合并至 BlinkDL 官方 `.pth`） | 自定义合并 / 研究 |

### 底座模型与内置/可选文件说明

| 文件 / 目录 | 默认位置 | 是否必选 | 获取方式 / 缺失时回退 |
| :--- | :--- | :---: | :--- |
| **官方 RWKV-7 权重**（`.rwkvq` 推荐，或 `.pth`） | `models/`（自动发现，优先 `.rwkvq`） | **`L2-Plugin` / `Phase 1` 必选** | 从 BlinkDL HuggingFace 下载 `.pth`，可用 `RWKV-Infer4CUDA` 的 `rwkv_quantize` 转为 W8A16 `.rwkvq` |
| **RWKV World 词表** | `assets/rwkv_vocab_v20230424.txt` | **已内置** | 随仓库与 Release 便携包附带，无需手动配置 |
| **Silero VAD ONNX**（2.2 MB） | `models/silero_vad.onnx` | 可选 | 运行 `rwkv-duplex --download-plugin` 时自动拉取；缺失时自动回退能量门限 RMS-VAD |
| **本地离线 TTS 权重**（Matcha + Vocos ~125 MB / Kokoro ~168 MB） | `models/matcha-icefall-zh-en/`、`models/kokoro-v1.1-zh/` | 推荐（可选） | 运行 `rwkv-duplex --download-tts matcha\|kokoro\|all` 一键拉取；默认优先使用 Matcha，本地文件缺失时自动优雅回退云端 Edge-TTS，亦可在 Web UI 顶栏实时切换 |

---

## 2. 五种运行模式启用指南

### 模式一：`Native Audio-In v2.1.1`（默认推荐 · 零-ASR 连续音频直喂主模型，C++20 支持）

主对话状态直接接收 `NativeAudioAdapter` 输出的连续声学向量（跳过 CTC 文本输入），同时复用 44 MB 360ms 实时控场支路与 `< 1 ms` 句边界滚动回滚。

1. **前置依赖**：确保已执行 `./rwkv-duplex --download-plugin` 拉取 SenseVoice ONNX、44 MB 实时控场支路与 Silero VAD（推荐再执行 `--download-tts matcha`）。
2. **获取原生音频权重**：从 HuggingFace 仓库 `native_audio_v2/` 下载 `rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq` 与 `native_audio_adapter.npz`（放到**任意目录**均可，不强制走 YAML）。
3. **启动方式（二选一，均不需要修改受 Git 追踪的 YAML）**：

```bash
# 方式 1（推荐）：命令行直接指定模型与适配器路径
# 注：--config configs/phase2_native_audio.yaml 用于加载训练对齐的 system_prompt（无 [情绪:...] 标签提示）与采样参数
./rwkv-duplex --config configs/phase2_native_audio.yaml \
  --model /path/to/rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq \
  --native-adapter /path/to/native_audio_adapter.npz

# 方式 2：放入约定目录 checkpoints/g1n-2.9b-native-audio/，直接按 YAML 默认路径启动（免敲长参数）
# （该目录自动发现 .rwkvq/.pth，兼容 v2.1.1 与 v1 归档文件名，优先 v2；不会误捞 models/ 下的官方底座）
./rwkv-duplex --config configs/phase2_native_audio.yaml
```

> - **能否省略 `--config`？** 可以。直接运行 `./rwkv-duplex --model <...> --native-adapter <...>` 同样会开启 `Native Audio-In`（C++ CLI 无 `--config` 时默认加载 `configs/phase2_plugin.yaml`），但建议配合 `--config configs/phase2_native_audio.yaml` 以使用训练对齐的提示词与采样参数。
> - **严格路径校验**：启动前会校验模型与 `native_audio_adapter.npz` 是否存在，缺失时直接报错退出（不会静默退化回 CTC 模式）。若将 `native_audio_adapter.npz` 放入 `local_bundle/` 且未显式指定 `phase2_native_adapter_path`，程序也会自动发现启用。
> - **与 `configs/local.yaml` 共存提示**：若之前在全局 `configs/local.yaml` 中写过其他模式的 `rwkv.model_path`，使用方式 2 时会被 `local.yaml` 覆盖（启动时会打印警告）；建议通过方式 1 传 `--model`，或将各模式权重路径分别写入 `configs/<profile>.local.yaml`。
> - v2.1.1 在线冻结 G1n KL 自蒸馏训练与评测记录见 **[docs/NATIVE_AUDIO_V2_PLAN.md](NATIVE_AUDIO_V2_PLAN.md)**；零-PyTorch 合并量化与 `c3_native_audio_test` 端到端验证见 **[docs/NATIVE_AUDIO_HANDOVER.md](NATIVE_AUDIO_HANDOVER.md)**。

### 模式二：`L2-Plugin`（可选 · 挂载任意未修改官方原版 2.9B，C++20 / Python 均支持）

使用任意官方原版 RWKV-7 2.9B 权重 + 44 MB 热插拔插件（不修改官方底座权重、跨版本兼容，主对话走 SenseVoice 四头 CTC 文本）：

```bash
# C++20 便携包 / 源码编译版（国内网络可追加 --hf-endpoint https://hf-mirror.com）
./rwkv-duplex --download-plugin
./rwkv-duplex --config configs/phase2_plugin.yaml --model /path/to/g1n-2.9b-w8a16.rwkvq

# Python 开发版
python scripts/setup.py --config configs/phase2_plugin.yaml --download-l2 --l2-variant plugin
./scripts/run_server.sh --config configs/phase2_plugin.yaml
```

> 程序检测到 `bundle_dir` 中存在 `ctrl_head.npz` 与 `ctrl_init_state.pth` 时，自动激活 `[L2-Plugin]`。

### 模式三：`L2-Hybrid`（旧版 LoRA 合并整权重，无需自备官方底座，C++20 / Python 均支持）

1. **下载权重**：
   - Python 一键拉取（约 3.3 GB，包含 `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` 与 `local_bundle/`）：
     ```bash
     python scripts/setup.py --config configs/phase2_l2.yaml --download-l2
     # 仅拉独立 LoRA (90 MB)：--l2-variant lora
     # 拉取未量化 BF16 (5.62 GB)：--l2-variant fp16
     ```
   - 或直接从 [HuggingFace](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex/tree/main) 手动下载：
     - `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` → 放入 `checkpoints/g1n-2.9b-l2/`
     - `local_bundle/` 下全部 4 个文件 → 放入 `checkpoints/g1n-2.9b-l2/local_bundle/`
2. **启动服务**：
   ```bash
   # C++20（bundle_dir 不含 ctrl_head.npz 时自动切换为 LoRA 词表控制头）
   ./rwkv-duplex --config configs/phase2_l2.yaml

   # Python
   ./scripts/run_server.sh --config configs/phase2_l2.yaml
   ```

### 模式四：`L2-Pure`（端到端纯音频无 ASR，Python 研究原型支持）

复用 `L2-Hybrid` 下载好的合并权重与 `local_bundle/`，新建或编辑 `configs/phase2_l2.local.yaml`：

```yaml
duplex:
  phase2_mode: "pure_l2"
```

随后通过 Python 端启动：`./scripts/run_server.sh --config configs/phase2_l2.yaml`（Windows 使用 `.\scripts\run_server.ps1 -Config configs/phase2_l2.yaml`）。

### 模式五：`Phase 1` 工程基座（无需 Phase 2 插件包，C++20 / Python 均支持）

适配任意官方 RWKV-7 1.5B / 2.9B 模型：

```bash
./rwkv-duplex --config configs/default.yaml --model /path/to/rwkv7-2.9b-w8a16.rwkvq
```

---

## 3. 便携 YAML 配置体系与覆盖优先级

C++20 与 Python 共用同一套 YAML 配置结构，**无需修改受 Git 追踪的默认配置文件**。程序启动时始终会先加载一份基础 Profile YAML（不传 `--config` 时默认 `configs/phase2_plugin.yaml`），再按优先级叠加覆盖；模型、词表、插件与适配器路径**既可以直接通过 CLI 参数传入，也可以写入本地 `.local.yaml` 或放到自动发现目录**。

加载优先级（从高到低）：
**CLI 命令行参数 > 环境变量 > `configs/<profile>.local.yaml` > `configs/local.yaml` > 基础配置 YAML**（默认 `configs/phase2_plugin.yaml`）。

### 方式 A · 零配置自动发现（按模式目录隔离）
当未在 CLI / 环境变量 / `.local.yaml` 中指定自定义路径（仍为 YAML 默认占位路径或 `"auto"`）时，程序仅扫描**当前模式对应的目录**并优先加载 `.rwkvq`（不会跨模式误加载不兼容权重；若显式传入了不存在的自定义路径会直接报错）：

- **`L2-Plugin` / `Phase 1`**：扫描 `models/`
- **`L2-Hybrid` / `L2-Pure`**：扫描 `checkpoints/g1n-2.9b-l2/`
- **`Native Audio-In`**：扫描 `checkpoints/g1n-2.9b-native-audio/`（优先 `.rwkvq`，且 `v2` 优先于 `v1`）

### 方式 B · 本地 `.local.yaml` 持久化覆盖（推荐）
复制 `configs/local.example.yaml` 为：
- `configs/local.yaml`（**对所有模式生效**，建议只放机器级通用项：`tune_cache_dir`、`speech` TTS 配置、`server` 端口、`turn_taking` 阈值）；
- `configs/<profile>.local.yaml`（如 `configs/phase2_plugin.local.yaml`、`configs/phase2_native_audio.local.yaml`、`configs/phase2_l2.local.yaml`，**仅对对应模式生效**，适合存放模式专属的 `rwkv.model_path` 与 `duplex.phase2_native_adapter_path`，切换模式互不干扰；以上 `.local.yaml` 均已加入 `.gitignore`）。

只需写需要覆盖的字段即可深度合并：

```yaml
# configs/local.yaml（通用机器配置示例）
rwkv:
  tune_cache_dir: "cache/tune"
sampling:
  temperature: 0.72
  top_k: 30
  top_p: 0.72
  alpha_presence: 0.45
  alpha_frequency: 0.25
duplex:
  system_prompt: "你是一个自然、亲切、简短精炼的实时全双工语音助手。"
  turn_taking:
    nearfield_rms_threshold: 0.018
    end_of_turn_silence_ms: 480
speech:
  tts_backend: "matcha"             # matcha | kokoro | edge | auto | mock（缺失本地权重时自动回退 edge，Web UI 顶栏支持热切换）
  matcha_model_dir: "models/matcha-icefall-zh-en"
  kokoro_model_dir: "models/kokoro-v1.1-zh"
  local_tts_speaker_id: -1          # -1 自动（Kokoro: 3=中文女声 zf_001, 0=英文女声 af_maple; Matcha: 0）
  local_tts_speed: 1.05
  local_tts_threads: 4
  edge_tts_voice: "zh-CN-XiaoxiaoNeural"
  edge_tts_voice_en: "en-US-AriaNeural"
server:
  host: "127.0.0.1"
  port: 8765
```

```yaml
# configs/phase2_plugin.local.yaml（模式专属权重路径示例，与 phase2_native_audio.local.yaml 互不覆盖）
rwkv:
  model_path: "/path/to/g1n-2.9b-w8a16.rwkvq"
```

### 方式 C · CLI 命令行参数与环境变量

CLI 路径参数优先级最高，相对路径优先按**当前工作目录 (CWD)** 解析（不存在时再回退到程序/仓库根目录），并支持 `~` 家目录展开；显式传入不存在的 `--config`、`--model` 或 `--native-adapter` 会在加载模型前立即报错退出。

- **C++20 常用 CLI 参数**：
  - `--config <yaml>`：指定基础配置文件（默认 `configs/phase2_plugin.yaml`；用于选择模式、提示词与采样预设）
  - `--model <path>`：直接覆盖 RWKV-7 权重路径（`.rwkvq` / `.pth`，无需写入 YAML）
  - `--vocab <path>`：覆盖词表路径
  - `--bundle-dir <dir>`：覆盖 Phase 2 插件 / `local_bundle` 目录
  - `--native-adapter <path>`：直接指定 `native_audio_adapter.npz` 开启零-ASR 原生音频输入模式（无需写入 YAML）
  - `--host <ip>` / `--port <port>`：覆盖监听地址与端口（默认 `127.0.0.1:8765`）
  - `--tts <backend>`：覆盖 TTS 后端（`edge` / `matcha` / `kokoro` / `auto` / `mock`）
  - `--tts-sid <id>` / `--tts-speed <float>`：覆盖本地离线 TTS 说话人 ID 与语速
  - `--mock`：启用 Mock 后端（无 GPU 时预览 WebRTC 界面与状态机）
  - `--download-plugin`：零 Python 断点续传拉取 44 MB 插件 + SenseVoice ONNX + Silero VAD
  - `--download-tts <name>`：零 Python 断点续传拉取本地离线 TTS 模型（`matcha` / `kokoro` / `all`）
  - `--hf-endpoint <url>`：指定 HuggingFace 镜像（如 `https://hf-mirror.com`）
- **支持的环境变量**：
  - `RWKV_MODEL_PATH`、`RWKV_VOCAB_PATH`、`RWKV_PHASE2_BUNDLE_DIR`、`RWKV_NATIVE_ADAPTER_PATH`、`RWKV_TUNE_CACHE`、`RWKV_TUNE_CACHE_DIR`、`RWKV_BRIDGE_LIB`（Python 桥接用）、`HF_ENDPOINT`、`HTTPS_PROXY`

---

## 4. 从源码编译纯 C++20 引擎与打包

- **NVIDIA CUDA（默认后端）**：使用未修改的 **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)**（传 `-DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA`）；也支持传 `-DRWKV_USE_LIGHTNING=ON` 切换至内置子模块 `third_party/rwkv_lightning_cuda`。
- **AMD ROCm / HIP（Linux / Windows WSL2 本地自编译）**：仓库已通过 Git 子模块内置未修改的 **[Alic-Li/rwkv_lightning_cuda](https://github.com/Alic-Li/rwkv_lightning_cuda)**（`third_party/rwkv_lightning_cuda`）。克隆时带上 `--recursive`（或执行 `git submodule update --init --recursive`），传 `-DRWKV_GPU_BACKEND=HIP` 即可针对本机 ROCm 版本与具体显卡 `gfx` 架构编译。

构建前置 SDK：准备 **[ONNX Runtime C++ SDK 1.20.1](https://github.com/microsoft/onnxruntime/releases)**；如需启用本地离线 Matcha / Kokoro TTS，额外下载纯 Apache-2.0 的 **[sherpa-onnx v2.0.4](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4)** C API 动态库（可选，未传 `-DSHERPA_ONNX_ROOT` 时仅启用 Edge-TTS）。

### Windows (Visual Studio 2022 + vcpkg + CUDA 12.x/13.x)

安装 vcpkg 依赖：`eigen3`、`libdatachannel[core,srtp,ws]`、`opus`、`nlohmann-json`、`yaml-cpp`、`jsoncpp`、`sqlite3`、`openssl`、`zlib`（triplet `x64-windows`）。

```powershell
# 默认使用 RWKV-Infer4CUDA
cmake -S cpp -B cpp/build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_TOOLCHAIN_FILE=/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake `
  -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA `
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-win-x64-1.20.1 `
  -DSHERPA_ONNX_ROOT=/path/to/sherpa-onnx-v2.0.4-win-x64-shared-MD-Release-lib
cmake --build cpp/build --config Release --target rwkv-duplex -j 8

# （可选）切换为子模块 rwkv_lightning_cuda（CUDA）：
#   追加 -DRWKV_USE_LIGHTNING=ON -DCMAKE_CXX_FLAGS="/Zc:preprocessor /EHsc /utf-8" -DCMAKE_CUDA_FLAGS="-Xcompiler=/Zc:preprocessor"

# 打包零 Python / 零 CUDA Toolkit 依赖的绿色便携压缩包
.\scripts\package_cpp_win.ps1 -SherpaOnnxRoot /path/to/sherpa-onnx-v2.0.4-win-x64-shared-MD-Release-lib -Zip
```

### Linux (NVIDIA CUDA · Ubuntu 22.04 / 24.04, CMake >= 3.24)

```bash
# 默认使用 RWKV-Infer4CUDA（可选传 -DRWKV_USE_LIGHTNING=ON 切换子模块 rwkv_lightning_cuda）
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA \
  -DONNXRUNTIME_ROOT=/opt/onnxruntime \
  -DSHERPA_ONNX_ROOT=/opt/sherpa-onnx
cmake --build cpp/build --target rwkv-duplex -j"$(nproc)"

# 打包带 $ORIGIN/lib RPATH 的便携归档
SHERPA_ONNX_ROOT=/opt/sherpa-onnx bash scripts/package_cpp_linux.sh
```

### Linux / WSL2 (AMD ROCm / HIP · 本地自编译)

由于不同 ROCm 版本的动态库 ABI 与各代 AMD 显卡 `gfx` 架构差异较大，AMD 平台推荐直接在本机针对当前 ROCm 与目标显卡编译（将 `CMAKE_HIP_ARCHITECTURES` 替换为你的显卡架构，如 RX 7900/W7900 用 `gfx1100`、MI250 用 `gfx90a`、MI300X 用 `gfx942`）：

```bash
# 确保已初始化 third_party/rwkv_lightning_cuda 子模块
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

> Windows AMD 用户可在 **WSL2（Ubuntu 22.04 + AMD ROCm for WSL2）** 中按上述命令编译运行，然后在 Windows 本机浏览器打开 `http://127.0.0.1:8765` 进行全双工语音对话。

### Linux Docker 一键部署

```bash
# NVIDIA CUDA（默认 RWKV-Infer4CUDA；可加 --build-arg RWKV_USE_LIGHTNING=ON 切至子模块 rwkv_lightning_cuda）
docker compose up --build

# AMD ROCm / HIP（本地针对目标显卡构建镜像，按需修改 --build-arg ROCM_VERSION 与 HIP_ARCHS）
docker build -f Dockerfile.rocm --build-arg HIP_ARCHS="gfx1100" -t rwkv-duplex-rocm .
# 浏览器访问 http://127.0.0.1:8765
```

---

## 5. Python 开发版与测试基准（可选）

适合需要修改训练管线、评测模型或二次开发 Python 原型的开发者（本地推理端零 PyTorch 依赖）：

```bash
# 1. 克隆并安装依赖（AMD ROCm 平台加 --recursive 拉取 rwkv_lightning_cuda 子模块）
git clone --recursive https://github.com/Nice0o0/RWKV-Full-Duplex.git && cd RWKV-Full-Duplex
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev,speech]"   # Linux: ./.venv/bin/pip install -e ".[dev,speech]"

# 2. 编译原生 C++/CUDA/HIP 桥接库（dll_path: "auto" 自动定位）
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA
# 可选 Lightning CUDA：-DRWKV_USE_LIGHTNING=ON
# AMD ROCm 平台：-DRWKV_GPU_BACKEND=HIP -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
cmake --build native/build --config Release --parallel

# 3. 拉取插件 / 权重并配置模型路径 & 体检
python scripts/setup.py --config configs/phase2_plugin.yaml --download-l2 --l2-variant plugin
python scripts/setup.py --config configs/phase2_plugin.yaml --model /path/to/g1n-2.9b-w8a16.rwkvq
python scripts/setup.py --check --config configs/phase2_plugin.yaml

# 4. 启动服务（支持 -Mock / --mock 无 GPU 预览）
.\scripts\run_server.ps1 -Config configs/phase2_plugin.yaml
# Linux: ./scripts/run_server.sh --config configs/phase2_plugin.yaml

# 5. 运行单元测试与本地 GPU 盲测
pytest -q tests/test_l2_runtime.py tests/test_l2_training_pipeline.py tests/test_protocol_and_fsm.py tests/test_orchestrator_mock.py
python scripts/eval_l2_plugin_local.py \
  --model /path/to/g1n-2.9b-w8a16.rwkvq \
  --plugin-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle \
  --sensevoice-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle
```

云端 Colab 单阶段插件训练与三阶段 LoRA 微调详见 **[PHASE2_L2_GUIDE.md](PHASE2_L2_GUIDE.md)**。

---

## 6. 自动打版本号与 Release 发版（`VERSION` 驱动）

仓库采用根目录 `VERSION` 文件自动驱动版本号与 GitHub Releases：
- 仅修改代码或文档并推送至 `main`（不修改 `VERSION`）时，GitHub Actions 仅执行几秒钟的版本校验并自动跳过重编译与重复发版；
- 需要发版时，只需将根目录 `VERSION` 更新为新语义化版本号（如 `0.7.0`）随代码推送到 `main`，Action 会自动完成 **Windows x64 CUDA / Linux x64 CUDA** 双平台构建（默认 `RWKV-Infer4CUDA`，手动 `workflow_dispatch` 可选切换 `rwkv_backend: lightning` 及自定义 `cuda_archs`）、冒烟校验 `rwkv-duplex --version`、自动为该 commit 打上 `v0.7.0` Tag 并发布 GitHub Release。AMD ROCm/HIP 请按第 4 节在本机从源码编译。
