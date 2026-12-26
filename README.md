# RWKV-Full-Duplex

[简体中文](README.md) | [English](README_EN.md)

[![Release](https://img.shields.io/github/v/release/Nice0o0/RWKV-Full-Duplex?include_prereleases&label=Releases)](https://github.com/Nice0o0/RWKV-Full-Duplex/releases)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Weights%20%26%20Plugins-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)
[![Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%2B%20CUDA%2012.9-00599C)](https://github.com/Nice0o0/RWKV-Infer4CUDA)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

基于 **RWKV-7 ("Goose")** 与 **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** 的单卡消费级 GPU 实时全双工语音交互系统。

系统采用 **纯 C++20 零 Python 独立引擎**，默认运行 **零-ASR 原生音频输入模态（`Native Audio-In v2.1.1`）**——通过 `52 MB` `NativeAudioAdapter` 将连续声学向量直接喂入 RWKV-7 2.9B 进行端到端语音对话，并协同 **44 MB 实时 360 ms 轮次控场支路** 与浏览器原生 WebRTC（AEC/NS/AGC），实现边听边说、附和过滤、非人声防误打断，以及基于 Pinned CPU RAM State Ring Buffer 的 **1 ms 级句边界精确滚动回滚**；同时也支持将 44 MB 控场插件挂载到任意未修改官方 RWKV-7 2.9B 的 `L2-Plugin` 模式。

> **开源权重仓库**：🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**  
> 包含 **`native_audio_v2/`（默认推荐 · 原生音频 v2.1.1：在线冻结 G1n KL 自蒸馏，`52 MB` 适配器 + `2.99 GiB` 量化整模型 + `90 MB` 独立 LoRA；旧版 `native_audio_v1/` 归档保留）**、**`plugin_v1/`（44 MB 360ms 实时控场支路，同时支持免微调挂接任意官方原版 RWKV-7 2.9B 运行 `L2-Plugin` 模式）**、**`local_bundle/`（SenseVoice 零 PyTorch 前端）**，以及开箱即用的 L2 LoRA 合并版 W8A16（`3.06 GB`）、BF16（`5.62 GB`）与独立 LoRA（`90 MB`）。完整文件清单见 **[部署与权重手册](docs/DEPLOYMENT_GUIDE.md)**。

---

## 核心架构与能力

- **纯 C++20 零 Python 引擎**：静态链接未修改的上游 `RWKV-Infer4CUDA`（0 行改动），便携包内置 CUDA / cuBLAS / ONNX Runtime / `sherpa-onnx` / WebRTC 依赖，仅需 NVIDIA 驱动（RTX 20–50，显存约 5.0–5.3 GB）解压即跑。
- **零-ASR 原生音频输入 v2.1.1（`Native Audio-In`，默认推荐）**：通过 `52 MB` 纯 C++20 Eigen3 `NativeAudioAdapter`（CPU `14–18 ms`，对齐 PyTorch `cos = 1.000000`）将连续声学向量直接喂入 RWKV-7 `inputs_embeds`（主对话态全程不经过 ASR 文本瓶颈）。经在线冻结 G1n KL 自蒸馏与短麦/打断切话题清洗，实测 **`AISHELL CER 0.86%`**、**`LibriSpeech` Val WER `6.48%`**、**短麦（24/24）与切话题（16/16）`100%`**，纯文本验证集 loss 为 `0.6434`（同集冻结原版为 `0.6994`）。
- **44 MB 360ms 实时轮次控场支路（同时支持独立 `L2-Plugin` 模式）**：在同份 2.9B GPU 权重上仅额外开辟 `10.31 MiB` 隔离控场态 `l2_ctrl_state_`，每 360 ms 切片经 `34 MB` 富上下文投影器 + `10 MB` State Tuning + 外置 `15 KB` 线性分类头（**不增改词表**）完成 3 路轮次/抢话初筛（`Native Audio v2.1.1` 上实测盲测 **79.58% / Macro-F1 69.32% / GPU 7.30 ms**），再联动同帧复用 CTC 非人声护盾与 `Phase1Arbitrator` 终裁实现附和忽略与防误打断；该 44 MB 插件亦可直接挂接任意官方原版 RWKV-7 2.9B（`G1n` / `G1m`）运行纯 CTC `L2-Plugin` 模式。
- **1 ms 句边界精确滚动回滚与多后端热切换 TTS**：在 Pinned CPU RAM 维护 64 槽位 `StateRingManager`（单槽 `10.81 MiB` 含状态/logits/惩罚表，同步 DMA Capture **0.81 ms** / Restore **0.82–0.84 ms**），支持智能淘汰与活跃回合 `is_turn_start` 保护、单换行零拷贝提升与跨界精确重放，并结合浏览器 100 ms `pc.getStats()` 抖动缓冲上报校准回滚；默认优先本地离线 **Matcha-zh-en**（41–113 ms，缺失模型自动回退 **Edge-TTS**），支持与 **Kokoro-v1.1-zh**（103 音色）及 **Edge-TTS** 通话中一键热切换。
- **实时 WebRTC 控制台**：支持跟随系统的浅色/深色主题、中英文界面一键切换、播放进度 1:1 同步三态字幕、实时 `RWKV 原始上下文` 查看器，以及通话中可热切换的独立 **自带降噪（NS/AGC）** 与 **回声消除（AEC）** 原始音频开关。

### 系统总架构（Native Audio-In v2.1.1）

单份 **RWKV-7 2.9B Native Audio v2.1.1（W8A16，2,924 MiB）** 模型在独占 GPU Actor 线程上共享服务两路隔离 FP16 递归状态（`l2_ctrl_state_` 与主对话 `state_`，每路纯隐状态 **10.31 MiB**，打包 logits 与采样器惩罚表后每快照槽 **10.81 MiB**；另常驻只读 `l2_ctrl_init_state_` 用于每轮 D2D 重置）；前端共享**单份 `SenseVoiceSmall INT8 ONNX`**，清晰拆分为两条职责完全解耦的通路：
- **左侧 · 4 级打断与话轮控制漏斗**：决定“说完了没 / 打断还是忽略附和与杂音”；
- **右侧 · Zero-ASR 主对话声学通路**：`NativeAudioAdapter` **不参与打断仲裁**，仅在确认 EOT 或短抢话后，将连续声学向量直接喂入主对话态 `state_`（CTC 绝不喂给主模型）。

```mermaid
flowchart TB
    Mic["浏览器 WebRTC 麦克风上行 (48 kHz Opus)<br/>可热切 NS/AGC 与 AEC"]
    VAD["第 1 关 · Silero VAD + 近场 RMS 门控<br/>PID 静音冻结 (S_t = S_t-1) + 240ms Pre-roll"]
    SV["CPU 共享 SenseVoiceSmall INT8 ONNX (0 VRAM)<br/>Kaldi LFR + 4-Prompt [auto, emo, event, withitn]"]

    Mic -->|"libopus 解码 + 重采样 (16 kHz / 20ms PCM)"| VAD
    VAD -->|"有效语音帧 & 240ms Pre-roll"| SV

    subgraph Ctrl["打断与话轮控制漏斗 (不经过 NativeAudioAdapter)"]
        CtrlProj["360ms 控场投影 (34MB CausalAudioProjector)<br/>1.8s 历史左窗 + [emo, event] -> 3x2560 FP16"]
        CtrlState["第 2 关 · 隔离控场态 l2_ctrl_state_ (10.31 MiB)<br/>复用同份 2.9B GPU 权重 (~7.3 ms) + 15KB ctrl_head"]
        Ctc["第 3 关 · 同帧复用 25MB SenseVoiceCtcDecoder (不喂主模型)<br/>非人声护盾 (咳嗽/BGM) / 重叠与短指令文本 / UI 字幕与语种"]
        Arb["第 4 关 · DuplexOrchestrator FSM + Phase1Arbitrator 终裁<br/>附和/非人声 -> 忽略续播 (不动 state_)<br/>打断词 / 持续重叠 / 双切片 -> 拍板 BARGE_IN"]

        CtrlProj -->|"3 步嵌入"| CtrlState
        CtrlState -->|"Incomplete / Ignore / Response"| Arb
        Ctc -.->|"非人声护盾 / 附和与短指令复核 / 字幕"| Arb
    end

    subgraph NativePath["Zero-ASR 主对话声学通路 (不参与打断仲裁)"]
        Adp["52MB NativeAudioAdapter (C++20 Eigen3 · 14–18 ms)<br/>4-Header + Stride-2 Conv1d + 2x ResBlock + MLP<br/>输出 [4+ceil(T/2), 2560] FP16 连续声学嵌入"]
    end

    SV -->|"360ms 滑动窗 (LISTENING / SPEAKING 重叠)"| CtrlProj
    SV -.->|"零额外编码复用 enc_full"| Ctc
    SV -->|"EOT 整句 / 短抢话 enc_full [4+T, 512]"| Adp

    ChatState["RWKV-7 2.9B Native Audio v2.1.1 主对话态 state_ (10.31 MiB · 独占 GPU Actor)<br/>User 前缀 + forward_embeds_f16 (pre-ln0) -> 截获 is_turn_start<br/>Assistant 流式解码 (4.5–6.8 ms/tok) + StreamingTextChunker 分句"]

    Arb -->|"确认 EOT 或短抢话 -> 开启本轮生成"| ChatState
    Adp -->|"Zero-ASR 连续声学嵌入直喂 pre-ln0"| ChatState

    subgraph OutLoop["流式合成与毫秒级滚动回滚闭环"]
        TTS["热切换 TTS: Matcha (默认) / Kokoro / Edge-TTS<br/>PrefetchSlot -> WebRtcAudioOutputSink (48 kHz Opus)"]
        Ring["StateRingManager (0 VRAM · 64 槽 Pinned CPU RAM · 10.81 MiB/槽)<br/>智能淘汰 & is_turn_start 保护 · 单换行零拷贝提升 / 跨界精确重放"]
        TTS -.->|"bind_audio_pts(start, end)"| Ring
    end

    ChatState -->|"PrefetchSlot 分句流"| TTS
    ChatState -->|"句边界对齐同步 DMA capture (~0.81 ms)"| Ring
    Arb -.->|"确认实质抢话 -> 取消 TTS & FLUSH_AUDIO"| TTS
    Arb -.->|"rollback_to_pts(effective_played_ms) (~0.82 ms)"| Ring
    Ring -.->|"DMA 恢复精确句界快照至 state_ (零重算续接下轮)"| ChatState

    Spk["浏览器 WebRTC 远端播放 + 三态字幕<br/>100ms pc.getStats() 上报 playback_ack 校准 effective_played_ms"]
    TTS -->|"48 kHz Opus 下行音频"| Spk
```

### 三种 L2 方案对比

| 对比维度 | **Native Audio-In v2.1.1（默认推荐 · Zero-ASR）** | **L2-Plugin（可选 · 官方冻结底座）** | **L2-Hybrid（合并 LoRA 整权重）** |
| :--- | :--- | :--- | :--- |
| **底座权重** | v2.1.1 在线 KL 自蒸馏 LoRA 合并整模型（`2.99 GiB`） | 官方原版 2.9B（权重只读不改动） | 合并 LoRA `r=32` + 尾部词表控制位 |
| **主对话听觉输入** | `52 MB` `NativeAudioAdapter` 连续声学向量直喂（CTC 不喂主模型） | SenseVoice 四头 CTC 文本 + 情绪/事件护盾 | SenseVoice 四头 CTC（可切换 `L2-Pure` 研究） |
| **全双工控制脑** | 复用 44 MB 控场支路（`l2_ctrl_state_` + 外置 `15 KB ctrl_head`，不改词表，GPU **~7.3 ms**） | 同左 44 MB 插件（1 次前向 3 步嵌入，GPU **~8.8–9.1 ms**） | LoRA + 词表控制位（5 步嵌入 + 1 步控制 token 解码，2 次前向共 6 步，GPU **~14 ms**） |
| **适用场景** | **默认首选**：端到端零-ASR 语音对话体验（`AISHELL 0.86%`、无纯文本智商退化） | 需要直接使用任意未修改官方原版 2.9B 底座、跨版本热插拔 | 无需自备官方底座的旧版 HF 整权重包 |

> 完整分层拓扑、状态机与消融实验见 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**；原生音频 v2.1.1 在线自蒸馏方案与实测见 **[docs/NATIVE_AUDIO_V2_PLAN.md](docs/NATIVE_AUDIO_V2_PLAN.md)**，早期 360h 管线交接见 **[docs/NATIVE_AUDIO_HANDOVER.md](docs/NATIVE_AUDIO_HANDOVER.md)**。

---

## 快速开始

### 方式一：下载预编译包（推荐，零 Python / 零 CUDA Toolkit）

前往 **[GitHub Releases](https://github.com/Nice0o0/RWKV-Full-Duplex/releases)** 下载对应平台的便携压缩包（NVIDIA CUDA，仅需 NVIDIA 显卡驱动，支持 RTX 20 至 RTX 50 系列）：
- **Windows x64（NVIDIA CUDA）**：`rwkv-duplex-win-x64.zip`
- **Linux x64（NVIDIA CUDA, glibc 2.35+）**：`rwkv-duplex-linux-x64.tar.gz`

> **AMD ROCm / HIP 平台（Linux / Windows WSL2）**：由于不同 ROCm 版本间动态库 ABI 及各代 AMD GPU `gfx` 架构差异较大，Release 不提供统一预编译包。请使用 `git clone --recursive` 拉取内置的 `third_party/rwkv_lightning_cuda` 子模块，按本机 ROCm 版本与显卡架构自行编译（或使用 `Dockerfile.rocm`），步骤见 **[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)**。

解压后按默认 **Native Audio-In v2.1.1** 模式启动：

```powershell
# 1. 下载 44 MB 360ms 实时控场支路 + SenseVoice ONNX + Silero VAD（国内网络可加 --hf-endpoint https://hf-mirror.com）
.\rwkv-duplex.exe --download-plugin

# 2. 下载默认本地离线 TTS 权重（Matcha-zh-en + Vocos ~125 MB，未下载时自动回退云端 Edge-TTS；另支持 kokoro ~168 MB / all）
.\rwkv-duplex.exe --download-tts matcha

# 3. 从 HuggingFace 仓库 native_audio_v2/ 下载 rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq 与 native_audio_adapter.npz
#    放入 checkpoints\g1n-2.9b-native-audio\（或任意目录并通过 --model / --native-adapter 指定）

# 4. 启动 Native Audio-In 全双工服务（默认优先 Matcha，可加 --tts matcha|kokoro|edge 或在网页顶栏实时切换）
.\rwkv-duplex.exe --config configs/phase2_native_audio.yaml `
  --model checkpoints/g1n-2.9b-native-audio/rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq `
  --native-adapter checkpoints/g1n-2.9b-native-audio/native_audio_adapter.npz

# 5. 浏览器打开 http://127.0.0.1:8765，点击「开始 WebRTC 通话」即可对话（状态栏可按需开关自带降噪 NS/AGC 与回声消除 AEC）
```

```bash
# Linux x64（Native Audio-In v2.1.1 默认模式）
tar -xzf rwkv-duplex-linux-x64.tar.gz && cd rwkv-duplex-linux-x64
./rwkv-duplex --download-plugin
./rwkv-duplex --download-tts matcha   # 可选：离线极速 TTS
./rwkv-duplex --config configs/phase2_native_audio.yaml \
  --model /path/to/rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq \
  --native-adapter /path/to/native_audio_adapter.npz
```

> 若希望挂载**任意未修改官方原版 RWKV-7 2.9B** 运行 `L2-Plugin`（CTC 文本）模式，只需运行 `./rwkv-duplex --config configs/phase2_plugin.yaml --model /path/to/g1n-2.9b-w8a16.rwkvq`。

### 方式二：Linux Docker 一键启动

```bash
# 将模型放入 ./checkpoints/g1n-2.9b-native-audio（或官方 2.9B 放入 ./models）后启动零 Python CUDA Runtime 镜像
docker compose up --build

# AMD ROCm 平台可使用 Dockerfile.rocm 构建零 Python HIP Runtime 镜像
docker build -f Dockerfile.rocm -t rwkv-duplex-rocm .
```

> - **无 GPU 预览**：运行 `rwkv-duplex --mock` 即可体验 WebRTC 界面、状态机与上下文查看器。
> - **自定义 YAML 配置 / 多模式切换 / 源码编译 / Python 开发版**：支持按模式目录零配置自动发现，或复制 `configs/local.example.yaml` 为 `configs/local.yaml` / `configs/phase2_native_audio.local.yaml` 覆盖模型路径、提示词、采样参数与音色。完整说明请查看 **[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)**。

---

## 运行模式一览

| 模式 | 配置文件 | 运行时支持 | 所需权重 | 适用场景 |
| :--- | :--- | :---: | :--- | :--- |
| **Native Audio-In v2.1.1（默认推荐 · Zero-ASR）** | `configs/phase2_native_audio.yaml` | C++20 | `native_audio_v2/` (2.99 GiB + 52 MB 适配器) + `plugin_v1/` (44 MB 控场) + `SenseVoice` | **默认首选模式**：主模型零 ASR 文本输入、中英文连续语音直懂、协同 360ms 实时控场 |
| **L2-Plugin（可选 · 官方冻结底座）** | `configs/phase2_plugin.yaml` | C++20 / Python | 任意官方 2.9B + `plugin_v1/` (44 MB) + `SenseVoice` | 不修改官方底座、跨版本热插拔、四头富感知护盾 |
| **L2-Hybrid** | `configs/phase2_l2.yaml` | C++20 / Python | HF `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` (3.06 GB) + `local_bundle/` | 无需自备官方底座，直接用旧版 HF 合并整权重 |
| **L2-Pure** | `configs/phase2_l2.yaml` (`pure_l2`) | Python | 同 `L2-Hybrid` | 无 ASR 端到端纯音频研究验证 |
| **Phase 1 工程基座** | `configs/default.yaml` | C++20 / Python | 任意官方 RWKV-7 1.5B / 2.9B | 无需 Phase 2 插件的轻量基线（Python 支持本地 Zipformer，C++20 走浏览器 ASR / 文本输入） |

> 五种模式的完整下载、放置与启动步骤见 **[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)**。

---

## 实测基准

测试平台：**RTX 5070 Ti Laptop GPU（12 GB, `sm_120`）**，本地零 PyTorch 推理；插件训练于 Colab L4（450 条 SmoothConv 双声道对话，35.6h 双视角，1200 步）。

### 1. 系统端到端性能

| 测试维度 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **权重显存 / 整卡占用** | **2,924 MiB / ~5.0–5.3 GB** | 含 GPU Embedding（320 MiB）与 `10.31 MiB` 隔离状态（`L2-Plugin` 不再懒加载重复 `raw_emb_f16`） |
| **单 360 ms 时间片总延迟** | **101.0 – 101.8 ms** | CPU INT8 SenseVoice ~92 ms + GPU 8.8–9.1 ms（3.5× 实时余量） |
| **RWKV-7 2.9B 生成速度** | **4.61 – 6.82 ms/tok**（~150–217 tok/s） | `RWKV_CUDA_GRAPH=1`（文本 decode/prefill）+ 官方 `User:/Assistant:` 干净状态格式 |
| **本地离线 TTS（Matcha / Kokoro）** | **Matcha 41 – 113 ms**（`RTF 0.033`, 0 VRAM） | 纯 Apache-2.0 `sherpa-onnx v2.0.4`；另支持 Kokoro-v1.1-zh（103 音色）与 Web UI 热切换 |
| **云端 Edge-TTS 首声延迟（TTFA）** | **238 – 343 ms**（热连接） | 按需异步预热 + 按标点平滑流式解码，句间 0 卡顿、0 重试 |
| **State Ring Buffer DMA** | **Capture 0.81–0.84 ms / Restore 0.84–1.05 ms** | 64 槽位 Pinned CPU RAM（`10.81 MiB/槽`），恢复后 logits 缓存差值 `0.0`（继续前向 ≤ 1 FP16 ULP 且 argmax 一致） |
| **长静音状态冻结（`PIDSilenceGate`）** | **60 s 静音 100% 召回**（跳过 3,000 帧） | 运行时硬门控冻结隐状态（`S_t = S_{t-1}`，`tests/test_native_rwkv_gpu.py`） |
| **静音抗衰减正则（`L_PID`）** | **10.8 s & 21.6 s 主动喂片 100% 召回** | `L2-Hybrid` 未冻结持续喂入 30 / 60 个静音噪声切片验证（`scripts/eval_l2_local_gt.py`） |

### 2. 360 ms 控场支路盲测与跨底座迁移（`unseen_test_clip.wav`）

| 评测组合 | Overall Acc | Macro-F1 | `incomplete` | `ignore` | GPU 步耗 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **C++20 引擎 + `Native Audio v2.1.1`（默认）+ 44 MB 控场** | **79.6%** (`191/240`) | **69.3%** | R 87.9% / F1 86.6% | R 93.9% / F1 85.3% | **7.30 ms** |
| **C++20 引擎 + 官方 `g1n-2.9b` + 44 MB 插件** | **78.8%** (`189/240`) | **67.1%** | R 90.5% / F1 88.4% | R 91.4% / F1 83.7% | **9.11 ms** |
| **Python 桥接 + 官方 `g1n-2.9b` + 44 MB 插件** | **77.1%** | **63.6%** | R 90.9% / F1 84.9% | R 89.9% / F1 86.4% | **8.83 ms** |
| 消融：关闭 State Tuning（零初始状态） | 64.2% | 59.2% | — | — | 8.83 ms |
| **跨版本热插拔**：官方 `g1m-2.9b` + 同一插件 | **77.1%** | **63.6%** | R 90.9% / F1 84.9% | R 89.9% / F1 86.4% | **8.93 ms** |

> 注：表中历史 `78.8%` 与 `77.1%` 的差异源于早期 `c1_parity_test.cpp` 与 `eval_l2_local_gt.py` 在窗口 tie-breaker（`c_txt`）及重采样方式上的细微差异（窗口选择逻辑现已在 `c1_parity_test.cpp` 对齐）。

---

## 目录结构

```text
RWKV-Full-Duplex/
├── cpp/                     # 纯 C++20 零 Python 跨平台全双工服务器 (rwkv-duplex)
├── third_party/             # Git 子模块：Alic-Li/rwkv_lightning_cuda (用于 AMD ROCm/HIP 及可选 Lightning CUDA 源码编译)
├── web/                     # 浏览器 WebRTC 实时通话界面、三态字幕与 RWKV 原始上下文查看器
├── configs/                 # phase2_native_audio.yaml (推荐默认) / phase2_plugin.yaml / phase2_l2.yaml / default.yaml
├── assets/                  # 内置 RWKV World 词表 (rwkv_vocab_v20230424.txt)
├── scripts/                 # Windows/Linux 打包脚本、Colab 训练脚本、评测基准与配置工具
├── native/                  # Python 开发版使用的 C++/CUDA/HIP C ABI 桥接库
├── src/rwkv_duplex/         # Python 开发版运行时与 Colab 训练管线
├── docs/                    # 架构设计、部署配置手册与 Phase 2 训练指南（中/英）
├── .github/workflows/       # GitHub Actions Windows & Linux CUDA C++20 Release 自动构建
├── Dockerfile               # 多阶段零 Python Linux CUDA Runtime 镜像
├── Dockerfile.rocm          # 多阶段零 Python Linux AMD ROCm/HIP 本地自编译镜像
└── docker-compose.yml       # Linux 一键 GPU Docker 启动配置
```

---

## 文档与协议

- **部署、权重与 YAML 配置手册**（HF 权重全览 / 四种模式启用 / YAML 覆盖 / 源码编译 / Python 开发版）：**[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)**
- **系统架构与 L2 实现原理**（L2-Plugin vs L2-Hybrid 详解 / State Ring Buffer / 四头富感知 / C++20 引擎）：**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**
- **Phase 2 云端训练与量化手册**（Colab L4 单阶段插件训练 / 三阶段 LoRA 微调 / 量化部署）：**[docs/PHASE2_L2_GUIDE.md](docs/PHASE2_L2_GUIDE.md)**
- **原生音频模态 v2.1.1 在线自蒸馏方案与实测记录**（GPU CTC 清洗 / 冻结 G1n KL 自蒸馏 / 短麦底噪与打断切话题清洗 / 检查点归档）：**[docs/NATIVE_AUDIO_V2_PLAN.md](docs/NATIVE_AUDIO_V2_PLAN.md)**
- **原生音频模态（Zero-ASR）基础管线与交接手册**（360h 数据集 / `NativeAudioAdapter` / C++20 Eigen3 对齐验证）：**[docs/NATIVE_AUDIO_HANDOVER.md](docs/NATIVE_AUDIO_HANDOVER.md)**
- **底层推理引擎与权重仓库**：**[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)**（默认 NVIDIA CUDA 发行后端） · **[rwkv_lightning_cuda](https://github.com/Alic-Li/rwkv_lightning_cuda)**（内置子模块，支持 AMD ROCm/HIP 及可选 CUDA 编译） · **[HuggingFace 权重](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**
- **开源协议**：本项目基于 **[Apache License 2.0](LICENSE)** 协议开源。
