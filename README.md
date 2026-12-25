# RWKV-Full-Duplex

[简体中文](README.md) | [English](README_EN.md)

[![Release](https://img.shields.io/github/v/release/Nice0o0/RWKV-Full-Duplex?include_prereleases&label=Releases)](https://github.com/Nice0o0/RWKV-Full-Duplex/releases)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Weights%20%26%2044MB%20Plugin-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)
[![Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%2B%20CUDA%2012.9-00599C)](https://github.com/Nice0o0/RWKV-Infer4CUDA)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

基于 **RWKV-7 ("Goose")** 与 **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** 的单卡消费级 GPU 实时全双工语音交互系统。

系统采用 **纯 C++20 零 Python 独立引擎** 与 **44 MB 热插拔 L2 控制插件**，通过浏览器原生 WebRTC（AEC/NS/AGC）实现低延迟双工通话：支持边听边说、实时附和识别、非人声防误打断、情绪共情感知，以及基于 Pinned CPU RAM State Ring Buffer 的 **1 ms 级无损上下文回滚**；同时提供**实验性零-ASR 原生音频输入模态（`Native Audio-In`）**，可通过 `52 MB` `NativeAudioAdapter` 将连续声学向量直接喂入 RWKV-7 2.9B 进行端到端语音对话。

> **开源权重仓库**：🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**  
> 包含 **`plugin_v1/`（44 MB 热插拔插件，挂接任意官方原版 RWKV-7 2.9B，零文本智力损失，默认推荐）**、**`native_audio_v2/`（推荐原生音频 v2.1.1：在线冻结 G1n KL 自蒸馏，`52 MB` 适配器 + `2.99 GiB` 量化整模型 + `90 MB` 独立 LoRA；旧版 `native_audio_v1/` 归档保留）**、**`local_bundle/`（SenseVoice 零 PyTorch 前端）**，以及开箱即用的 L2 LoRA 合并版 W8A16（`3.06 GB`）、BF16（`5.62 GB`）与独立 LoRA（`90 MB`）。完整文件清单见 **[部署与权重手册](docs/DEPLOYMENT_GUIDE.md)**。

---

## 核心架构与能力

- **纯 C++20 零 Python 引擎 & 多后端可切换 TTS**：静态链接未修改的上游 `RWKV-Infer4CUDA`（0 行改动），便携包内置 CUDA / cuBLAS / ONNX Runtime / `sherpa-onnx` / WebRTC 动态库；基于 `libdatachannel` + `libopus` 保留浏览器原生回声消除，默认优先使用纯 Apache-2.0 **本地离线神经网络 TTS**（**Matcha-icefall-zh-en** 41–113 ms 极速 CPU 合成，内置标点/英文缩写归一化与 Windows SEH 防护，未下载本地模型时自动优雅回退云端 **Edge-TTS**），同时支持 **Kokoro-v1.1-zh**（103 音色）与**平滑流式 Edge-TTS**（按需预热首声 **238 – 343 ms**，中/英/粤/日/韩路由），支持在 Web UI 顶栏通话前及通话中一键无感热切换。
- **44 MB 热插拔 L2 控制插件（`[L2-Plugin]`）**：100% 冻结官方 RWKV-7 2.9B 底座，仅通过 `34 MB` 富上下文投影器 + `10 MB` RWKV-7 State Tuning 初始状态（消融 `+12.9%`）+ `15 KB` 独立控制头（跳过 65536 词表 `lm_head`，单切片 GPU 仅 **8.8 – 9.1 ms**）实现原生轮次/抢话控制，支持跨官方底座零样本热插拔（`G1n` → `G1m` 零掉点）。
- **SenseVoice 四头富感知与抗误打断护盾**：单次 CPU INT8 前向零额外显存同步提取 `[lang, emotion, event, itn]`，自动过滤咳嗽/喷嚏/叹气/BGM/掌声误打断，将非中性情绪无感注入 RWKV-7 状态引导共情回复，并配合 240 ms 全状态 Pre-roll、跨轮衰减重复惩罚与跨线程状态互斥锁保障长会话稳定。
- **原生音频输入模态 v2.1.1（`[NativeAudio + L2-Plugin]`，Zero-ASR）**：提供 `13.65M` 参数（`52 MB`）纯 C++20 Eigen3 `NativeAudioAdapter`（CPU 仅 `14–18 ms`，与 PyTorch 数值对齐 `cos = 1.000000`），将 SenseVoice 4-Prompt 连续声学表征（8.33 Hz）直接注入 RWKV-7 2.9B `inputs_embeds`。v2.1.1 采用零额外显存在线冻结 G1n KL 自蒸馏 + 短麦底噪与双轮打断切话题清洗，实测 **`AISHELL-1` Test CER `0.86%`**、**`LibriSpeech` Val WER `6.48%`**、**短麦可靠度 `100%`（24/24）**、**打断切话题 `100%`（16/16）**、**纯文本 `text_iq_drift = -0.0561` 零退化**，并与 44 MB L2-Plugin 控场及 `< 1 ms` 回滚协同（生产通用对话亦可选零改动官方底座的默认 `L2-Plugin`）。
- **Zero-VRAM State Ring Buffer 毫秒回滚与 Web 控制台**：在 `cudaHostAlloc` 页锁定内存维护 64 槽位完整状态快照（Capture **0.81 ms** / Restore **0.84–1.05 ms**，逐比特无损），抢话时精准回滚至用户听达最后一字；Web 控制台默认跟随系统浅色/深色主题（支持手动切换），内置播放进度 1:1 同步的三态字幕、实时 **`RWKV 原始上下文` 查看器**，以及通话中可热切换的独立 **自带降噪（NS/AGC）** 与 **回声消除（AEC）** 原始音频采集开关。

### L2-Plugin 与 L2-Hybrid 架构对照图

两种 L2 模式均基于**单份 RWKV-7 2.9B W8A16 权重 + 两个显存仅 10.81 MB 的隔离状态**（`_l2_ctrl_state` 专职每 360 ms 听觉轮次/打断控制，`_state` 隔离承接本地 SenseVoice 四头 CTC 字幕与 `< 1 ms` 状态回滚）：

#### L2-Plugin 架构（44 MB 热插拔插件 + 100% 冻结官方原版 2.9B，默认推荐）

```mermaid
flowchart LR
    Mic["浏览器 WebRTC<br/>麦克风<br/>(AEC 16kHz)"] --> VAD["Silero VAD +<br/>近场门控 +<br/>PID Gate"]
    VAD -->|"360ms 滑动窗<br/>(1.80s 左窗口)"| SV["SenseVoiceSmall<br/>ONNX (CPU INT8)<br/>+ 4-Prompt"]
    SV -->|"6x512 声学帧 +<br/>[emo, event] 1024d"| Proj["Rich<br/>CausalProjector<br/>(34MB) -> 3x2560"]
    Proj -->|"3 步<br/>forward_embeds_hidden_f16<br/>(8.8-9.1ms)"| Ctrl["冻结官方 2.9B +<br/>10MB State Tuning<br/>(_l2_ctrl_state)"]
    Ctrl -->|"post-ln_out -><br/>15KB ctrl_head<br/>(3路 logits)"| Orch["DuplexOrchestrator<br/>全双工编排器"]
    VAD -->|"整句/增量<br/>语音缓冲"| Rich["同份 SenseVoice ONNX<br/>+ 4-Prompt + 25MB CTC<br/>字幕/语种/情绪护盾"]
    Rich --> Orch
    Orch -->|"同份官方 2.9B<br/>主对话状态 _state<br/>(0% 智力损失)"| Chat["RWKV-7 2.9B<br/>流式生成 +<br/>StateRingBuffer<br/>(0.8ms DMA)"]
    Chat -->|"多语种<br/>音色路由"| TTS["Edge-TTS / Matcha /<br/>Kokoro (本地离线)<br/>(ZH/EN/JA/KO/YUE)<br/>-> WebRTC 48kHz"]
    Ctrl -.->|"实质抢话 -> 1ms 精准回滚"| Chat
```

#### L2-Hybrid 架构（LoRA 合并版 L2 2.9B 词表控制头 + 双状态融合）

```mermaid
flowchart LR
    Mic["浏览器 WebRTC<br/>麦克风<br/>(AEC 16kHz)"] --> VAD["Silero VAD +<br/>近场门控 +<br/>PID Gate"]
    VAD -->|"360ms 滑动窗<br/>(1.80s 左窗口)"| SV["SenseVoiceSmall<br/>ONNX (CPU INT8)<br/>纯声学无 4-Prompt"]
    SV -->|"6x512<br/>纯声学帧"| Proj["CausalProjector<br/>(32MB) -><br/>3x2560"]
    Proj -->|"5 步 (a_start+3+a_end)<br/>forward_embeds_f16<br/>(~14ms)"| Ctrl["LoRA 合并版<br/>L2 2.9B 控制状态<br/>(_l2_ctrl_state)"]
    Ctrl -->|"LM Head 词表控制位<br/>(65532/65533/65534)<br/>+ 步进控制 Token"| Orch["DuplexOrchestrator<br/>全双工编排器"]
    VAD -->|"整句/增量<br/>语音缓冲"| Rich["同份 SenseVoice ONNX<br/>+ 4-Prompt + 25MB CTC<br/>字幕/语种/情绪护盾"]
    Rich --> Orch
    Orch -->|"同份合并版 2.9B<br/>主对话状态 _state<br/>(与音频流隔离)"| Chat["RWKV-7 2.9B<br/>流式生成 +<br/>StateRingBuffer<br/>(0.8ms DMA)"]
    Chat -->|"多语种<br/>音色路由"| TTS["Edge-TTS / Matcha /<br/>Kokoro (本地离线)<br/>(ZH/EN/JA/KO/YUE)<br/>-> WebRTC 48kHz"]
    Ctrl -.->|"实质抢话 -> 1ms 精准回滚"| Chat
```

| 核心差异 | **L2-Plugin（默认推荐）** | **L2-Hybrid（LoRA 合并版）** |
| :--- | :--- | :--- |
| **底座改动与智力影响** | **0 修改 / 0.00% 损失**（冻结官方原版 2.9B） | 合并 LoRA `r=32` + 尾部 6 个词表控制行 |
| **控制脑与输出头** | **10 MB State Tuning** + **15 KB `ctrl_head`**（跳过 `lm_head`，**8.8–9.1 ms**） | LoRA 权重 + 完整 65536 词表 `lm_head` 读控制位（**~14 ms**） |
| **音频投影输入** | `6×512` 声学帧 + **`[emo_vec, event_vec]` 1024d** 残差融合 | 仅 `6×512` 声学帧 |
| **跨版本热插拔 / 依赖** | **支持跨官方底座零掉点**（需自备官方 2.9B + 44 MB 插件） | 绑定底座，HF 直接提供 **3.06 GB 整模型**（支持切 `L2-Pure`） |

#### Native Audio-In + L2-Plugin 架构（零-ASR 连续音频向量直喂主对话）

```mermaid
flowchart LR
    Mic["浏览器 WebRTC<br/>麦克风<br/>(AEC 16kHz)"] --> VAD["Silero VAD +<br/>近场门控 +<br/>PID Gate"]
    VAD -->|"360ms 滑动窗"| CtrlSV["SenseVoiceSmall<br/>+ Rich Projector<br/>(34MB)"]
    CtrlSV -->|"3步 hidden -> 15KB<br/>ctrl_head (9ms)"| Ctrl["L2-Plugin<br/>控场状态<br/>(_l2_ctrl_state)"]
    VAD -->|"EOT / 打断整句"| UtSV["SenseVoiceSmall<br/>4-Prompt 编码<br/>[4+T, 512]"]
    UtSV -->|"连续声学向量"| Adp["NativeAudioAdapter<br/>(52MB Eigen3, ~15ms)<br/>-> [4+ceil(T/2), 2560]"]
    UtSV -.->|"零额外耗时复用<br/>仅作 UI 字幕与护盾"| Ctc["25MB CTC 字幕<br/>(不喂给 RWKV)"]
    Ctrl --> Orch["DuplexOrchestrator<br/>全双工编排器"]
    Adp -->|"forward_embeds_f16<br/>(零 ASR 直喂)"| Chat["RWKV-7 2.9B<br/>Native-Audio W8A16<br/>+ StateRingBuffer"]
    Orch <--> Chat
    Chat --> TTS["Edge-TTS / Matcha /<br/>Kokoro (本地离线)<br/>-> WebRTC 48kHz"]
    Ctrl -.->|"实质抢话 -> 1ms 精准回滚"| Chat
```

> 完整设计推导与消融细节见 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**；原生音频模态 v2.1.1 在线冻结 G1n KL 自蒸馏方案与实测见 **[docs/NATIVE_AUDIO_V2_PLAN.md](docs/NATIVE_AUDIO_V2_PLAN.md)**，早期 360h 特征管线与 C++20 对齐交接见 **[docs/NATIVE_AUDIO_HANDOVER.md](docs/NATIVE_AUDIO_HANDOVER.md)**。

---

## 快速开始

### 方式一：下载预编译包（推荐，零 Python / 零 CUDA Toolkit）

前往 **[GitHub Releases](https://github.com/Nice0o0/RWKV-Full-Duplex/releases)** 下载对应平台的便携压缩包（仅需 NVIDIA 显卡驱动，支持 RTX 20 至 RTX 50 系列）：
- **Windows x64**：`rwkv-duplex-win-x64.zip`
- **Linux x64**（glibc 2.35+）：`rwkv-duplex-linux-x64.tar.gz`

解压后 3 步启动：

```powershell
# 1. 下载 44 MB L2 控制插件与 SenseVoice 前端（国内网络可加 --hf-endpoint https://hf-mirror.com）
.\rwkv-duplex.exe --download-plugin

# 2. 下载默认本地离线 TTS 权重（Matcha 极速中英 ~95 MB，未下载时自动回退云端 Edge-TTS；另支持 kokoro / all）
.\rwkv-duplex.exe --download-tts matcha

# 3. 启动全双工服务（指向任意官方原版 RWKV-7 2.9B .rwkvq；默认优先 Matcha，可加 --tts matcha|kokoro|edge 或在网页顶栏实时切换）
.\rwkv-duplex.exe --model models\g1n-2.9b-w8a16.rwkvq

# 4. 浏览器打开 http://127.0.0.1:8765，点击「开始 WebRTC 通话」即可对话（状态栏可按需开关自带降噪 NS/AGC 与回声消除 AEC）
```

```bash
# Linux x64
tar -xzf rwkv-duplex-linux-x64.tar.gz && cd rwkv-duplex-linux-x64
./rwkv-duplex --download-plugin
./rwkv-duplex --download-tts matcha   # 可选：离线极速 TTS
./rwkv-duplex --model /path/to/g1n-2.9b-w8a16.rwkvq
```

### 方式二：Linux Docker 一键启动

```bash
# 将官方 RWKV-7 .rwkvq 放入 ./models 后启动零 Python CUDA Runtime 镜像
docker compose up --build
```

> - **无 GPU 预览**：运行 `rwkv-duplex --mock` 即可体验 WebRTC 界面、状态机与上下文查看器。
> - **自定义 YAML 配置 / 多模式切换 / 源码编译 / Python 开发版**：支持将模型放入 `models/` 零配置直跑，或复制 `configs/local.example.yaml` 为 `configs/local.yaml` 覆盖模型路径、提示词、采样参数与音色。完整说明请查看 **[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)**。

---

## 运行模式一览

| 模式 | 配置文件 | 运行时支持 | 所需权重 | 适用场景 |
| :--- | :--- | :---: | :--- | :--- |
| **L2-Plugin（默认）** | `configs/phase2_plugin.yaml` | C++20 / Python | 任意官方 2.9B + `plugin_v1/` (44 MB) + `SenseVoice` | **首选生产模式**：零智力损失、跨版本热插拔、富感知护盾 |
| **Native Audio-In（Zero-ASR）** | `configs/phase2_native_audio.yaml` | C++20 | Native-Audio 2.9B W8A16 + `native_audio_adapter.npz` (52 MB) + `plugin_v1/` | **原生音频直喂模式**：主模型零 ASR 文本输入、中英文语音直懂、协同 44 MB 控场 |
| **L2-Hybrid** | `configs/phase2_l2.yaml` | C++20 / Python | HF `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` (3.06 GB) + `local_bundle/` | 无需自备官方底座，直接用 HF 合并整权重 |
| **L2-Pure** | `configs/phase2_l2.yaml` (`pure_l2`) | Python | 同 `L2-Hybrid` | 无 ASR 端到端纯音频研究验证 |
| **Phase 1 工程基座** | `configs/default.yaml` | C++20 / Python | 任意官方 RWKV-7 1.5B / 2.9B | 无需 Phase 2 插件的轻量基线部署 |

> 四种模式的完整下载、放置与启动步骤见 **[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)**。

---

## 实测基准

测试平台：**RTX 5070 Ti Laptop GPU（12 GB, `sm_120`）**，本地零 PyTorch 推理；插件训练于 Colab L4（450 条 SmoothConv 双声道对话，35.6h 双视角，1200 步）。

### 1. 系统端到端性能

| 测试维度 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **权重显存 / 整卡占用** | **2,924 MiB / ~5.3 GB** | 含 GPU Embedding（320 MiB）与 10.81 MB/slot 状态 |
| **单 360 ms 时间片总延迟** | **101.0 – 101.8 ms** | CPU INT8 SenseVoice ~92 ms + GPU 8.8–9.1 ms（3.5× 实时余量） |
| **RWKV-7 2.9B 生成速度** | **4.61 – 6.82 ms/tok**（~150–217 tok/s） | `RWKV_CUDA_GRAPH=1` + 官方 `User:/Assistant:` 无污染状态格式 |
| **本地离线 TTS（Matcha / Kokoro）** | **Matcha 41 – 113 ms**（`RTF 0.033`, 0 VRAM） | 纯 Apache-2.0 `sherpa-onnx v2.0.4`；另支持 Kokoro-v1.1-zh（103 音色）与 Web UI 热切换 |
| **云端 Edge-TTS 首声延迟（TTFA）** | **238 – 343 ms**（热连接） | 按需异步预热 + 按标点平滑流式解码，句间 0 卡顿、0 重试 |
| **State Ring Buffer DMA** | **Capture 0.81–0.84 ms / Restore 0.84–1.05 ms** | 64 槽位 Pinned CPU RAM，回滚差值严格 `0.0` |
| **长静音记忆保持（`L_PID`）** | **10.8 s & 21.6 s 静音 100% 召回** | 冻结底座 `L2-Plugin` 文本推理零退化 |

### 2. L2-Plugin 盲测与跨版本迁移（`unseen_test_clip.wav`）

| 评测组合（官方原版底座，0 改动） | Overall Acc | Macro-F1 | `incomplete` | `ignore` | GPU 步耗 | 智力损失 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **C++20 引擎 + 官方 `g1n-2.9b` + 44 MB 插件** | **78.8%** (`189/240`) | **67.1%** | R 90.5% / F1 88.4% | R 91.4% / F1 83.7% | **9.11 ms** | **0.00%** |
| **Python 桥接 + 官方 `g1n-2.9b` + 44 MB 插件** | **77.1%** | **63.6%** | R 90.9% / F1 84.9% | R 89.9% / F1 86.4% | **8.83 ms** | **0.00%** |
| 消融：关闭 State Tuning（零初始状态） | 64.2% | 59.2% | — | — | 8.83 ms | 0.00% |
| **跨版本热插拔**：官方 `g1m-2.9b` + 同一插件 | **77.1%** | **63.6%** | R 90.9% / F1 84.9% | R 89.9% / F1 86.4% | **8.93 ms** | **0.00%** |

---

## 目录结构

```text
RWKV-Full-Duplex/
├── cpp/                     # 纯 C++20 零 Python 跨平台全双工服务器 (rwkv-duplex)
├── web/                     # 浏览器 WebRTC 实时通话界面、三态字幕与 RWKV 原始上下文查看器
├── configs/                 # phase2_plugin.yaml (默认) / phase2_native_audio.yaml / phase2_l2.yaml / default.yaml
├── assets/                  # 内置 RWKV World 词表 (rwkv_vocab_v20230424.txt)
├── scripts/                 # Windows/Linux 打包脚本、Colab 训练脚本、评测基准与配置工具
├── native/                  # Python 开发版使用的 C++/CUDA C ABI 桥接库
├── src/rwkv_duplex/         # Python 开发版运行时与 Colab 训练管线
├── docs/                    # 架构设计、部署配置手册与 Phase 2 训练指南（中/英）
├── .github/workflows/       # GitHub Actions Windows & Linux C++20 Release 自动构建
├── Dockerfile               # 多阶段零 Python Linux CUDA Runtime 镜像
└── docker-compose.yml       # Linux 一键 GPU Docker 启动配置
```

---

## 文档与协议

- **部署、权重与 YAML 配置手册**（HF 权重全览 / 四种模式启用 / YAML 覆盖 / 源码编译 / Python 开发版）：**[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)**
- **系统架构与 L2 实现原理**（L2-Plugin vs L2-Hybrid 详解 / State Ring Buffer / 四头富感知 / C++20 引擎）：**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**
- **Phase 2 云端训练与量化手册**（Colab L4 单阶段插件训练 / 三阶段 LoRA 微调 / 量化部署）：**[docs/PHASE2_L2_GUIDE.md](docs/PHASE2_L2_GUIDE.md)**
- **原生音频模态 v2.1.1 在线自蒸馏方案与实测记录**（GPU CTC 清洗 / 冻结 G1n KL 自蒸馏 / 短麦底噪与打断切话题清洗 / 检查点归档）：**[docs/NATIVE_AUDIO_V2_PLAN.md](docs/NATIVE_AUDIO_V2_PLAN.md)**
- **原生音频模态（Zero-ASR）基础管线与交接手册**（360h 数据集 / `NativeAudioAdapter` / C++20 Eigen3 对齐验证）：**[docs/NATIVE_AUDIO_HANDOVER.md](docs/NATIVE_AUDIO_HANDOVER.md)**
- **底层推理引擎与权重仓库**：**[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** · **[HuggingFace 权重](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**
- **开源协议**：本项目基于 **[Apache License 2.0](LICENSE)** 协议开源。
