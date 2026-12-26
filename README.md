# RWKV-Full-Duplex

[简体中文](README.md) | [English](README_EN.md)

[![Release](https://img.shields.io/github/v/release/Nice0o0/RWKV-Full-Duplex?include_prereleases&label=Releases)](https://github.com/Nice0o0/RWKV-Full-Duplex/releases)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Weights%20%26%20Plugins-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)
[![Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%2B%20CUDA%2012.9-00599C)](https://github.com/Nice0o0/RWKV-Infer4CUDA)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

基于 **RWKV-7 ("Goose")** 与 **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** 的单卡消费级 GPU 实时全双工语音交互系统。

系统采用 **纯 C++20 零 Python 独立引擎** 与 **44 MB 热插拔 L2 控制插件**，通过浏览器原生 WebRTC（AEC/NS/AGC）实现低延迟双工通话：支持边听边说、实时附和识别、非人声防误打断、情绪共情感知，以及基于 Pinned CPU RAM State Ring Buffer 的 **1 ms 级无损上下文回滚**；同时提供**实验性零-ASR 原生音频输入模态（`Native Audio-In`）**，可通过 `52 MB` `NativeAudioAdapter` 将连续声学向量直接喂入 RWKV-7 2.9B 进行端到端语音对话。

> **开源权重仓库**：🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**  
> 包含 **`plugin_v1/`（44 MB 热插拔插件，挂接任意未修改的官方 RWKV-7 2.9B，默认推荐）**、**`native_audio_v2/`（推荐原生音频 v2.1.1：在线冻结 G1n KL 自蒸馏，`52 MB` 适配器 + `2.99 GiB` 量化整模型 + `90 MB` 独立 LoRA；旧版 `native_audio_v1/` 归档保留）**、**`local_bundle/`（SenseVoice 零 PyTorch 前端）**，以及开箱即用的 L2 LoRA 合并版 W8A16（`3.06 GB`）、BF16（`5.62 GB`）与独立 LoRA（`90 MB`）。完整文件清单见 **[部署与权重手册](docs/DEPLOYMENT_GUIDE.md)**。

---

## 核心架构与能力

- **纯 C++20 零 Python 引擎**：静态链接未修改的上游 `RWKV-Infer4CUDA`（0 行改动），便携包内置 CUDA / cuBLAS / ONNX Runtime / `sherpa-onnx` / WebRTC 依赖，仅需 NVIDIA 驱动（RTX 20–50，显存约 5.0–5.3 GB）解压即跑。
- **44 MB 热插拔全双工控场（`L2-Plugin`，默认）**：不修改官方 RWKV-7 2.9B 权重，每 360 ms 切片经 `34 MB` 富上下文投影器（融合 `[emo_vec, event_vec]` 1024d 隐向量）+ `10 MB` State Tuning + `15 KB` 控制头完成单次 3-token 轮次/抢话控场（GPU **8.8–9.1 ms**，实测可跨 `G1n` / `G1m` 直接迁移），并结合独立整句/抢话缓冲的 SenseVoice 4-Prompt CTC 前向（一次编码产出文本与 `[lang, emotion, event, itn]` 四头标签）实现咳嗽/BGM 防误打断、附和过滤与情绪共情提示注入。
- **零-ASR 原生音频输入 v2.1.1（`Native Audio-In`）**：通过 `52 MB` 纯 C++20 Eigen3 `NativeAudioAdapter`（CPU `14–18 ms`，对齐 PyTorch `cos = 1.000000`）将连续声学向量直接喂入 RWKV-7 `inputs_embeds`。经在线冻结 G1n KL 自蒸馏与短麦/打断切话题清洗，实测 **`AISHELL CER 0.86%`**、**`LibriSpeech` Val WER `6.48%`**、**短麦（24/24）与切话题（16/16）`100%`**，纯文本验证集 loss 为 `0.6434`（同集冻结原版为 `0.6994`）。
- **1 ms 无损回滚与多后端热切换 TTS**：在 Pinned CPU RAM 维护 64 槽位 State Ring Buffer（单槽 `10.81 MiB` 含状态/logits/惩罚表，同步 DMA Capture **0.81 ms** / Restore **0.84 ms**），按 TTS 分句粒度存档并结合浏览器 100 ms `pc.getStats()` 抖动缓冲上报校准回滚；默认优先本地离线 **Matcha-zh-en**（41–113 ms，缺失模型自动回退 **Edge-TTS**），支持与 **Kokoro-v1.1-zh**（103 音色）及 **Edge-TTS** 通话中一键热切换。
- **实时 WebRTC 控制台**：支持跟随系统的浅色/深色主题、中英文界面一键切换、播放进度 1:1 同步三态字幕、实时 `RWKV 原始上下文` 查看器，以及通话中可热切换的独立 **自带降噪（NS/AGC）** 与 **回声消除（AEC）** 原始音频开关。

### 系统总架构

单份 RWKV-7 2.9B W8A16 权重在独占 GPU Actor 线程上维护两路隔离递归状态（纯 RWKV-7 FP16 隐状态为 **10.31 MiB**，打包 logits 与采样器惩罚表后每快照槽 **10.81 MiB**；`L2-Plugin` 模式下另在 GPU 常驻一份只读 `l2_ctrl_init_state_` 用于每轮 D2D 重置）：

```mermaid
flowchart TB
    Mic["浏览器 WebRTC 音频轨<br/>48 kHz Opus · 可热切 NS/AGC 与 AEC"] -->|"libopus 解码 + 重采样<br/>16 kHz / 20ms PCM"| VAD["Silero VAD + 近场 RMS 门控<br/>+ PID 静音冻结 + 240ms Pre-roll"]

    VAD -->|"360ms 滑动窗<br/>(1.8s 历史窗口)"| CtrlEnc["SenseVoiceSmall CPU INT8 (4-Prompt)<br/>提取 [emo_vec, event_vec] + 34MB Projector -> 3x2560"]
    CtrlEnc -->|"GPU: forward_embeds_hidden_f16<br/>(1 次前向 3 步 · 8.8–9.1 ms)"| CtrlBrain["隔离控制态 l2_ctrl_state_ (10.31 MiB)<br/>10MB State Tuning + 15KB ctrl_head"]
    CtrlBrain -->|"3 路 logits (Incomplete / Ignore / Response)<br/>+ 抢话复核 (CTC + 附和/关键词仲裁)"| Orch["DuplexOrchestrator<br/>FSM + 附和 / 非人声护盾 + 抢话确认"]

    VAD -->|"整句 / 抢话缓冲 (16 kHz)"| UttEnc["SenseVoiceSmall 4-Prompt ONNX<br/>共享特征 enc_full [4+T, 512]"]
    UttEnc -->|"默认 L2-Plugin"| CtcPath["25MB SenseVoiceCtcDecoder<br/>字幕 + 语种 / 情绪 / 非人声护盾"]
    UttEnc -->|"Native Audio-In v2.1.1"| AdpPath["52MB NativeAudioAdapter (Eigen3)<br/>[4+ceil(T/2), 2560] 连续声学向量<br/>(同份 CTC 仅作字幕与护盾)"]

    CtcPath --> Orch
    AdpPath --> Orch

    Orch -->|"文本 prefill 或<br/>forward_embeds_f16"| Chat["RWKV-7 2.9B 主对话态 state_ (10.31 MiB)<br/>流式解码 + StreamingTextChunker 分句"]
    Chat -->|"每句同步 DMA capture (0.81 ms)"| Ring["StateRingManager<br/>64 槽位 Pinned CPU RAM 快照环 (10.81 MiB/槽)"]
    Chat -->|"PrefetchSlot 分句流"| TTS["热切换 TTS: Matcha (默认) / Kokoro / Edge-TTS<br/>24kHz PCM -> WebRtcAudioOutputSink (48kHz Opus)"]
    TTS -.->|"bind_audio_pts(start, end)<br/>+ 客户端抖动缓冲 playback_ack"| Ring
    Orch -.->|"确认实质抢话 -> FLUSH_AUDIO<br/>rollback_to_pts(played_ms) (~0.84 ms)"| Ring
    Ring -.->|"DMA 恢复快照至 state_"| Chat
```

### 三种 L2 方案对比

| 对比维度 | **L2-Plugin（默认推荐）** | **Native Audio-In v2.1.1（Zero-ASR）** | **L2-Hybrid（合并 LoRA 整权重）** |
| :--- | :--- | :--- | :--- |
| **底座权重** | 官方原版 2.9B（权重只读不改动） | v2.1.1 在线 KL 自蒸馏 LoRA 合并整模型 | 合并 LoRA `r=32` + 尾部词表控制位 |
| **主对话听觉输入** | SenseVoice 四头 CTC + 情绪/事件护盾 | `52 MB` `NativeAudioAdapter` 连续声学向量直喂 | SenseVoice 四头 CTC（可切换 `L2-Pure` 研究） |
| **全双工控制脑** | `44 MB` 插件（1 次前向 3 步嵌入 → `d_hidden_out` + `15 KB ctrl_head`，GPU **~9 ms**） | 复用同一 `44 MB` `L2-Plugin` 控场（GPU **~9 ms**） | LoRA + 词表控制位（5 步嵌入 + 1 步控制 token 解码，2 次前向共 6 步，GPU **~14 ms**） |
| **适用场景** | **通用生产首选**：完整保留官方原版底座行为、跨版本热插拔 | 端到端零-ASR 语音对话体验（`AISHELL 0.86%`） | 无需自备官方底座的 HF 整权重包 |

> 完整分层拓扑、状态机与消融实验见 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**；原生音频 v2.1.1 在线自蒸馏方案与实测见 **[docs/NATIVE_AUDIO_V2_PLAN.md](docs/NATIVE_AUDIO_V2_PLAN.md)**，早期 360h 管线交接见 **[docs/NATIVE_AUDIO_HANDOVER.md](docs/NATIVE_AUDIO_HANDOVER.md)**。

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

# 2. 下载默认本地离线 TTS 权重（Matcha-zh-en + Vocos ~125 MB，未下载时自动回退云端 Edge-TTS；另支持 kokoro ~168 MB / all）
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
| **L2-Plugin（默认）** | `configs/phase2_plugin.yaml` | C++20 / Python | 任意官方 2.9B + `plugin_v1/` (44 MB) + `SenseVoice` | **首选生产模式**：不修改官方底座、跨版本热插拔、富感知护盾 |
| **Native Audio-In（Zero-ASR）** | `configs/phase2_native_audio.yaml` | C++20 | Native-Audio 2.9B W8A16 + `native_audio_adapter.npz` (52 MB) + `plugin_v1/` | **原生音频直喂模式**：主模型零 ASR 文本输入、中英文语音直懂、协同 44 MB 控场 |
| **L2-Hybrid** | `configs/phase2_l2.yaml` | C++20 / Python | HF `rwkv7-g1n-2.9b-l2-w8a16.rwkvq` (3.06 GB) + `local_bundle/` | 无需自备官方底座，直接用 HF 合并整权重 |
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

### 2. L2-Plugin 盲测与跨版本迁移（`unseen_test_clip.wav`）

| 评测组合（官方原版底座，未修改权重） | Overall Acc | Macro-F1 | `incomplete` | `ignore` | GPU 步耗 |
| :--- | ---: | ---: | ---: | ---: | ---: |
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
