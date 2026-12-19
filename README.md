# RWKV-Full-Duplex

[简体中文](README.md) | [English](README_EN.md)

基于 **RWKV-7 ("Goose")** 与 **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)** 的单卡消费级 GPU 实时全双工语音交互系统（**全新纯 C++20 零 Python 独立可执行程序** + 浏览器 WebRTC 原生 AEC + **44 MB 热插拔 L2 控制插件 / L2-Hybrid 双状态融合** + **SenseVoice 四头富感知情绪/事件/语种路由**）。

> **预训练权重与 44 MB 热插拔插件已开源至 HuggingFace**：🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**  
> 包含全新 **`plugin_v1/`（仅 44 MB，直接热插拔到任意官方原版 RWKV-7 2.9B `.rwkvq`，0 底座改动、0 文本智力损失）**，以及合并版 W8A16 `.rwkvq`、BF16 `.pth`、独立 LoRA `l2_delta.npz` 与完整零 PyTorch `local_bundle/` 音频前端。

---

## 核心特性

- **全新 · 纯 C++20 零 Python 跨平台独立引擎（`cpp/` -> `rwkv-duplex.exe` / `rwkv-duplex`，`cpp20` 分支）**
  - **终端用户彻底告别 Python / PyTorch / CUDA Toolkit / pip / Conda**：仅需一块带官方驱动的 NVIDIA 显卡，解压即跑（内置所有 CUDA/cuBLAS/ONNX Runtime/WebRTC 运行时动态库；已通过清空 `PATH=C:\Windows\System32;C:\Windows` 隔离实测）。
  - **100% 保留浏览器 WebRTC 原生 AEC / NS / AGC**：基于 `libdatachannel` + `libopus` + `cpp-httplib` 实现完整双工 48kHz Opus 音频轨（含 1ms 高精度定时器、连续跨块防补零帧队列、Clash/VPN `198.18.0.0/15` ICE 候选过滤与有状态 15-tap FIR `Resampler48To16`）。
  - **内置纯 C++20 保活长连接流式 Edge-TTS 与零 Python 模型下载器**：内置 `Sec-MS-GEC v2`（CS64 + 盐值 SHA-256）+ OpenSSL 保活 WSS 长连接 + 后台异步预热（`warmup_async()`）+ `dr_mp3` 浮点流式解码，热连接首声延迟低至 **`272 – 372 ms`**、句间零停顿；按回复文本脚本自动路由 ZH/EN/YUE/JA/KO 音色；一条 `rwkv-duplex --download-plugin` 零 Python 断点续传拉取 44 MB 插件与 SenseVoice 前端。
  - **全双工对话鲁棒性增强**：240 ms 全状态持续 Pre-roll（防首字吞音）、短语音防日语误判复核、800 ms 硬静音判停兜底、跨轮衰减重复惩罚（`decay_sampler` 防多轮复读吸引子）、**1:1 跟随真实播放进度的卡拉 OK 级白/蓝字幕同步**，以及前端实时联动回滚的 **`RWKV 原始上下文` 查看器**（直观查看 `System / User / Assistant / [情绪:...]` 原文与大窗复制）。
  - **直接静态链接上游 `RWKV-Infer4CUDA`**（上游仓库 **0 行修改**，同步上游零冲突），完整兼容已有 Hugging Face 权重（`.rwkvq` / `.pth` / `.onnx` / `.npz` 零重新导出）。
- **全新 · 44 MB 热插拔 L2 控制插件（`[L2-Plugin]`，推荐默认）**
  - **100% 冻结官方 RWKV-7 2.9B 底座**（零 LoRA、零词表改动、零 `.pth` 合并、零上游 `RWKV-Infer4CUDA` 代码修改），仅通过外挂 **`44.06 MB`** 轻量插件即可为任意官方 RWKV-7 2.9B 赋予原生全双工轮次/打断控制能力：
    1. `audio_projector.npz`（`34.04 MB`）：因果卷积 + SenseVoice `[emo_vec, event_vec]` `1024d` 情绪/事件隐向量残差融合；
    2. `ctrl_init_state.pth`（`10.01 MB` BF16）：**RWKV-7 State Tuning** 初始隐状态（实测消融带来 **`+12.9%`** 真实盲测绝对提升，`FLA` ↔ `RWKV-Infer4CUDA` 数值一致性 **`cos = 0.99994`**）；
    3. `ctrl_head.npz`（**`15 KB`**）：直接读取 post-`ln_out` 隐状态（`d_hidden_out`）输出 3 路控制 logits，GPU 单切片步耗降至 **`8.83 ms`**（提速近 2×）。
  - **跨版本零样本热插拔验证**：在 `G1n` 上训练的 44 MB 插件直接挂接到从未见过的官方旧版 **`g1m-2.9b-w8a16.rwkvq`** 上，盲测精度 **`77.1% / 63.6%` 完全零掉点**，未来升级 `G1o / G1p` 官方底座无需重训！
- **全新 · SenseVoice 四头富感知（零额外推理耗时）**
  - 单次本地 `SenseVoiceSmall` ONNX + CTC 前向零成本同步提取 `[lang, emotion, event, itn]` 四个富信息头：
    - **非人声防误打断护盾**：自动过滤咳嗽 `<|Cough|>`、打喷嚏 `<|Sneeze|>`、叹气 `<|Breath|>`、背景音乐 `<|BGM|>`、掌声 `<|Applause|>` 与纯笑声 `<|Laughter|>`；
    - **无感共情提示注入**：非中性情绪与事件（如 `[情绪:生气]`、`[情绪:开心]`、`[笑声]`、`[哭泣]`）仅注入 RWKV-7 隐藏状态引导共情回复，前端对话气泡保持干净原文；
    - **多语种自动音色切换**：根据 `lang` 头自动在中文 / 英文 / 粤语 / 日语 / 韩语 `Edge-TTS` 音色间无缝切换。
- **原生 C++/CUDA 推理桥接（`native/rwkv_duplex_bridge.dll` / `.so`）**
  - 通过 C ABI 直连 `RWKV-Infer4CUDA`（上游仓库 **0 行修改**），原生支持 **W8A16 `.rwkvq`**（2.9B 权重仅占 **2.92 GB VRAM**）、`RWKV_CUDA_GRAPH=1`、State Tuning `.pth` 加载与 `forward_embeds_hidden_f16` 隐状态导出。
  - 本地推理端 **零 PyTorch 依赖**，单卡 RTX 5070 Ti Laptop GPU（12 GB VRAM）整卡显存仅 **~5.3 GB**。
- **Zero-VRAM Pinned CPU RAM State Ring Buffer & 播放时间轴精准回滚**
  - `cudaHostAlloc` 页锁定内存保存 64 槽位完整 RWKV-7 状态快照（`10.81 MB/slot`，显存零额外占用），Capture **0.82 ms** / Restore **0.89–1.06 ms**，逐比特无损（`max_abs_diff == 0.0`），打断时原子回滚至“用户实际听达的最后一字”。
- **双重 PID 静音状态保护（工程冻结门控 + 训练侧 `L_PID` 正则）**
  - 工程侧 `PIDSilenceGate` 在静音期冻结 `S_t = S_{t-1}` 并保留 160 ms Pre-roll；训练侧 `L_PID` 正则确保连续 **21.6 秒（60 切片）** 静音后随机验证码依然 **100% 精准召回**。
- **浏览器 WebRTC 实时调试控制台（`web/`）**
  - 强制开启浏览器原生 AEC/NS/AGC，内置 FSM 状态机、PID 冻结开关、近场抗旁人门限滑块、播放时间轴 1:1 同步的 Committed / Speculative / Rolled-Back 三态字幕、**`RWKV 原始上下文` 实时查看器（随回滚同步截断 + 全屏放大 + 一键复制）**、一键附和/打断测试与实时延迟/显存遥测。

---

## 四种运行模式对比

| 模式 | 配置方式 | 底座要求 | 感知与仲裁方式 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 2 L2-Plugin**（强烈推荐） | `configs/phase2_plugin.yaml` | **任意官方原版 RWKV-7 2.9B `.rwkvq`**（0 修改） | 44 MB 热插拔插件（富上下文 Projector + 10 MB State Tuning + 15 KB `ctrl_head`，`8.83 ms`）+ 本地 SenseVoice CTC 四头富感知 | **首选生产模式**：0 智力损失、跨版本热插拔、情绪/防咳嗽护盾、完整 2.9B 对话能力 |
| **Phase 2 L2-Hybrid** | `configs/phase2_l2.yaml` (`phase2_mode: "hybrid"`) | LoRA 合并版 L2 2.9B `.rwkvq` | L2 词表控制头（`_l2_ctrl_state`）+ 本地离线 `SenseVoiceSmall` CTC 转写 | 已下载合并版 L2 权重时的双状态融合模式 |
| **Phase 2 L2-Pure** | `configs/phase2_l2.yaml` (`phase2_mode: "pure_l2"`) | LoRA 合并版 L2 2.9B `.rwkvq` | 360ms 原始音频 → SenseVoice ONNX + Projector → RWKV-7 单流直通（零 ASR） | 纯端到端 L2 研究验证与大规模音频-语义对齐验收 |
| **Phase 1 工程基座** | `configs/default.yaml` (`phase: 1`) | 任意官方 RWKV-7 1.5B / 2.9B | Silero VAD + 流式 Zipformer / 浏览器 ASR + 轻量仲裁器 | 无 Phase 2 音频包时的轻量基线部署 |

### L2-Plugin 热插拔实时数据流

```mermaid
flowchart LR
    Mic["浏览器 WebRTC 麦克风 (AEC 16kHz)"] --> VAD["Silero VAD + 近场门控 + PID Gate"]
    VAD -->|"360ms 切片 (1.80s 左窗口)"| SV["SenseVoiceSmall ONNX (CPU INT8)"]
    SV -->|"6x512 声学帧 + [emo, event] 1024d"| Proj["NumPy CausalProjector (34MB) -> 3x2560"]
    Proj -->|"3 步 forward_embeds_hidden_f16 (8.8ms)"| Ctrl["冻结官方 2.9B + 10MB State Tuning (_l2_ctrl_state)"]
    Ctrl -->|"post-ln_out -> 15KB ctrl_head"| Orch["DuplexOrchestrator 全双工编排器"]
    SV -->|"4-Prompt + 25MB NumPy CTC"| Rich["字幕 + 语种 + 情绪/事件护盾 (70-145ms)"]
    Rich --> Orch
    Orch -->|"同份官方 2.9B 主对话状态 _state (0% 智力损失)"| Chat["RWKV-7 2.9B 流式生成 + StateRingBuffer (0.8ms DMA)"]
    Chat -->|"多语种音色路由"| TTS["Kokoro / Edge-TTS (ZH/EN/JA/KO/YUE) -> WebRTC 48kHz"]
    Ctrl -.->|"实质抢话 -> 1ms 精准回滚"| Chat
```

---

## 实测基准（RTX 5070 Ti Laptop 12 GB + Colab L4 训练）

### 1. 热插拔 L2-Plugin 盲测 & 跨版本零样本迁移（`unseen_test_clip.wav`，零 PyTorch）

训练：Colab L4 单阶段冻结 2.9B 底座，450 条 SmoothConv 双声道对话（双视角 `35.6h` / `340,524` 切片，`1200` 步，`~6.98 CU`）。

| 评测组合（全部为官方原版底座，0 改动） | Overall Acc | Macro-F1 | `incomplete` (说话/打断) | `ignore` (静音/附和过滤) | GPU 单切片步耗 | 文本智力损失 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **纯 C++20 零 Python（AVX2 + 官方 `g1n-2.9b-w8a16.rwkvq` + 44MB 插件）** | **78.8%** (`189/240`) | **67.1%** | **R 90.5% / F1 88.4%** | **R 91.4% / F1 83.7%** | **`9.11 ms`** (`fe 92.7ms`) | **0.00%** |
| **Python + C Bridge（官方 `g1n-2.9b-w8a16.rwkvq` + 44MB 插件）** | **77.1%** | **63.6%** | **R 90.9% / F1 84.9%** | **R 89.9% / F1 86.4%** | **`8.83 ms`** | **0.00%** |
| 消融：同一插件 **关闭 State Tuning（零初始状态）** | 64.2% | 59.2% | — | — | `8.83 ms` | 0.00% |
| **零样本跨版本热插拔**：官方旧版 **`g1m-2.9b-w8a16.rwkvq`** + 同一 44MB 插件 | **77.1%** | **63.6%** | **R 90.9% / F1 84.9%** | **R 89.9% / F1 86.4%** | **`8.93 ms`** | **0.00%** |

> 端到端数值对齐验证：Colab BF16 `FLA` 与本地 RTX 5070 Ti W8A16 `RWKV-Infer4CUDA` 加载 `ctrl_init_state.pth` 后的隐状态余弦相似度达 **`0.99988 – 0.99994`**，多轮实时通话与 `1.4 ms` 抢话回滚全部一次通过。

### 2. 三阶段 LoRA L2 合并版基线（Colab L4, SmoothConv 39.32h 双视角）

| 阶段 / 版本 | 训练数据 | Val CE Loss | `<\|incomplete\|>` | `<\|ignore\|>` | `<\|response\|>` | `<\|interrupted\|>` | 3 分类总准确率 |
| :--- | :--- |---:|---:|---:|---:|---:|---:|
| Full Stage 2.1（冻结主干 300 步） | 39.32h | 2.3048 | 92.5% | 88.0% | 50.9% | 86.7% | 86.1% |
| Full Stage 2.2（LoRA `r=32`, 600 步） | 39.32h | 1.6078 | 96.8% | 89.5% | 67.9% | 88.0% | 90.4% |
| **Full Stage 2.3（+ `L_PID`, 300 步）** | 39.32h | **1.5580** | **96.7%** | **88.9%** | **70.1%** | **82.7%** | **90.3%** |

### 3. 本地 RTX 5070 Ti（12 GB, `sm_120`）通用系统性能指标（零 PyTorch）

| 测试维度 | 实测指标 | 说明 |
| :--- | :--- | :--- |
| **模型权重显存 / 整卡占用** | **2,924 MiB 权重 / ~5.3 GB 整卡** | 含 GPU Emb（320 MiB）与 10.8 MB/slot 状态 |
| **单 360ms 时间片总延迟** | **101.0 ms（L2-Plugin）/ 100–103 ms（L2-Hybrid）** | CPU INT8 SenseVoice `~92 ms` + GPU **`8.83 ms`**（**3.5× 实时余量**） |
| **本地 SenseVoice 四头富感知 + CTC** | **70 – 145 ms（CPU）** | 同步产出字幕 + 语种 + 情绪 + 声学事件，0 MB 额外 VRAM |
| **纯 C++20 保活 WSS Edge-TTS 首声延迟（TTFA）** | **`272 – 372 ms`（热连接）** | 后台 `warmup_async()` 预热，连续 6 句 100% 零丢句、句间零卡顿 |
| **RWKV-7 2.9B 实时生成速度（C++20）** | **`5.46 – 6.82 ms/tok`（~150–183 tok/s）** | `RWKV_CUDA_GRAPH=1` + 跨轮衰减重复惩罚防复读 |
| **State Ring Buffer Capture / Restore** | **0.81–0.84 ms / 0.84–1.05 ms** | 64 槽位 Pinned CPU RAM，回滚 logits 差值严格 `0.0` |
| **`L_PID` 长静音记忆保持** | **10.8s & 21.6s 静音均 100% 召回 `936418`** | `L2-Plugin` 底座完全冻结，文本智力零退化 |

---

## 目录结构

```text
RWKV-Full-Duplex/
├── assets/
│   └── rwkv_vocab_v20230424.txt      # 内置 RWKV World 词表（开箱即用）
├── configs/
│   ├── phase2_plugin.yaml            # ★ Phase 2 44MB 热插拔插件便携配置（推荐，适配任意官方 2.9B）
│   ├── phase2_l2.yaml                # Phase 2 LoRA 合并版 L2-Hybrid / L2-Pure 便携配置
│   ├── default.yaml                  # Phase 1 通用便携配置（支持 ${ENV:-default}）
│   └── local.example.yaml            # 本机私有路径覆盖模板（复制为 local.yaml，gitignored）
├── cpp/                              # ★ 纯 C++20 零 Python 跨平台全双工服务器（rwkv-duplex.exe / rwkv-duplex）
│   ├── CMakeLists.txt                # 静态链接上游 RWKV-Infer4CUDA（0 修改）+ ORT + Eigen3 + libdatachannel + libopus
│   └── src/
│       ├── audio/                    # npz_reader / kaldi_lfr / resampler / sensevoice_frontend (4头CTC+富投影) / silero_vad
│       ├── config/                   # app_config (yaml-cpp) / downloader (零 Python 断点续传 HTTPS 下载器)
│       ├── duplex/                   # fsm / pid_gate / text_chunker / arbitrator / control_head / state_ring_manager / orchestrator
│       ├── rwkv/                     # rwkv_engine (直连 ModelBackend + Pinned RAM RingPool)
│       ├── speech/                   # edge_tts (纯 C++ Sec-MS-GEC v2 + OpenSSL WSS + dr_mp3 流式解码)
│       ├── server/                   # webrtc_session (libdatachannel + libopus) / http_server (cpp-httplib)
│       └── main.cpp                  # 零 Python CLI（--download-plugin / --model / --mock / --host / --port）
├── Dockerfile                        # 多阶段零 Python Linux CUDA Runtime 镜像（仅 ~400 MB）
├── docker-compose.yml                # Linux 一键 GPU Docker 启动（host 网络低延迟 WebRTC）
├── docs/
│   ├── ARCHITECTURE.md / _EN.md      # 系统架构设计、富感知护盾、热插拔插件原理与真卡基线（中/英）
│   └── PHASE2_L2_GUIDE.md / _EN.md   # 热插拔插件训练 / LoRA 三阶段微调 / 量化与本地部署手册（中/英）
├── native/                           # 链接 RWKV-Infer4CUDA 的 C++/CUDA 动态库（上游 0 修改）
│   ├── CMakeLists.txt
│   ├── rwkv_duplex_bridge.h          # 暴露 forward_embeds_hidden_host_f16 / load_state_pth 等 C ABI
│   └── rwkv_duplex_bridge.cpp
├── scripts/
│   ├── setup.py                      # 跨平台配置向导、环境体检（--check）与 HF 一键拉取（支持 plugin/w8a16/lora/fp16）
│   ├── run_server.ps1 / run_server.sh# Windows / Linux 一键启动脚本
│   ├── colab_l2_plugin_job.py        # ★ Colab L4 单阶段 44MB 热插拔插件训练脚本（State Tuning + 富上下文）
│   ├── eval_l2_plugin_local.py       # ★ 本地 RTX GPU 插件盲测、State Tuning 消融与跨版本热插拔评测
│   ├── colab_l2_job.py               # Colab L4/A100 三阶段 LoRA L2 训练脚本
│   ├── merge_l2_delta_to_pth.py      # 零 PyTorch Memmap 合并 LoRA Delta 至 BlinkDL .pth
│   ├── extract_sensevoice_ctc.py     # HTTP Range 零 PyTorch 提取 SenseVoiceSmall 25MB CTC 头
│   ├── download_speech_models.py     # 可选下载 Silero VAD / Sherpa Zipformer / Kokoro TTS
│   ├── test_l2_local_gpu.py          # 本地 GPU 360ms 延迟与 L_PID 静音召回基准
│   ├── eval_l2_local_gt.py           # LoRA 合并版未见双声道 Ground-Truth 控制准确率评测
│   └── test_hybrid_l2_e2e.py         # L2-Hybrid 真实语音多轮对话端到端验证
├── src/rwkv_duplex/
│   ├── config.py                     # 便携 Pydantic 配置、环境变量展开与模型自动发现
│   ├── core/                         # NativeRWKVBackend / L2TimeSliceEngine / NumpyControlHead / StateRingBuffer / PIDGate / Orchestrator
│   ├── perception/                   # Silero VAD / Sherpa ASR / KaldiLfr + ONNX SenseVoice + Rich Projector + 四头 CTC 解码器
│   ├── protocol/                     # TimeSlice 协议 (360ms) & DataChannel 事件
│   ├── speech/                       # StreamingTextChunker / Kokoro / 多语种 Edge-TTS / ToneTestTTS
│   ├── server/                       # FastAPI 信令 + aiortc WebRTC 会话与插件自动发现
│   └── training/                     # SmoothConv 富上下文预处理 / CausalAudioProjector / L_PID / train_l2_plugin / train_l2
├── tests/                            # 35 项单元测试 + GPU 真卡基准测试（全部通过）
├── web/                              # 浏览器 WebRTC 实时通话与遥测调试控制台
└── pyproject.toml
```

---

## 开箱即用：方式一 · 纯 C++20 零 Python 部署（最推荐，Windows & Linux）

> **终端用户无需安装 Python、PyTorch、CUDA Toolkit 或 Visual Studio**，只需已安装 NVIDIA 显卡驱动。

### 1. 直接使用绿色便携包 / Docker（终端用户）

- **Windows 便携包**（或本地运行 `.\scripts\package_cpp_win.ps1 -Zip` 打包）：
  ```powershell
  # 1. 下载 44 MB L2-Plugin 插件与 SenseVoice ONNX（零 Python，国内可加 --hf-endpoint https://hf-mirror.com）
  .\rwkv-duplex.exe --download-plugin

  # 2. 启动全双工 WebRTC 服务（指向任意官方原版 RWKV-7 2.9B .rwkvq）
  .\rwkv-duplex.exe --model D:\models\g1n-2.9b-w8a16.rwkvq
  # 或双击 start_duplex.bat，随后用 Chrome / Edge 打开 http://127.0.0.1:8765 即可语音通话！

  # （无 GPU 时可加 --mock 先预览 WebRTC 界面与全双工状态机）
  .\rwkv-duplex.exe --mock
  ```
- **Linux Docker 一键启动（零 Python CUDA Runtime 镜像）**：
  ```bash
  docker compose up --build
  # 打开 http://127.0.0.1:8765（模型放入 ./models，插件放入 ./checkpoints）
  ```

### 2. 从源码编译纯 C++20 引擎（开发者）

仅需先克隆未修改的上游 [RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)（0 行改动）与预编译 [ONNX Runtime C++ SDK](https://github.com/microsoft/onnxruntime/releases)：

```powershell
# Windows (Visual Studio 2022 + vcpkg: eigen3, libdatachannel[core,srtp,ws], opus, nlohmann-json, yaml-cpp, openssl, zlib)
cmake -S cpp -B cpp/build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_TOOLCHAIN_FILE=G:/vcpkg/scripts/buildsystems/vcpkg.cmake `
  -DRWKV_INFER_ROOT=G:/RWKV-Infra/RWKV-Infer4CUDA `
  -DONNXRUNTIME_ROOT=G:/RWKV-Infra/deps/onnxruntime-win-x64-1.20.1
cmake --build cpp/build --config Release --target rwkv-duplex -j 8

# 一键打包免依赖 Windows 绿色便携包（内置 cudart/cublas/onnxruntime/datachannel/opus 全部 DLL）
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

## 方式二 · Python 开发版与 Colab 训练环境（可选）

> **只想先看 WebRTC 界面和全双工状态机（无需 GPU / 无需模型）？**
> 安装依赖后直接运行 `python -m rwkv_duplex.server.app --mock`，打开 `http://127.0.0.1:8765` 即可体验。

### 第 1 步：克隆仓库并安装 Python 依赖（本地零 PyTorch）

```bash
git clone https://github.com/Nice0o0/RWKV-Full-Duplex.git
cd RWKV-Full-Duplex
python -m venv .venv

# Windows
.\.venv\Scripts\pip.exe install -e ".[dev,speech]"
# Linux
./.venv/bin/pip install -e ".[dev,speech]"
```

### 第 2 步：编译原生 C++/CUDA 推理桥接库

先克隆底层推理引擎 [RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)（**无需改动上游任何一行代码**），再编译本项目 `native/`（配置文件里 `dll_path: "auto"` 会自动定位生成好的 `.dll` / `.so`）：

```bash
# Linux（生成 native/build/librwkv_duplex_bridge.so）
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release \
  -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA
cmake --build native/build --parallel

# Windows（生成 native/build/Release/rwkv_duplex_bridge.dll）
cmake -S native -B native/build -G "Visual Studio 17 2022" -A x64 \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake \
  -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA
cmake --build native/build --config Release --parallel
```

### 第 3 步：下载 44 MB 热插拔插件 & 指向你的官方 RWKV-7 模型

- **方式 A · 44 MB 热插拔 L2-Plugin 模式（最推荐，适配你已有的任意官方 RWKV-7 2.9B `.rwkvq`）**
  ```bash
  # 1. 一键从 HuggingFace 拉取 44MB 插件 + SenseVoice ONNX/CTC（总计约 284MB，含镜像参数 --hf-endpoint https://hf-mirror.com）
  python scripts/setup.py --config configs/phase2_plugin.yaml --download-l2 --l2-variant plugin

  # 2. 指向你本机任意官方原版 RWKV-7 2.9B W8A16 (.rwkvq) 或直接丢进 models/ 自动发现：
  python scripts/setup.py --config configs/phase2_plugin.yaml --model /path/to/g1n-2.9b-w8a16.rwkvq
  ```
- **方式 B · 直接拉取 LoRA 合并版完整 L2 W8A16 权重（~3.3 GB，无需自备底座）**
  ```bash
  python scripts/setup.py --config configs/phase2_l2.yaml --download-l2
  # 仅拉独立 LoRA (90MB) + 音频前端：--l2-variant lora
  # 拉取未量化 BF16 整权重 (5.49GB)：--l2-variant fp16
  ```
- **环境体检与命令行 / 环境变量覆盖**
  ```bash
  python scripts/setup.py --check --config configs/phase2_plugin.yaml
  # 支持环境变量：RWKV_MODEL_PATH / RWKV_VOCAB_PATH / RWKV_BRIDGE_LIB / RWKV_TUNE_CACHE / RWKV_TUNE_CACHE_DIR / RWKV_PHASE2_BUNDLE_DIR
  ```

### 第 4 步：启动 WebRTC 全双工服务

```bash
# Windows
.\scripts\run_server.ps1 -Config configs/phase2_plugin.yaml  # ★ Phase 2 44MB 热插拔插件（推荐）
.\scripts\run_server.ps1 -Config configs/phase2_l2.yaml      # Phase 2 LoRA 合并版 L2-Hybrid
.\scripts\run_server.ps1                                     # Phase 1 工程基座
.\scripts\run_server.ps1 -Mock                               # 无 GPU 界面演示

# Linux
./scripts/run_server.sh --config configs/phase2_plugin.yaml
./scripts/run_server.sh --config configs/phase2_l2.yaml
./scripts/run_server.sh --mock
```

启动后浏览器打开 `http://127.0.0.1:8765`，点击 **开始 WebRTC 通话 (AEC)** 即可直接语音对话（顶部状态栏将显示 `[L2-Plugin]`）。

### 第 5 步：运行测试与 GPU 基准

```bash
# 运行 30 项离线单元测试（或直接 pytest tests/ 跑含真机 GPU 的全部 35 项测试）
pytest -q tests/test_l2_runtime.py tests/test_l2_training_pipeline.py tests/test_protocol_and_fsm.py tests/test_orchestrator_mock.py

# 本地 RTX GPU 44MB 插件盲测 + State Tuning 消融 + 原版智力检验
python scripts/eval_l2_plugin_local.py \
  --model /path/to/g1n-2.9b-w8a16.rwkvq \
  --plugin-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle \
  --sensevoice-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle
```

---

## 训练与架构文档

- 完整云端单阶段插件训练（`train_l2_plugin.py`）、三阶段 LoRA 微调与量化部署手册详见 **[docs/PHASE2_L2_GUIDE.md](docs/PHASE2_L2_GUIDE.md)**。
- 底层系统架构、四头富感知护盾、RWKV-7 State Tuning 布局对齐原理与真卡实测基线详见 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**。
