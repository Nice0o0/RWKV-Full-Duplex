# RWKV-Full-Duplex 原生音频模态（Zero-ASR Audio-In）技术交接文档

> **文档目的**：完整记录 RWKV-7 2.9B 全双工语音系统原生音频输入模态（Zero-ASR Native Audio-In）的系统架构、数据选型与特征流水线、两阶段 + 多轮抗打断训练超参、消融结论，以及权重合并、量化与 C++20 引擎部署细节，便于复现与二次开发。
>
> **许可协议**：Apache 2.0（上游推理引擎 `RWKV-Infer4CUDA` 保持 0 行侵入修改）

---

## 1. 系统总体架构

系统为 **纯 C++20 零 Python 运行时** 的实时 WebRTC 全双工语音服务（`rwkv-duplex.exe`），在单张消费级 GPU（如 RTX 5070 Ti 12GB）上仅需 **~3.2 GB 显存** 即可同时驱动：

1. **实时全双工控场分支（44 MB L2-Plugin，每 360ms 切片）**：监听说话中打断（Barge-in）、附和过滤（Backchannel）与非人声防护（咳嗽/掌声/BGM 护盾），触发 `< 1 ms` CUDA Pinned DMA 状态回滚。
2. **原生音频对话主分支（52 MB `NativeAudioAdapter` + 3.06 GB `RWKV-7 2.9B W8A16`）**：整句结束或打断确认后，将 SenseVoiceSmall 4-Prompt 编码器输出的连续声学向量经 `NativeAudioAdapter`（CPU Eigen3，`< 18 ms`）直接注入 RWKV-7 2.9B 的 `inputs_embeds`（`apply_ln0=true`），**主对话模型全程不经过任何 ASR 文本瓶颈**；本地 SenseVoice CTC 仅复用同一次编码输出，零额外耗时地提供屏幕字幕、非人声过滤与 TTS 语种提示。

### 1.1 端到端数据流图

```mermaid
flowchart TD
    MIC["浏览器 WebRTC 麦克风 (AEC/NS/AGC 48kHz -> 16kHz)"]
    VAD["Silero-VAD ONNX (CPU) + 近场 RMS 门限 + PID 静音冻结"]
    SV["SenseVoiceSmall ONNX (INT8 CPU)\n输入: 4-Prompt [auto, emo, event, withitn] + Kaldi LFR 560d"]

    MIC --> VAD --> SV

    subgraph CTRL["分支 A: 360ms 实时全双工控场 (L2-Plugin 44MB)"]
        CP["Rich CausalProjector (34MB)\n512d 声学 + [emo, event] 1024d -> 3x2560d"]
        CTRL_ST["RWKV-7 2.9B 独立控场状态 l2_ctrl_state (10.8MB)\n+ 10MB State Tuning 初始态"]
        HEAD["15KB 线性控场头 ctrl_head\n<|incomplete|> / <|ignore|> / <|response|>"]
        CP --> CTRL_ST --> HEAD
    end

    subgraph NATIVE["分支 B: 整句零-ASR 原生音频输入 (NativeAudioAdapter 52MB)"]
        ADP["NativeAudioAdapter (13.65M, C++20 Eigen3, ~15ms)\n4-Header 分支 + Stride-2 Conv1d + 2x TemporalResBlock + MLP\n输出: [4 + ceil(T/2), 2560] FP16 (pre-ln0)"]
        CTC["零额外算力复用: 25MB SenseVoice CTC 头\n仅用于 UI 字幕 / 非人声护盾 / TTS 语种提示 (不喂给 RWKV)"]
    end

    SV -->|"360ms 滚动切片"| CP
    SV -->|"EOT 整句 / 打断整句"| ADP
    SV -->|"复用同次 encoder_out"| CTC

    ORCH["DuplexOrchestrator 全双工编排器\nFSM + Barge-in 仲裁 + StateRingBuffer (64 槽位 Pinned DMA)"]
    HEAD --> ORCH
    CTC -->|"字幕与护盾"| ORCH
    ADP -->|"连续音频 Embedding 直喂\nforward_embeds_f16(..., apply_ln0=true)"| RWKV["RWKV-7 G1n 2.9B Native-Audio (W8A16 .rwkvq, 3.06GB)\nRWKV-Infer4CUDA (0 行修改) · 主对话 state_"]

    ORCH <-->|"DMA Capture ~1.0ms / Rollback ~0.85ms"| RWKV
    RWKV -->|"流式 Token (5.6-6.9 ms/tok) + 标点分句"| TTS["流式 TTS (运行时热切换)\nEdge-TTS / 本地 Matcha / 本地 Kokoro (24kHz -> 48kHz Opus)"]
    TTS --> SPK["WebRTC 下行音频 + 卡拉 OK 播放进度同步"]
```

### 1.2 核心代码模块映射

| 模块 | 关键文件 | 职责说明 |
|---|---|---|
| 音频适配层 (PyTorch) | `src/rwkv_duplex/training/native_audio_adapter.py` | `NativeAudioAdapter`（13.65M）、Masked 批量训练与纯 NumPy 参考实现、安全 `.npz` 导出 |
| 特征提取管线 | `src/rwkv_duplex/training/prepare_native_audio.py` | 流式读取 HF Parquet、GPU 批量提取 SenseVoice 4-Prompt FP16 分片、断点续传至 HF |
| 关联多轮数据集 | `src/rwkv_duplex/training/prepare_ctx_multiturn.py` | 10 音色中英神经语音合成 + 真实人声拼接，构建跨轮回溯/连乘心算/用户纠错/指代追问 4,600 训练 + 120 验证多轮特征分片 |
| 训练主引擎 | `src/rwkv_duplex/training/train_native_audio.py` | Stage 1 ASR 对齐、Stage 2 单轮/多轮语音 QA + 模拟打断回滚、自动评测 CER/WER/QA Loss、PEFT LoRA 导出与实时 HF 备份 |
| 远程训练引导 | `scripts/colab_native_audio_job.py` | Colab GPU 环境自举、依赖安装、基座下载、分片同步与训练编排 |
| 零-PyTorch 合并器 | `scripts/merge_l2_delta_to_pth.py` | 纯 NumPy + `np.memmap` 将 `native_audio_lora_delta.npz` 合并进官方 BlinkDL `.pth`（BF16 精度对齐 `1e-9`） |
| C++20 音频前端 | `cpp/src/audio/sensevoice_frontend.{h,cpp}` | Kaldi LFR + SenseVoice ONNX + Eigen3 `NativeAudioAdapter::project_f16()` + 单次编码同时产出 Native 向量与 CTC 字幕 |
| C++20 全双工编排 | `cpp/src/duplex/orchestrator.{h,cpp}` | 全双工 FSM、L2-Plugin 360ms 仲裁、零-ASR `forward_embeds_f16` 注入、跨轮防复读惩罚、StateRingBuffer DMA 回滚 |
| C++20 推理封装 | `cpp/src/rwkv/rwkv_engine.{h,cpp}` | 封装上游 `RWKV-Infer4CUDA`（含 `forward_embeds_f16`、`decay_sampler`、`NativeRingPool`） |
| 端到端测试工具 | `cpp/tests/c3_native_audio_test.cpp` | `C3` 数值对齐测试（`cos=1.000000`）、单轮 WAV 零-ASR 测试、多轮连续 WAV 抗复读测试 |
| 运行配置 | `configs/phase2_native_audio.yaml` | 原生音频模式完整配置文件（含 Stage 2 一致的 `system_prompt`） |

---

## 2. 基座模型与 `NativeAudioAdapter` 网络结构

### 2.1 基座模型
- **LLM 基座**：`BlinkDL/rwkv7-g1` → `rwkv7-g1n-2.9b-20261212-ctx65536.pth`（`L=32`, `C=2560`, `vocab=65536`, BF16 `5.49 GB`）
- **声学编码器**：FunASR `SenseVoiceSmall`（INT8 ONNX 推理，16kHz 输入 → 80 维 Fbank + LFR(m=7, n=6) 560 维特征 → 16.67 Hz / 每帧 60 ms，输出维度 `512`）
- **关键一致性约束**：训练抽特征与 C++20 推理均在 LFR 特征前拼接完全相同的 4 个 Prompt 嵌入 `prompt_4_auto`（`[4, 560]`，对应 `[<|auto|>, <|EMO_UNKNOWN|>, <|Speech/Event|>, <|withitn|>]`），Encoder 输出切分为：
  - `headers = enc_full[0:4]`（`[4, 512]`）：全局语种、情绪、声学事件、ITN 摘要向量
  - `speech = enc_full[4:]`（`[T_raw, 512]`）：16.67 Hz 时序语音表征

### 2.2 `NativeAudioAdapter` 精确结构（总参数 `13.65M`，导出 `.npz` `52.1 MB` FP32）

全部使用 `Conv1d`、`LayerNorm`、`GELU(approximate='none', 精确 erf)`、`Linear` 且带严格长度 Mask，保证 `B > 1` 批量训练与 `B = 1` C++20 Eigen3 推理误差 `< 1e-3`（FP16 量化底噪）：

1. **全局 4-Header 分支**：`[4, 512]` → `LayerNorm(512)` → `Linear(512 → 1024)` → `GELU` → `Linear(1024 → 2560)` × 可学习标量 `header_scale`（初值 `0.15`）→ `[4, 2560]`
2. **语音时序分支**：
   - **2× 下采样卷积**：右侧补 0 对齐偶数长度 → `Conv1d(512 → 512, k=2, stride=2)`，帧率 `16.67 Hz → 8.33 Hz`（每 token 120 ms，约 2–3 token/汉字）
   - **2 层 Masked `TemporalResBlock`**：每层为 `LayerNorm(512)` → Depthwise `Conv1d(512, k=5, pad=2, groups=512)`（单层感受野 ±240 ms）→ `Linear(512 → 1024)` → `GELU` → `Linear(1024 → 512)` + 残差连接（Padding 位置严格置 0）
   - **投影 MLP**：`LayerNorm(512)` → `Linear(512 → 2560)` → `GELU` → `Linear(2560 → 2560)` × 可学习标量 `out_scale`（初值 `0.15`）→ `[ceil(T_raw/2), 2560]`
3. **输出拼接**：`concat([hdr_emb, sp_emb], dim=0)` → `[4 + ceil(T_raw/2), 2560]`，直接送入 RWKV-7 `blocks.0.ln0`（pre-`ln0` 空间，与文本词表 `emb.weight` 输出空间严格同分布）。

---

## 3. 数据集选型与特征分片仓库（总计 ~360 小时）

全部特征已预提取为紧凑 FP16 `.pt` 分片并持久化在私有 Hugging Face 数据集仓库 **`Nice0o0/rwkv-native-audio-shards`**，后续任何续训都无需再重跑 SenseVoice 特征提取。

### 3.1 数据集明细

| 阶段 | 数据集来源 (HF Repo) | 分片前缀 | 样本条数 | 时长 | 验证集 / 用途 |
|---|---|---|---:|---:|---|
| **Stage 1 (中文干净 ASR)** | `knoveleng/aishell1-mandarin` (`train` / `test`) | `s1_aishell` (60 片) | 120,000 | ~153.7 h | `val/val_aishell_test.pt` (400 条官方测试集，用于严格盲测 CER) |
| **Stage 1 (中文真实场景 ASR)** | `pengyizhou/wenetspeech-subset-S` (`train`) | `s1_wenet` (40 片) | 80,000 | ~50.8 h | `val/val_wenet.pt` (250 条 holdout) |
| **Stage 1 (英文双语保持 ASR)** | `openslr/librispeech_asr` (`train.clean.100` / `validation.clean`) | `s1_libri` (8 片) | 15,000 | ~48.6 h | `val/val_libri.pt` (200 条官方验证集 WER) |
| **Stage 2 (中文语音问答)** | `JerryAGENDD/chinese_speech_sft_cosy_audio` | `s2_zh_qa` (28 片) | 55,000 | ~79.9 h | `val/val_zh_qa.pt` (250 条) + `text_replay_zh.json` (25,000 条互斥纯文本 QA) |
| **Stage 2 (英文语音问答)** | `gpt-omni/VoiceAssistant-400K` | `s2_en_qa` (8 片) | 15,000 | ~26.7 h | `val/val_en_qa.pt` (150 条) + `text_replay_en.json` (6,000 条互斥纯文本 QA) |
| **Stage 2+ (关联多轮精调)** | 真实人声 + 10 音色神经 TTS（`prepare_ctx_multiturn.py`） | `s3_ctx_multiturn` (3 片) | 4,600 对话 (~14,000 轮) | ~8.5 h | `val/val_ctx_multiturn.pt` (120 组)：跨轮纯音频回溯 1,600、连乘/四则追问 1,200、纠错(`mask_loss`) 1,200、澄清追问 600 |
| **合计** | 5 个公开数据集 + 关联多轮合成 | 147 个 `.pt` 分片 + 6 个验证集 + 2 个文本回放集 | **289,600 语音/对话 + 31,000 文本** | **~368.2 h** | `prompt_4_auto.npy`, `manifest_stage1.json`, `manifest_stage2.json`, `manifest_ctx_multiturn.json` |

### 3.2 数据清洗与质量审计发现
- **时长与音频规范**：全部通过 `Audio(decode=False)` + `soundfile` + `scipy.signal.resample_poly` 统一重采样为 16 kHz 单声道 Float32，过滤 `< 0.6s` 与 `> 16.0s` 异常音频。
- **回复口语化过滤**：剔除含代码块（```` ``` ````）、URL、Markdown 表格、HTML、`OpenAI/ChatGPT/Omni` 身份泄露样本；剥离 Markdown 粗体/标题/列表符号；限制中文回复 `4–260` 字符、英文回复 `6–380` 字符；排除 `VoiceAssistant-400K` 的 `identity` 子集。
- **重要数据质量审计发现（交接必看）**：
  - 本地 CTC 核查 `val_aishell_test.pt` 6/6 全匹配，确认特征提取管线 100% 精确。
  - 本地 CTC 抽检 `val_zh_qa.pt`（来自 `chinese_speech_sft_cosy_audio`）发现 **约 20% 的 CosyVoice 合成提问音频本身存在乱码/胡言乱语**（例如 GT 写“列出三个国家的首都”，实际音频 CTC 为 `Lge was sgaatta the shle.`；GT 写“给出一个具有挑战性的数学问题”，实际音频为 `Gchiji Todes in the Svan.`）。因此 **评估中文 QA 时必须对照真实清晰语音或过滤乱码条目**，避免把源数据坏音频误判为模型听错（该数据集若后续做 v2 清洗，可直接用 SenseVoice CTC 过滤 `CER > 0.35` 的坏样本，预计可进一步显著拉低 `zh_qa_val_loss`）。

---

## 4. 提示词格式与精确 Token 边界规范

全程遵循 **BlinkDL 官方 RWKV-7 G1/World 多轮模板**（严格不注入 `<think>\n</think>` 避免污染多轮 RNN 状态，不在 `Assistant:` 后多加空格，由模型自回归吐出前导空格 token `33`）：

- **System Prompt（训练与 C++ 推理严格逐字一致）**：
  ```text
  System: 你是一个自然、亲切、反应敏捷的实时全双工语音助手。请始终用口语化、简短精炼的语言直接回答（用户用中文就答中文，用英文就答英文），每次回复控制在1到3句以内，不要输出Markdown格式、列表符号、代码块或思考过程标签。
  ```
- **Stage 1 ASR 指令前置模板（关键设计！）**：
  ```text
  User: 请逐字转写下面的语音：\n<audio_embeds [4+T_out, 2560]>\n\nAssistant: <逐字转写文本>\n\n
  ```
  - 英文：`User: Transcribe the speech below word for word:\n<audio_embeds>\n\nAssistant: <transcript>\n\n`
- **Stage 2 单轮 / 多轮语音 QA 模板**：
  ```text
  System: <VOICE_SYSTEM_PROMPT>

  User: <audio_embeds_1>

  Assistant: <reply_1>

  User: <audio_embeds_2>

  Assistant: <reply_2>
  ```
- **Token 边界对齐细节（已修复）**：
  - RWKV World 词表中 `"。\n"` 会被合编为单个 token `28329`，而 C++ 引擎在逐轮推理时是分段编码：`encode("System: ...")` + `encode("\n\nUser: ")`（`[261, 24281, 59, 33]`）+ `<audio>` + `encode("\n\nAssistant:")`（`[261, 5585, 41693, 59]`），且生成遇到 `261`（`"\n\n"`）即停止且不把 `261` 喂入状态。
  - 已将 `train_native_audio.py` 的单轮与多轮构造器统一为与 C++ `orchestrator.cpp` **100% 逐 token 一致**的切分方式（回复结束直接监督独立停止符 `[261]`）。

---

## 5. 训练策略、超参数与完整实验演进

### 5.1 为什么用 FLA 训练 + `RWKV-Infer4CUDA` 推理？
- 训练加载官方 `rwkv7-g1n-2.9b-20261212-ctx65536.pth` 权重转入 `fla`（BF16 前向与官方推理引擎对齐精度 `cos = 0.99994`），规避了 FLA 仅在“从头随机初始化预训练”才出现的初始化差异问题。
- 推理部署**零 FLA、零 PyTorch**：LoRA 合并回官方 `.pth` 并经 `RWKV-Infer4CUDA` 量化为 `W8A16 .rwkvq`。

### 5.2 训练阶段与精确超参数一览

所有 LoRA 阶段均遵循 **RWKV 官方微调规范**：LoRA 目标层为全 32 层的 `["r_proj", "k_proj", "v_proj", "o_proj", "key", "value"]`（共 `192` 个线性矩阵，`r=32`, `alpha=64`, `lora_dropout=0.05`，可训练参数 `47.19M`），**LoRA 学习率严格采用 `0 warmup` + 余弦退火（最小比例 `0.10`）**，AdamW（`betas=(0.9, 0.95)`, `weight_decay=0.01`, `grad_clip=1.0`），等效批大小恒定为 **`32`**。

| Run 名称 (HF 路径) | 硬件 / 精度 | 步数 | 初始权重 | Adapter LR | LoRA LR (`0 warmup`) | 数据配比 / 特性 | 核心结论与结果 |
|---|---|---|---|---:|---:|---|---|
| `stage1_v1` (消融废弃) | A100 40GB BF16 | 1,000 (早停) | 随机 Adapter，**100% 冻结 2.9B** | `3.0e-4` (warmup 30) | 无 LoRA | 100% ASR，指令在音频后 | **停滞在 `CER=107.14%`**。原因：纯 RNN 无 KV-Cache，音频后 15 个指令 token 冲刷掉未对齐向量且冻结 WKV 无法为连续声学建立门控记忆。 |
| **`stage1_v2`** (`checkpoints/stage1_v2/best`) | A100 40GB BF16 (`mb=8, ga=4`, 无 GC) | **2,800** (早停于峰值) | 随机 Adapter + Fresh LoRA `r=32` | `3.0e-4` → `2.4e-5` | `1.0e-5` → `1.0e-6` | **指令前置** + 85% ASR + 15% Text Replay (`seed=2026`) | 发生显著相变：`400步 89.2% → 800步 53.2% → 1200步 6.91% → 1600步 2.76% → 2800步` **`AISHELL=2.30%` / `Wenet=8.33%` / `Libri=3.46%`**。 |
| `stage2_v1` (`checkpoints/stage2_v1/best`) | A100 40GB BF16 (`mb=4, ga=8`, 无 GC) | 1,200 (累计 1,200) | `stage1_v2/best` | `5.0e-5` | `8.0e-6` | 65% 单轮 QA + 15% ASR + 20% Text (`max_len=512`, `seed=2026`) | `zh_qa`: `1.3198 → 1.2598`，`en_qa`: `1.1123 → 1.0452`，ASR 保持完好（Colab 断联回收于 1200 步）。 |
| `stage2_v2` (`checkpoints/stage2_v2/best`) | L4 24GB BF16 (`mb=2, ga=16`, GC=True) | 300 (累计 1,500) | `stage2_v1/best` | `3.5e-5` | `5.5e-6` | 同上 (`seed=4096`) | `zh_qa=1.2473`, `en_qa=1.0501`, `AISHELL=2.30%`。 |
| `stage2_final` (`checkpoints/stage2_final/best`) | A100 40GB BF16 (`mb=4, ga=8`, 无 GC, `19.5GB`) | 600 (累计 2,100 ≈ `0.62 epoch`) | `stage2_v2/best` | `2.5e-5` | `4.5e-6` | 同上 (`seed=8192`) | 单轮最佳基线：`zh_qa=1.2410`, `en_qa=1.0352`, `AISHELL=2.30%`, `Wenet=8.33%`, `Libri=6.15%`。 |
| `stage2_multiturn` (`checkpoints/stage2_multiturn/best`) | A100 40GB BF16 (`mb=4, ga=8`, 无 GC, `98.8m`) | **750** (累计 **2,850** 步，等效 ~5 万多轮轮次) | `stage2_final/best` | `2.0e-5` → `1.6e-6` | `4.0e-6` → `4.0e-7` | **70% QA 启用 2–3 轮连续音频打包 + 25% 模拟打断半句截断** + 15% ASR + 20% Text (`max_len=600`, `eval_every=150`, `seed=16384`) | **五连降**：`zh_qa=1.2395`（首次破 `1.24`）、`mt_qa=1.3559`、`AISHELL=2.07%`、`Libri=3.46%`、`best=1.2977`。 |
| **`stage2_ctx_polish`** (`checkpoints/stage2_ctx_polish/best`, **最终部署模型**) | A100 40GB BF16 (`mb=4, ga=8`, 无 GC, `70.2m`) | **450** (累计 **3,300** 步) | `stage2_multiturn/best` | `1.5e-5` → `1.5e-6` | `3.5e-6` → `3.5e-7` | **45% 关联多轮（回溯/连乘/带 `mask_loss` 纠错/追问）** + 25% 通用多轮 QA + 15% ASR + 15% Text (`max_len=640`, `eval_every=150`, `seed=32768`) | **`ctx_mt` 三连降至 `0.6108`**，`Wenet=9.21%`、`AISHELL=2.30%`、`Libri=3.85%`、`best=0.9923`；彻底打通跨轮纯音频回溯、连乘与运算优先级、用户纠错覆盖。 |

### 5.3 Stage 1 & Stage 2 关键收敛曲线

| 阶段 / 累计步数 | `AISHELL-1 test CER` | `WenetSpeech val CER` | `LibriSpeech val WER` | `zh_qa val_loss` | `en_qa val_loss` |
|---|---:|---:|---:|---:|---:|
| S1 step 400 | 89.17% | 99.56% | 103.46% | — | — |
| S1 step 800 | 53.23% | 62.28% | 86.54% | — | — |
| S1 step 1,200 | 6.91% | 14.04% | 17.31% | — | — |
| S1 step 1,600 | 2.76% | 10.09% | 8.85% | — | — |
| S1 step 2,000 | 2.53% | 12.28% | 5.77% | — | — |
| **S1 step 2,800 (Best)** | **2.30%** | **8.33%** | **3.46%** | — | — |
| S2 total 300 | 2.30% | 9.21% | 5.38% | 1.3198 | 1.1123 |
| S2 total 600 | 2.07% | 9.21% | 4.62% | 1.2960 | 1.0729 |
| S2 total 900 | 3.23% | 9.21% | 5.00% | 1.2718 | 1.0529 |
| S2 total 1,200 | 3.00% | 9.65% | 4.62% | 1.2598 | 1.0452 |
| S2 total 1,500 | 2.30% | 9.65% | 5.00% | 1.2473 | 1.0501 |
| S2 total 1,800 | 3.23% | 10.09% | 4.62% | 1.2438 | 1.0372 |
| S2 total 2,100 (`stage2_final`) | 2.30% | 8.33% | 6.15% | 1.2410 | 1.0352 |
| S2-MT +150 (`2,250`) | 2.30% | 10.96% | 3.85% | 1.2491 | 1.0389 (`mt=1.3610`) |
| S2-MT +300 (`2,400`) | 2.53% | 10.96% | 3.46% | 1.2455 | 1.0411 (`mt=1.3609`) |
| S2-MT +450 (`2,550`) | 2.30% | 10.96% | **3.08%** | 1.2420 | 1.0420 (`mt=1.3594`) |
| S2-MT +600 (`2,700`) | **2.07%** | 10.09% | 3.85% | 1.2398 | 1.0393 (`mt=1.3571`) |
| S2-MT +750 (`2,850`) | **2.07%** | 10.53% | **3.46%** | **1.2395** | 1.0396 (`mt=1.3559`) |
| S2-Ctx +150 (`3,000`) | 2.30% | 9.65% | 4.23% | 1.2545 | 1.0634 (`mt=1.3771`, `ctx=0.6658`) |
| S2-Ctx +300 (`3,150`) | **2.07%** | **8.77%** | 3.85% | 1.2515 | 1.0702 (`mt=1.3695`, `ctx=0.6222`) |
| **S2-Ctx +450 (`3,300`)** | **2.30%** | **9.21%** | **3.85%** | 1.2515 | 1.0699 (`mt=1.3678`, **`ctx=0.6108`**) |
| **最终部署：`40/60 WiSE-FT` 权重融合** | — | — | — | — | `0.40 × stage2_multiturn + 0.60 × stage2_ctx_polish`（零算力线性融合，兼顾自然人设、5/5 连乘运算优先级与跨轮回溯） |

---

## 6. 已验证的本机部署实测与问题诊断记录

### 6.1 RTX 5070 Ti 纯 C++20 `W8A16` 零-ASR 端到端实测（`stage2_ctx_polish @ 3,300` 步）
- **合并与量化精度**：`merge_l2_delta_to_pth.py` 合并 192 个 LoRA 矩阵后与 PyTorch 校验误差 **`max_mean_err = 9.53e-10`, `max_std_err = 9.31e-09`**；量化后 `rwkv7-g1n-2.9b-native-audio-w8a16.rwkvq` 大小 **`2.99 GB`**（~`3.21 GB` 十进制字节）。
- **Adapter 跨语言对齐**：C++20 Eigen3 vs Python 参考实现 **`cos = 1.000000`, `max_abs_diff = 0.000786`**（FP16 极限精度），单句 CPU 耗时 `13.7–18.2 ms`。
- **端到端性能与回归**：
  - 显存占用：**`2,924 MiB`**（模型）+ `320 MiB`（GPU emb+ln0）；本地 WebRTC + Matcha TTS 实测 **`TTFA = 123.8–175.4 ms`**、解码 **`4.75–4.93 ms/tok`**、DMA Capture/Restore **`0.81–0.90 ms`**；
  - 回归验证：`C1`（L2 控场 `79.58%` / DMA 回滚 `0.82–0.84 ms`）与 `C2`（全双工 FSM + TTS）100% 通过，`0` 回归。
- **4 组 24 轮纯音频零-ASR 端到端实测（`c3_native_audio_test --multi-wav`，全程不喂任何 ASR 文本）**：
  1. **连乘 + 连续追问 + 运算优先级（5/5 全对）**：
     - `1乘2乘3乘4等于多少` → **`1乘2等于2，再乘3等于6，再乘4等于24。`**
     - 追问 `那再乘以2呢` → **`24乘以2等于48。`**
     - `1乘2乘3等于多少` → **`1乘2等于2，再乘3等于6。`**；`2乘2等于几` → **`2乘2等于4。`**
     - `3加5乘以2等于多少` → **`先算乘法，5乘2等于10，再加3等于13。`**（解决早先心算答 `10` 的问题）
  2. **中英跨轮纯音频回溯（零幻觉，精准区分“我刚才”与“你刚才”）**：
     - Turn 1 `中国的首都是哪里` → `中国的首都是北京。`
     - Turn 2 `不是，是我刚才在说什么` → **`你刚才说的是：中国的首都是哪里？`**
     - Turn 3 `那你刚才在说什么` → **`我刚才说的是：中国的首都是北京。`**
     - Turn 4–5 英文 `What is the largest planet in our solar system?` → `What did I just say?` → **`You just said: The largest planet in our solar system is Jupiter.`**
  3. **用户纠错与“原生音频超越 CTC 字幕”实证**：
     - Turn 1 `中国的首都是哪里` → Turn 2 `不对，我问的是日本的首都` → **`日本的首都是东京。`**
     - Turn 5 用户语音 `我说的是乘，不是加`（**同音频 CTC 字幕误识别为 `我说的是成不是假`**），RWKV-7 直接从连续声学向量听懂“乘/加”并纠错输出：**`抱歉，刚才算成加法了，1乘2等于2，再乘3等于6，再乘4等于24。`**
  4. **9 轮中英交替压力测试（生产采样 `temp=0.50`）**：9/9 零复读、中→英→中零样本流畅切换，且第 9 轮追问「不是是我刚才在说什么」仍逐字回忆出第 8 轮提问 **`为什么天空是蓝色的？`**。

### 6.2 WiSE-FT 零算力融合消融与 C++20 运行时稳定性加固
在 `stage2_ctx_polish` 真人实测中发现 45% 合成模板配比导致通用问答出现轻度模板过拟合（`zh_qa 1.2395 → 1.2515`、偶发身份漂移），因此对同盆权重 `stage2_multiturn`（`α=0`）与 `stage2_ctx_polish`（`α=1`）做了 5 档本地零算力 WiSE-FT 线性插值消融（`α ∈ {0.00, 0.25, 0.50, 0.60, 1.00}`），最终选定 **`40/60 WiSE-FT`（`α=0.60`）**：
- `α=0.00`：自然度高但 `1×2×3×4` 算错（`=10`）、`3+5×2=8`；
- `α=0.25`：解锁 `1×2×3×4=24`，但 `×2` 追问与回溯偏弱；
- `α=0.50`：解锁 `24×2=48` 与纠错，但 `3+5×2=16`；
- **`α=0.60`（最终选定）**：**连乘 + 追问 + 运算优先级 5/5 全对**（`1×2×3×4=24 → ×2=48`、`3+5×2=13`）、跨 3 轮回溯命中、9 轮双语实测零模板腔且自我介绍完全自然；
- `α=1.00`：虽然回溯最强，但易触发模板腔与身份漂移。

同时完成了以下通用 C++20 运行时稳定性加固（**不对共用采样路径添加任何会干扰默认 `L2-Plugin` 的特化惩罚补丁**，保持原本干净的 `decay_sampler(0.65, prev_open_toks, 0.9)`）：
1. **全局单例 `Ort::Env`（`silero_vad.{h,cpp}` + `sensevoice_frontend.{h,cpp}`）**：修复 Silero VAD 与 SenseVoice 各自创建 `Ort::Env` 并与 `sherpa-onnx` 共享 `onnxruntime.dll` 时的多线程并发访问冲突（`0xC0000005`），并在 `main.cpp` 加入 Windows SEH 模块/RVA 诊断与 `webrtc_session.cpp` 音频线程异常兜底。
2. **本地离线 TTS 符号归一化（`sherpa_tts.cpp`）**：对 Matcha / Kokoro 自动将 `℃`/`°C` → `摄氏度`、`×` → `乘以`、`÷` → `除以`、`=` → `等于`，消除 OOV 静默跳过。
3. **当前边界与 v2 演进方向（坦诚记录）**：
   - **`L2-Plugin` 仍是生产首选模式**（100% 冻结官方原版 2.9B 底座，零智力损失、长上下文与中英混说/技术词理解最稳）；
   - 当前 `Native Audio-In` 属于**实验性零-ASR 原生音频模态基线**：由于 Stage 2 中文语音 QA 源数据仅 ~106h 且混含约 20% 坏音频（见 §3.2）、缺少中英混说与技术领域语音问答，实测在复杂开放域指令（如中英混合翻译、专业术语、长程跨轮回忆）上仍明显弱于原版冻结底座的 `L2-Plugin`。后续 v2 需先用 SenseVoice CTC 过滤 `CER > 0.35` 的源数据坏音频并补充高质真实人声/双语混说/代码技术语音 QA 重训，或改用更强音频编码器 + 冻结主干架构来避免灾难性遗忘。

---

## 7. 交接操作手册（复现、续训、合并与启动）

### 7.1 续训 `stage2_multiturn`（Colab 或任意 24GB+/40GB+ Linux GPU）

> **Colab 运维避坑铁律**：
> 1. 使用 `colab exec` 时**务必加 `--timeout 0`**（默认 30s 会在加载 5.9GB `.pth` 时断联，导致内核无人连接 ~80 分钟后被 Colab 回收）。
> 2. 推荐设置 `NA_EVAL_EVERY=150`、`NA_MAX_SEQ_LEN=600`、`NA_STEPS=750`，每 150 步自动把 `best/*` 增量备份到私有 HF 仓库 `Nice0o0/rwkv-native-audio-shards/checkpoints/stage2_multiturn`。
> 3. 训练完成或中途停止后，务必确认 `colab usage` 显示 `Active assignments: 0`（`0.00 CU/hr`），防止空转扣费。

关键环境变量（配合 `scripts/colab_native_audio_job.py --mode train_s2`）：
```bash
export NA_MODE=train_s2
export NA_RUN_NAME=stage2_multiturn
export NA_HF_SHARDS_REPO=Nice0o0/rwkv-native-audio-shards
export NA_HF_TOKEN=<YOUR_HF_TOKEN>
export NA_INIT_ADAPTER=<path-to-stage2_final/best/native_audio_adapter.pt>
export NA_INIT_PEFT=<path-to-stage2_final/best/peft_lora>
export NA_USE_LORA=1
export NA_LORA_R=32
export NA_LR_LORA=4.0e-6
export NA_LR_ADAPTER=2.0e-5
export NA_STEPS=750
export NA_MICRO_BATCH=4        # >=36GB VRAM (A100); 24GB L4 用 2
export NA_GRAD_ACCUM=8         # >=36GB VRAM (A100); 24GB L4 用 16
export NA_MAX_SEQ_LEN=600
export NA_MULTITURN_PROB=0.70
export NA_MULTITURN_MAX_TURNS=3
export NA_BARGE_IN_TRUNC_PROB=0.25
export NA_EVAL_EVERY=150
export NA_SAVE_EVERY=300
export NA_SEED=16384
python scripts/colab_native_audio_job.py --mode train_s2
```

### 7.2 零-PyTorch 合并 LoRA 与量化 `W8A16 .rwkvq`
```powershell
# 1. 从 HF checkpoints/stage2_multiturn/best/ 下载 native_audio_adapter.npz 与 native_audio_lora_delta.npz
#    到 checkpoints/g1n-2.9b-native-audio/

# 2. 零 PyTorch 精确合并到官方 BlinkDL .pth（校验 max_mean_err < 1e-4）
python scripts/merge_l2_delta_to_pth.py `
  --base-pth <path-to-official>/rwkv7-g1n-2.9b-20261212-ctx65536.pth `
  --delta-npz checkpoints/g1n-2.9b-native-audio/native_audio_lora_delta.npz `
  --out-pth checkpoints/g1n-2.9b-native-audio/rwkv7_g1n_native_audio_merged.pth

# 3. 使用上游 RWKV-Infer4CUDA 量化为 W8A16（请按目标 GPU 架构选择对应构建目录）
<path-to-RWKV-Infer4CUDA>/build_sm120/Release/rwkv_quantize.exe `
  --format w8a16 `
  checkpoints/g1n-2.9b-native-audio/rwkv7_g1n_native_audio_merged.pth `
  checkpoints/g1n-2.9b-native-audio/rwkv7-g1n-2.9b-native-audio-w8a16.rwkvq
```

### 7.3 C++20 编译、端到端验证与启动全双工服务
```powershell
# 编译主服务与测试
cmake --build cpp/build --config Release --target rwkv-duplex c1_parity_test c2_orchestrator_test c3_native_audio_test

# 单轮 WAV 零-ASR 验证
cpp/build/Release/c3_native_audio_test.exe `
  --adapter checkpoints/g1n-2.9b-native-audio/native_audio_adapter.npz `
  --model checkpoints/g1n-2.9b-native-audio/rwkv7-g1n-2.9b-native-audio-w8a16.rwkvq `
  --wav <16k_mono_pcm.wav> --mode qa

# 多轮连续 WAV 抗复读验证（同一 RWKV state 连续推理）
cpp/build/Release/c3_native_audio_test.exe `
  --adapter checkpoints/g1n-2.9b-native-audio/native_audio_adapter.npz `
  --model checkpoints/g1n-2.9b-native-audio/rwkv7-g1n-2.9b-native-audio-w8a16.rwkvq `
  --multi-wav "<wav1>,<wav2>,<wav3>" --temp 0.70

# 启动纯 C++20 WebRTC 原生音频全双工服务（http://127.0.0.1:8765/）
cpp/build/Release/rwkv-duplex.exe --config configs/phase2_native_audio.yaml
```
