# RWKV-Full-Duplex 系统架构与实现方案

[简体中文](ARCHITECTURE.md) | [English](ARCHITECTURE_EN.md)

> **版本**：v0.5（纯 C++20 零 Python 引擎 + 44 MB 热插拔 `L2-Plugin` + `Native Audio-In v2.1.1` + Python 开发版）  
> **定位**：面向单张消费级 GPU（12–24GB VRAM）的 RWKV-7 实时全双工语音对话系统  
> **演进路线**：渐进式双阶段（Phase 1 工程基座 → Phase 2 L2 360ms 时间片微调、44 MB 热插拔 `L2-Plugin` 与零-ASR `Native Audio-In v2.1.1`）

---

## 1. 项目目标与核心设计原则

### 1.1 目标指标

本项目旨在充分释放 **RWKV-7 ("Goose")** 的纯 RNN 线性递归架构红利——`O(1)` 恒定显存与单步延迟、原生状态机跟踪能力、毫秒级零重算 State Rollback——在单张 12–24GB 消费级 GPU 上落地一套可交互、可观测、可演进的全双工语音系统，并通过 **浏览器 WebRTC** 直接体验。

| 指标维度 | Phase 1 目标（工程闭环） | Phase 2 目标（L2 原生全双工） |
| :--- | :--- | :--- |
| **端到端首声响应延迟 (TTFA)** | P50 ≤ 350ms / P95 ≤ 500ms | P50 ≤ 280ms / P95 ≤ 400ms |
| **打断级联取消 + 状态回滚耗时** | ≤ 250ms（含 VAD 确认） | ≤ 200ms（原生 `<incomplete>` + 抢话复核） |
| **状态回滚对齐精度** | 分句边界对齐（零未播尾字泄漏） | 分句边界对齐（零未播尾字泄漏） |
| **附和（Backchannel）误打断率** | ≤ 15%（规则 + 词表仲裁） | ≤ 5%（`L2-Plugin` + CTC 与附和词表联合仲裁） |
| **长静音记忆保持（60s / 300s 静音）** | 100% 无衰减（硬门控 State Freeze） | ≥ 98%（硬门控 + 训练侧 `L_PID` 正则双保险） |
| **长时通话显存稳定性（≥ 30 分钟）** | VRAM 增长斜率为 0（严格 `O(1)`） | VRAM 增长斜率为 0（严格 `O(1)`） |
| **单卡显存占用上限** | 16GB 卡 ≤ 8GB / 24GB 卡 ≤ 16GB | 16GB 卡 ≤ 10GB / 24GB 卡 ≤ 18GB |

### 1.2 四项不可妥协的架构原则

1. **单引擎双阶段同构（Single Runtime, Two Phases）**：Phase 1（文本/ASR 输入）与 Phase 2（连续声学编码器特征输入）共享同一套 WebRTC 传输层、全双工编排器、State Ring Buffer、静音门控和流式 TTS 管线，仅通过可插拔的声学前端与控场器完成升级。
2. **播放时间轴为唯一真相源（Playback Clock as Source of Truth）**：所有状态快照（State Snapshot）必须绑定到音频播放时间轴（PTS）与客户端抖动缓冲遥测，而非 LLM token 生成时刻，从根本上解决“生成快于播放”导致的上下文污染。
3. **严守 RWKV-7 状态安全不变式**：
   - 严禁在纯静音期向 RWKV-7 持续输入占位符触发空转衰减（PID）。
   - 严禁在未拷贝至 Pinned CPU RAM 快照环的情况下持有 RWKV-7 状态引用（防范 CUDA 内核 in-place 覆盖破坏快照）。
4. **训练与推理时间片协议 100% 一致**：Phase 2 离线数据预处理脚本与线上流式推理引擎严格共享同一份 `360 ms / 3 audio tokens` 时间片对齐协议。

---

## 2. 系统总体架构与实时数据流

### 2.1 分层系统拓扑

```mermaid
flowchart TB
    subgraph Client["浏览器客户端 (WebRTC + AEC)"]
        Mic["麦克风采集 (getUserMedia AEC/NS/AGC)"]
        Spk["远端音频播放 (<audio> + 100ms pc.getStats() 抖动缓冲上报)"]
        UI["调试与可观测面板 (FSM / 延迟 / Rollback / 原始上下文)"]
    end

    subgraph Transport["实时传输层 (C++20 libdatachannel+libopus / Python FastAPI+aiortc)"]
        WS["HTTP 信令服务 (SDP / ICE)"]
        InTrack["Inbound Audio Track (48kHz Opus -> 16kHz PCM 20ms)"]
        OutTrack["Outbound Audio Track (可中断队列 + 语音 PTS 计数)"]
        DC["WebRTC DataChannel (控制事件 / 字幕 / 遥测 / playback_ack)"]
    end

    subgraph Perception["可插拔听觉感知前端 (CPU)"]
        VAD["Silero VAD + 近场 RMS 门控"]
        P1["Phase 1: 浏览器 ASR (C++20) 或 Sherpa Zipformer (Python)"]
        P2["Phase 2: SenseVoiceSmall INT8 ONNX + CausalAudioProjector / NativeAudioAdapter / 四头 CTC"]
    end

    subgraph Core["全双工核心编排引擎 (独占 GPU Actor 线程)"]
        FSM["全双工状态机 (IDLE / LISTENING / SPEAKING / ROLLING_BACK)"]
        PIDGate["PID 静音状态冻结门控 (Skip-Step + 240ms Pre-roll)"]
        StateMgr["StateRingManager (64 槽位 Pinned CPU RAM 快照环)"]
        Arb["联合仲裁器 (L2 控制头 + SenseVoice CTC + 附和/抢话词表)"]
    end

    subgraph Backbone["RWKV-7 推理层 (RWKV-Infer4CUDA)"]
        RWKV["RWKV-7 2.9B W8A16 (state_ + l2_ctrl_state_ + 只读 l2_ctrl_init_state_)"]
    end

    subgraph SpeechOut["可热切换流式语音合成层"]
        Chunker["标点优先分句器 (StreamingTextChunker)"]
        TTS["Matcha-zh-en (默认) / Kokoro-v1.1-zh / Edge-TTS"]
    end

    Mic -->|"Opus 20ms"| InTrack
    OutTrack -->|"Opus 20ms"| Spk
    Spk -.->|"playback_ack (buffer_ms) + 调试指令"| DC
    DC -.->|"状态 / 字幕 / 回滚轨迹 / 上下文"| UI

    InTrack --> VAD
    VAD -->|"有效语音帧"| P1
    VAD -->|"有效语音帧"| P2
    VAD -->|"纯静音信号"| PIDGate

    P1 -->|"Phase 1 文本"| Arb
    P2 -->|"360ms 控场嵌入 & 整句 CTC / 原生音频嵌入"| RWKV
    Arb <--> FSM
    PIDGate --> StateMgr
    FSM <--> StateMgr
    StateMgr <--> RWKV

    RWKV -->|"流式文本 Token"| Chunker
    Chunker -->|"短句 + snapshot_id"| TTS
    TTS -->|"24kHz PCM -> 48kHz Opus + PTS"| OutTrack
    TTS -.->|"绑定播放时间戳"| StateMgr
```

### 2.2 全双工状态机（Turn-Taking FSM）

> 注：枚举中的 `ARBITRATING` 状态目前仅用于 Python Phase 1 本地 ASR 路径；在 C++20 全模式及 Python Phase 2（`L2-Plugin` / `Native Audio-In` / `L2-Hybrid`）中，重叠语音复核在 `SPEAKING` 态内联执行，确认实质抢话后再切入 `ROLLING_BACK`。

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING: VAD 触发近场语音活动 (解除 State Freeze)
    IDLE --> IDLE: 静音期 (PID 门控激活, S_t = S_t_minus_1)

    LISTENING --> IDLE: 超时无有效语音 / 非人声护盾拦截 (Cough/BGM 等)
    LISTENING --> LISTENING: 用户未说完 (incomplete / 近场持续发声)
    LISTENING --> SPEAKING: 话轮结束确认 (response + 静音>=220ms 或 VAD 硬静音兜底)

    SPEAKING --> SPEAKING: 播放期间重叠复核 (L2 incomplete -> CTC + 附和词表 -> 附和/噪声忽略续播)
    SPEAKING --> ROLLING_BACK: 确认实质抢话 (CTC + 关键词/持续重叠/短指令爆发)
    SPEAKING --> IDLE: 播放完毕且队列清空

    ROLLING_BACK --> LISTENING: 掐断播放 + 原子回滚至 played_ms 快照 + 续接打断语音
    ROLLING_BACK --> SPEAKING: 短打断指令已完整, 立即切入新回复
```

### 2.3 Barge-in 毫秒级级联取消与 State Rollback 时序

当模型已超前生成多句、浏览器尚在播放前句时，用户插话打断的真实执行闭环如下：

```mermaid
sequenceDiagram
    participant User as 用户 (Browser AEC)
    participant VAD as VAD / SenseVoice 前端
    participant Orch as DuplexOrchestrator
    participant RWKV as RWKV-7 + StateRingManager
    participant TTS as 流式 TTS + Outbound 队列

    Note over RWKV,TTS: LLM 已超前生成多句，浏览器实际播至 effective_played_ms
    User->>VAD: 用户开始抢话 ("等一下，换个方案")
    VAD->>Orch: 高门限重叠 VAD 触发 + 拼接 240ms Pre-roll
    Orch->>RWKV: 360ms L2 控制切片预测 Incomplete（或短指令停顿 >=200ms 直通）
    Orch->>VAD: SenseVoice CTC + 非人声护盾 + Phase1Arbitrator 词表/时长确认

    par 级联取消
        Orch->>TTS: 立即取消在途 TTS 预取线程 & 清空 WebRTC Opus 发送队列
        Orch->>RWKV: 取消旧的 LLM 生成线程
        Orch->>User: DataChannel 发送 flush_audio 指令（前端静音 <audio> 120ms 抑尾音）
    end

    Orch->>RWKV: 查询最大完整已播快照 (end_pts_ms <= effective_played_ms，否则回退 turn_start)
    RWKV->>RWKV: 独立 Copy Stream 同步 DMA 恢复 state_ (~0.84 ms)
    Orch->>RWKV: 直接衔接干净 `\n\nUser: ...` 对话格式（不注入 `<|interrupted|>` 特殊符）
```

---

## 3. RWKV-7 核心机制与四大专属难点解法

### 3.1 RWKV-7 状态张量精确测算与 Ring Buffer 设计

RWKV-7 采用广义 Delta 规则更新固定大小的矩阵状态：

$$S_t = S_{t-1}\left(\operatorname{diag}(1 + w_{\Delta,t}) - \hat{k}_t(\hat{k}_t \odot a_t)^\top\right) + \tilde{k}_t v_t^\top$$

在 `RWKV-Infer4CUDA` 中，每一层维护三个状态张量（显存物理布局为 `[B, H, K, V]`，与 BlinkDL/FLA `.pth` 落盘布局 `[H, V, K]` 互为转置）：
- `shift0`（`att_x_prev`）：Time-Mixing 的 token-shift 向量，形状 `[C]`（FP16）
- `wkv_state`：广义 Delta 规则矩阵状态，形状 `[H, 64, 64]`（默认 FP16，`use_wkv32: true` 时为 FP32）
- `shift1`（`ffn_x_prev`）：Channel-Mixing 的 token-shift 向量，形状 `[C]`（FP16）

下表给出 **RWKV-7 G1 1.5B** 与 **2.9B** 的精确状态与快照槽体积（`NativeRingPool` 每个快照槽除纯状态外，还打包 `logits` `0.25 MiB` 与采样器惩罚表 `penalties` `0.25 MiB`）：

| 模型规格 | `L / C / H` | 纯 `wkv_state` (FP16 / FP32) | `shift` (FP16) | **纯隐状态体积** | **单快照槽总计（含 logits + 惩罚表）** | 64 槽位 Pinned Host RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RWKV-7 1.5B** | 24 / 2048 / 32 | 6.00 MiB / 12.00 MiB | 0.19 MiB | **6.19 MiB / 12.19 MiB** | **6.69 MiB / 12.69 MiB** | ~428–812 MiB（**0 VRAM**） |
| **RWKV-7 2.9B** | 32 / 2560 / 40 | 10.00 MiB / 20.00 MiB | 0.31 MiB | **10.31 MiB / 20.31 MiB** | **10.81 MiB / 20.81 MiB** | ~692 MiB–1.33 GiB（**0 VRAM**） |

**工程优化设计：Pinned CPU RAM 环形状态池（Zero-VRAM Ring Buffer）**
- 在主机页锁定内存（`cudaHostAlloc`）预分配固定 `64` 槽位，GPU 上仅保留活跃工作状态（C++20 `L2-Plugin` 为 `state_`、`l2_ctrl_state_` 及只读 `l2_ctrl_init_state_` 共 3 份状态，无额外的 `shadow_arbitrate_state` 与 `staging_copy_buf`）。
- 每次存档/恢复快照在独占 GPU Actor 线程上通过独立 CUDA Copy Stream 执行**同步 DMA（`cudaStreamSynchronize`）**；PCIe 4.0 x16 下传输 `10.81 MiB`（2.9B FP16 WKV 槽）实测 Capture **0.81–0.84 ms**、Restore **0.84–1.05 ms**，**Ring Buffer 显存开销严格为 0**。

### 3.2 难点一：静音期“占位符空转衰减（PID）”防护

若在用户沉默期间持续向 RWKV-7 喂入 `[silence]` / `<|listen|>` 占位符，衰减项 $\operatorname{diag}(w_t)$ 会随时间步指数级冲刷历史记忆 $S_t$。本项目采用 **工程硬门控 + 训练恒等正则** 双层防线：

1. **工程侧：静音门控状态冻结（Phase 1 & Phase 2 常驻）**
   - 前端结合近场 RMS 能量阈值与 Silero VAD 概率（连续 `300 ms` 无语音）进入 `SILENCE_FROZEN` 子态。
   - 冻结期间**完全不调用 `rwkv.forward()`**，严格维持 $S_t = S_{t-1}$；仅由外部时钟累加 `silence_duration_ms`。
   - 维护可配置的环形 Pre-roll 音频缓存（`pid_gate.pre_roll_ms`，默认 **`240 ms`**），在 `IDLE` 与 `SPEAKING` 状态持续滚动，确保起音辅音不被切掉。
2. **训练侧：静音帧恒等映射正则（Phase 2 引入）**
   - 现实环境中空调声、键盘声等低幅噪声偶发穿透 VAD 时，模型会收到无语义音频切片并预测 `<|ignore|>`。
   - 在 Phase 2 训练时，对标注为 `<|ignore|>` / 背景底噪的切片步长 $t \in \mathcal{T}_{\text{idle}}$，对衰减门 $w_t$ 与写入键 $k_t$ 施加辅助 PID 防护损失：

$$\mathcal{L}_{\text{PID}} = \frac{1}{|\mathcal{T}_{\text{idle}}|} \sum_{t \in \mathcal{T}_{\text{idle}}} \left( \lambda_w \|1 - w_t\|_2^2 + \lambda_k \|k_t\|_2^2 \right)$$

   - 物理含义：迫使模型在识别到无信息音频帧时自动收敛为恒等变换 $S_t \approx S_{t-1}$，缓解残余噪声导致的记忆漂移。

### 3.3 难点二：播放进度与 State Rollback 的精准对齐

TTS 合成速度通常是播放速度的 5–10 倍，单靠 LLM 生成进度记录快照必然导致“用户没听到的字留在记忆里”。解法如下：

1. **三级对齐时间戳机制**：
   - **分句边界快照**：`StreamingTextChunker` 按标点切出完整子句（首句软标点 ≥ 6 字、后续 ≥ 12 字或硬标点、安全上限 64 字），每切出 1 个 TTS 子句触发 1 次 `StateRingManager::capture`，记录 `snapshot_id` 与 `committed_text`。
   - **子句 → 音频 PTS**：`WebRtcAudioOutputSink` / `DuplexAudioOutputTrack` 按纯语音帧累进单调时间区间 `[start_pts_ms, end_pts_ms]`，回填到对应 `snapshot_id`。
   - **客户端抖动缓冲上报（`playback_ack`）**：浏览器每 100 ms 调用 W3C `pc.getStats()` 读取 `inbound-rtp` 音频轨的 `jitterBufferDelay / jitterBufferEmittedCount`，通过 DataChannel 上报 `{ type: "playback_ack", buffer_ms }`（服务端同时兼容显式 `played_ms` 供单测与自定义客户端使用）；服务端据此计算 `effective_played_ms = max(0, sent_pts_ms - client_buffer_ms)`（无遥测时回退静态 `playback_jitter_compensation_ms: 60`）。
2. **三种并发打断场景的状态策略**：
   - **Barge-in（真抢话）**：严格定位满足 `end_pts_ms <= effective_played_ms` 的最大完整已播 `snapshot_id`（若第 1 句尚未播完则回滚至 `is_turn_start` 快照，杜绝未播尾字残留），DMA 恢复 `state_` 后直接拼接干净的 `\n\nUser: ...` 对话前缀（不注入 `<|interrupted|>` 特殊标记）。
   - **Backchannel（附和：“嗯、对、明白”）**：由独立控制态 `l2_ctrl_state_` + SenseVoice CTC + `Phase1Arbitrator` 识别并忽略，不中断正在播放的语音，也完全不扰动主对话态 `state_`。
   - **False Alarm（咳嗽/BGM/瞬间杂音）**：由 SenseVoice 四头非人声护盾拦截并丢弃，零状态回滚开销。

### 3.4 难点三：超长对话精确回忆补偿（规划预留）

针对 RWKV-7 固定状态容量在 20–30 分钟以上长对话中对早期数字、专有名词精确召回偏弱的问题，可在 `RwkvEngine` / `RWKVBackend` 抽象层预留外挂异步记忆钩子（`EpisodicMemoryHook`，**当前代码库尚未实现**）或未来平滑切换至 **RWKV-8** 混合记忆底座。

### 3.5 难点四：训练与推理时间片严格对齐（Time-Slice Alignment）

为彻底消灭帧率小数漂移，本项目规定时间片长度必须是 **WebRTC 帧长（20ms）** 与 **声学编码器下采样后帧长** 的公倍数：

| 声学前端方案 | 原始输出帧率 | Projector 因果下采样 | 下采样后帧率 | **锁定时间片窗口** | 每时间片 WebRTC 帧数 | 每时间片音频 Token 数 | 实现状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SenseVoiceSmall（主力）** | 16.67 Hz (60ms/帧) | `stride=2` | **8.33 Hz (120ms/tok)** | **360 ms** | 18 帧 | 严格 **3 tokens** | 已实现 |
| **Whisper-small（协议预留）** | 50.00 Hz (20ms/帧) | `stride=5` | **10.00 Hz (100ms/tok)** | **400 ms** | 20 帧 | 严格 **4 tokens** | 仅协议常量 |

---

## 4. 双阶段演进详细方案

### 4.1 Phase 1：L0/L1 工程闭环与状态基座（零训练快速落地）

Phase 1 的核心价值是 **在不消耗训练算力的前提下，先验证 RWKV-7 的全双工实时工程优势**（恒定显存、State Rollback 精度、PID 静音冻结、WebRTC AEC 实测体验）。

- **底座模型**：`BlinkDL/rwkv7-g1-1.5b`（16GB 卡首选）或 `BlinkDL/rwkv7-g1-2.9b`（24GB 卡首选），直接加载官方权重，可叠加轻量 **State Tuning** 初始状态文件定制口语化短句回复风格（引导模型回复简短自然、避免 Markdown 列表与冗长书面语）。
- **听觉前端（全 CPU，0 VRAM 占用）**：
  - `Silero VAD v5`（ONNX，单帧 < 1ms）负责语音端点检测与 PID 静音冻结触发。
  - `sherpa-onnx` 流式 `Zipformer-Bilingual-ZH-EN`（CPU 实时因子 RTF < 0.15，输出流式 Partial 文本延迟 < 80ms）。
- **两级快速话语权仲裁（Phase 1 过渡实现）**：
  1. **快路径（< 100ms）**：静音期间，依据 Silero VAD 尾静音时长（动态阈值：句末有疑问/完整语义 320ms 抢答，句中停顿放宽至 650ms）触发响应；播放期间，语音活动需持续 ≥ 160ms 且能量高于动态门限才进入 `ARBITRATING`，滤除咳嗽/按键声。
  2. **语义校验（100–200ms）**：在 `ARBITRATING` 期间，将流式 ASR 吐出的前 1–3 个字送入轻量仲裁器（优先匹配中文/英文附和短词表如“嗯/哦/对/好的/没错/uh-huh”且无后续新词 → 判定 Backchannel；否则或用户持续发声超过 400ms → 立即触发 Barge-in 并执行 State Rollback）。
- **文本领跑与首句激进分句**：
  - 首句策略：生成满 4–6 个汉字遇到逗号/语气词立即送入流式 TTS 抢首包（TTFA）；
  - 续句策略：按句号/问号/感叹号或 12–18 字语义边界送入 TTS，兼顾自然韵律与细粒度 Snapshot 锚点。

### 4.2 Phase 2：L2 时间片交错单主干原生全双工

当 Phase 1 工程闭环稳定运行后，进入 Phase 2：移除外部 ASR 与启发式打断规则，让 **RWKV-7 直接“听”连续声学特征并原生输出控制 Token**。

#### 4.2.1 模型结构改造

1. **连续声学编码器（推荐 `SenseVoiceSmall` SAN-M Encoder）**：
   - 参数量 ~230M，输出维度 `d_enc = 512`，帧率 `16.67 Hz`，在中文语音、中英混读、情感及非人声事件（笑声、掌声、环境噪声）上表现极强，天然有助于模型区分噪声与人声。
   - **流式分块适配**：采用 **滑动左上下文窗口（Chunked Look-back Streaming）**——每次步进 360ms（6 帧），拼接过去 1.44s（24 帧）历史音频作为左上下文输入 Encoder（无右侧未来帧，零前瞻延迟），只截取当前最新 360ms 对应的 6 帧隐状态送入下游投影层。
2. **因果音频投影层（`CausalAudioProjector`）**：
   - 结构：`CausalConv1d(512, 512, kernel_size=2, stride=2)` → `LayerNorm(512)` → `Linear(512, d_rwkv)` → `GELU` → `Linear(d_rwkv, d_rwkv)`。
   - 参数量仅 ~6M–8M，将 360ms 语音压缩为严格 **3 个连续向量**，直接与 RWKV-7 的 Embedding 空间拼接送入第 0 层。
3. **全双工控制词表扩展**：
   - 复用或新增 7 个专用特殊 Token（保持词表大小对齐 65536 或最小化扩充）：
     - `<|a_start|>`, `<|a_end|>`：包裹单个时间片的连续音频特征向量
     - `<|incomplete|>`：用户话未说完，继续倾听
     - `<|ignore|>`：背景噪声、第三方语音或纯附和（Backchannel），忽略并不中断当前输出
     - `<|response|>`：切入回复，或在说话中途立即响应抢话打断
     - `<|interrupted|>`：显式标记上一句助手输出在此处被用户打断截断
     - `<|eot|>`：本轮助手发言自然结束

#### 4.2.2 时间片交错序列格式（训练与推理 100% 同构）

在每个 360ms 时间片 $k$ 中，模型按严格固定的交错协议运行：

- **场景 A：用户连续说话（模型保持倾听）**
  ```text
  <|a_start|> [e_1, e_2, e_3] <|a_end|> <|incomplete|>
  <|a_start|> [e_4, e_5, e_6] <|a_end|> <|incomplete|>
  <|a_start|> [e_7, e_8, e_9] <|a_end|> <|response|> 好的，我马上帮你查一下 <|eot|>
  ```
- **场景 B：助手说话期间，用户插话附和（“嗯嗯”）→ 模型不中断，无缝续说**
  ```text
  ... <|response|> 这套方案的核心优势在于
  <|a_start|> [e_uh1, e_uh2, e_uh3] <|a_end|> <|ignore|>
  显存占用恒定且支持毫秒级状态回滚。 <|eot|>
  ```
- **场景 C：助手说话期间，用户抢话打断（“等等，换 1.5B 的”）→ 状态回滚后切入新回复**
  ```text
  ... <|response|> 建议先部署 2.9B 模型 <|interrupted|>
  <|a_start|> [e_b1, e_b2, e_b3] <|a_end|> <|incomplete|>
  <|a_start|> [e_b4, e_b5, e_b6] <|a_end|> <|response|> 没问题，那我们直接以 1.5B 版本为准。 <|eot|>
  ```

> **关键设计**：在场景 B 与场景 C 中，线上推理引擎每推进一个 360ms 播放窗口，就会将同步到达的 3 个用户音频特征向量插入文本流；若此时处于静音冻结态，则直接跳过音频片注入，避免 PID 衰减。

#### 4.2.3 单卡 16–24GB 三阶段微调方案

利用 `rwkv-fla`（Flash Linear Attention）的 chunked Triton 训练内核 + BF16 混合精度 + Gradient Checkpointing，单张 24GB 显卡（或 16GB 显卡配合 1.5B 模型与 `batch_size=1` 梯度累积）即可完成全部微调：

| 训练阶段 | 可训练参数 | 核心数据与任务 | 损失函数 | 预估单卡 24GB 显存 |
| :--- | :--- | :--- | :--- | :---: |
| **Stage 2.1 声学对齐** | 仅 `CausalAudioProjector` (~7M) | 中文/双语语音 ASR 转写 + 语音问答（如 WenetSpeech 子集 + 合成对话，约 100–300 小时） | 文本 Next-Token CE Loss | ~9 GB (1.5B) / ~14 GB (2.9B) |
| **Stage 2.2 轮次状态判别** | `Projector` + RWKV-7 LoRA (`r=32`) | 时间片切分对话，学习预测 `<|incomplete|>` / `<|ignore|>` / `<|response|>` | 加权 CE Loss（提高控制 Token 权重 2–3×） | ~13 GB (1.5B) / ~19 GB (2.9B) |
| **Stage 2.3 全双工重叠与抗 PID 精调** | `Projector` + RWKV-7 LoRA (`r=32`) | 重叠抢话、附和插话、背景人声干扰、长静音底噪插槽混合数据 | $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{PID}}$（见 3.2 节） | ~14 GB (1.5B) / ~20 GB (2.9B) |

#### 4.2.4 低成本全双工合成数据管线

由于公开的高质量中文全双工双声道语料极度稀缺，本项目内置自动化数据合成流水线（基于开源中文多轮对话 + 多音色 TTS + 开源噪声/附和集）：
1. **脚本改写**：用强文本 LLM 将普通多轮对话改写为口语短句风格，并标注预期插话点（`barge_in_offset`）和附和点（`backchannel_offset`）。
2. **双轨音频合成与强制对齐**：分别用不同音色合成 User 轨和 Assistant 轨音频，提取精确的字级时间戳（借助 MFA 或 WhisperX/SenseVoice CTC 对齐）。
3. **四类交互场景混音与时间片序列化**：
   - **Normal Turn-taking (40%)**：正常轮换，句中切片标 `<|incomplete|>`，句末标 `<|response|>`。
   - **Barge-in Interruption (25%)**：在 Assistant 播放至第 $k$ 个字时叠入 User 抢话音频，精确在 $k$ 字处截断 Assistant 文本并插入 `<|interrupted|>`。
   - **Backchannel Overlap (20%)**：在 Assistant 播放中途叠入 0.3–0.8s 的“嗯/对/是的”附和音频，标注 `<|ignore|>` 并保持 Assistant 后续文本不断裂。
   - **Noise & Third-Party Chatter (15%)**：叠加 DNS Challenge 环境噪声或低音量第三方对话，标注 `<|ignore|>` 并加入 PID 恒等约束掩码。

---

## 5. 关键模块选型对比与资源预算

### 5.1 核心组件实现现状（已落地 vs. 远期规划）

| 模块 | 生产默认（C++20） | Python 开发版 | 显存占用 | 延迟表现 | 说明 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **RWKV-7 推理引擎** | 静态链接 `RWKV-Infer4CUDA` W8A16 | C ABI `rwkv_duplex_bridge` | ~2.92 GiB（权重）+ 320 MiB（GPU Emb） | 4.6–6.8 ms/tok | `RWKV_CUDA_GRAPH=1` 覆盖文本 decode/prefill（`forward_embeds` 走 eager CUDA） |
| **VAD** | `Silero VAD v5` ONNX（CPU） | 同左（`RMSVad` 兜底） | 0 GB | < 1 ms/帧 | 跨平台零显存 |
| **Phase 1 ASR** | 浏览器 Web Speech API / 文本输入 | `sherpa-onnx` 流式双语 Zipformer 或浏览器 ASR | 0 GB (CPU) | < 80 ms | C++20 生产模式推荐使用 Phase 2 本地 SenseVoice |
| **Phase 2 编码器 + ASR** | `SenseVoiceSmall` INT8 ONNX + 25 MB CTC + `NativeAudioAdapter`（52 MB Eigen3） | 同左（不含 `NativeAudioAdapter`） | 0 GB (CPU) | ~92 ms/360ms 切片，70–145 ms CTC | 360 ms 控场与整句 CTC 各自独立编码；`Native Audio-In` 整句编码与 CTC 共享特征（`Whisper-small` 仅保留协议常量） |
| **流式 TTS** | `Matcha-zh-en`（默认）/ `Kokoro-v1.1-zh`（`sherpa-onnx` CPU）/ `Edge-TTS`（OpenSSL WSS） | `Kokoro` / `Edge-TTS` / `ToneTestTTS` | 0 GB | 41–113 ms（Matcha）/ 238–343 ms（Edge） | 支持通话中热切换（`CosyVoice2-0.5B` 与 `RWKVTTS` 属于未实现的远期备选） |
| **WebRTC 服务端** | `libdatachannel` + `libopus` + `cpp-httplib` | `FastAPI` + `aiortc` | CPU | 局域网 < 20 ms | 零外部媒体服务器依赖 |

> 注：下表 5.2 为早期 PyTorch BF16 设计估算；实际基于 `RWKV-Infer4CUDA` W8A16 + CPU ONNX 前端与 CPU 离线 TTS 的 2.9B 实测整卡占用仅约 **5.0–5.3 GB**（见第 10 节与 README 实测表）。

### 5.2 早期 BF16/PyTorch 显存估算参考

> 以下为 Phase 1 设计初期的 PyTorch BF16 估算表（保留作对比参考；当前默认 C++20 W8A16 零 PyTorch 引擎显存占用已大幅降低）。

| 组件 | 档位 A：16GB 甜点版（1.5B + Kokoro） | 档位 B：24GB 规划档（2.9B + CosyVoice2，未实现） |
| :--- | :---: | :---: |
| **RWKV-7 主干权重 (BF16)** | 3.05 GB (`1.5B`) | 5.90 GB (`2.9B`) |
| **RWKV-7 活跃状态区 (3 槽位 FP32)** | 0.04 GB | 0.07 GB |
| **音频前端** | Phase 1: 0 GB (CPU) / Phase 2: 0.55 GB (`SenseVoice` FP16) | Phase 1: 0 GB (CPU) / Phase 2: 0.55 GB (`SenseVoice` FP16) |
| **Audio Projector (Phase 2)** | 0.02 GB | 0.03 GB |
| **流式 TTS 模型** | 0.85 GB (`Kokoro-82M-zh`) | 5.20 GB (`CosyVoice2-0.5B` FP16) |
| **PyTorch CUDA 上下文与峰值激活** | ~1.50 GB | ~2.20 GB |
| **合计推理显存占用** | **~5.46 GB (Phase 1) / ~6.03 GB (Phase 2)** | **~13.37 GB (Phase 1) / ~13.95 GB (Phase 2)** |
| **显存安全余量** | **> 9.5 GB（16GB 卡极其充裕）** | **> 9.5 GB（24GB 卡游刃有余）** |

### 5.3 端到端延迟拆解预算

#### A. 正常对话首声响应（TTFA，用户停顿结束 → 浏览器出首声）
| 环节 | Phase 1 预算 | Phase 2 预算 | 说明 |
| :--- | :---: | :---: | :--- |
| 浏览器采集 + Opus 编码 + 上行传输 | 30 ms | 30 ms | 20ms 打包 + 局域网 10ms |
| VAD / 感知前端处理 | 75 ms | 70–145 ms | Phase 1 为 Zipformer；Phase 2 为 SenseVoice 整句 CTC 或 Adapter |
| RWKV-7 生成首句前 6 个 Token | 65 ms | 35–45 ms | 2.9B W8A16 CUDA Graph 单步 ~5–6 ms |
| 流式 TTS 首块音频合成 | 41–113 ms | 41–113 ms | 本地 Matcha-zh-en CPU 实测区间（云端热连接 Edge-TTS 约 238–343 ms） |
| Opus 打包 + 下行传输 + 浏览器 Jitter Buffer | 60 ms | 60 ms | WebRTC Audio Track 实测由 `pc.getStats()` 动态校准 |
| **合计端到端 TTFA** | **~270–340 ms** | **~250–350 ms** | 处于人类自然对话响应区间 |

#### B. 说话中途打断响应（Barge-in → 停播 + 状态回滚完成）
| 环节 | 延迟预算 | 说明 |
| :--- | :---: | :--- |
| WebRTC 上行音频到达 | 30 ms | 20ms 帧 |
| VAD 激活 + 重叠确认（L2 切片 / 短爆发 + CTC 仲裁） | 140–220 ms | 过滤附和与非人声误打断 |
| 级联取消（停 TTS + 清 Outbound + 下发前端 `flush_audio`） | 15 ms | 异步事件广播 |
| RWKV-7 State Ring Buffer DMA 原子回滚 | < 1.1 ms | Pinned CPU RAM → GPU 同步 DMA |
| **合计打断切换耗时** | **~190–265 ms** | 听感接近真人即时收声 |

---

## 6. WebRTC 浏览器交互与可观测调试台

浏览器控制台不仅用于体验对话，更是全双工时序调试的核心仪器：

1. **浏览器侧音频约束与实时抖动缓冲校准**：
   ```javascript
   const stream = await navigator.mediaDevices.getUserMedia({
     audio: {
       channelCount: 1,
       sampleRate: 48000,
       echoCancellation: true,
       noiseSuppression: true,
       autoGainControl: true,
     }
   });
   ```
   - 支持通话中独立热切换 **自带降噪（NS/AGC）** 与 **回声消除（AEC）**；
   - 连接建立后每 100 ms 调用 `pc.getStats()` 读取 `inbound-rtp` 音频轨的 `jitterBufferDelay / jitterBufferEmittedCount`，通过 DataChannel 上报 `{ type: "playback_ack", buffer_ms }` 实时校准服务端回滚时钟；
   - 收到服务端 `flush_audio` 控制帧时，前端立即将 `<audio id="remoteAudio">` 静音 120 ms，抑制打断瞬间残留的抖动缓冲尾音。
2. **DataChannel 实时遥测协议（JSON Events）**：
   - `state_transition`：实时高亮当前 FSM 状态与 PID 静音冻结指示灯（`FROZEN`）。
   - `transcript`：区分展示“已听达的助手文本（实色）”、“已生成但未播出的超前文本（半透明）”以及“被 Barge-in 截断并回滚丢弃的文本（删除线）”，直观验证 State Rollback 精度。
   - `latency_metrics`：实时展示每轮 TTFA、打断延迟、RWKV 单步耗时、Ring Buffer DMA 耗时/槽位占用与显存状态。
   - `context_snapshot`：实时联动回滚的 `RWKV 原始上下文` 查看器。
   - 控制指令：支持在线开关 **PID 静音冻结**、调节近场 RMS 门限、热切换 TTS 后端与重置会话。

---

## 7. 推荐代码仓库结构与核心接口契约

### 7.1 项目目录树

```text
RWKV-Full-Duplex/
├── configs/
│   ├── phase1_1.5b_kokoro.yaml       # 16GB 单卡默认配置
│   ├── phase1_2.9b_cosyvoice.yaml    # 24GB 高品质配置
│   └── phase2_l2_sensevoice.yaml     # Phase 2 原生微调与推理配置
├── docs/
│   └── ARCHITECTURE.md               # 本架构设计文档
├── src/
│   └── rwkv_duplex/
│       ├── protocol/
│       │   ├── timeslice.py          # 训练与推理共享的 Time-Slice 格式与控制 Token 定义
│       │   └── events.py             # 内部异步事件与 DataChannel JSON 协议
│       ├── core/
│       │   ├── rwkv_backend.py       # RWKV-7 推理抽象 (CUDA / rwkv-fla 适配器)
│       │   ├── state_ring_buffer.py  # Pinned RAM 环形状态快照队列与毫秒级回滚
│       │   ├── pid_gate.py           # 静音门控状态冻结 (Skip-Step) 模块
│       │   ├── fsm.py                # 全双工 Turn-Taking 状态机
│       │   ├── arbitrator.py         # Phase 1 轻量仲裁 / Phase 2 原生控制 Token 仲裁
│       │   └── orchestrator.py       # 全双工总编排器 (级联取消 + 播放进度对齐)
│       ├── perception/
│       │   ├── vad.py                # Silero VAD + Pre-roll 环形缓冲
│       │   ├── asr_sherpa.py         # Phase 1 流式 Zipformer ASR
│       │   └── audio_encoder.py      # Phase 2 SenseVoice/Whisper 连续编码器 + CausalProjector
│       ├── speech/
│       │   ├── text_chunker.py       # 首句激进 + 后续语义流式分句器
│       │   ├── tts_base.py           # 流式 TTS 统一接口
│       │   ├── tts_kokoro.py         # Kokoro-82M-zh 适配器
│       │   └── tts_cosyvoice.py      # CosyVoice2-0.5B 适配器
│       ├── server/
│       │   ├── app.py                # FastAPI 信令入口与静态页面托管
│       │   └── webrtc_session.py     # aiortc PeerConnection / 可中断 AudioTrack / DataChannel
│       └── training/                 # Phase 2 专属：数据合成与三阶段微调
│           ├── synth_duplex_data.py  # 双轨重叠/抢话/附和/底噪数据合成管线
│           ├── pid_loss.py           # 静音帧恒等映射正则损失 L_PID
│           └── train_l2.py           # Stage 2.1 ~ 2.3 微调脚本 (rwkv-fla)
├── web/                              # 浏览器 WebRTC 客户端 + 调试可视化台
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── tests/
│   ├── test_state_rollback.py        # 状态快照克隆安全与精确回滚单测
│   ├── test_pid_silence.py           # 60s/300s 静音空转记忆保持对比实验
│   └── test_timeslice_consistency.py # 训练与推理格式 100% 一致性测试
└── pyproject.toml
```

### 7.2 核心 Python 接口契约

为保证 Phase 1 到 Phase 2 的平滑演进，三个底层核心契约在项目启动时即锁定：

```python
from dataclasses import dataclass
from typing import Protocol, Sequence
import torch

@dataclass(frozen=True)
class StateSnapshotMeta:
    snapshot_id: int
    turn_id: int
    token_count: int
    committed_text: str
    start_pts_ms: float | None = None
    end_pts_ms: float | None = None

class RWKVStateHandle:
    """封装单次推理的 RWKV-7 状态张量，强制隔离 in-place 写入风险。"""
    att_x_prev: torch.Tensor   # [L, C] BF16
    ffn_x_prev: torch.Tensor   # [L, C] BF16
    wkv_state: torch.Tensor    # [L, H, 64, 64] FP32

class RWKVBackend(Protocol):
    def alloc_state(self) -> RWKVStateHandle: ...
    def forward_tokens(
        self, token_ids: Sequence[int], state: RWKVStateHandle
    ) -> torch.Tensor:
        """Phase 1 & 2 文本/控制 Token 前向，返回末尾 logits [V]。"""
        ...
    def forward_embeds(
        self, embeds: torch.Tensor, state: RWKVStateHandle
    ) -> torch.Tensor:
        """Phase 2 连续音频特征前向，embeds 形状 [T, C]，返回末尾 logits [V]。"""
        ...

class StateRingBuffer(Protocol):
    def capture(self, state: RWKVStateHandle, meta: StateSnapshotMeta) -> int:
        """深拷贝并异步 DMA 至 Pinned CPU RAM，返回 snapshot_id。"""
        ...
    def bind_audio_pts(self, snapshot_id: int, start_pts_ms: float, end_pts_ms: float) -> None:
        """由 OutboundAudioTrack 回填实际播放时间区间。"""
        ...
    def rollback_to_pts(self, played_ms: float, target_state: RWKVStateHandle) -> StateSnapshotMeta:
        """定位已播出的最后合法快照并原子恢复至 target_state。"""
        ...
```

---

## 8. 评测基准与分阶段实施里程碑

### 8.1 核心评测与回归套件

1. **PID 静音退化基准测试（`tests/test_pid_silence.py`）**：
   - 在对话开头注入 5 组随机数字/事实（Needle-in-Voice），随后插入 30s / 60s / 300s 模拟静音（分别对比“无门控喂入占位符”、“开启工程 State Freeze”、“Phase 2 + $\mathcal{L}_{\text{PID}}$ 底噪穿透”三种模式），评测事实召回准确率。
2. **State Rollback 精确度回归（`tests/test_state_rollback.py`）**：
   - 模拟播放至第 $k$ 字被抢话打断后，向模型追问“你刚才说到哪里停下了？”与新问题，验证模型不会泄漏第 $k+1$ 字之后的未播出内容，且状态张量与“只喂入前 $k$ 字的基线状态”完全数值一致（`max_abs_diff == 0`）。
3. **全双工对话自动仿真评测（离线双工压测）**：
   - 使用固定测试音频集（含正常轮换、中途抢话、附和、多人背景噪声）自动回放，统计 TTFA (P50/P95)、Barge-in 响应耗时、附和误打断率与 30 分钟连续压测显存曲线。

### 8.2 实施里程碑（Milestones）

| 里程碑 | 核心目标 | 关键交付物 | 验收标准 |
| :--- | :--- | :--- | :--- |
| **M1：RWKV-7 状态基座与离线仿真** | 打通 RWKV-7 1.5B/2.9B 推理、`StateRingBuffer` 与 `PIDGate` | `rwkv_backend.py`、`state_ring_buffer.py`、`pid_gate.py` 及自动化测试集 | 单次快照/回滚 < 2ms；回滚状态 `max_abs_diff == 0`；60s 静音事实召回率 100% |
| **M2：Phase 1 WebRTC 端到端实时全双工 Demo** | 集成 WebRTC (AEC)、Silero VAD、Sherpa-ONNX 流式 ASR、Kokoro 流式 TTS 与调试面板 | 可运行的 FastAPI + `aiortc` 后端与浏览器可视化前端 | 浏览器直连实时通话；TTFA ≤ 350ms；说话中途随时打断无回声死循环，面板可见精准截断回滚 |
| **M3：Phase 2 连续声学接入与数据/微调管线** | 接入 `SenseVoiceSmall` 流式编码器 + `CausalAudioProjector`，完成双工数据合成与三阶段微调 | `audio_encoder.py`、`synth_duplex_data.py`、`train_l2.py`、`pid_loss.py` | 单卡 24GB 跑通 Stage 2.1–2.3；`<incomplete>/<ignore>/<response>` 离线准确率 ≥ 90% |
| **M4：Phase 2 原生 L2 上线与性能闭环** | 无缝替换 Phase 1 前端，完成全双工对比消融评测与长时压测 | L2 模型权重与配置、Phase 1 vs Phase 2 完整评测报告、快慢双脑异步扩展接口 | 附和误打断率 ≤ 5%；TTFA ≤ 280ms；连续 30 分钟通话 VRAM 零增长 |

---

## 9. 未来演进预留（Post-M4）

- **“快慢双脑”异步委派**：在 `orchestrator.py` 预留 `AsyncToolWorker` 钩子，当 RWKV-7 前台识别到搜索/复杂推理/工具调用意图时，立即口头稳场（如“稍等，我帮你查一下”），后台异步调用强模型或外部 Tool，结果返回后作为系统事件安全注入当前状态并在自然停顿处播报。
- **RWKV-8 底座平滑升级**：待 RWKV-8 混合注意力/ROSA 权重成熟后，仅需新增一个 `RWKVBackend` 实现类即可无损提升超长通话精确回忆能力。

---

## 10. 实际落地实现与真卡基线实测（RWKV-Infer4CUDA）

实际工程已将推理后端直接对接本地 **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)**（通过 `native/rwkv_duplex_bridge.dll` C ABI 直连 `rwkv_infer_core.lib`），无需额外 PyTorch 推理显存开销，并在 **RTX 5070 Ti Laptop GPU（12 GB GDDR7, `sm_120`, CUDA 13.0）+ `rwkv7-g1m-2.9b-w8a16.rwkvq`** 上完成 M1 + M2 全量验证：

| 验证项 | 实测结果 | 备注 |
| :--- | :--- | :--- |
| **模型权重显存（2.9B W8A16）** | **2,924 MiB**（+ 320 MiB GPU Emb） | 系统整卡已用约 5.0 GB / 12.2 GB，剩余 > 7.2 GB VRAM |
| **单步 Decode 速度 (`RWKV_CUDA_GRAPH=1`)** | **5.84 ms/tok（171.1 tok/s）** | 远超实时语音播报速率，首句 6 tok 仅 ~35ms |
| **Pinned CPU RAM Ring Buffer 槽位大小** | **10.81 MB / slot**（FP16 WKV） | 64 槽位全驻留主机页锁定内存，GPU 额外显存为 0 |
| **State Snapshot / Rollback DMA 耗时** | Capture **0.82 ms** / Restore **0.89–1.06 ms** | 立即回滚 logits 差值严格 **`0.0`（逐比特无损）** |
| **60 秒静音 PID 记忆保持测试** | 跳过 3,000 静音帧，安全码 `847291` **100% 精准召回** | 无门控 60s 占位空转导致 logits 漂移高达 `5.914` |
| **Phase 2 `forward_embeds_f16` 对齐** | `argmax` 100% 一致，`max_abs_err = 0.031` | 已为后续 SenseVoice/Whisper 连续声学特征接入打通零拷贝通路 |
| **端到端全双工打断与附和实测** | 附和“嗯，对”不断播；Barge-in `0.89ms` 回滚至已播截断点并无缝续答 | 全部 14 项 `pytest` 测试通过 |

---

## 11. Phase 2 L2 实训落地、零 PyTorch 部署与 L2-Hybrid 双状态架构

基于上述基座，项目已完整落地 Phase 2 L2 训练与本地零 PyTorch 推理闭环（详见 [docs/PHASE2_L2_GUIDE.md](PHASE2_L2_GUIDE.md)）：

### 11.1 40h SmoothConv 三阶段云端微调（Colab L4）
- **底座模型**：`rwkv7-g1n-2.9b-20261212-ctx65536`（`L=32, C=2560, V=65536`），复用预留词表尾部 6 个控制 Token（`65530..65535`：`AUDIO_START`、`AUDIO_END`、`INCOMPLETE`、`IGNORE`、`RESPONSE`、`INTERRUPTED`）及 `EOT=0`。
- **数据集与预处理（`prepare_smoothconv.py`）**：500 条真实双声道中文对话（`qualialabsAI/SmoothConv`，`19.66h` 立体声 × 双视角 = **`39.32h`**，切分为 `3,435` 训练 / `180` 验证窗口），采用 1.80s 严格因果左窗口（zero lookahead）提取冻结 `SenseVoiceSmall` 512d 声学特征。
- **关键训练稳定化策略（`train_l2.py`）**：
  - 类别均衡交叉熵权重（`IGNORE=2.0, INCOMPLETE=2.5, RESPONSE=6.0, INTERRUPTED=8.0, EOT=2.0`），缓解对话中长段 `<|incomplete|>` 类别偏斜；
  - `emb.weight` / `head.weight` 仅对控制行 `65530..65535` 启用梯度并设置 `weight_decay=0.0`，确保 `0..65529` 原始文本词表零漂移；
  - Stage 2.3 引入 `L_PID` 静音状态恒等正则（`0.1302 → 0.1181`），最终验证集 `val_loss=1.5580`、`ctrl3_overall=90.3%`（`<|incomplete|> 96.7%`, `<|ignore|> 88.9%`, `<|response|> 70.1%`, `<|interrupted|> 82.7%`）。

### 11.2 零 PyTorch 本地合并、W8A16 量化与推理前端
- **紧凑增量合并（`scripts/merge_l2_delta_to_pth.py`）**：云端仅回传 `90.25 MB` 的 `l2_delta.npz`（192 个 LoRA 矩阵 + 6 个控制 Token 嵌入/输出行），本地纯 NumPy Memmap 直接合并进原始 BlinkDL 单共享存储 `.pth`，与云端 PyTorch 合并权重逐张量校验误差 **`max_mean_err = 7.35e-10`、`max_std_err = 8.85e-09`**，再经 `rwkv_quantize.exe --format w8a16` 量化为 `2.99 GB` `.rwkvq`。
- **零 PyTorch 本地音频前端（`perception/audio_encoder.py`）**：
  - `KaldiLfrFrontend`（纯 NumPy 80-mel + LFR(7,6) + CMVN，与 FunASR 余弦相似度 `0.9981`）
  - INT8 量化 `sensevoice_encoder.onnx`（`214.48 MB`，与 FP32 余弦相似度 `0.9878`）
  - `NumpyCausalAudioProjector`（`32.03 MB`，与 PyTorch 最大绝对误差 `5.9e-5`）
  - `SenseVoiceCtcDecoder`（`25.33 MB` `sensevoice_ctc.npz`，经 HTTP Range 从官方权重提取，复用同一 ONNX 编码器实现 70–145ms 本地离线中文/英文带标点 ASR）。

### 11.3 L2-Hybrid 双状态全双工融合架构
针对 40h 纯闲聊数据在开放域语义长答上的客观数据量边界，本地运行时在 `L2-Pure` 之外默认提供 **L2-Hybrid** 模式：
- 在**同一份 2.9B W8A16 权重**上仅额外分配 1 个 `10.81 MB` 控制状态 `_l2_ctrl_state`：
  - `_l2_ctrl_state` 专注执行训练好的 360ms 原生控制流（`<|incomplete|> / <|ignore|> / <|response|>`），单时间片耗时 **100–103 ms / 360 ms 预算**（3.5× 实时余量），未见真实双声道音频 3 分类控制准确率 **85.4%**（`<|incomplete|> 99.0%`）；
  - 主状态 `_state` 承接本地 `SenseVoiceSmall` CTC 转写文本与完整 2.9B 中文对话能力，并配合 `StateRingBuffer` 实现播放进度对齐的 **< 1 ms** 打断回滚与附和免疫；
  - 实测 RTX 5070 Ti 端到端多轮真实语音对话 `TTFA = 80.7 – 89.2 ms`，静音期 `0` 误触发，`L_PID` 21.6 秒连续静音后随机验证码 `936418` 依然 100% 召回，全部 21 项单元测试通过。

---

## 12. 架构升级：SenseVoice 四头富感知与 44 MB 热插拔 L2 控制插件（v0.3）

在不改动上游 `RWKV-Infer4CUDA` 任何一行代码（保持与 `Alic-Li/rwkv_lightning_cuda` 同步零冲突）的前提下，v0.3 完成了两项关键升级：

### 12.1 零额外耗时 SenseVoice 四头富感知（Step 1）
- 在整句 / 抢话缓冲的 CTC 前向中，`SenseVoiceCtcDecoder.decode_full` 利用原有 `[4 + T_lfr, 512]` 编码输出的前 4 帧同步解码 `[lang, emotion, event, itn]`（屏蔽 `<|EMO_UNKNOWN|>` 25009 防止情绪头坍缩；C++20 对 `<= 2.2s` 且 `auto` 判为 `ja/ko/yue` 的短音频还会触发一次 `zh` 提示重编码防误识别）：
  - **非人声防误打断护盾**：在 `DuplexOrchestrator` 中拦截 `<|Cough|>`、`<|Sneeze|>`、`<|Breath|>`、`<|BGM|>`、`<|Applause|>` 与无文本 `<|Laughter|>`；
  - **无感共情提示注入**：非中性情绪（生气/开心/低落/紧张/惊讶等）与笑声/哭泣事件仅作为 `[情绪:...]` 前缀注入 RWKV-7 递归状态，UI 气泡保留干净原文；
  - **脚本优先的多语种音色路由**：Python `EdgeStreamingTTS.select_voice` 与 C++20 `EdgeTtsBackend::select_voice` 均以**助手回复文本自身的文字脚本**（假名 / 谚文 / 汉字 / 拉丁字母）为主路由，保守参考 SenseVoice `lang` 提示（C++20 仅在 `preferred_lang == "yue"` 且文本含粤语标记词时切 `zh-HK`），避免短语音 LID 误判导致选错音色。

### 12.2 44 MB 热插拔 L2 控制插件（Step 2，零底座修改）
- **零上游冲突的隐状态导出**：直接复用 `RWKV-Infer4CUDA` `forward.cu` 原生支持的 `embed_in->d_hidden_out`，在 C++20 `rwkv_engine.cpp` 与 Python 桥接 `native/rwkv_duplex_bridge.cpp` 中封装 `forward_embeds_hidden_f16`。相比 `L2-Hybrid` 每切片需 5 步嵌入 + 1 步 `forward_decode(ctrl_id)`（2 次 GPU 前向共 6 步），`L2-Plugin` 仅需 **1 次 GPU 前向（3 步音频嵌入）**，将单切片 GPU 推理降至 **`8.83–9.11 ms`**（注：上游 `RWKV-Infer4CUDA` 未改动时 `forward_embeds` 内部仍会执行一次 `lm_head`，若需跳过需修改上游 `forward.cu`）。同时，编排器在 `L2-Plugin` / `Native Audio-In` 模式下跳过 `lookup_raw_embeds_f16`，避免在 GPU 上额外懒加载第二份 320 MiB `raw_emb_f16`。
- **三合一轻量插件（总计 `44.06 MB`）**：
  1. 富上下文 `CausalAudioProjector`（`34.04 MB`）：零初始化残差投影融合 360 ms 控场前向提取的 SenseVoice `[emo_vec, event_vec]` `1024d` 隐向量；
  2. RWKV-7 State Tuning `ctrl_init_state.pth`（`10.01 MB` BF16，`[32, 40, 64, 64]`）：经 `[K,V] → [V,K]` 数学探针自动对齐，Colab BF16 `FLA` ↔ 本地 RTX 5070 Ti W8A16 `RWKV-Infer4CUDA` 实测余弦相似度 **`cos = 0.99994`**；
  3. 纯 NumPy / C++20 3 路控制头 `ctrl_head.npz`（**`15 KB`**，`Linear(2560 → 3)`）。
- **真机实测与消融（RTX 5070 Ti + 官方原版 `.rwkvq`）**：
  - 未见双声道盲测：`overall = 77.1%`、`macro_f1 = 63.6%`（`incomplete R=90.9%/F1=84.9%`、`ignore R=89.9%/F1=86.4%`），**关闭 State Tuning 消融降至 `64.2% / 59.2%`**（实证 10 MB 初始状态带来 **`+12.9%`** 绝对增益）；
  - **零样本跨版本热插拔**：将 `G1n` 训练的 44 MB 插件直接插到从未见过的官方旧版 **`g1m-2.9b-w8a16.rwkvq`** 上，盲测结果同为 **`77.1% / 63.6%`**；
  - 真实多轮语音打断回滚耗时 `1.4 ms`，全套 **`35 / 35` 项测试**（含全部真机 GPU 测试）通过。

### 12.3 L2-Plugin 与 L2-Hybrid 具体实现对比

两种模式共享同一底层设计：**单份 RWKV-7 2.9B W8A16 权重 + 两路隔离 `10.31 MiB` 工作状态**（`l2_ctrl_state_` 专职每 360 ms 听觉轮次/打断控制并在 `L2-Plugin` 中从只读 `l2_ctrl_init_state_` 重置；`state_` 隔离承接本地 SenseVoice 四头 CTC 文本与 `< 1 ms` `10.81 MiB`/槽 `StateRingBuffer` 回滚），核心差异如下：

| 对比维度 | **L2-Plugin（默认推荐）** | **L2-Hybrid（LoRA 合并版）** |
| :--- | :--- | :--- |
| **底座权重是否修改** | **0 修改**（直接加载任意官方原版 2.9B `.rwkvq`） | 需合并 LoRA `r=32` + 尾部 6 个词表控制行（`65530..65535`） |
| **控制脑编程方式** | **10.01 MB RWKV-7 State Tuning**（`ctrl_init_state.pth`） | LoRA 权重微调 + 词表控制 Token |
| **音频投影输入** | `6×512` 声学帧 + **`[emo_vec, event_vec]` 1024d** 残差融合（34.04 MB） | 仅 `6×512` 声学帧（32.03 MB） |
| **控制输出方式 & 耗时** | `forward_embeds_hidden_f16`（1 次前向 3 步）→ **15 KB `ctrl_head`**（**8.8–9.1 ms**） | `forward_embeds_f16`（5 步）+ `forward_decode`（1 控制 token）= 2 次前向共 6 步（**~14 ms**） |
| **附加体积 / 依赖** | **44.06 MB** 插件 + 自备官方 2.9B 底座 | **3.06 GB** 合并整模型（开箱即用）+ 32 MB Projector |
| **跨官方底座热插拔** | **支持**（`G1n` → `G1m` 已实测，未来 `G1o/G1p` 免重训） | 不支持（与训练底座绑定） |
| **官方底座权重状态** | **完全冻结只读**（原版权重零修改） | 经 LoRA（`r=32`）合并修改 |
| **是否支持 `L2-Pure` 无 ASR** | 否（专注生产级双工控制） | **支持**（Python 版将 `phase2_mode` 切为 `"pure_l2"`） |

---

## 13. 纯 C++20 零 Python 独立引擎架构（`cpp/`）

为彻底消除终端用户的 Python / PyTorch / CUDA Toolkit / Conda 环境门槛，同时 100% 保留浏览器原生 WebRTC AEC/NS/AGC，系统提供纯 C++20 跨平台独立可执行程序（`rwkv-duplex.exe` / `rwkv-duplex`）：
- **静态链接上游 `RWKV-Infer4CUDA`（0 行改动）**：直接复用 `ModelBackend`、W8A16 `.rwkvq`、`RWKV_CUDA_GRAPH=1`（文本 decode/prefill）、State Tuning `.pth` 与 `cudaHostAlloc` 64 槽位页锁定状态环；
- **纯 C++20 WebRTC 媒体与信令栈**：基于 `libdatachannel` + `libopus` + `cpp-httplib` 实现 48 kHz Opus 双工音频轨（1 ms 定时器发送队列、连续跨块无补零缓冲、VPN `198.18.0.0/15` ICE 候选过滤、有状态 15-tap FIR `Resampler48To16`）与 JSON DataChannel（含 100 ms `pc.getStats()` `playback_ack`）；
- **内置保活长连接 Edge-TTS、本地 `sherpa-onnx` TTS 与零 Python 模型下载器**：原生实现 `Sec-MS-GEC v2`、OpenSSL 保活 WSS 长连接、后台异步预热（`warmup_async()`）与 `dr_mp3` 浮点流式解码（热连接首声延迟 **238 – 343 ms**，连续句 0% 丢包），内置 Matcha-zh-en（含 Vocos ~125 MB）与 Kokoro-v1.1-zh（~168 MB）离线合成支持及 `--download-plugin` / `--download-tts` 断点续传拉取器；
- **全双工对话鲁棒性增强**：可配置连续 Pre-roll（默认 `240 ms`，覆盖全部状态）、短语音 CJK 防误判复核、短爆发抢话直通确认、800 ms 硬静音兜底、跨轮衰减重复惩罚（`decay_sampler`）、1:1 跟随真实播放进度的白/蓝字幕同步，以及前端实时联动回滚的 `RWKV 原始上下文` 查看器。



