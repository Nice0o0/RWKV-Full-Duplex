# RWKV-Full-Duplex System Architecture & Implementation Design

[English](ARCHITECTURE_EN.md) | [简体中文](ARCHITECTURE.md)

> **Version**: v0.6 (Pure C++20 Zero-Python Runtime · Recommended Default Zero-ASR `Native Audio-In v2.1.1` + 44 MB Turn-Control Branch / Optional Frozen-Backbone `L2-Plugin` + Optional Python Dev Runtime)  
> **Target Hardware**: Single consumer NVIDIA GPU (12–24 GB VRAM)  
> **Evolution Roadmap**: Two-phase architecture (Phase 1 engineering & state foundation → Phase 2 L2 360ms turn-control, `L2-Plugin`, and default Zero-ASR `Native Audio-In v2.1.1`)

---

## 1. Project Goals & Core Architectural Principles

### 1.1 Target Metrics

This project unlocks the structural advantages of **RWKV-7 ("Goose")** — constant `O(1)` memory and per-step latency, recurrent state-machine tracking, and sub-millisecond zero-recompute State Rollback — to deliver a real-time, observable, evolvable full-duplex voice assistant on a single consumer GPU over **browser WebRTC**.

| Metric | Phase 1 Target (Engineering Base) | Phase 2 Target (L2 Native Full-Duplex) |
| :--- | :--- | :--- |
| **End-to-End Time-to-First-Audio (TTFA)** | P50 ≤ 350 ms / P95 ≤ 500 ms | P50 ≤ 280 ms / P95 ≤ 400 ms |
| **Barge-in Cascade Cancel + State Rollback** | ≤ 250 ms (including VAD confirmation) | ≤ 200 ms (native `<incomplete>` + overlap confirmation) |
| **State Rollback Alignment Error** | Clause-level boundary alignment (zero unheard tail leakage) | Clause-level boundary alignment (zero unheard tail leakage) |
| **Backchannel False-Interrupt Rate** | ≤ 15% (rules + lexicon check) | ≤ 5% (`L2-Plugin` + CTC & lexicon arbitrator) |
| **Long-Silence Memory Retention (60s / 300s)** | 100% zero decay (hard State Freeze gate) | ≥ 98% (hard gate + training `L_PID` dual guard) |
| **Long-Call VRAM Stability (≥ 30 min)** | Strictly `0` growth slope (`O(1)`) | Strictly `0` growth slope (`O(1)`) |
| **Single-GPU VRAM Ceiling** | 16 GB GPU ≤ 8 GB / 24 GB GPU ≤ 16 GB | 16 GB GPU ≤ 10 GB / 24 GB GPU ≤ 18 GB |

### 1.2 Four Non-Negotiable Architectural Invariants

1. **Single Runtime, Two Phases**: Phase 1 (text/ASR input) and Phase 2 (continuous acoustic encoder features) share the exact same WebRTC transport, `DuplexOrchestrator`, `StateRingBuffer`, `PIDSilenceGate`, and streaming TTS pipeline, swapping only the acoustic frontend and turn-taking controller.
2. **Playback Clock as Source of Truth**: Every RWKV-7 state snapshot is anchored to outbound audio Presentation Timestamps (PTS) and client jitter-buffer telemetry rather than LLM token generation time, eliminating context pollution when generation runs ahead of playback.
3. **Strict RWKV-7 State Safety**:
   - Never feed repeated silence placeholder tokens during pure silence (prevents Placeholder Idling Decay).
   - Never hold aliased references to RWKV-7 recurrent tensors without copying into the Pinned CPU RAM Ring Buffer (prevents in-place kernel overwrites).
4. **100% Training–Inference Time-Slice Parity**: Offline Phase 2 data preparation and the online streaming engine share the exact same `TimeSliceProtocol` (360 ms / 3 audio tokens) implementation.

---

## 2. System Topology & Real-Time Dataflow

### 2.1 Layered Architecture

```mermaid
flowchart TB
    subgraph Client["Browser Client (WebRTC + Native AEC)"]
        Mic["Microphone Capture (getUserMedia AEC/NS/AGC)"]
        Spk["Remote Audio Playback (<audio> + 100ms pc.getStats() jitter ack)"]
        UI["Observability Console (FSM / Latency / Rollback / Raw Context)"]
    end

    subgraph Transport["Real-Time Transport (C++20 libdatachannel+libopus / Python FastAPI+aiortc)"]
        WS["HTTP Signaling Server (SDP / ICE)"]
        InTrack["Inbound Audio Track (48kHz Opus -> 16kHz PCM 20ms)"]
        OutTrack["Outbound Audio Track (Interruptible Queue + Speech PTS)"]
        DC["WebRTC DataChannel (Control / Transcripts / Telemetry / playback_ack)"]
    end

    subgraph Perception["Pluggable Auditory Frontend (CPU)"]
        VAD["Silero VAD + Near-Field RMS Gate"]
        P1["Phase 1: Browser ASR (C++20) or Sherpa Zipformer (Python)"]
        P2["Phase 2: SenseVoiceSmall INT8 ONNX + CausalAudioProjector / NativeAudioAdapter / 4-Header CTC"]
    end

    subgraph Core["Full-Duplex Orchestrator (Single GPU Actor Thread)"]
        FSM["Turn-Taking FSM (IDLE / LISTENING / SPEAKING / ROLLING_BACK)"]
        PIDGate["PID Silence Freeze Gate (Skip-Step + 240ms Pre-roll)"]
        StateMgr["StateRingManager (64-Slot Pinned CPU RAM Ring Buffer)"]
        Arb["Hybrid Arbitrator (L2 Control Head + SenseVoice CTC + Backchannel/Barge-In Lexicon)"]
    end

    subgraph Backbone["RWKV-7 Inference Layer (RWKV-Infer4CUDA)"]
        RWKV["RWKV-7 2.9B W8A16 (state_ + l2_ctrl_state_ + read-only l2_ctrl_init_state_)"]
    end

    subgraph SpeechOut["Live-Switchable Streaming TTS"]
        Chunker["Punctuation-First Clause Chunker (StreamingTextChunker)"]
        TTS["Matcha-zh-en (Default) / Kokoro-v1.1-zh / Edge-TTS"]
    end

    Mic -->|"Opus 20ms"| InTrack
    OutTrack -->|"Opus 20ms"| Spk
    Spk -.->|"playback_ack (buffer_ms) + Controls"| DC
    DC -.->|"FSM / Transcripts / Rollback / Context"| UI

    InTrack --> VAD
    VAD -->|"Active Speech"| P1
    VAD -->|"Active Speech"| P2
    VAD -->|"Pure Silence"| PIDGate

    P1 -->|"Phase 1 Text"| Arb
    P2 -->|"360ms Control Embeds & Utterance CTC / Native Embeds"| RWKV
    Arb <--> FSM
    PIDGate --> StateMgr
    FSM <--> StateMgr
    StateMgr <--> RWKV

    RWKV -->|"Streaming Text"| Chunker
    Chunker -->|"Clauses + snapshot_id"| TTS
    TTS -->|"24kHz PCM -> 48kHz Opus + PTS"| OutTrack
    TTS -.->|"Bind Playback PTS"| StateMgr
```

### 2.2 Turn-Taking Finite State Machine (FSM)

> Note: `ARBITRATING` is entered in the Python Phase 1 local-ASR path; in C++20 and Python Phase 2 (`L2-Plugin` / `Native Audio-In` / `L2-Hybrid`), overlap verification executes inline while remaining in `SPEAKING` until a substantive barge-in transitions to `ROLLING_BACK`.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING: VAD detects near-field speech (unfreeze PID gate)
    IDLE --> IDLE: Pure silence (PID frozen, S_t = S_t_minus_1)

    LISTENING --> IDLE: Empty timeout / Non-speech shield (Cough/BGM/etc.)
    LISTENING --> LISTENING: User still speaking (incomplete / active VAD)
    LISTENING --> SPEAKING: EOT confirmed (response + silence >= 220ms or VAD silence failsafe)

    SPEAKING --> SPEAKING: Overlap check (L2 incomplete -> CTC + lexicon -> Backchannel/Noise ignored)
    SPEAKING --> ROLLING_BACK: Confirmed Barge-in (CTC + lexicon / sustained overlap / short-burst command)
    SPEAKING --> IDLE: Playback queue drained

    ROLLING_BACK --> LISTENING: Flush audio + atomic rollback to played_ms + carry user audio
    ROLLING_BACK --> SPEAKING: Complete short-burst barge-in -> immediate new reply
```

### 2.3 Barge-in Cascade Cancellation & State Rollback Timeline

When the assistant has generated ahead while the browser is still playing earlier clauses, a confirmed user interruption executes:

```mermaid
sequenceDiagram
    participant User as User (Browser AEC)
    participant VAD as VAD / SenseVoice Frontend
    participant Orch as DuplexOrchestrator
    participant RWKV as RWKV-7 + StateRingManager
    participant TTS as Streaming TTS + Outbound Queue

    Note over RWKV,TTS: LLM generated multiple clauses ahead; browser playback at effective_played_ms
    User->>VAD: User interrupts ("Wait, try another way")
    VAD->>Orch: High-threshold overlap VAD + 240ms pre-roll buffered
    Orch->>RWKV: 360ms L2 control slice (Incomplete) or short-burst (>=200ms stop)
    Orch->>VAD: SenseVoice CTC + non-speech shield + Phase1Arbitrator overlap confirmation

    par Cascade Cancellation
        Orch->>TTS: Cancel in-flight TTS prefetch workers & flush outbound Opus queue
        Orch->>RWKV: Cancel active LLM generation thread
        Orch->>User: Send flush_audio via DataChannel (mute <audio> 120ms to suppress tail)
    end

    Orch->>RWKV: Find highest fully-heard snapshot (end_pts_ms <= effective_played_ms, else turn_start)
    RWKV->>RWKV: Synchronous copy-stream DMA restore (~0.84 ms) into state_
    Orch->>RWKV: Append clean `\n\nUser: ...` turn (no special <|interrupted|> token)
```

---

## 3. RWKV-7 Mechanics & Four Core Engineering Solutions

### 3.1 RWKV-7 State Sizing & Zero-VRAM Pinned CPU RAM Ring Buffer

RWKV-7 updates a fixed-size matrix state per head using the generalized delta rule:

$$S_t = S_{t-1}\left(\operatorname{diag}(1 + w_{\Delta,t}) - \hat{k}_t(\hat{k}_t \odot a_t)^\top\right) + \tilde{k}_t v_t^\top$$

Each layer maintains three state tensors during decoding (physically stored as `[B, H, K, V]` in `RWKV-Infer4CUDA`, transposed from BlinkDL/FLA `[H, V, K]` disk layout):
- `shift0` (`att_x_prev`): Time-Mixing token-shift vector `[C]` (FP16)
- `wkv_state`: generalized delta-rule state matrix `[H, 64, 64]` (FP16 default; FP32 optional via `use_wkv32: true`)
- `shift1` (`ffn_x_prev`): Channel-Mixing token-shift vector `[C]` (FP16)

| Model | `L` / `C` / `H` | Pure `wkv_state` (FP16 / FP32) | `shift` (FP16) | **Pure State Size** | **Ring Slot (+ logits 0.25 MiB + penalties 0.25 MiB)** | 64-Slot Pinned Host RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RWKV-7 1.5B** | 24 / 2048 / 32 | 6.00 MiB / 12.00 MiB | 0.19 MiB | **6.19 MiB / 12.19 MiB** | **6.69 MiB / 12.69 MiB** | ~428–812 MiB (**0 VRAM**) |
| **RWKV-7 2.9B** | 32 / 2560 / 40 | 10.00 MiB / 20.00 MiB | 0.31 MiB | **10.31 MiB / 20.31 MiB** | **10.81 MiB / 20.81 MiB** | ~692 MiB–1.33 GiB (**0 VRAM**) |

**Zero-VRAM Pinned CPU RAM Ring Buffer**:
- Pre-allocates `capacity = 64` page-locked host slots (`cudaHostAlloc`), keeping only active working states on GPU (`state_`, `l2_ctrl_state_`, plus read-only `l2_ctrl_init_state_` in `L2-Plugin` mode; no separate `shadow_arbitrate_state` or GPU `staging_copy_buf`).
- Snapshots copy on a dedicated CUDA copy stream via **synchronous DMA (`cudaStreamSynchronize`)** on the single GPU actor thread, transferring `10.81 MiB` (FP16 WKV + logits + sampler penalties) in **0.81–0.84 ms** capture / **0.84–1.05 ms** restore over PCIe 4.0 x16 with **zero extra VRAM**.

### 3.2 Challenge 1: Placeholder Idling Decay (PID) Protection

Feeding silence placeholders repeatedly into RWKV-7 exponentially decays historical state $S_t$ through $\operatorname{diag}(w_t)$. We combine two complementary defenses:

1. **Engineering Hard Gate (`PIDSilenceGate`, active in Phase 1 & Phase 2)**:
   - After continuous silence (default `300 ms`), the gate enters `SILENCE_FROZEN` and **skips `rwkv.forward()` completely** ($S_t = S_{t-1}$).
   - Maintains a configurable circular pre-roll buffer (`pid_gate.pre_roll_ms`, default **`240 ms`**) so initial consonants are never clipped when speech resumes in either `IDLE` or `SPEAKING`.
2. **Training Identity Regularization (`L_PID`, Phase 2 Stage 2.3 & `L2-Plugin`)**:
   - For ambient noise / `<|ignore|>` slices $t \in \mathcal{T}_{\text{idle}}$ that pass VAD, regularize the Time-Mixing decay gate $w_t \in (0,1)^C$ and write key $k_t \in \mathbb{R}^C$:

$$\mathcal{L}_{\text{PID}} = \frac{1}{|\mathcal{T}_{\text{idle}}|} \sum_{t \in \mathcal{T}_{\text{idle}}} \left( \lambda_w \|1 - w_t\|_2^2 + \lambda_k \|k_t\|_2^2 \right)$$

   - Forces idle frames toward the identity transition $S_t \approx S_{t-1}$, preventing memory erosion under residual background noise.

### 3.3 Challenge 2: Exact Playback-PTS Rollback Alignment

Because TTS synthesizes 5–10× faster than real-time playback, snapshots must be tied to playback clocks rather than generation timestamps:

1. **Three-Level Timestamp Chain**:
   - **Clause Boundary Snapshot**: `StreamingTextChunker` splits assistant output on punctuation (first clause ≥ 6 chars on soft punct, subsequent ≥ 12 chars, any strong punct, 64-char safety cap) and triggers 1 `StateRingManager::capture` per TTS clause (`snapshot_id`, `committed_text`).
   - **Clause → Audio PTS**: `WebRtcAudioOutputSink` / `DuplexAudioOutputTrack` stamps monotonic speech-only `[start_pts_ms, end_pts_ms]` onto each `snapshot_id` as TTS PCM enqueues.
   - **Client Jitter-Buffer Playback Ack**: The browser queries W3C `pc.getStats()` (`inbound-rtp` audio `jitterBufferDelay` / `jitterBufferEmittedCount`) every 100 ms and sends `{ type: "playback_ack", buffer_ms }` over DataChannel (servers also accept explicit `played_ms` for tests/custom clients). The server computes `effective_played_ms = max(0, sent_pts_ms - client_buffer_ms)` (falling back to static `playback_jitter_compensation_ms: 60` if telemetry is absent).
2. **Concurrent Overlap Policies**:
   - **Barge-in**: Restore the highest fully-heard snapshot satisfying `end_pts_ms <= effective_played_ms` (or the `is_turn_start` snapshot if interrupted before Clause 1 finished playing — guaranteeing zero unheard tail leakage), then append a clean `\n\nUser: ...` prompt (no artificial `<|interrupted|>` marker is injected into chat state).
   - **Backchannel ("uh-huh", "yeah", "right")**: Filtered by `l2_ctrl_state_` + SenseVoice CTC + `Phase1Arbitrator` without interrupting playback or touching `state_`.
   - **False Alarm / Non-Speech Noise**: Cough/sneeze/BGM/applause blocked by SenseVoice 4-header shield with zero rollback overhead.

### 3.4 Challenge 3: Ultra-Long Exact Recall Compensation (Planned Extension)

For 30+ minute sessions requiring verbatim recall of early numbers or proper nouns, an asynchronous external memory hook (`EpisodicMemoryHook`, **not yet implemented** in current code) or drop-in future **RWKV-8** hybrid-memory weights can attach cleanly at the `RwkvEngine` / `RWKVBackend` abstraction boundary.

### 3.5 Challenge 4: Strict Integer Time-Slice Alignment

All time-slice durations must be exact integer multiples of both the **WebRTC frame size (20 ms)** and the **projected audio token period**:

| Acoustic Frontend | Raw Frame Rate | Causal Downsample | Token Rate | **Locked Time-Slice** | WebRTC Frames / Slice | Audio Tokens / Slice | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SenseVoiceSmall (Active)** | 16.67 Hz (60 ms) | `stride=2` | **8.33 Hz (120 ms/tok)** | **360 ms** | 18 frames | Exactly **3 tokens** | Implemented |
| **Whisper-small (Spec Only)** | 50.00 Hz (20 ms) | `stride=5` | **10.00 Hz (100 ms/tok)** | **400 ms** | 20 frames | Exactly **4 tokens** | Protocol spec only |

---

## 4. Two-Phase Evolution Design

### 4.1 Phase 1: L0/L1 Engineering Base (Zero Training)
- **Backbone**: RWKV-7 G1 1.5B or 2.9B W8A16 via `RWKV-Infer4CUDA`.
- **CPU Perception (0 VRAM)**: `Silero VAD v5` ONNX + near-field RMS bystander filter; Python runtime supports `sherpa-onnx` streaming bilingual Zipformer (or Browser Web Speech fallback), while the C++20 runtime uses Browser Web Speech API or direct text input in Phase 1.
- **Two-Stage Fast Arbitration**: energy/VAD debounce (`180 ms`) + lexical/duration backchannel vs. barge-in check (`400 ms`).
- **Text-Leading Streaming TTS**: punctuation-first clause splitting into `Matcha-zh-en`, `Kokoro-v1.1-zh`, or `Edge-TTS`.

### 4.2 Phase 2: L2 Interleaved Single-Backbone Native Full-Duplex
- **Acoustic Encoder**: frozen `SenseVoiceSmall` SAN-M encoder (512d @ 16.67 Hz) with **1.80 s strictly causal chunked look-back** (zero future frames).
- **Projector (`CausalAudioProjector`)**: `CausalConv1d(512, 512, k=2, s=2)` → (optional `[emo_vec, event_vec]` 1024d residual) → `LayerNorm` → `Linear(512, 2560)` → `GELU` → `Linear(2560, 2560)` × learnable `out_scale`.
- **Control Vocabulary (`65530..65535` + `0`, used in `L2-Hybrid` / `L2-Pure`)**:
  - `<|a_start|>`, `<|a_end|>`, `<|incomplete|>`, `<|ignore|>`, `<|response|>`, `<|interrupted|>`, `<|eot|>`.
- **Interleaved Sequence Examples (`L2-Pure` / training format)**:
  ```text
  # Normal listening -> response
  <|a_start|> [e_1, e_2, e_3] <|a_end|> <|incomplete|>
  <|a_start|> [e_4, e_5, e_6] <|a_end|> <|response|> Sure, let me check that for you. <|eot|>

  # Backchannel during assistant speech -> uninterrupted continuation
  ... <|response|> The main advantage of this design is
  <|a_start|> [e_uh1, e_uh2, e_uh3] <|a_end|> <|ignore|>
  constant memory and sub-millisecond state rollback. <|eot|>

  # Barge-in during assistant speech -> truncation + new reply
  ... <|response|> I recommend deploying the 2.9B model <|interrupted|>
  <|a_start|> [e_b1, e_b2, e_b3] <|a_end|> <|incomplete|>
  <|a_start|> [e_b4, e_b5, e_b6] <|a_end|> <|response|> Got it, let's switch to 1.5B instead. <|eot|>
  ```
- **Three-Stage Single-GPU Fine-Tuning (`L2-Hybrid` / `L2-Pure`)**:
  1. **Stage 2.1**: Projector + control token rows only (frozen backbone).
  2. **Stage 2.2**: Projector + RWKV-7 LoRA (`r=32`) with class-balanced control weighting.
  3. **Stage 2.3**: Joint $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{PID}}$ stabilization on idle/noise slices.

---

## 5. Component Tradeoffs & Resource Budgets

### 5.1 Core Stack Selection (Implemented vs. Planned)

| Component | Production C++20 Default | Python Dev Option | VRAM | Latency | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **RWKV-7 Runtime** | Static-linked `RWKV-Infer4CUDA` W8A16 | C ABI `rwkv_duplex_bridge` | ~2.92 GiB (weights) + 320 MiB (GPU emb) | 4.6–6.8 ms/tok | `RWKV_CUDA_GRAPH=1` applies to token decode/prefill (`forward_embeds` runs eager CUDA) |
| **VAD** | `Silero VAD v5` ONNX (CPU) | Same (`RMSVad` fallback) | 0 GB | < 1 ms/frame | Cross-platform, zero VRAM |
| **Phase 2 Encoder + Offline ASR** | `SenseVoiceSmall` INT8 ONNX + 25 MB CTC + `NativeAudioAdapter` (52 MB Eigen3) | Same (without `NativeAudioAdapter`) | 0 GB (CPU) | ~92 ms/360ms slice, 70–145 ms CTC | Separate ONNX passes for 360 ms control vs. utterance CTC; shared pass in `Native Audio-In` |
| **Streaming TTS** | `Matcha-zh-en` (default) / `Kokoro-v1.1-zh` (`sherpa-onnx` CPU) / `Edge-TTS` (OpenSSL WSS) | `Kokoro` / `Edge-TTS` / `ToneTestTTS` | 0 GB | 41–113 ms (Matcha) / 238–343 ms (Edge) | Live hot-swappable in Web UI (`CosyVoice2` & `RWKVTTS` are unimplemented future options) |
| **WebRTC Transport** | `libdatachannel` + `libopus` + `cpp-httplib` | `FastAPI` + `aiortc` | CPU | < 20 ms LAN | Zero external media server required |

### 5.2 End-to-End Latency Targets

- **Normal Turn TTFA**: ~250–350 ms with local Matcha/Kokoro TTS (30 ms WebRTC uplink + perception + 55–65 ms RWKV first clause + 41–113 ms TTS + downlink/jitter).
- **Barge-in Switch**: ~190–250 ms total (uplink + overlap confirmation + cascade cancel + < 1 ms DMA state rollback).

---

## 6. Browser WebRTC Observability Console

- Requests `getUserMedia({ audio: { echoCancellation, noiseSuppression, autoGainControl, sampleRate: 48000 } })` with live mid-call NS/AGC and AEC toggles.
- Queries `pc.getStats()` (`inbound-rtp` audio `jitterBufferDelay` / `jitterBufferEmittedCount`) every 100 ms to report `{ type: "playback_ack", buffer_ms }` over DataChannel, and mutes `<audio id="remoteAudio">` for 120 ms on `flush_audio` to suppress jitter tails.
- Visualizes live FSM state, PID freeze counter + toggle, near-field RMS threshold slider, three-state transcripts (Committed / Speculative / Rolled-Back strikethrough), latency cards, VRAM usage, live RWKV Raw Context Inspector, and timestamped rollback logs.

---

## 7. Core Interfaces & Repository Structure

The repository follows the portable structure documented in [README_EN.md](../README_EN.md), anchored by three core abstractions:
- `RWKVBackend` (`src/rwkv_duplex/core/rwkv_backend.py`): unifies `NativeRWKVBackend` (C ABI `.dll`/`.so`) and `MockRWKVBackend`, supporting `forward_prefill`, `forward_decode`, `forward_embeds_f16`, `lookup_raw_embeds_f16`, and `get_token_logits_f32`.
- `StateRingBuffer` (`src/rwkv_duplex/core/state_ring_buffer.py`): Pinned host RAM snapshot ring with `capture`, `bind_audio_pts`, and `rollback_to_pts`.
- `L2TimeSliceEngine` (`src/rwkv_duplex/core/l2_runtime.py`): runs both `step_timeslice` (`pure_l2`) and `step_control_only` (`hybrid`).

---

## 8. Verification Suite & Milestones

| Milestone | Scope | Status |
| :--- | :--- | :---: |
| **M1: RWKV-7 State Base** | `NativeRWKVBackend`, `StateRingBuffer`, `PIDSilenceGate`, GPU parity tests | Done |
| **M2: Phase 1 WebRTC Demo** | FastAPI + `aiortc`, Silero VAD, streaming TTS, WebRTC debug console | Done |
| **M3: Phase 2 L2 Training Pipeline** | SmoothConv 40h preprocessing, `CausalAudioProjector`, `L_PID`, 3-stage LoRA | Done |
| **M4: Zero-PyTorch L2 & L2-Hybrid Local Deployment** | W8A16 quantization, ONNX + NumPy frontend, local SenseVoice CTC, RTX 5070 Ti eval | Done |

---

## 9. Future Extensions (Post-M4)

- **Fast/Slow Dual-Brain Delegation**: async `AsyncToolWorker` hook allowing RWKV-7 to stall naturally while invoking external search/tools and injecting results cleanly at turn boundaries.
- **Stage 2.1b Audio-Semantic Alignment**: 150h–500h Chinese ASR + spoken QA pre-alignment to unlock strong open-domain zero-ASR responses in `pure_l2` mode.
- **RWKV-8 Backbone Drop-in**: swap `RWKVBackend` implementation once RWKV-8 weights mature for lossless ultra-long recall.

---

## 10. Real-GPU Phase 1 Baseline (RTX 5070 Ti, `sm_120`, `RWKV-Infer4CUDA`)

Verified on **RTX 5070 Ti Laptop GPU (12 GB GDDR7, CUDA 13.0) + `rwkv7-g1m-2.9b-w8a16.rwkvq`**:

| Verification Item | Measured Result | Notes |
| :--- | :--- | :--- |
| **2.9B W8A16 Weight VRAM** | **2,924 MiB** (+ 320 MiB GPU Emb) | ~5.0 GB total GPU usage / 12.2 GB (> 7.2 GB free) |
| **Single-Step Decode (`RWKV_CUDA_GRAPH=1`)** | **5.84 ms/tok (171.1 tok/s)** | 6-token first clause takes ~35 ms |
| **Pinned CPU RAM Ring Buffer Slot** | **10.81 MB / slot** (FP16 WKV) | 64 slots in pinned host RAM, 0 extra GPU VRAM |
| **Snapshot Capture / Restore DMA** | **0.82 ms** / **0.89–1.06 ms** | Bit-exact rollback logits (`max_abs_diff == 0.0`) |
| **60s PID Silence Recall Test** | 3,000 silence frames skipped; code `847291` **100% recalled** | Un-gated 60s idling drifted logits by `5.914` |
| **Phase 2 `forward_embeds_f16` Parity** | 100% `argmax` match (`max_abs_err = 0.031`) | Zero-copy continuous feature pathway validated |

---

## 11. Phase 2 L2 Fine-Tuning, Zero-PyTorch Deployment & L2-Hybrid Verification

Full reproducible instructions live in [PHASE2_L2_GUIDE_EN.md](PHASE2_L2_GUIDE_EN.md), and trained weights are hosted on Hugging Face at **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**.

### 11.1 Three-Stage Fine-Tuning on 40h SmoothConv (Colab L4)
- **Backbone**: `rwkv7-g1n-2.9b-20261212-ctx65536` (`L=32, C=2560, V=65536`), reusing tail vocabulary IDs `65530..65535` + `EOT=0`.
- **Dataset (`prepare_smoothconv.py`)**: 500 real dual-channel Chinese conversations (`qualialabsAI/SmoothConv`, `19.66h` stereo × 2 perspectives = **`39.32h`**, `3,435` train / `180` val windows) with strictly causal 1.80s lookback SenseVoiceSmall features.
- **Stabilization Techniques (`train_l2.py`)**:
  - Class-balanced control token weighting (`IGNORE=2.0, INCOMPLETE=2.5, RESPONSE=6.0, INTERRUPTED=8.0, EOT=2.0`);
  - Dedicated `weight_decay=0.0` parameter group for control rows `65530..65535` so frozen text vocabulary rows `0..65529` suffer zero drift;
  - Stage 2.3 `L_PID` regularization (`0.1302 → 0.1181`), reaching final `val_loss=1.5580` and `ctrl3_overall=90.3%` (`incomplete=96.7%`, `ignore=88.9%`, `response=70.1%`, `interrupted=82.7%`).

### 11.2 Zero-PyTorch Local Merge, W8A16 Quantization & Audio Frontend
- **Compact Delta Merge (`scripts/merge_l2_delta_to_pth.py`)**: merges 90.25 MB `l2_delta.npz` into BlinkDL shared-storage `.pth` via pure-NumPy `np.memmap` with exact parity (**`max_mean_err = 7.35e-10`**, **`max_std_err = 8.85e-09`**), then quantizes via `rwkv_quantize --format w8a16` to 2.99 GB `.rwkvq`.
- **Zero-PyTorch Local Audio Stack (`perception/audio_encoder.py`)**:
  - `KaldiLfrFrontend` (pure-NumPy 80-mel + LFR(7,6) + CMVN, `cos = 0.9981` vs. FunASR)
  - Dynamic INT8 `sensevoice_encoder.onnx` (214.48 MB, `cos = 0.9878` vs. FP32)
  - `NumpyCausalAudioProjector` (32.03 MB, `max_diff = 5.9e-5` vs. PyTorch)
  - `SenseVoiceCtcDecoder` (25.33 MB `sensevoice_ctc.npz`, extracted via HTTP Range, giving 70–145 ms CPU offline punctuated ZH/EN ASR reusing the same ONNX encoder).

### 11.3 L2-Hybrid Dual-State Full-Duplex Architecture
To pair our strong 40h native L2 turn-taking controller with full open-domain 2.9B conversational intelligence without loading a second LLM, **L2-Hybrid** allocates two lightweight 10.81 MB states on the single loaded 2.9B W8A16 model:
- `_l2_ctrl_state` runs the trained 360ms audio control protocol (`100–103 ms / 360 ms` budget, **3.5× real-time margin**, **85.4%** unseen stereo quantized 3-way accuracy with **99.0%** `<|incomplete|>` accuracy).
- `_state` handles local SenseVoice CTC transcripts and multi-turn Chinese/English generation with **< 1 ms** `StateRingBuffer` playback-PTS rollback and backchannel immunity.
- Verified end-to-end on RTX 5070 Ti: live multi-turn `TTFA = 80.7 – 89.2 ms`, `0` phantom turns during idle silence even with PID gate disabled, **100% exact recall (`936418`) after 21.6 s continuous silence**, and 24/24 unit tests passing.

---

## 12. Architecture Upgrade (v0.3): SenseVoice 4-Header Rich Perception & 44 MB Hot-Pluggable L2 Plugin

Keeping upstream `RWKV-Infer4CUDA` **100% untouched (0 lines modified)** for conflict-free syncs with `Alic-Li/rwkv_lightning_cuda`, v0.3 introduces two major upgrades:

### 12.1 Zero-Overhead SenseVoice 4-Header Rich Perception (Step 1)
- In the utterance / overlap CTC pass, `SenseVoiceCtcDecoder.decode_full` decodes `[lang, emotion, event, itn]` from frames `0..3` of the same `[4 + T_lfr, 512]` encoder output (masking `<|EMO_UNKNOWN|>` token `25009`; in C++20, short clips `<= 2.2s` auto-detected as `ja/ko/yue` trigger a second `zh`-prompt pass to guard against CJK hallucinations):
  - **Non-Speech Noise Shield**: filters `<|Cough|>`, `<|Sneeze|>`, `<|Breath|>`, `<|BGM|>`, `<|Applause|>`, and textless `<|Laughter|>` before triggering turns or interruptions;
  - **Stealth Empathy Cue Injection**: prepends non-neutral cues (e.g. `[情绪:生气]`, `[笑声]`) strictly to RWKV-7 state prompts while keeping browser UI bubbles clean;
  - **Script-Grounded Multilingual TTS Routing**: both Python `EdgeStreamingTTS.select_voice` and C++20 `EdgeTtsBackend::select_voice` ground voice selection primarily on the assistant reply's actual script (Kana / Hangul / CJK / Latin), using the SenseVoice `lang` hint conservatively (in C++20, only for `yue` when Cantonese markers are also present) so short-clip LID errors never force the wrong voice.

### 12.2 44 MB Hot-Pluggable L2 Control Plugin (Step 2, Frozen Official Backbone)
- **Zero-Upstream-Diff Hidden Extraction**: leverages `RWKV-Infer4CUDA`'s native `embed_in->d_hidden_out` inside C++20 `rwkv_engine.cpp` and Python bridge `native/rwkv_duplex_bridge.cpp` (`rwkv_duplex_forward_embeds_hidden_host_f16`). Feeding only 3 audio embeddings in 1 GPU pass (instead of `L2-Hybrid`'s 5 embeds + 1 `forward_decode(ctrl_id)` across 2 passes) cuts GPU per-slice latency to **`8.83–9.11 ms`** (note: unmodified upstream `RWKV-Infer4CUDA` still runs `lm_head` inside `forward_embeds`; skipping it would require an upstream change). In `L2-Plugin` / `Native Audio-In` mode, the orchestrator also skips `lookup_raw_embeds_f16`, avoiding a duplicate 320 MiB `raw_emb_f16` GPU allocation.
- **Compact 3-Part Plugin (`44.06 MB` total)**:
  1. Rich-context `CausalAudioProjector` (`34.04 MB`): zero-init residual fusion of SenseVoice `[emo_vec, event_vec]` `1024d` vectors extracted in the 360 ms control pass;
  2. RWKV-7 State Tuning `ctrl_init_state.pth` (`10.01 MB` BF16, `[32, 40, 64, 64]`): exported with automatic `[K,V] → [V,K]` layout probe, achieving **`cos = 0.99994`** parity between Colab BF16 `FLA` and local RTX 5070 Ti W8A16 `RWKV-Infer4CUDA`;
  3. Pure-NumPy / C++20 3-way control head `ctrl_head.npz` (**`15 KB`**, `Linear(2560 → 3)`).
- **Verified RTX 5070 Ti Results (Unmodified Official Backbones)**:
  - Unseen stereo benchmark: **`77.1%` overall / `63.6%` Macro-F1** (`incomplete R=90.9%/F1=84.9%`, `ignore R=89.9%/F1=86.4%`), vs. `64.2% / 59.2%` without State Tuning (**`+12.9%` absolute gain from the 10 MB initial state**);
  - **Zero-Shot Cross-Version Transfer**: plugging the `G1n`-trained 44 MB plugin onto an unseen official **`g1m-2.9b-w8a16.rwkvq`** scores an identical **`77.1% / 63.6%`**;
  - Multi-turn real-GPU barge-in rollback verified at `1.4 ms`, with all **`35 / 35` tests** (including full real-GPU suite) passing.

### 12.3 L2-Plugin vs. L2-Hybrid Implementation Comparison

> Note: The recommended default mode is now **Zero-ASR `Native Audio-In v2.1.1`** (which feeds continuous embeddings via the `52 MB NativeAudioAdapter` into `state_` while reusing the 44 MB 360 ms turn-control branch below). The table below compares the frozen-backbone `L2-Plugin` controller against the legacy `L2-Hybrid` merged-LoRA controller:

| Dimension | **L2-Plugin (Frozen Official Backbone / Native Audio Controller)** | **L2-Hybrid (Legacy Merged LoRA)** |
| :--- | :--- | :--- |
| **Backbone Modifications** | **Zero** (any unmodified official 2.9B `.rwkvq`) | Merged LoRA `r=32` + 6 trailing vocab rows (`65530..65535`) |
| **Controller Mechanism** | **10.01 MB RWKV-7 State Tuning** (`ctrl_init_state.pth`) | Fine-tuned LoRA + vocab control tokens |
| **Projector Input** | `6×512` acoustic + **`[emo_vec, event_vec]` 1024d** residual (34.04 MB) | `6×512` acoustic frames only (32.03 MB) |
| **Control Readout & GPU Step** | `forward_embeds_hidden_f16` (1 pass, 3 embeds) → **15 KB `ctrl_head`** (**8.8–9.1 ms**) | `forward_embeds_f16` (5 embeds) + `forward_decode` (1 ctrl tok) = 2 passes / 6 steps (**~14 ms**) |
| **Artifact Footprint** | **44.06 MB** plugin + bring your own official 2.9B | **3.06 GB** all-in-one merged model + 32 MB projector |
| **Cross-Version Drop-In** | **Yes** (`G1n` → `G1m` verified; future `G1o/G1p` ready) | No (bound to trained base checkpoint) |
| **Official Backbone Behavior** | **Frozen read-only** (unmodified official weights) | Modified by merged LoRA (`r=32`) |
| **Supports `L2-Pure` (ASR-free)** | No (focused on production duplex control) | **Yes** (via `phase2_mode: "pure_l2"` in Python) |

---

## 13. Pure C++20 Zero-Python Standalone Runtime (`cpp/`)

To eliminate Python, PyTorch, CUDA Toolkit, and Conda prerequisites for end users while preserving 100% browser-native WebRTC AEC/NS/AGC, the project ships a cross-platform C++20 executable (`rwkv-duplex.exe` / `rwkv-duplex`):
- **Direct Static Link to Unmodified `RWKV-Infer4CUDA` (0 upstream edits)**: uses `ModelBackend`, W8A16 `.rwkvq`, `RWKV_CUDA_GRAPH=1` (text decode/prefill), State Tuning `.pth`, and the 64-slot `cudaHostAlloc` pinned-RAM state ring directly in C++;
- **Native WebRTC Media & Signaling**: bidirectional 48 kHz Opus audio (`libdatachannel` + `libopus` + `cpp-httplib`) with 1 ms Windows pacing, zero-gap carry-over buffering, VPN `198.18.0.0/15` ICE filtering, stateful 15-tap FIR `Resampler48To16`, and JSON DataChannel telemetry (including 100 ms `pc.getStats()` `playback_ack`);
- **Built-In Warm-WSS Edge-TTS, Local `sherpa-onnx` TTS & Resumable Downloader**: native `Sec-MS-GEC v2`, persistent OpenSSL WSS + background `warmup_async()`, streaming float `dr_mp3` decoding (**238 – 343 ms** warm TTFA, 0% clause drops), offline Matcha-zh-en (~125 MB incl. Vocos) & Kokoro-v1.1-zh (~168 MB) via `sherpa-onnx`, and zero-Python `--download-plugin` / `--download-tts`;
- **Full-Duplex Robustness**: configurable continuous pre-roll (default `240 ms` across all states), short-clip CJK language guard, short-burst barge-in confirmation, 800 ms hard-silence EOT failsafe, cross-turn decayed repetition penalty (`decay_sampler`), 1:1 playback-PTS karaoke subtitles, and a rollback-synced live RWKV Raw Context Inspector.


