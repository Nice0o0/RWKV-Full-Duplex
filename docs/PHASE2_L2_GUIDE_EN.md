# Phase 2 L2 Training, Quantization & Local Deployment Guide

[English](PHASE2_L2_GUIDE_EN.md) | [简体中文](PHASE2_L2_GUIDE.md)

This guide documents the complete reproducible pipeline for **RWKV-7 G1n 2.9B** Phase 2 L2 Full-Duplex: from SmoothConv dual-channel audio preprocessing and 3-stage Colab L4/A100 fine-tuning, to zero-PyTorch local LoRA merging, W8A16 quantization, and real-time inference on a consumer RTX GPU.

> **Skip Training — Download Pre-trained Weights / 44 MB Hot-Pluggable Plugin Directly**: 🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**
> ```bash
> # ★ Recommended: 44 MB Hot-Pluggable Plugin + SenseVoice ONNX/CTC (works on ANY unmodified official RWKV-7 2.9B .rwkvq)
> python scripts/setup.py --config configs/phase2_plugin.yaml --download-l2 --l2-variant plugin
>
> # Or download the merged LoRA W8A16 all-in-one weights (~3.3 GB)
> python scripts/setup.py --config configs/phase2_l2.yaml --download-l2
> ```

---

## 0. Track A (Recommended): 44 MB Hot-Pluggable L2 Control Plugin (Frozen Backbone + State Tuning)

If you want **zero modifications to official RWKV-7 2.9B weights** (0 LoRA, 0 vocab slots, 0 `.pth` merging, 0.00% text intelligence degradation, and cross-version drop-in portability), use the single-stage plugin training pipeline:

### 0.1 Architecture (100% Training–Inference Parity)
- **100% Frozen Official Backbone**: trains only `14.17M` lightweight plugin parameters (`44.06 MB` on disk):
  1. **`CausalAudioProjector(include_rich_ctx=True)` (`34.04 MB`)**: fuses strictly causal `6×512` speech frames with SenseVoice header embeddings `[enc[1], enc[2]]` (`[emo_vec, event_vec]` `1024d` emotion + acoustic-event context) via a zero-initialized residual projection → `3×2560` embeddings per 360ms slice.
  2. **`ctrl_init_state` (`10.01 MB` BF16, `[32, 40, 64, 64]`)**: RWKV-7 State Tuning initial recurrent state reprogramming the frozen 2.9B backbone into a turn-taking brain (`+12.9%` unseen accuracy lift in ablation).
  3. **`ctrl_head` (`15 KB`, `Linear(2560 → 3)`)**: classifies the post-`ln_out` hidden state (`d_hidden_out`) at every 3rd audio embedding, eliminating `<|a_start|>`/`<|a_end|>` boundary embeds and the second `forward_decode(ctrl_id)` pass (1 GPU pass of 3 embeds vs. 2 passes totaling 6 steps in `L2-Hybrid`), reducing GPU per-slice latency from `~14–15 ms` to **`8.83 ms`** (note: unmodified upstream `RWKV-Infer4CUDA` still runs `lm_head` inside `forward_embeds`).
- **Automatic State-Layout Orientation Probe**: at startup `train_l2_plugin.py` runs an analytical 1-step identity probe on `fla.ops.rwkv7.chunk_rwkv7`, confirming `fla` uses `[K, V]` and automatically transposing to BlinkDL `[V, K]` on export so `RWKV-Infer4CUDA`'s `load_state_from_pth` matches BF16 `FLA` at **`cos = 0.99994`**.

### 0.2 Single-Stage Colab L4 Training (~7 CU, 13.8 GB Peak VRAM)

```bash
python scripts/colab_l2_plugin_job.py \
  --mode all \
  --max-clips 450 \
  --max-slices 160 \
  --steps 1200 \
  --micro-batch 4 \
  --grad-accum 4 \
  --lr-projector 3e-4 \
  --lr-head 5e-4 \
  --lr-state 5e-3 \
  --response-weight 3.0 \
  --pid-weight 0.2 \
  --run-name plugin_v1
```

Place exported files into `checkpoints/g1n-2.9b-l2-plugin/local_bundle/` and verify on your local RTX GPU:

```bash
python scripts/eval_l2_plugin_local.py \
  --model /path/to/g1n-2.9b-w8a16.rwkvq \
  --plugin-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle \
  --sensevoice-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle
```

---

## 1. Track B: Merged 3-Stage LoRA Architecture & Time-Slice Protocol

Phase 2 L2 uses an identical **360 ms interleaved time-slice protocol** across training and inference (defined in `src/rwkv_duplex/protocol/timeslice.py`):

- **Frozen Acoustic Encoder**: `FunAudioLLM/SenseVoiceSmall` SAN-M encoder (16.67 Hz, 60 ms/frame, 512d) run with a strictly causal **1.80 s left lookback window** (4 history slices + 1 current slice, zero future lookahead).
- **Causal Audio Projector (`CausalAudioProjector`)**: stride-2 causal Conv1d (6 raw frames → 3 audio tokens @ 8.33 Hz) + LayerNorm + GELU MLP (512 → 2560) with a learnable `out_scale` matching RWKV-7 `emb.weight` scale (injected pre-`ln0`).
- **Control Token Allocation (`65530..65535`)**:
  - `65530`: `<|a_start|>`, `65531`: `<|a_end|>`
  - `65532`: `<|incomplete|>` (user still speaking / interrupting)
  - `65533`: `<|ignore|>` (silence / background noise / backchannel)
  - `65534`: `<|response|>` (assistant should take the floor)
  - `65535`: `<|interrupted|>` (assistant utterance cut off by user)
  - `0`: `<|eot|>` (natural end of assistant turn)
- **Per-Slice Token Layout**:
  ```text
  <|a_start|> [audio_tok_0, audio_tok_1, audio_tok_2] <|a_end|> <ctrl_token> [assistant_text_tokens...]
  ```

---

## 2. Three-Stage Fine-Tuning on Colab L4 / A100

Entry script: `scripts/colab_l2_job.py` (orchestrating `prepare_smoothconv.py`, `train_l2.py`, and `export_l2_bundle.py`).

### Verified Recipe (Colab L4 24 GB, Peak VRAM 10.6 GB)

```bash
python scripts/colab_l2_job.py \
  --work-dir /content/rwkv_l2_work \
  --run-name run_l2_full \
  --max-clips 500 \
  --stage1-steps 300 \
  --stage2-steps 600 \
  --stage3-steps 300 \
  --micro-batch-size 4 \
  --grad-accum 4 \
  --lora-rank 32 \
  --lr-stage1 2e-4 \
  --lr-lora-stage2 2e-5 \
  --lr-proj-stage2 5e-5 \
  --lr-lora-stage3 1e-5 \
  --lr-proj-stage3 2e-5
```

- **Stage 2.1 (Frozen Backbone)**: trains only `CausalAudioProjector` and the 6 control-token rows in `emb.weight` / `head.weight`.
- **Stage 2.2 (LoRA `r=32`)**: jointly fine-tunes low-rank adapters across all 32 layers + projector, lifting 3-way control accuracy from 86.1% to 90.4%.
- **Stage 2.3 (`+L_PID` Regularization)**: applies silence-state identity regularization (`pid_loss.py`) on `<|ignore|>` idle frames, preserving 90.3% control accuracy while eliminating long-silence memory drift.

> **Practical Notes**:
> - Always set `weight_decay=0.0` on the `emb.weight` / `head.weight` control-row parameter group so AdamW does not decay frozen vocabulary rows `0..65529`.
> - The training job exports a compact **90 MB `l2_delta.npz`** (192 LoRA matrices + 6 control rows + tensor parity stats) so you do not need to transfer the full 5.5 GB `.pth` out of Colab if you already have the base checkpoint locally.

---

## 3. Zero-PyTorch Local Merge & W8A16 Quantization

Merge `l2_delta.npz` directly into your local BlinkDL `.pth` checkpoint using pure-NumPy memory-mapped I/O (zero PyTorch required, verified `max_mean_err = 7.35e-10`):

```bash
# 1. Merge 90 MB l2_delta.npz into base .pth
python scripts/merge_l2_delta_to_pth.py \
  --base-pth "/path/to/rwkv7-g1n-2.9b-20261212-ctx65536.pth" \
  --delta-npz "checkpoints/g1n-2.9b-l2/l2_delta.npz" \
  --out-pth "checkpoints/g1n-2.9b-l2/rwkv7_l2_duplex_merged.pth"

# 2. Quantize to W8A16 .rwkvq (~2.99 GB) using RWKV-Infer4CUDA
/path/to/RWKV-Infer4CUDA/build/rwkv_quantize \
  --input "checkpoints/g1n-2.9b-l2/rwkv7_l2_duplex_merged.pth" \
  --output "checkpoints/g1n-2.9b-l2/rwkv7-g1n-2.9b-l2-w8a16.rwkvq" \
  --format w8a16
```

---

## 4. Extract the Local SenseVoiceSmall CTC ASR Head (Required for L2-Hybrid)

`L2-Hybrid` reuses the already-loaded `sensevoice_encoder.onnx` and only needs a 25.3 MB file containing `embed.weight`, `ctc.ctc_lo`, and the 25,055 SentencePiece tokens:

```bash
python scripts/extract_sensevoice_ctc.py \
  --out-npz "checkpoints/g1n-2.9b-l2/local_bundle/sensevoice_ctc.npz"
```

This script uses HTTP Range requests to fetch only the 3 required tensors (~49 MB) from `FunAudioLLM/SenseVoiceSmall/model.pt` without downloading the full 893 MB file and without requiring PyTorch or `sentencepiece`.

Your final `checkpoints/g1n-2.9b-l2/local_bundle/` directory should contain:
- `sensevoice_encoder.onnx` (INT8 quantized, ~214 MB)
- `sensevoice_frontend.npz` (Kaldi CMVN + LFR parameters, ~10 KB)
- `audio_projector.npz` (pure-NumPy causal projector, ~32 MB)
- `sensevoice_ctc.npz` (pure-NumPy CTC linear head & BPE vocab, ~25 MB)

---

## 5. Local GPU Benchmarks & Mode Switching

```bash
# 1. 360ms time-slice latency + 10.8s L_PID silence recall test
python scripts/test_l2_local_gpu.py \
  --model checkpoints/g1n-2.9b-l2/rwkv7-g1n-2.9b-l2-w8a16.rwkvq \
  --bundle-dir checkpoints/g1n-2.9b-l2/local_bundle

# 2. Unseen stereo ground-truth 3-way control accuracy + 21.6s recall + general intelligence check
python scripts/eval_l2_local_gt.py

# 3. End-to-end L2-Hybrid live voice multi-turn verification
python scripts/test_hybrid_l2_e2e.py
```

Switch between modes anytime in `configs/phase2_l2.yaml` via `duplex.phase2_mode`:
- `"hybrid"` (default): L2 native 360ms control state (`_l2_ctrl_state`) + local SenseVoice CTC captions + full 2.9B main dialogue state + `StateRingBuffer` playback-PTS rollback.
- `"pure_l2"`: single-stream raw-audio embedding pass-through (zero ASR; ready for large-scale Stage 2.1b audio-semantic alignment checkpoints).
