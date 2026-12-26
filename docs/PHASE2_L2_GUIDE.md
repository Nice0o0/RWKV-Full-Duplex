# Phase 2 L2 训练、量化与本地部署手册

[简体中文](PHASE2_L2_GUIDE.md) | [English](PHASE2_L2_GUIDE_EN.md)

本手册记录 **RWKV-7 G1n 2.9B** 从 SmoothConv 双声道中文对话数据预处理、Colab L4/A100 三阶段微调、零 PyTorch 本地合并量化，到本地 RTX 消费级 GPU 实时运行的完整复现流程。

> **免训练直接下载已训好的权重 / 44 MB 热插拔插件**：🤗 **[Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex)**
> ```bash
> # ★ 推荐：仅拉取 44 MB 热插拔插件 + SenseVoice ONNX/CTC（适配任意官方原版 RWKV-7 2.9B .rwkvq）
> python scripts/setup.py --config configs/phase2_plugin.yaml --download-l2 --l2-variant plugin
>
> # 或拉取 LoRA 合并版完整 W8A16 权重 (~3.3 GB)
> python scripts/setup.py --config configs/phase2_l2.yaml --download-l2
> ```

---

## 0. 路线 A（推荐）：44 MB 热插拔 L2 控制插件（零底座改动 + RWKV-7 State Tuning）

若希望**完全不改官方 RWKV-7 2.9B 权重**（0 LoRA、0 词表占位、0 `.pth` 合并、0 文本智力损失、跨版本热插拔），直接使用单阶段热插拔插件训练管线：

### 0.1 核心设计（训练与推理 100% 同构）
- **冻结 100% 官方底座**：仅联合训练三个总计 `14.17M` 参数（导出仅 `44.06 MB`）的轻量插件模块：
  1. **`CausalAudioProjector(include_rich_ctx=True)`（`34.04 MB`）**：每 360ms 切片接收 `6×512` 因果声学帧 + SenseVoice 前置提示头输出 `[enc[1], enc[2]]`（`[emo_vec, event_vec]` `1024d` 情绪与非人声事件隐向量），经零初始化残差线性层融合后输出 `3×2560` 音频嵌入；
  2. **`ctrl_init_state`（`10.01 MB` BF16，`[32, 40, 64, 64]`）**：RWKV-7 State Tuning 初始递归状态，在不改任何权重的前提下把冻结的 2.9B 主干编程为全双工控制脑；
  3. **`ctrl_head`（`15 KB`，`Linear(2560 → 3)`）**：直接读取每第 3 个音频 token 的 post-`ln_out` 隐向量（`d_hidden_out`），省去 `<|a_start|>`/`<|a_end|>` 包装与二次 `forward_decode(ctrl_id)` 调用（从 `L2-Hybrid` 的 2 次前向共 6 步缩减为 1 次前向共 3 步），GPU 单切片延迟从 `~14–15 ms` 降至 **`8.83 ms`**（注：上游 `RWKV-Infer4CUDA` 未改动时 `forward_embeds` 内部仍会执行一次 `lm_head`，若需进一步跳过需修改上游 `forward.cu`）。
- **State Tuning 矩阵朝向自动探针**：`train_l2_plugin.py` 启动时在 `fla.ops.rwkv7.chunk_rwkv7` 上运行单步恒等矩阵探针，实证确认 `fla` 使用 `[K, V]`，并在导出 `ctrl_init_state.pth` 时自动转置为 BlinkDL `[V, K]`（与 `RWKV-Infer4CUDA` `load_state_from_pth` 的 `transpose_time_state_for_runtime` 严格对齐，实测跨引擎余弦相似度 **`cos = 0.99994`**）。

### 0.2 Colab L4 一键单阶段训练（约 7 CU，峰值显存 13.8 GB）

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

训练完成后导出至 `outputs/plugin_v1/final/`（与 `best/`），放入 `checkpoints/g1n-2.9b-l2-plugin/local_bundle/` 并运行本地真机盲测与 State Tuning 消融：

```bash
python scripts/eval_l2_plugin_local.py \
  --model /path/to/g1n-2.9b-w8a16.rwkvq \
  --plugin-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle \
  --sensevoice-dir checkpoints/g1n-2.9b-l2-plugin/local_bundle
```

---

## 1. 路线 B：LoRA 三阶段合并版架构与时间片协议

Phase 2 L2 使用严格一致的 **360 ms 时间片交错协议**（定义于 `src/rwkv_duplex/protocol/timeslice.py`）：

- **声学前端**：冻结 `FunAudioLLM/SenseVoiceSmall` SAN-M 编码器（16.67 Hz，60 ms/帧，512 维），采用 1.80 s 严格因果左窗口（4 个历史片 + 1 个当前片，零未来前瞻）。
- **因果投影层（`CausalAudioProjector`）**：步长 2 的因果 Conv1d（6 原始帧 → 3 音频 Token @ 8.33 Hz）+ LayerNorm + GELU MLP（512 → 2560），含可学习 `out_scale` 缩放因子直接对齐 RWKV-7 `emb.weight` 范数（pre-`ln0` 注入）。
- **词表尾部控制 Token（`65530..65535`）**：
  - `65530`: `<|a_start|>`、`65531`: `<|a_end|>`
  - `65532`: `<|incomplete|>`（用户说话未完 / 抢话）
  - `65533`: `<|ignore|>`（静音 / 背景噪声 / 附和）
  - `65534`: `<|response|>`（轮到助手开口回复）
  - `65535`: `<|interrupted|>`（回复被用户打断）
  - `0`: `<|eot|>`（正常说完结束）
- **单切片 Token 排列**：
  ```text
  <|a_start|> [audio_tok_0, audio_tok_1, audio_tok_2] <|a_end|> <ctrl_token> [assistant_text_tokens...]
  ```

---

## 2. 云端三阶段微调（Colab L4 / A100）

入口脚本：`scripts/colab_l2_job.py`（底层调用 `prepare_smoothconv.py`、`train_l2.py`、`export_l2_bundle.py`）。

### 推荐训练配方（已在 Colab L4 24 GB 验证，峰值显存 10.6 GB）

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

- **Stage 2.1（冻结主干）**：仅训练 `CausalAudioProjector` 与 6 个控制 Token 嵌入/输出行，快速完成模态对齐。
- **Stage 2.2（LoRA `r=32`）**：联合微调主干低秩适配器与投影层，控制准确率从 86.1% 提升至 90.4%。
- **Stage 2.3（+ `L_PID` 正则）**：对静音 `<|ignore|>` 切片施加状态恒等正则（`pid_loss.py`），在保持 90.3% 控制准确率的同时防止长静音冲刷 RWKV-7 递归记忆。

> **工程避坑提示（Colab）**：
> - `emb.weight` 与 `head.weight` 的控制行参数组必须设 `weight_decay=0.0`，否则 AdamW 会对冻结词表 `0..65529` 产生权重衰减漂移。
> - 训练脚本会自动将 `rwkv_duplex` 权重增量导出为紧凑的 `l2_delta.npz`（~90 MB），避免直接下载 5.5 GB 完整 `.pth` 触发 Colab Jupyter 内存溢出。

---

## 3. 零 PyTorch 本地合并与 W8A16 量化

如果本地已有原始底座权重 `rwkv7-g1n-2.9b-*.pth`，无需本地安装 PyTorch，直接运行纯 NumPy Memmap 合并器：

```bash
# 1. 将云端导出的 90MB l2_delta.npz 精确合并入底座 .pth（误差 < 1e-8）
python scripts/merge_l2_delta_to_pth.py \
  --base-pth "/path/to/rwkv7-g1n-2.9b-20261212-ctx65536.pth" \
  --delta-npz "checkpoints/g1n-2.9b-l2/l2_delta.npz" \
  --out-pth "checkpoints/g1n-2.9b-l2/rwkv7_l2_duplex_merged.pth"

# 2. 使用 RWKV-Infer4CUDA 量化工具转为 W8A16 .rwkvq（约 2.99 GB）
/path/to/RWKV-Infer4CUDA/build/rwkv_quantize \
  --input "checkpoints/g1n-2.9b-l2/rwkv7_l2_duplex_merged.pth" \
  --output "checkpoints/g1n-2.9b-l2/rwkv7-g1n-2.9b-l2-w8a16.rwkvq" \
  --format w8a16
```

---

## 4. 提取本地离线 SenseVoiceSmall CTC 识别头（L2-Hybrid 必需）

`L2-Hybrid` 复用本地已加载的 `sensevoice_encoder.onnx`，只需提取 25.3 MB 的 `embed.weight + ctc_lo + 25,055 BPE 词表`：

```powershell
.\.venv\Scripts\python.exe scripts\extract_sensevoice_ctc.py `
  --out-npz "checkpoints\g1n-2.9b-l2\local_bundle\sensevoice_ctc.npz"
```

该脚本通过 HTTP Range 请求仅拉取 `FunAudioLLM/SenseVoiceSmall/model.pt` 中所需的 3 个小张量（~49 MB），无需下载完整权重，也无需 PyTorch 或 `sentencepiece`。

最终 `checkpoints/g1n-2.9b-l2/local_bundle/` 目录应包含：
- `sensevoice_encoder.onnx`（INT8 量化，~214 MB）
- `sensevoice_frontend.npz`（Kaldi CMVN + LFR 参数，~10 KB）
- `audio_projector.npz`（纯 NumPy 因果投影层，~32 MB）
- `sensevoice_ctc.npz`（纯 NumPy CTC 线性头与词表，~25 MB）

---

## 5. 本地 GPU 验收与模式切换

```powershell
# 1. 360ms 时间片实时性 + 10.8s L_PID 静音召回测试
.\.venv\Scripts\python.exe scripts\test_l2_local_gpu.py `
  --model checkpoints\g1n-2.9b-l2\rwkv7-g1n-2.9b-l2-w8a16.rwkvq `
  --bundle-dir checkpoints\g1n-2.9b-l2\local_bundle

# 2. 未见双声道对话 Ground-Truth 3 分类控制准确率 + 21.6s 静音召回 + 通用智力检验
.\.venv\Scripts\python.exe scripts\eval_l2_local_gt.py

# 3. L2-Hybrid 真实语音多轮对话端到端验收
.\.venv\Scripts\python.exe scripts\test_hybrid_l2_e2e.py
```

在 `configs/phase2_l2.yaml` 中可通过 `duplex.phase2_mode` 一键切换：
- `"hybrid"`（默认）：L2 原生控制头（`_l2_ctrl_state`）+ SenseVoice CTC 离线字幕 + 2.9B 主对话状态 + `StateRingBuffer` 精准回滚。
- `"pure_l2"`：纯音频 Embedding 单流端到端直通（适合后续接入大规模 Stage 2.1b 音频-语义对齐权重后验证）。
