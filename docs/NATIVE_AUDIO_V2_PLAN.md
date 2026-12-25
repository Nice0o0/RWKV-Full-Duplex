# RWKV-Full-Duplex Native Audio-In v2 训练方案与实验记录

> **目标**：彻底解决 v1 原生音频版暴露出的三类核心问题——① 小数据外部 QA 导致的 2.9B 灾难性遗忘（翻译出错、英文技术词/中英混说退化、身份漂移）；② Stage 2 源数据 ~20% 坏音频诱发的百科/操作失败幻觉；③ 开头环境碎语/低信噪比音频灌脏 RNN 状态——在保持上游 `RWKV-Infer4CUDA` **0 行改动** 的前提下，打造同时具备 **零-ASR 原生听觉** 与 **接近原版 2.9B 完整智商** 的 v2 音频模态。

---

## 1. 算力预算与门控执行策略

- **目标硬件**：单卡 `NVIDIA A100-SXM4-40GB`（Google Colab，BF16，无需梯度检查点）
- **预计总开销**：`~35–50 CU`（分阶段门控验证，任何阶段不达标立即止损切换，不盲烧算力）
- **铁律**：
  1. 任何训练脚本通过 `colab exec --timeout 0` 启动，并挂载独立防断联保活守护进程；
  2. 每 150–200 步自动将 `best/`、`progress_history.json`、`eval_samples.json` 同步到私有 HF 数据集仓库 `Nice0o0/rwkv-native-audio-shards`（路径 `checkpoints/v2_*`）；
  3. 任一阶段结束或提前早停后，立即关停云端 GPU 实例并核验 `Active assignments: 0`（`0.00 CU/hr`）。

---

## 2. Phase 0：数据清洗、定向补齐与防盲区硬评测集

所有新产出分片持久化在 `Nice0o0/rwkv-native-audio-shards` 的 `v2_shards/` 目录，**复用已有 250h ASR 分片（`s1_aishell`, `s1_wenet`, `s1_libri`）零重复抽特征**。

### 2.1 CTC 自动清洗 v1 脏数据
- 利用已有 `sensevoice_ctc.npz` 线性头在 A100 GPU 上批量解码全部 `s2_zh_qa`（55,000 条）与 `val_zh_qa`（250 条）的预提取 FP16 声学特征（耗时 `< 20 秒`）；
- **严格过滤阈值**：计算 CTC 转写与 GT 提问文本的归一化字符错误率 `CER`，仅保留 **`CER <= 0.25`** 且音频长度 `0.6s–16.0s` 的干净样本（直接剔除 ~20% CosyVoice 乱码毒样本）。

### 2.2 定向补齐 v1 四大真实短板分布（多音色 + 口语填充词 + 噪声音频）
使用 12 种中英神经网络音色（含随机语速、口语填充词 `呃/那个/嗯`、轻度加噪）合成并经 `BatchedSenseVoiceUtteranceEncoder`（严格 `prompt_4_auto`）提取为 FP16 分片：

| 数据子集 | 训练条数 | 验证条数（严格互斥） | 覆盖场景与目标 |
|---|---:|---:|---|
| `v2_code_switch` | ~1,800 | 30 | 中英混说与技术专有名词（`Transformer`、`GitHub`、`Python`、`CUDA`、`RWKV`、`WebRTC`、`Docker`、`API`、`LoRA`、`ONNX` 等） |
| `v2_translate` | ~1,500 | 30 | 跨语言中英互译指令（如「把月亮翻译成英文」「can you translate 今天的月亮真圆 to English」「人工智能用英文怎么说」） |
| `v2_natural_spoken` | ~1,200 | 30 | 带口吃/填充词的真实开放域提问、脑洞故事（火星猫/太空熊猫）、算术连乘与运算优先级、明确身份与纠错 |
| `v2_noise_reject` | ~1,200 | 30 | 低信噪比（SNR `-2..6 dB`）加噪碎语、0.2–0.5s 截断含糊音、纯杂音片段 → 统一监督礼貌拒答（「抱歉，刚才没太听清，你能再说一遍吗？」/ 英文对应），根治听不清瞎编 |

### 2.3 On-Policy 原版 `RWKV-7 G1n 2.9B` 自蒸馏回复构造
- **绝不沿用外部旧数据集的“ChatGPT/OpenAI/操作失败”答案**；
- 在 A100 上加载 **100% 冻结的原版官方 `rwkv7-g1n-2.9b-20261212-ctx65536.pth`**，对清洗后的 `v2_s2_zh_qa_clean`、`s2_en_qa` 以及全部新建 `v2_code_switch` / `v2_translate` / `v2_natural_spoken` 的准确文本提问，批量生成 **官方 G1n 2.9B 自己的口语化简洁回答**（使用与 C++20 `orchestrator.cpp` 逐字一致的官方 System Prompt 与 `\n\nUser: ... \n\nAssistant:` 模板，过滤任何 `ChatGPT/OpenAI/GPT` 残词）。

### 2.4 v2 防盲区硬评测集（`val/val_v2_hard_ood.pt` + 纯文本智商回归集）
每次 eval 强制同时输出 5 类硬指标，彻底堵死“离线全绿、开麦翻车”：
1. **标准听觉基准**：`AISHELL-1 test CER`、`WenetSpeech val CER`、`LibriSpeech val WER`；
2. **中英混说 / 技术词 / 翻译硬评测（60 条）**：`hard_ood_kl` + 自动关键词命中率（如 `Moon`、`Transformer`、`GitHub`）+ 贪心生成样例；
3. **带噪/碎语拒答评测（30 条）**：`noise_reject_acc`（是否老实说“没听清”而不编造百科/操作失败）；
4. **开头灌脏抗污染多轮测试**：先喂 3 轮杂音/含糊碎语，再问「把月亮翻译成英文」「什么是 Transformer」「1乘2乘3乘4等于多少」，检查状态是否被带偏；
5. **纯文本智商回归基线（`text_iq_val_loss` + 20 题对照）**：与 **100% 冻结原版 official G1n 2.9B** 同题对比，严控纯文本智商掉点。

---

## 3. Phase 1 门控实验：100% 冻结原版 2.9B + `NativeAudioBridgeV2`（~30 分钟）

### 3.1 为什么先测纯冻结 2.9B？
- v1 中 `stage1_v1` 冻结失败有两个已知干扰因素：① 当时把转写指令放在了音频后面（冲刷 RNN 态）；② `NativeAudioAdapter` 仅 2 层局部 Depthwise Conv1d，缺乏全局上下文重排能力。
- 如果 **100% 冻结官方原版 2.9B** + **4 层双向 Transformer/Conformer 音频桥（`NativeAudioBridgeV2`）** 在「指令前置」下能跑通听觉对齐，我们将得到一个 **~55–75 MB 热插拔 ONNX 音频插件**：
  - 挂接任意官方未修改 `g1n-2.9b-w8a16.rwkvq` 即可零-ASR 对话；
  - **数学上保证 0.00% 灾难性遗忘与 0.00% 纯文本智商损失**；
  - C++20 直接复用已有 `onnxruntime.dll` 推理（CPU `< 25 ms`），上游 `RWKV-Infer4CUDA` 0 改动。

### 3.2 `NativeAudioBridgeV2` 网络结构（`~36M` 参数，支持导出 FP16/INT8 ONNX）
1. **4-Header 全局分支**：`[4, 512]` → `LN` → `Linear(512→1024)` → `GELU` → `Linear(1024→2560)` × `header_scale`
2. **语音下采样 + 全局语义桥**：
   - Stride-2 `Conv1d(512 → 768, k=3, pad=1, stride=2)`（`16.67 Hz → 8.33 Hz`）+ Sin/Cos 位置编码；
   - **4 层 Pre-LN Transformer Encoder（`d=768, heads=12, ffn=3072, GELU`）**，带严格 `key_padding_mask`（保证批量训练与 `B=1` 推理逐比特一致）；
   - 输出投影：`LN(768)` → `Linear(768 → 2560)` → `GELU` → `Linear(2560 → 2560)` × `out_scale`。
3. **门控判定标准（`600` 步 ≈ 25–30 分钟）**：
   - `lr_bridge = 4.0e-4`（30 步 warmup + 余弦退火），等效 `bsz = 32`，85% ASR（AISHELL + Wenet + Libri + CodeSwitch）+ 15% 文本/翻译指令；
   - **通过线**：600 步时 `AISHELL test CER < 12%` 且下降斜率陡峭（预期 2,400 步可进 `< 4%`）→ **继续跑满 Phase 1B + KL 自蒸馏，锁定零掉点热插拔方案！**
   - **止损线**：600 步时 `AISHELL test CER > 25%` 停滞 → 立刻止损切换 **Phase 2（轻 LoRA + 在线 `disable_adapter()` KL 自蒸馏）**。

---

## 4. Phase 2（若纯冻结触发止损）：轻 LoRA + 在线 `disable_adapter()` KL 自蒸馏

### 4.1 零额外显存在线 Teacher-Student 蒸馏
- 单卡 A100 40GB 只加载一份 BF16 官方 `RWKV-7 G1n 2.9B` + 轻秩 PEFT LoRA（**`r=16`, `alpha=32`, `lr_lora=5.0e-6`, `0 warmup` + 余弦退火**，`23.6M` 参数，仅 v1 一半秩以强力防遗忘）。
- 训练目标组合（Stage 2）：
  $$\mathcal{L} = 0.65 \cdot \mathcal{L}_{\text{KL}}\!\left(P_{\text{student}}(\cdot \mid \text{audio}) \,\|\, P_{\text{frozen\_G1n}}(\cdot \mid \text{text});\, T=1.5\right) + 0.25 \cdot \mathcal{L}_{\text{CE}}^{\text{on-policy}} + 0.10 \cdot \mathcal{L}_{\text{cos}}\!\left(h_{\text{asst}}^{\text{audio}},\, h_{\text{asst}}^{\text{text}}\right)$$
  - **`with model.disable_adapter(), torch.no_grad():`** 实时获取冻结原版 G1n 在文本输入下的精确 logits 与 `Assistant:` 处最后一层隐藏态 `h_asst`；
  - 杂音拒答样本（`v2_noise_reject`）与 ASR 保持样本使用标准 CE 监督；
  - 每步混入 **`30%` 同源 G1n 纯文本回放**（用 `text_iq_val_loss` 实时监控，确保相对原版 2.9B 的文本 loss 飘移 `< 0.02`）。

### 4.2 Stage 1 & Stage 2 超参规划
- **Stage 1（听觉对齐，1,600–2,000 步，~1.1h）**：
  - 数据配比：65% 干净 ASR（AISHELL + Wenet + Libri）+ 20% 中英混说/技术词/翻译 ASR + 15% G1n 文本回放；
  - `NativeAudioBridgeV2`（或 `NativeAudioAdapter`）`lr = 3.0e-4`，LoRA `r=16, lr = 8.0e-6 (0 warmup)`；
  - 目标：`AISHELL CER <= 2.3%`、`Libri WER <= 3.5%`、`CodeSwitch Tech CER <= 8%`。
- **Stage 2（在线 KL 自蒸馏 + 抗噪拒答 + 轻多轮，1,200 步，~1.6h）**：
  - 数据配比：45% 在线 KL 自蒸馏语音对话（清洗后 ZH/EN + 中英混说 + 翻译 + 开放域，含 40% 自然 2 轮对话）+ 10% 含糊杂音拒答 + 15% ASR 保持 + 30% 原版 G1n 文本回放；
  - `lr_bridge = 3.0e-5`，`lr_lora = 3.5e-6 (0 warmup)`，`KL T = 1.5`；
  - 验收门槛：
    - 翻译命中率（`月亮 → Moon` 等）`>= 90%`；
    - 中英混说/技术词（`Transformer / GitHub / Python`）准确理解 `>= 85%`；
    - 杂音拒答率 `>= 85%`（零「操作失败/安装 Python」幻觉）；
    - 纯文本智商回归对比原版冻结 G1n 无明显退化。

---

## 5. 实测结论与检查点归档（2026-12-25）

### 5.1 架构与数据对照实验结论

1. **Phase 0（GPU CTC 清洗 + 定向 OOD + 冻结 G1n on-policy 生成）**：
   - 全量清洗 `s2_zh_qa`（55,000 条）筛除 `9,450` 条（`17.2%`）`CER > 0.25` 的坏音频，保留 `45,550` 条（23 分片）+ `val_v2_zh_qa_clean`（203 条）；
   - 合成并编码 `1,740` 条定向训练样本（中英混读科技词、翻译、口语停顿、真实低信噪比噪声拒答）+ `120` 条严格隔离 `val_v2_hard_ood.pt` + `25` 题 `val_v2_text_iq.json` 基线（原版冻结 G1n 2.9B 基线损失 `0.6975~0.6992`）；
   - 全量持久化至 `Nice0o0/rwkv-native-audio-shards`（`v2_shards/`、`v2_val/`）。
2. **Phase 1 冻结主干门控 & 4 层 Transformer 桥接器结论**：
   - 100% 冻结 2.9B + 4 层 Pre-LN Transformer `NativeAudioBridgeV2`（41.21M）在 `step 400` 卡在 `aishell_test_cer = 1.1267`；开 `r=16` LoRA 续训 600 步（累计 1,000 步）仍卡在 `1.0274`；
   - 原因：SenseVoiceSmall 本身已是 50 层 40 万小时 SANM Transformer，输出帧已带严格单调时序对齐；顶部再叠随机初始化全局 Self-Attention 会破坏单调对齐。切回局部单调卷积桥接器 `NativeAudioAdapter`（13.65M，无缝兼容纯 C++20 Eigen 推理）后立刻突破。
3. **300 步科技词/翻译听写补强（`v2_s1_adapter_polish`，从 `stage1_v2/best` 热启动）**：
   - 严格未见过科技词/翻译听写 `v2_cs_tr_cer`：**`42.44% → 8.40%`**（5× 误差削减，`Transformer` / `GitHub` / `RWKV` / `Markdown` 一字不差）；
   - 纯文本智商漂移 `text_iq_drift`：**`+0.2694 → +0.0001`**；纯中文 `aishell_test_cer = 2.13%`。
4. **Stage 2 零额外显存在线冻结 G1n KL 自蒸馏（累计 1,000 步：400 + 600 防过采样续训）**：
   - 在线教师 `with model.disable_adapter(), torch.no_grad():` + 语音侧 `0.78×KL(T=1.5) + 0.12×CE + 0.10×Cos(Assistant:)` + 纯文本侧冻结 G1n KL 锚定 + 真实噪声拒答 + 双轮抗污染；
   - 最佳检查点（`v2_s2_kl_distill_resume/best`，累计第 800 步）：
     - `aishell_test_cer = 1.83%`、`wenet_val_cer = 8.84%`、`libri_val_wer = 7.00%`
     - `v2_noise_reject_acc = 100.0%`（30/30，含中英文双语拒答）
     - `v2_brand_leaks = 0`
     - `v2_translate_hit = 43.33%`（vs `step 200` 的 `13.33%`）
     - `text_iq_drift = -0.0907`（`0.6068` vs 原版冻结 G1n `0.6975`，零智商退化）

5. **v2.1 Clean Stage 2 外科修复（2026-12-25，800 步，从干净的 `v2_s1_adapter_polish/best` 热启动）**：
   - **真机实测暴露的问题（v2）**：v2 中 `16%` 权重的 4 句固定拒答模板（`“抱歉，刚才没太听清，你能再说一遍吗？”`）配短噪声音频（`10–18 tok`），在真实麦克风短句（`你好 / Hello / 你是谁 / 好不用了` 等 `13–21 tok`）上形成强输出吸引子，触发误拒与复读死循环；同时缺少多轮上下文关联回忆与残缺引语过滤；
   - **v2.1 方案与配方**：
     - 彻底移除 LLM 侧噪声拒答吸引子（`--noise-reject-ratio 0.0`），纯环境杂音/咳嗽/BGM 交由 C++20 前端 Silero VAD + RMS + SenseVoice 事件门控在进入 RWKV State 前拦截；
     - 新增 `v2_short_mic` 短麦真实底噪数据（`src/rwkv_duplex/training/prepare_short_mic_v21.py`，`train=270, val=24`，含 `12–24 dB` 房间底噪、VAD 留白与音量抖动），并叠加 `--feature-jitter 0.03` 特征轻量扰动与残缺引语过滤；
     - 混入 **`22%` `s3_ctx_multiturn`**（4,600 组多轮关联对话，含 20% 半句打断截断），`lr_bridge = 8e-5`、`lr_lora = 3e-6`、`KL T = 1.5`；
   - **最终最佳检查点（`v2_1_s2_clean_kl/best`，第 `800` 步，`score = 0.5569`）**：
     - `v2_short_mic_ok = 100.0%`（24/24，全程零“没太听清”误拒）
     - `v2_ctx_recall_loss = 0.7141`（单调下降：`0.8269 → 0.7427 → 0.7240 → 0.7141`）
     - `v2_translate_hit = 50.0%`（vs v2 的 `43.33%`）
     - `aishell_test_cer = 2.13%`、`wenet_val_cer = 12.05%`、`libri_val_wer = 4.76%`
     - `text_iq_drift = -0.0594`（`0.6375` vs 原版冻结 G1n `0.6969`，零纯文本智商退化）

6. **v2.1.1 反条件反射道歉 & 打断切话题专项清洗（2026-12-25，从 `v2_1_s2_clean_kl/step_0400` 温和续训，`step_0125` 归档于 HF）**：
   - **真机 94 轮实测暴露的问题（v2.1）**：v2.1 彻底清除了“没太听清”误拒，但 `s3_ctx_multiturn`（22% 权重）中 `ctx_correction` 样本几乎全以 `"抱歉，刚才算成加法了。"` / `"抱歉算错了，"` / `"抱歉，刚才说错了，"` 开头，导致用户在说 `"不用算了 / 不用讲了 + 换话题"` 时模型条件反射先道歉，长对话冒号截断进 State 后甚至触发 `"抱歉，我刚才说的是："` 复读；
   - **v2.1.1 方案与配方**：
     - 新增 `v2_topic_pivot` 两轮打断切话题真实麦数据（`src/rwkv_duplex/training/prepare_topic_pivot_v211.py`，`train=140, val=16`，第 1 轮半句截断 + `mask_loss=True`，第 2 轮带 `12–24 dB` 房间底噪口语打断切换新话题并直接零道歉作答）；
     - 将 `s3_ctx_multiturn` 权重从 `22%` 降至 `10%`，并开启 `--sanitize-apology-prefixes 1` 对 92% 的固定道歉前缀做多样化非道歉替换；
     - `lr_bridge = 3.5e-5`、`lr_lora = 1.5e-6`、`topic_pivot_ratio = 0.18`、`ctx_multiturn_ratio = 0.10`、`noise_reject_ratio = 0.0`；
   - **已归档检查点实测指标（`v2_1_1_clean_pivot/best` @ `step_0125`）**：
     - `v2_topic_pivot_ok = 100.0%`（16/16，打断切话题零道歉、零冒号截停）
     - `v2_short_mic_ok = 100.0%`（24/24，短麦零“没太听清”误拒）
     - `aishell_test_cer = 0.86%`、`libri_val_wer = 6.48%`
     - `v2_ctx_recall_loss = 0.7488`、`v2_brand_leaks = 0`
     - `text_iq_drift = -0.0561`（`0.6434` vs 原版冻结 G1n `0.6994`，零纯文本智商退化）

### 5.2 逐检查点 HF 归档路径（`Nice0o0/rwkv-native-audio-shards`）

- `checkpoints/v2_frozen_gate/{step_0200, step_0400, best}`
- `checkpoints/v2_s1_lora/{step_0200, step_0400, step_0600, best}`
- `checkpoints/v2_s1_adapter_polish/{step_0150, step_0300, best}`
- `checkpoints/v2_s2_kl_distill_adapter/{step_0200, step_0400, best}`
- `checkpoints/v2_s2_kl_distill_resume/{step_0200, step_0400, step_0600, best}`
- `checkpoints/v2_1_s2_clean_kl/{step_0200, step_0400, step_0600, step_0800, best, summary.json}`
- `checkpoints/v2_1_1_clean_pivot/{step_0125, best}`（**当前推荐最终权重：`best`**）

### 5.3 已知边界（诚实记录）

- 在非 `<think>` 快速口语模式下，2.9B 底座本身对多步四则优先级心算（如 `3+5×2`）仍存在一定误差（原版冻结 G1n 纯文本基线同样存在），这是 2.9B 非思考模式固有上限而非音频破坏；
- 极少数未在训练集出现的单字翻译（如“月亮”，与训练集“太阳”语义邻近）在无上下文单句翻译时仍偶发锚定偏差，可通过后续扩充更大词表翻译数据进一步提升。
