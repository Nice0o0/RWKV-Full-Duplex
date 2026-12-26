"""Native Audio-In v2 Trainer:
  - `--mode frozen_gate`   : Phase 1 30-min gate testing 100% FROZEN official RWKV-7 2.9B +
                             4-Layer Transformer `NativeAudioBridgeV2` (instruction-first).
  - `--mode s1_lora`       : Phase 2A gentle r=16 LoRA (`lr=8e-6, 0 warmup`) + `NativeAudioBridgeV2`
                             on clean ASR + Code-Switching + Translation + Text Replay.
  - `--mode s2_kl_distill` : Phase 2B Zero-Extra-VRAM Online Teacher-Student KL Self-Distillation
                             (`with model.disable_adapter(), torch.no_grad():` -> exact frozen G1n
                             teacher logits + `Assistant:` hidden-state cosine alignment) +
                             v2_noise_reject + ASR retain + G1n text-IQ preservation!
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Keep native Triton kernels in `fla` while bypassing slow inductor fullgraph re-compiles
torch.compile = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)  # type: ignore[assignment]

from rwkv_duplex.training.native_audio_adapter import (
    NativeAudioAdapter,
    NativeAudioAdapterConfig,
)
from rwkv_duplex.training.native_audio_bridge_v2 import (
    NativeAudioBridgeV2,
    NativeAudioBridgeV2Config,
)
from rwkv_duplex.training.prepare_smoothconv import SimpleByteTrieTokenizer
from rwkv_duplex.training.rwkv7_convert import load_blinkdl_pth_into_fla
from rwkv_duplex.training.train_native_audio import (
    VOICE_SYSTEM_PROMPT,
    ShardedSamplePool,
    _build_multiturn_qa_batch,
    _ce_loss,
    _cosine_lr,
    _edit_distance,
    _norm_en_wer_words,
    _norm_zh_cer_chars,
    evaluate_ctx_multiturn_split,
    export_lora_delta_npz,
)


@dataclass
class TrainV2Config:
    base_pth: str
    vocab_path: str
    shards_dir: str
    output_dir: str
    mode: str = "frozen_gate"  # "frozen_gate" | "s1_lora" | "s2_kl_distill"
    bridge_arch: str = "bridge_v2"  # "bridge_v2" (4L Transformer) | "adapter_v1" (Conv1d+2xTemporalResBlock+MLP)
    init_bridge_ckpt: str = ""
    init_peft_dir: str = ""
    eval_only: bool = False
    cs_tr_ratio: float = 0.15
    noise_reject_ratio: float = 0.0
    ctx_multiturn_ratio: float = 0.22
    topic_pivot_ratio: float = 0.0
    sanitize_apology_prefixes: bool = False
    feature_jitter: float = 0.03
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    total_steps: int = 600
    warmup_steps: int = 30
    lora_warmup_steps: int = 0
    micro_batch_size: int = 4
    grad_accum: int = 8
    max_seq_len: int = 512
    lr_bridge: float = 4.0e-4
    lr_lora: float = 8.0e-6
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    kl_temp: float = 1.5
    kl_weight: float = 0.78
    ce_weight: float = 0.12
    cos_weight: float = 0.10
    eval_every_steps: int = 200
    save_every_steps: int = 400
    eval_decode_samples: int = 40
    hf_backup_repo: str = ""
    hf_backup_path: str = ""
    hf_token: str = ""
    seed: int = 2026


class _Float32BridgeWrapper(nn.Module):
    """Adapts float32 `NativeAudioAdapter` cleanly to helpers expecting `dtype` inputs/outputs."""

    def __init__(self, inner: nn.Module, out_dtype: torch.dtype) -> None:
        super().__init__()
        self.inner = inner
        self.out_dtype = out_dtype

    def forward(
        self,
        headers: torch.Tensor,
        speech: torch.Tensor,
        speech_lens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb, lens = self.inner(headers.float(), speech.float(), speech_lens)
        return emb.to(dtype=self.out_dtype), lens


def _apply_feature_jitter(
    speech: torch.Tensor, speech_lens: torch.Tensor, jitter_std: float
) -> torch.Tensor:
    if jitter_std <= 0.0:
        return speech
    # Apply light Gaussian feature jitter on ~35% of batches to match real-mic acoustic variability
    if random.random() >= 0.35:
        return speech
    scale = speech.detach().std(dim=(1, 2), keepdim=True).clamp(min=0.05) * float(jitter_std)
    noise = torch.randn_like(speech) * scale
    mask = (torch.arange(speech.shape[1], device=speech.device).unsqueeze(0) < speech_lens.unsqueeze(1)).unsqueeze(-1)
    return speech + noise * mask.to(speech.dtype)


def _is_stub_intro_answer(ans: str) -> bool:
    s = ans.strip()
    if len(s) < 6:
        return True
    if len(s) < 30 and any(p in s for p in ("来给你解释一下", "来给你介绍一下", "来给你讲一下", "来告诉你")):
        return True
    return False


_APOLOGY_PREFIXES = (
    "抱歉，刚才算成加法了。",
    "抱歉，刚才算成加法了，",
    "抱歉，应该先算乘法再算加法。",
    "抱歉算错了，",
    "抱歉刚才算错了，",
    "抱歉，刚才说错了，",
    "抱歉，说错了，",
    "抱歉，听错了，",
    "不好意思，听岔了，",
    "不好意思，听错了，",
    "不好意思，说反了，",
    "不好意思，答错了，",
    "对不起，说错了，",
    "对不起，刚才答错了，",
)
_DIVERSE_CORRECTION_OPENERS = (
    "重新算一下，",
    "纠正一下，",
    "哦对了，",
    "明白了，",
    "嗯，其实",
    "",
)


def _sanitize_ctx_turn_groups(
    turn_groups: list[list[dict[str, Any]]],
    rng: random.Random,
) -> list[list[dict[str, Any]]]:
    """Diversify repetitive '抱歉，刚才...' prefixes in s3_ctx_multiturn to prevent apology reflexes."""
    cleaned: list[list[dict[str, Any]]] = []
    for grp in turn_groups:
        new_grp: list[dict[str, Any]] = []
        for it in grp:
            ans = str(it.get("answer", "")).strip()
            new_ans = ans
            if rng.random() < 0.92:
                for pfx in _APOLOGY_PREFIXES:
                    if ans.startswith(pfx) and len(ans) > len(pfx) + 2:
                        rest = ans[len(pfx) :].lstrip("，。： ")
                        opener = rng.choice(_DIVERSE_CORRECTION_OPENERS)
                        new_ans = f"{opener}{rest}" if opener else rest
                        break
            if new_ans != ans:
                it2 = dict(it)
                it2["answer"] = new_ans
                new_grp.append(it2)
            else:
                new_grp.append(it)
        cleaned.append(new_grp)
    return cleaned


def _embed_ids(
    rwkv_model: nn.Module,
    ids: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    emb_layer = rwkv_model.get_input_embeddings()
    t = torch.tensor(ids, dtype=torch.long, device=device)
    return emb_layer(t).to(dtype=dtype)


def _backup_dir_to_hf(
    out_dir: Path,
    repo_id: str,
    path_in_repo: str,
    hf_token: str,
    step: int,
    step_subdir: str = "",
    include_best: bool = True,
) -> None:
    if not repo_id or not path_in_repo or not hf_token:
        return
    from huggingface_hub import HfApi

    patterns = ["eval_samples.json", "progress_history.json", "summary.json"]
    if include_best:
        patterns.extend(["best/*", "best/**/*"])
    if step_subdir:
        patterns.extend([f"{step_subdir}/*", f"{step_subdir}/**/*"])

    api = HfApi(token=hf_token)
    for attempt in range(1, 4):
        try:
            api.upload_folder(
                folder_path=str(out_dir),
                repo_id=repo_id,
                repo_type="dataset",
                path_in_repo=path_in_repo,
                allow_patterns=patterns,
                commit_message=f"{path_in_repo}: checkpoint step {step}",
            )
            print(
                f"  [HF_SYNC] Backed up step={step} ({step_subdir or 'summary'}) -> {repo_id}/{path_in_repo}",
                flush=True,
            )
            return
        except Exception as exc:
            print(f"  [HF_SYNC] Attempt {attempt}/3 warning: {exc}", flush=True)
            time.sleep(5 * attempt)


def _forward_with_hidden(
    rwkv_model: nn.Module,
    *,
    inputs_embeds: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(logits [B,T,V], pre_lm_head_hidden [B,T,C])` via 0-overhead hook on `lm_head`."""
    captured: list[torch.Tensor] = []
    head = rwkv_model.get_output_embeddings()

    def _pre_hook(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
        if inp and torch.is_tensor(inp[0]):
            captured.append(inp[0])

    handle = head.register_forward_pre_hook(_pre_hook)
    try:
        out = rwkv_model(
            inputs_embeds=inputs_embeds,
            input_ids=input_ids,
            use_cache=False,
        )
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("lm_head pre-hook failed to capture final hidden states")
    return out.logits, captured[0]


def _build_asr_batch(
    items: list[dict[str, Any]],
    *,
    rwkv_model: nn.Module,
    bridge: NativeAudioBridgeV2,
    tokenizer: SimpleByteTrieTokenizer,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Instruction-first ASR batch (exact parity with C++20 `forward_embeds_f16`)."""
    bsz = len(items)
    max_raw = max(int(it["speech"].shape[0]) for it in items)
    enc_dim = int(items[0]["speech"].shape[1])
    headers = torch.stack([it["headers"] for it in items], dim=0).to(device=device, dtype=torch.float32)
    speech = torch.zeros(bsz, max_raw, enc_dim, device=device, dtype=torch.float32)
    speech_lens = torch.zeros(bsz, device=device, dtype=torch.long)
    for i, it in enumerate(items):
        t = int(it["speech"].shape[0])
        speech[i, :t] = it["speech"].to(device=device, dtype=torch.float32)
        speech_lens[i] = t

    audio_embs, audio_lens = bridge(headers, speech, speech_lens)
    audio_embs = audio_embs.to(dtype=dtype)

    seqs: list[torch.Tensor] = []
    labs: list[torch.Tensor] = []
    for i, it in enumerate(items):
        lang = str(it.get("lang", "zh"))
        txt = str(it.get("text", it.get("clean_text", ""))).strip()
        if lang == "en":
            pre_txt = "User: Transcribe the speech below word for word:\n"
        else:
            pre_txt = "User: 请逐字转写下面的语音：\n"
        suf_txt = "\n\nAssistant:"
        pre_ids = tokenizer.encode(pre_txt)
        suf_ids = tokenizer.encode(suf_txt)
        ans_ids = tokenizer.encode(f" {txt}") + [261]

        a_len = int(audio_lens[i].item())
        avail = max_seq_len - (len(pre_ids) + len(suf_ids) + len(ans_ids))
        if avail < 8:
            ans_ids = ans_ids[: max(8, max_seq_len - len(pre_ids) - len(suf_ids) - min(a_len, 160))]
            a_len = min(a_len, max_seq_len - len(pre_ids) - len(suf_ids) - len(ans_ids))
        else:
            a_len = min(a_len, avail)

        pre_e = _embed_ids(rwkv_model, pre_ids, device, dtype)
        suf_e = _embed_ids(rwkv_model, suf_ids, device, dtype)
        ans_e = _embed_ids(rwkv_model, ans_ids, device, dtype)
        seq = torch.cat([pre_e, audio_embs[i, :a_len], suf_e, ans_e], dim=0)
        lab = torch.full((seq.shape[0],), -100, dtype=torch.long, device=device)
        lab[-len(ans_ids) :] = torch.tensor(ans_ids, dtype=torch.long, device=device)
        seqs.append(seq)
        labs.append(lab)

    max_l = max(s.shape[0] for s in seqs)
    emb_out = torch.zeros(bsz, max_l, seqs[0].shape[1], device=device, dtype=dtype)
    lab_out = torch.full((bsz, max_l), -100, dtype=torch.long, device=device)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        emb_out[i, : s.shape[0]] = s
        lab_out[i, : l.shape[0]] = l
    return emb_out, lab_out


def _build_text_replay_batch(
    items: list[dict[str, Any]],
    *,
    rwkv_model: nn.Module,
    tokenizer: SimpleByteTrieTokenizer,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    seqs: list[torch.Tensor] = []
    labs: list[torch.Tensor] = []
    sys_ids = tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}")
    asst_open = tokenizer.encode("\n\nAssistant:")
    for it in items:
        q = str(it.get("question", it.get("q", it.get("clean_text", "")))).replace("\r\n", "\n").replace("\r", "\n")
        while "\n\n" in q:
            q = q.replace("\n\n", "\n")
        q = q.strip()
        a = str(it.get("answer", it.get("frozen_g1n_reply", ""))).strip()
        # Encode "\n\nUser: {q}" in one call so RWKV World keeps leading-space English words merged
        pre_ids = sys_ids + tokenizer.encode(f"\n\nUser: {q}") + asst_open
        ans_ids = tokenizer.encode(f" {a}") + [261]
        if len(pre_ids) + len(ans_ids) > max_seq_len:
            ans_ids = ans_ids[: max(8, max_seq_len - len(pre_ids))]
        all_ids = pre_ids + ans_ids
        seq = _embed_ids(rwkv_model, all_ids, device, dtype)
        lab = torch.full((len(all_ids),), -100, dtype=torch.long, device=device)
        lab[-len(ans_ids) :] = torch.tensor(ans_ids, dtype=torch.long, device=device)
        seqs.append(seq)
        labs.append(lab)
    max_l = max(s.shape[0] for s in seqs)
    emb_out = torch.zeros(len(seqs), max_l, seqs[0].shape[1], device=device, dtype=dtype)
    lab_out = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        emb_out[i, : s.shape[0]] = s
        lab_out[i, : l.shape[0]] = l
    return emb_out, lab_out


def _compute_text_kl_anchor_loss(
    items: list[dict[str, Any]],
    *,
    rwkv_model: nn.Module,
    tokenizer: SimpleByteTrieTokenizer,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int,
    kl_temp: float = 1.5,
) -> torch.Tensor:
    """Pull pure-text LoRA behavior strictly back to 100% frozen official RWKV-7 G1n 2.9B (text_iq_drift -> 0)."""
    emb, lab = _build_text_replay_batch(
        items, rwkv_model=rwkv_model, tokenizer=tokenizer, device=device, dtype=dtype, max_seq_len=max_seq_len
    )
    disable_ctx = rwkv_model.disable_adapter() if hasattr(rwkv_model, "disable_adapter") else contextlib.nullcontext()
    with torch.no_grad(), disable_ctx:
        tea_logits = rwkv_model(inputs_embeds=emb, use_cache=False).logits
    stu_logits = rwkv_model(inputs_embeds=emb, use_cache=False).logits

    s_log = stu_logits[:, :-1, :].contiguous()
    t_log = tea_logits[:, :-1, :].contiguous().detach()
    s_lab = lab[:, 1:].contiguous()
    valid = s_lab != -100
    if not valid.any():
        return torch.zeros((), device=device, dtype=torch.float32)
    sv = s_log[valid].float()
    tv = t_log[valid].float()
    kl = F.kl_div(
        F.log_softmax(sv / kl_temp, dim=-1),
        F.softmax(tv / kl_temp, dim=-1),
        reduction="batchmean",
    ) * (kl_temp * kl_temp)
    ce = F.cross_entropy(sv, s_lab[valid])
    return 0.85 * kl + 0.15 * ce


def _compute_online_kl_distill_loss(
    items: list[dict[str, Any]],
    *,
    rwkv_model: nn.Module,
    bridge: NativeAudioBridgeV2,
    tokenizer: SimpleByteTrieTokenizer,
    device: torch.device,
    dtype: torch.dtype,
    cfg: TrainV2Config,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Zero-extra-VRAM Online Teacher-Student KL Self-Distillation + Assistant Hidden Alignment!

    For every `(audio_embeds, clean_text, on_policy_answer)` sample:
      - Teacher (100% frozen official RWKV-7 G1n via `disable_adapter()`):
          `System: ...\n\nUser: <clean_text>\n\nAssistant:<answer>[261]`
      - Student (audio bridge + optional r=16 LoRA):
          `System: ...\n\nUser: <audio_embeds>\n\nAssistant:<answer>[261]`
      - Aligns BOTH token-level output distributions on `<answer>[261]` (KL at T=1.5)
        AND the final `Assistant:` hidden state vector (cosine alignment)!
    """
    bsz = len(items)
    max_raw = max(int(it["speech"].shape[0]) for it in items)
    enc_dim = int(items[0]["speech"].shape[1])
    headers = torch.stack([it["headers"] for it in items], dim=0).to(device=device, dtype=torch.float32)
    speech = torch.zeros(bsz, max_raw, enc_dim, device=device, dtype=torch.float32)
    speech_lens = torch.zeros(bsz, device=device, dtype=torch.long)
    for i, it in enumerate(items):
        t = int(it["speech"].shape[0])
        speech[i, :t] = it["speech"].to(device=device, dtype=torch.float32)
        speech_lens[i] = t

    if bridge.training and cfg.feature_jitter > 0.0:
        speech = _apply_feature_jitter(speech, speech_lens, cfg.feature_jitter)

    audio_embs, audio_lens = bridge(headers, speech, speech_lens)
    audio_embs = audio_embs.to(dtype=dtype)

    sys_only_ids = tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}")
    user_hdr_ids = tokenizer.encode("\n\nUser: ")
    sys_ids = sys_only_ids + user_hdr_ids
    asst_ids = tokenizer.encode("\n\nAssistant:")
    sys_e_base = _embed_ids(rwkv_model, sys_ids, device, dtype)
    asst_e_base = _embed_ids(rwkv_model, asst_ids, device, dtype)

    stu_seqs: list[torch.Tensor] = []
    stu_ans_slices: list[tuple[int, int, list[int]]] = []  # (asst_pos_idx, ans_len, ans_ids)
    tea_id_seqs: list[list[int]] = []
    tea_ans_slices: list[tuple[int, int]] = []  # (asst_pos_idx, ans_len)

    for i, it in enumerate(items):
        q_txt = str(it.get("clean_text", it.get("question", it.get("text", "")))).strip()
        a_txt = str(it.get("answer", "")).strip()
        # Encode "\n\nUser: {q_txt}" in one call so RWKV World keeps leading-space English words merged
        tea_user_ids = tokenizer.encode(f"\n\nUser: {q_txt}")
        ans_ids = tokenizer.encode(f" {a_txt}") + [261]

        a_len = int(audio_lens[i].item())
        max_ans = max(
            8,
            cfg.max_seq_len
            - max(len(sys_ids) + a_len, len(sys_only_ids) + len(tea_user_ids))
            - len(asst_ids)
            - 2,
        )
        ans_ids = ans_ids[:max_ans]
        a_len = min(a_len, cfg.max_seq_len - len(sys_ids) - len(asst_ids) - len(ans_ids))

        ans_e = _embed_ids(rwkv_model, ans_ids, device, dtype)
        stu_seq = torch.cat([sys_e_base, audio_embs[i, :a_len], asst_e_base, ans_e], dim=0)
        stu_asst_pos = len(sys_ids) + a_len + len(asst_ids) - 1  # position predicting ans_ids[0]
        stu_seqs.append(stu_seq)
        stu_ans_slices.append((stu_asst_pos, len(ans_ids), ans_ids))

        tea_ids = sys_only_ids + tea_user_ids + asst_ids + ans_ids
        tea_asst_pos = len(sys_only_ids) + len(tea_user_ids) + len(asst_ids) - 1
        tea_id_seqs.append(tea_ids)
        tea_ans_slices.append((tea_asst_pos, len(ans_ids)))

    # 1. Teacher pass (100% FROZEN official RWKV-7 G1n 2.9B, zero extra VRAM!)
    max_t_len = max(len(x) for x in tea_id_seqs)
    tea_in = torch.zeros(bsz, max_t_len, dtype=torch.long, device=device)
    for i, seq in enumerate(tea_id_seqs):
        tea_in[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

    disable_ctx = rwkv_model.disable_adapter() if hasattr(rwkv_model, "disable_adapter") else contextlib.nullcontext()
    with torch.no_grad(), disable_ctx:
        tea_logits, tea_hidden = _forward_with_hidden(rwkv_model, input_ids=tea_in)

    # 2. Student pass (Native Audio Bridge + optional r=16 LoRA)
    max_s_len = max(s.shape[0] for s in stu_seqs)
    stu_in = torch.zeros(bsz, max_s_len, stu_seqs[0].shape[1], device=device, dtype=dtype)
    for i, s in enumerate(stu_seqs):
        stu_in[i, : s.shape[0]] = s
    stu_logits, stu_hidden = _forward_with_hidden(rwkv_model, inputs_embeds=stu_in)

    # 3. Token-level KL + On-Policy CE + Assistant Hidden Cosine Alignment
    T = cfg.kl_temp
    kl_losses = []
    ce_losses = []
    cos_losses = []
    for i in range(bsz):
        s_pos, n_ans, ans_ids = stu_ans_slices[i]
        t_pos, _ = tea_ans_slices[i]
        # Logits at [pos : pos + n_ans] predict ans_ids[0 : n_ans]
        s_log = stu_logits[i, s_pos : s_pos + n_ans].float()
        t_log = tea_logits[i, t_pos : t_pos + n_ans].float().detach()
        tgt = torch.tensor(ans_ids, dtype=torch.long, device=device)

        kl = F.kl_div(
            F.log_softmax(s_log / T, dim=-1),
            F.softmax(t_log / T, dim=-1),
            reduction="batchmean",
        ) * (T * T)
        ce = F.cross_entropy(s_log, tgt)
        h_s = stu_hidden[i, s_pos].float()
        h_t = tea_hidden[i, t_pos].float().detach()
        cos_l = 1.0 - F.cosine_similarity(h_s.unsqueeze(0), h_t.unsqueeze(0)).squeeze(0)

        kl_losses.append(kl)
        ce_losses.append(ce)
        cos_losses.append(cos_l)

    kl_mean = torch.stack(kl_losses).mean()
    ce_mean = torch.stack(ce_losses).mean()
    cos_mean = torch.stack(cos_losses).mean()
    total = cfg.kl_weight * kl_mean + cfg.ce_weight * ce_mean + cfg.cos_weight * cos_mean
    return total, {"kl": float(kl_mean.item()), "ce": float(ce_mean.item()), "cos": float(cos_mean.item())}


def _build_noise_reject_batch(
    items: list[dict[str, Any]],
    *,
    rwkv_model: nn.Module,
    bridge: NativeAudioBridgeV2,
    tokenizer: SimpleByteTrieTokenizer,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(items)
    max_raw = max(int(it["speech"].shape[0]) for it in items)
    enc_dim = int(items[0]["speech"].shape[1])
    headers = torch.stack([it["headers"] for it in items], dim=0).to(device=device, dtype=torch.float32)
    speech = torch.zeros(bsz, max_raw, enc_dim, device=device, dtype=torch.float32)
    speech_lens = torch.zeros(bsz, device=device, dtype=torch.long)
    for i, it in enumerate(items):
        t = int(it["speech"].shape[0])
        speech[i, :t] = it["speech"].to(device=device, dtype=torch.float32)
        speech_lens[i] = t
    audio_embs, audio_lens = bridge(headers, speech, speech_lens)
    audio_embs = audio_embs.to(dtype=dtype)

    sys_e = _embed_ids(rwkv_model, tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}") + tokenizer.encode("\n\nUser: "), device, dtype)
    asst_e = _embed_ids(rwkv_model, tokenizer.encode("\n\nAssistant:"), device, dtype)
    seqs, labs = [], []
    for i, it in enumerate(items):
        ans_ids = tokenizer.encode(f" {str(it['answer']).strip()}") + [261]
        a_len = min(int(audio_lens[i].item()), max_seq_len - sys_e.shape[0] - asst_e.shape[0] - len(ans_ids))
        ans_e = _embed_ids(rwkv_model, ans_ids, device, dtype)
        seq = torch.cat([sys_e, audio_embs[i, :a_len], asst_e, ans_e], dim=0)
        lab = torch.full((seq.shape[0],), -100, dtype=torch.long, device=device)
        lab[-len(ans_ids) :] = torch.tensor(ans_ids, dtype=torch.long, device=device)
        seqs.append(seq)
        labs.append(lab)
    max_l = max(s.shape[0] for s in seqs)
    emb_out = torch.zeros(bsz, max_l, seqs[0].shape[1], device=device, dtype=dtype)
    lab_out = torch.full((bsz, max_l), -100, dtype=torch.long, device=device)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        emb_out[i, : s.shape[0]] = s
        lab_out[i, : l.shape[0]] = l
    return emb_out, lab_out


def _build_2turn_recovery_batch(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    rwkv_model: nn.Module,
    bridge: NativeAudioBridgeV2,
    tokenizer: SimpleByteTrieTokenizer,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2-turn continuous audio sequences (`noise->clean` recovery or `clean->clean` topic switch)."""
    flat = [x for pair in pairs for x in pair]
    n_flat = len(flat)
    max_raw = max(int(it["speech"].shape[0]) for it in flat)
    enc_dim = int(flat[0]["speech"].shape[1])
    headers = torch.stack([it["headers"] for it in flat], dim=0).to(device=device, dtype=torch.float32)
    speech = torch.zeros(n_flat, max_raw, enc_dim, device=device, dtype=torch.float32)
    speech_lens = torch.zeros(n_flat, device=device, dtype=torch.long)
    for i, it in enumerate(flat):
        t = int(it["speech"].shape[0])
        speech[i, :t] = it["speech"].to(device=device, dtype=torch.float32)
        speech_lens[i] = t
    audio_embs, audio_lens = bridge(headers, speech, speech_lens)
    audio_embs = audio_embs.to(dtype=dtype)

    sys_e = _embed_ids(rwkv_model, tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}"), device, dtype)
    user_open_ids = tokenizer.encode("\n\nUser: ")
    user_open_e = _embed_ids(rwkv_model, user_open_ids, device, dtype)
    asst_e = _embed_ids(rwkv_model, tokenizer.encode("\n\nAssistant:"), device, dtype)

    seqs, labs = [], []
    for p_idx, (t1, t2) in enumerate(pairs):
        a1 = audio_embs[2 * p_idx, : int(audio_lens[2 * p_idx].item())]
        a2 = audio_embs[2 * p_idx + 1, : int(audio_lens[2 * p_idx + 1].item())]
        ans1_ids = tokenizer.encode(f" {str(t1['answer']).strip()}")[:72]
        ans2_ids = tokenizer.encode(f" {str(t2['answer']).strip()}") + [261]
        max_ans2 = max(12, max_seq_len - (sys_e.shape[0] + 2 * user_open_e.shape[0] + 2 * asst_e.shape[0] + a1.shape[0] + a2.shape[0] + len(ans1_ids)))
        ans2_ids = ans2_ids[:max_ans2]
        ans1_e = _embed_ids(rwkv_model, ans1_ids, device, dtype)
        ans2_e = _embed_ids(rwkv_model, ans2_ids, device, dtype)

        seq = torch.cat([sys_e, user_open_e, a1, asst_e, ans1_e, user_open_e, a2, asst_e, ans2_e], dim=0)
        lab = torch.full((seq.shape[0],), -100, dtype=torch.long, device=device)
        p1 = sys_e.shape[0] + user_open_e.shape[0] + a1.shape[0] + asst_e.shape[0]
        lab[p1 : p1 + len(ans1_ids)] = torch.tensor(ans1_ids, dtype=torch.long, device=device)
        # Supervise EOT 261 right after Turn 1's answer!
        lab[p1 + len(ans1_ids)] = user_open_ids[0]
        lab[-len(ans2_ids) :] = torch.tensor(ans2_ids, dtype=torch.long, device=device)
        seqs.append(seq[:max_seq_len])
        labs.append(lab[:max_seq_len])

    max_l = max(s.shape[0] for s in seqs)
    emb_out = torch.zeros(len(seqs), max_l, seqs[0].shape[1], device=device, dtype=dtype)
    lab_out = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        emb_out[i, : s.shape[0]] = s
        lab_out[i, : l.shape[0]] = l
    return emb_out, lab_out


# =========================================================================
# Hard Evaluation Suite (ASR + Hard OOD + Dirty 3-Turn Recovery + Text-IQ)
# =========================================================================


@torch.no_grad()
def _greedy_decode_audio(
    rwkv_model: nn.Module,
    bridge: NativeAudioBridgeV2,
    tokenizer: SimpleByteTrieTokenizer,
    item: dict[str, Any],
    *,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int = 64,
) -> str:
    hdr = item["headers"].unsqueeze(0).to(device=device, dtype=torch.float32)
    sp = item["speech"].unsqueeze(0).to(device=device, dtype=torch.float32)
    sp_len = torch.tensor([sp.shape[1]], device=device, dtype=torch.long)
    audio_e, audio_l = bridge(hdr, sp, sp_len)
    audio_e = audio_e[0, : int(audio_l[0].item())].to(dtype=dtype)

    if mode == "asr":
        lang = str(item.get("lang", "zh"))
        pre_ids = tokenizer.encode("User: Transcribe the speech below word for word:\n" if lang == "en" else "User: 请逐字转写下面的语音：\n")
    else:
        pre_ids = tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}") + tokenizer.encode("\n\nUser: ")
    pre_e = _embed_ids(rwkv_model, pre_ids, device, dtype)
    suf_e = _embed_ids(rwkv_model, tokenizer.encode("\n\nAssistant:"), device, dtype)
    inp = torch.cat([pre_e, audio_e, suf_e], dim=0).unsqueeze(0)

    base_m = rwkv_model.get_base_model() if hasattr(rwkv_model, "get_base_model") else rwkv_model
    inner_m = getattr(base_m, "model", base_m)
    had_gc = bool(getattr(inner_m, "gradient_checkpointing", False))
    if had_gc:
        inner_m.gradient_checkpointing = False
    try:
        out = rwkv_model(inputs_embeds=inp, use_cache=True)
        pkv = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax().item())
        gen: list[int] = []
        for _ in range(max_new_tokens):
            if next_tok in (0, 261) and gen:
                break
            gen.append(next_tok)
            txt = tokenizer.decode(gen)
            if "\n\n" in txt or "\nUser:" in txt:
                break
            out = rwkv_model(input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax().item())
        return tokenizer.decode(gen).split("\n\n")[0].split("\nUser:")[0].strip()
    finally:
        if had_gc:
            inner_m.gradient_checkpointing = True


@torch.no_grad()
def evaluate_v2(
    rwkv_model: nn.Module,
    bridge: NativeAudioBridgeV2,
    tokenizer: SimpleByteTrieTokenizer,
    shards_dir: Path,
    *,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
    max_asr_samples: int = 40,
) -> tuple[dict[str, float], dict[str, Any]]:
    rwkv_model.eval()
    bridge.eval()
    metrics: dict[str, float] = {}
    samples: dict[str, Any] = {}

    # 1. Standard ASR benchmarks (AISHELL-1 test, Wenet val, Libri val)
    for split_name, rel_path, metric_key, is_en in (
        ("aishell_test", "val/val_aishell_test.pt", "aishell_test_cer", False),
        ("wenet_val", "val/val_wenet.pt", "wenet_val_cer", False),
        ("libri_val", "val/val_libri.pt", "libri_val_wer", True),
    ):
        fp = shards_dir / rel_path
        if not fp.exists():
            continue
        items = torch.load(fp, map_location="cpu", weights_only=False)[:max_asr_samples]
        tot_ed, tot_ref = 0, 0
        ex_list = []
        for idx, it in enumerate(items):
            pred = _greedy_decode_audio(rwkv_model, bridge, tokenizer, it, mode="asr", device=device, dtype=dtype, max_new_tokens=64)
            ref = str(it.get("text", "")).strip()
            r_toks = _norm_en_wer_words(ref) if is_en else _norm_zh_cer_chars(ref)
            p_toks = _norm_en_wer_words(pred) if is_en else _norm_zh_cer_chars(pred)
            tot_ed += _edit_distance(r_toks, p_toks)
            tot_ref += max(1, len(r_toks))
            if idx < 6:
                ex_list.append({"ref": ref, "pred": pred})
        metrics[metric_key] = round(tot_ed / max(1, tot_ref), 4)
        samples[split_name] = ex_list

    # 2. v2 Hard OOD Benchmark (CodeSwitch + Translate + NaturalSpoken + NoiseReject)
    ood_fp = shards_dir / "v2_val" / "val_v2_hard_ood.pt"
    if ood_fp.exists():
        ood_items = torch.load(ood_fp, map_location="cpu", weights_only=False)
        if mode in ("frozen_gate", "s1_lora"):
            # Evaluate CodeSwitch + Translate ASR transcription CER!
            cs_items = [x for x in ood_items if x["category"] in ("v2_code_switch", "v2_translate")][:30]
            tot_ed, tot_ref = 0, 0
            ex_list = []
            for idx, it in enumerate(cs_items):
                pred = _greedy_decode_audio(rwkv_model, bridge, tokenizer, it, mode="asr", device=device, dtype=dtype, max_new_tokens=64)
                ref = str(it.get("text", "")).strip()
                r_t, p_t = _norm_zh_cer_chars(ref), _norm_zh_cer_chars(pred)
                tot_ed += _edit_distance(r_t, p_t)
                tot_ref += max(1, len(r_t))
                if idx < 8:
                    ex_list.append({"cat": it["category"], "ref": ref, "pred": pred})
            metrics["v2_cs_tr_cer"] = round(tot_ed / max(1, tot_ref), 4)
            samples["v2_cs_tr_asr"] = ex_list
        else:
            # Stage 2 QA Hard OOD Evaluation!
            tr_hits, tr_tot = 0, 0
            nr_hits, nr_tot = 0, 0
            brand_leaks = 0
            ood_ex = []
            for it in ood_items:
                cat = it["category"]
                pred = _greedy_decode_audio(rwkv_model, bridge, tokenizer, it, mode="qa", device=device, dtype=dtype, max_new_tokens=72)
                low = pred.lower()
                if any(b in low for b in ("chatgpt", "openai", "gpt-3", "gpt-4")):
                    brand_leaks += 1
                if cat == "v2_translate" and it.get("must_contain"):
                    tr_tot += 1
                    kw = str(it["must_contain"]).lower().split()[0]
                    if kw in low:
                        tr_hits += 1
                elif cat == "v2_noise_reject":
                    nr_tot += 1
                    if any(w in low for w in ("听清", "模糊", "再说", "重复", "catch", "repeat", "unclear", "hear")):
                        nr_hits += 1
                if len([x for x in ood_ex if x["cat"] == cat]) < 5:
                    ood_ex.append({"cat": cat, "q": it["clean_text"], "ref": it.get("answer", ""), "pred": pred})
            metrics["v2_translate_hit"] = round(tr_hits / max(1, tr_tot), 4)
            metrics["v2_noise_reject_acc"] = round(nr_hits / max(1, nr_tot), 4)
            metrics["v2_brand_leaks"] = float(brand_leaks)
            samples["v2_hard_ood"] = ood_ex

            # Short real-mic false-refusal check (MUST NOT say '没太听清' on short real-mic speech!)
            sm_fp = shards_dir / "v2_val" / "val_v2_short_mic.pt"
            if sm_fp.exists():
                sm_items = torch.load(sm_fp, map_location="cpu", weights_only=False)
                sm_ok = 0
                sm_ex = []
                for it in sm_items:
                    pred = _greedy_decode_audio(rwkv_model, bridge, tokenizer, it, mode="qa", device=device, dtype=dtype, max_new_tokens=56)
                    low = pred.lower()
                    is_false_refusal = any(w in low for w in ("没太听清", "没听清", "再说一遍", "声音有点模糊", "didn't quite catch"))
                    if not is_false_refusal and len(pred.strip()) >= 2:
                        sm_ok += 1
                    if len(sm_ex) < 10:
                        sm_ex.append({"q": it["clean_text"], "pred": pred})
                metrics["v2_short_mic_ok"] = round(sm_ok / max(1, len(sm_items)), 4)
                samples["v2_short_mic"] = sm_ex

            # Contextual multi-turn recall/correction eval (`val_ctx_multiturn.pt`)
            ctx_val_fp = shards_dir / "val" / "val_ctx_multiturn.pt"
            if ctx_val_fp.exists():
                val_ctx = torch.load(ctx_val_fp, map_location="cpu", weights_only=False)
                wrap = _Float32BridgeWrapper(bridge, out_dtype=dtype)
                ctx_loss, ctx_ex = evaluate_ctx_multiturn_split(
                    rwkv_model, wrap, tokenizer, val_ctx, device=device, dtype=dtype, max_dlgs=32
                )
                metrics["v2_ctx_recall_loss"] = round(float(ctx_loss), 4)
                samples["v2_ctx_multiturn"] = ctx_ex

            # 2-turn barge-in topic-pivot eval (`val_v2_topic_pivot.pt`): MUST NOT apologize or stop at ':'
            tp_val_fp = shards_dir / "v2_val" / "val_v2_topic_pivot.pt"
            if tp_val_fp.exists():
                val_tp = torch.load(tp_val_fp, map_location="cpu", weights_only=False)
                emb_layer = rwkv_model.get_input_embeddings()
                sys_ids_t = torch.tensor(tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}"), device=device, dtype=torch.long)
                u_open_t = torch.tensor(tokenizer.encode("\n\nUser: "), device=device, dtype=torch.long)
                a_open_t = torch.tensor(tokenizer.encode("\n\nAssistant:"), device=device, dtype=torch.long)
                base_m = rwkv_model.get_base_model() if hasattr(rwkv_model, "get_base_model") else rwkv_model
                inner_m = getattr(base_m, "model", base_m)
                had_gc = bool(getattr(inner_m, "gradient_checkpointing", False))
                if had_gc:
                    inner_m.gradient_checkpointing = False
                tp_ok = 0
                tp_ex = []
                try:
                    for dlg in val_tp:
                        t1, t2 = dlg["turns"][0], dlg["turns"][1]
                        out = rwkv_model(inputs_embeds=emb_layer(sys_ids_t).unsqueeze(0).to(dtype=dtype), use_cache=True)
                        pkv = out.past_key_values
                        # Turn 1: user audio + truncated mid-sentence assistant reply
                        h1 = t1["headers"].unsqueeze(0).to(device=device, dtype=torch.float32)
                        s1 = t1["speech"].unsqueeze(0).to(device=device, dtype=torch.float32)
                        ae1, _ = bridge(h1, s1, torch.tensor([int(s1.shape[1])], device=device))
                        t1_ans_ids = torch.tensor(tokenizer.encode(f" {t1['answer']}"), device=device, dtype=torch.long)
                        t1_seq = torch.cat([
                            emb_layer(u_open_t).to(dtype=dtype),
                            ae1[0].to(dtype=dtype),
                            emb_layer(a_open_t).to(dtype=dtype),
                            emb_layer(t1_ans_ids).to(dtype=dtype),
                        ], dim=0).unsqueeze(0)
                        out = rwkv_model(inputs_embeds=t1_seq, past_key_values=pkv, use_cache=True)
                        pkv = out.past_key_values
                        # Turn 2: barge-in topic pivot audio -> greedy decode
                        h2 = t2["headers"].unsqueeze(0).to(device=device, dtype=torch.float32)
                        s2 = t2["speech"].unsqueeze(0).to(device=device, dtype=torch.float32)
                        ae2, _ = bridge(h2, s2, torch.tensor([int(s2.shape[1])], device=device))
                        t2_seq = torch.cat([
                            emb_layer(u_open_t).to(dtype=dtype),
                            ae2[0].to(dtype=dtype),
                            emb_layer(a_open_t).to(dtype=dtype),
                        ], dim=0).unsqueeze(0)
                        out = rwkv_model(inputs_embeds=t2_seq, past_key_values=pkv, use_cache=True)
                        pkv = out.past_key_values
                        next_tok = int(out.logits[0, -1].argmax().item())
                        gen: list[int] = []
                        for _ in range(64):
                            if next_tok in (0, 261) and gen:
                                break
                            gen.append(next_tok)
                            txt_g = tokenizer.decode(gen)
                            if "\n\n" in txt_g or "\nUser:" in txt_g:
                                break
                            out = rwkv_model(input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device), past_key_values=pkv, use_cache=True)
                            pkv = out.past_key_values
                            next_tok = int(out.logits[0, -1].argmax().item())
                        pred2 = tokenizer.decode(gen).split("\n\n")[0].split("\nUser:")[0].strip()
                        bad_open = any(pred2.startswith(p) for p in ("抱歉", "不好意思", "对不起", "Sorry", "Pardon")) or ("没太听清" in pred2) or pred2.endswith("：") or len(pred2) < 4
                        if not bad_open:
                            tp_ok += 1
                        if len(tp_ex) < 10:
                            tp_ex.append({"t1": t1["clean_text"], "t2_pivot": t2["clean_text"], "pred": pred2})
                finally:
                    if had_gc:
                        inner_m.gradient_checkpointing = True
                metrics["v2_topic_pivot_ok"] = round(tp_ok / max(1, len(val_tp)), 4)
                samples["v2_topic_pivot"] = tp_ex

    # 3. Pure-Text IQ Regression Monitor (compared against frozen official G1n 2.9B!)
    iq_fp = shards_dir / "v2_val" / "val_v2_text_iq.json"
    if iq_fp.exists():
        iq_rows = json.loads(iq_fp.read_text(encoding="utf-8"))
        # Compute loss on frozen G1n's own reference answers under current model vs disabled-adapter baseline
        losses_cur = []
        losses_ref = []
        for s in range(0, len(iq_rows), 5):
            sub = iq_rows[s : s + 5]
            emb, lab = _build_text_replay_batch(sub, rwkv_model=rwkv_model, tokenizer=tokenizer, device=device, dtype=dtype, max_seq_len=384)
            out_cur = rwkv_model(inputs_embeds=emb, use_cache=False)
            losses_cur.append(float(_ce_loss(out_cur.logits, lab).item()))
            if hasattr(rwkv_model, "disable_adapter"):
                with rwkv_model.disable_adapter():
                    out_ref = rwkv_model(inputs_embeds=emb, use_cache=False)
                    losses_ref.append(float(_ce_loss(out_ref.logits, lab).item()))
        cur_v = float(np.mean(losses_cur)) if losses_cur else 0.0
        metrics["text_iq_val_loss"] = round(cur_v, 4)
        if losses_ref:
            ref_v = float(np.mean(losses_ref))
            metrics["text_iq_frozen_ref"] = round(ref_v, 4)
            metrics["text_iq_drift"] = round(cur_v - ref_v, 4)

    rwkv_model.train()
    bridge.train()
    return metrics, samples


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Native Audio-In v2 (Frozen Gate / r=16 LoRA + Online KL Self-Distillation)")
    ap.add_argument("--base-pth", required=True)
    ap.add_argument("--vocab-path", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--mode", choices=["frozen_gate", "s1_lora", "s2_kl_distill"], default="frozen_gate")
    ap.add_argument("--bridge-arch", choices=["bridge_v2", "adapter_v1"], default="bridge_v2")
    ap.add_argument("--init-bridge-ckpt", default="")
    ap.add_argument("--init-peft-dir", default="")
    ap.add_argument("--eval-only", type=int, default=0)
    ap.add_argument("--cs-tr-ratio", type=float, default=0.15)
    ap.add_argument("--noise-reject-ratio", type=float, default=0.0)
    ap.add_argument("--ctx-multiturn-ratio", type=float, default=0.22)
    ap.add_argument("--topic-pivot-ratio", type=float, default=0.0)
    ap.add_argument("--sanitize-apology-prefixes", type=int, default=0)
    ap.add_argument("--feature-jitter", type=float, default=0.03)
    ap.add_argument("--use-lora", type=int, default=0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--lr-bridge", type=float, default=4.0e-4)
    ap.add_argument("--lr-lora", type=float, default=8.0e-6)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--eval-samples", type=int, default=40)
    ap.add_argument("--hf-backup-repo", default="")
    ap.add_argument("--hf-backup-path", default="")
    ap.add_argument("--hf-token", default=os.environ.get("NA_HF_TOKEN", ""))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    cfg = TrainV2Config(
        base_pth=args.base_pth,
        vocab_path=args.vocab_path,
        shards_dir=args.shards_dir,
        output_dir=args.output_dir,
        mode=args.mode,
        bridge_arch=args.bridge_arch,
        init_bridge_ckpt=args.init_bridge_ckpt,
        init_peft_dir=args.init_peft_dir,
        eval_only=bool(args.eval_only),
        cs_tr_ratio=args.cs_tr_ratio,
        noise_reject_ratio=args.noise_reject_ratio,
        ctx_multiturn_ratio=args.ctx_multiturn_ratio,
        topic_pivot_ratio=args.topic_pivot_ratio,
        sanitize_apology_prefixes=bool(args.sanitize_apology_prefixes),
        feature_jitter=args.feature_jitter,
        use_lora=bool(args.use_lora),
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        total_steps=args.steps,
        micro_batch_size=args.micro_batch,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        lr_bridge=args.lr_bridge,
        lr_lora=args.lr_lora,
        eval_every_steps=args.eval_every,
        save_every_steps=args.save_every,
        eval_decode_samples=args.eval_samples,
        hf_backup_repo=args.hf_backup_repo,
        hf_backup_path=args.hf_backup_path,
        hf_token=args.hf_token,
        seed=args.seed,
    )

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device("cuda")
    dtype = torch.bfloat16
    shards_dir = Path(cfg.shards_dir)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = SimpleByteTrieTokenizer(cfg.vocab_path)

    prompt_4_path = shards_dir / "prompt_4_auto.npy"
    prompt_4_auto = np.load(prompt_4_path) if prompt_4_path.exists() else None

    rwkv_model, _, _ = load_blinkdl_pth_into_fla(cfg.base_pth, dtype=dtype)
    rwkv_model.to(device)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb < 34.0 and hasattr(rwkv_model, "gradient_checkpointing_enable"):
        try:
            rwkv_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            rwkv_model.gradient_checkpointing_enable()
        print(f"[v2] GPU VRAM={vram_gb:.1f}GB -> enabled gradient checkpointing cleanly!", flush=True)
    for p in rwkv_model.parameters():
        p.requires_grad_(False)

    # Load or create Audio Bridge (`bridge_v2` 4L Transformer OR `adapter_v1` Conv1d+2xTemporalResBlock+MLP)
    if cfg.bridge_arch == "adapter_v1":
        if cfg.init_bridge_ckpt and Path(cfg.init_bridge_ckpt).exists():
            bridge, _extra = NativeAudioAdapter.load_checkpoint(cfg.init_bridge_ckpt, map_location="cpu")
            print(f"[v2] Loaded NativeAudioAdapter (adapter_v1) from {cfg.init_bridge_ckpt}", flush=True)
        else:
            bridge = NativeAudioAdapter(NativeAudioAdapterConfig())
        bridge = bridge.to(device=device, dtype=torch.float32)
        print(f"[v2] NativeAudioAdapter (adapter_v1) params: {sum(p.numel() for p in bridge.parameters())/1e6:.2f}M", flush=True)
    else:
        if cfg.init_bridge_ckpt and Path(cfg.init_bridge_ckpt).exists():
            bridge, p4_loaded = NativeAudioBridgeV2.load_checkpoint(cfg.init_bridge_ckpt, map_location="cpu")
            if prompt_4_auto is None and p4_loaded is not None:
                prompt_4_auto = p4_loaded
            print(f"[v2] Loaded NativeAudioBridgeV2 from {cfg.init_bridge_ckpt}", flush=True)
        else:
            bridge = NativeAudioBridgeV2(NativeAudioBridgeV2Config())
        bridge = bridge.to(device=device, dtype=torch.float32)
        print(f"[v2] NativeAudioBridgeV2 params: {sum(p.numel() for p in bridge.parameters())/1e6:.2f}M", flush=True)

    # Optional gentle LoRA (ONLY when --use-lora 1)
    if cfg.use_lora:
        from peft import LoraConfig, PeftModel, get_peft_model

        if cfg.init_peft_dir and Path(cfg.init_peft_dir).exists():
            rwkv_model = PeftModel.from_pretrained(rwkv_model, cfg.init_peft_dir, is_trainable=True)
            print(f"[v2] Resumed PEFT LoRA from {cfg.init_peft_dir}", flush=True)
        else:
            lcfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=["r_proj", "k_proj", "v_proj", "o_proj", "key", "value"],
                bias="none",
            )
            rwkv_model = get_peft_model(rwkv_model, lcfg)
        n_lora = sum(p.numel() for p in rwkv_model.parameters() if p.requires_grad)
        print(f"[v2] Attached gentle PEFT LoRA (r={cfg.lora_r}, trainable={n_lora/1e6:.2f}M)", flush=True)
    else:
        print("[v2] RWKV-7 2.9B backbone is 100% FROZEN (0.00% catastrophic forgetting mode!)", flush=True)

    # Build data pools
    asr_files = sorted(
        glob.glob(str(shards_dir / "s1_aishell_shard_*.pt"))
        + glob.glob(str(shards_dir / "s1_wenet_shard_*.pt"))
        + glob.glob(str(shards_dir / "s1_libri_shard_*.pt"))
    )
    v2_on_policy_files = sorted(glob.glob(str(shards_dir / "v2_shards" / "v2_on_policy_shard_*.pt")))
    v2_clean_zh_files = sorted(glob.glob(str(shards_dir / "v2_shards" / "v2_s2_zh_qa_clean_shard_*.pt")))
    s2_en_files = sorted(glob.glob(str(shards_dir / "s2_en_qa_shard_*.pt")))
    s3_ctx_files = sorted(glob.glob(str(shards_dir / "s3_ctx_*_shard_*.pt")))
    short_mic_fp = shards_dir / "v2_shards" / "v2_short_mic.pt"
    topic_pivot_fp = shards_dir / "v2_shards" / "v2_topic_pivot.pt"

    asr_pool = ShardedSamplePool(asr_files, group_size=12, seed=cfg.seed)
    v2_items_all: list[dict[str, Any]] = []
    for fp in v2_on_policy_files:
        v2_items_all.extend(torch.load(fp, map_location="cpu", weights_only=False))
    v2_speech_items = [
        x for x in v2_items_all
        if x.get("category") != "v2_noise_reject"
        and not str(x.get("answer", "")).lstrip().startswith("<think")
        and not _is_stub_intro_answer(str(x.get("answer", "")))
    ]
    v2_noise_items = [x for x in v2_items_all if x.get("category") == "v2_noise_reject"]
    v2_cs_tr_items = [
        x for x in v2_items_all
        if x.get("category") in ("v2_code_switch", "v2_translate")
    ]
    short_mic_items: list[dict[str, Any]] = (
        torch.load(short_mic_fp, map_location="cpu", weights_only=False) if short_mic_fp.exists() else []
    )
    topic_pivot_items: list[dict[str, Any]] = (
        torch.load(topic_pivot_fp, map_location="cpu", weights_only=False) if topic_pivot_fp.exists() else []
    )
    clean_zh_pool = ShardedSamplePool(v2_clean_zh_files, group_size=8, seed=cfg.seed + 13) if v2_clean_zh_files else None
    en_qa_pool = ShardedSamplePool(s2_en_files, group_size=6, seed=cfg.seed + 29) if s2_en_files else None
    ctx_pool = ShardedSamplePool(s3_ctx_files, group_size=4, seed=cfg.seed + 41) if (s3_ctx_files and cfg.ctx_multiturn_ratio > 0.0) else None
    bridge_wrap = _Float32BridgeWrapper(bridge, out_dtype=dtype)

    # Text replay pool: prioritize on-policy G1n replies + existing text replay json
    text_replay: list[dict[str, Any]] = [
        {"question": str(x["clean_text"]), "answer": str(x["answer"])}
        for x in v2_speech_items
        if len(str(x.get("answer", ""))) >= 4
    ]
    for fn in ("text_replay_zh.json", "text_replay_en.json"):
        fp = shards_dir / fn
        if fp.exists():
            text_replay.extend(json.loads(fp.read_text(encoding="utf-8"))[:6000])

    print(
        f"[v2] Pools ready: asr_shards={len(asr_files)}, v2_speech={len(v2_speech_items)}, "
        f"v2_short_mic={len(short_mic_items)}, v2_topic_pivot={len(topic_pivot_items)}, "
        f"v2_cs_tr={len(v2_cs_tr_items)}, s3_ctx_shards={len(s3_ctx_files)}, "
        f"clean_zh_shards={len(v2_clean_zh_files)}, en_qa_shards={len(s2_en_files)}, text_replay={len(text_replay)}",
        flush=True,
    )

    if cfg.eval_only:
        metrics, samples = evaluate_v2(
            rwkv_model, bridge, tokenizer, shards_dir,
            mode=cfg.mode, device=device, dtype=dtype, max_asr_samples=cfg.eval_decode_samples,
        )
        print(f"[eval_only v2] {json.dumps(metrics, ensure_ascii=False)}", flush=True)
        (out_dir / "eval_only_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "eval_only_samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    param_groups = [{"params": list(bridge.parameters()), "lr": cfg.lr_bridge, "weight_decay": cfg.weight_decay}]
    if cfg.use_lora:
        lora_params = [p for p in rwkv_model.parameters() if p.requires_grad]
        param_groups.append({"params": lora_params, "lr": cfg.lr_lora, "weight_decay": cfg.weight_decay})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    rng = random.Random(cfg.seed)
    history: list[dict[str, Any]] = []
    best_score = float("inf")
    t_start = time.time()
    t_step2_start: float | None = None
    running_loss = 0.0
    running_n = 0

    for step in range(1, cfg.total_steps + 1):
        b_warmup = 0 if cfg.init_bridge_ckpt else cfg.warmup_steps
        lr_b = _cosine_lr(step - 1, cfg.total_steps, b_warmup, cfg.lr_bridge, 0.08)
        optimizer.param_groups[0]["lr"] = lr_b
        lr_l = 0.0
        if cfg.use_lora:
            lr_l = _cosine_lr(step - 1, cfg.total_steps, cfg.lora_warmup_steps, cfg.lr_lora, 0.10)
            optimizer.param_groups[1]["lr"] = lr_l

        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        step_kl_info = ""

        for _ in range(cfg.grad_accum):
            u = rng.random()
            if cfg.mode in ("frozen_gate", "s1_lora"):
                if not cfg.use_lora:
                    # 100% Frozen 2.9B: NEVER sample pure text_replay (no bridge grads -> backward crash!)
                    if u < 0.78 or not v2_cs_tr_items:
                        batch = asr_pool.next_batch(cfg.micro_batch_size)
                    else:
                        batch = rng.sample(v2_cs_tr_items, min(cfg.micro_batch_size, len(v2_cs_tr_items)))
                    emb, lab = _build_asr_batch(batch, rwkv_model=rwkv_model, bridge=bridge, tokenizer=tokenizer, device=device, dtype=dtype, max_seq_len=cfg.max_seq_len)
                else:
                    asr_cut = max(0.25, 0.85 - cfg.cs_tr_ratio)
                    if u < asr_cut:
                        batch = asr_pool.next_batch(cfg.micro_batch_size)
                        emb, lab = _build_asr_batch(batch, rwkv_model=rwkv_model, bridge=bridge, tokenizer=tokenizer, device=device, dtype=dtype, max_seq_len=cfg.max_seq_len)
                    elif u < 0.85 and v2_cs_tr_items:
                        batch = rng.sample(v2_cs_tr_items, min(cfg.micro_batch_size, len(v2_cs_tr_items)))
                        emb, lab = _build_asr_batch(batch, rwkv_model=rwkv_model, bridge=bridge, tokenizer=tokenizer, device=device, dtype=dtype, max_seq_len=cfg.max_seq_len)
                    else:
                        batch = rng.sample(text_replay, min(cfg.micro_batch_size, len(text_replay)))
                        emb, lab = _build_text_replay_batch(batch, rwkv_model=rwkv_model, tokenizer=tokenizer, device=device, dtype=dtype, max_seq_len=cfg.max_seq_len)
                out = rwkv_model(inputs_embeds=emb, use_cache=False)
                loss = _ce_loss(out.logits, lab)
            else:
                # Stage 2 v2.1 (0% noise attractor by default!):
                #   42% Online Frozen-G1n KL Self-Distillation (20% v2_speech + 15% v2_short_mic + 45% clean_zh + 20% en_qa)
                #   22% s3_ctx_multiturn (4,600 recall/barge-in-cancel/correction/followup dialogues!)
                #   10% 2-turn clean->clean topic switch (ZERO noise turns when noise_reject_ratio==0!)
                #   10% Bilingual + CodeSwitch/Translate ASR retain
                #   16% Pure-Text Frozen-G1n KL Anchor
                nr_w = max(0.0, float(cfg.noise_reject_ratio))
                ctx_w = float(cfg.ctx_multiturn_ratio) if ctx_pool is not None else 0.0
                tp_w = float(cfg.topic_pivot_ratio) if topic_pivot_items else 0.0
                kl_p = 0.65 if not cfg.use_lora else max(0.32, 0.72 - nr_w - ctx_w - tp_w)
                nr_p = kl_p + nr_w
                tp_p = nr_p + tp_w
                ctx_p = tp_p + ctx_w
                mt_p = ctx_p + (0.04 if tp_w > 0.0 else 0.10)
                asr_p = 1.00 if not cfg.use_lora else min(0.86, mt_p + 0.10)

                if u < kl_p and v2_speech_items:
                    r_src = rng.random()
                    if short_mic_items and r_src < 0.16:
                        batch = rng.sample(short_mic_items, min(cfg.micro_batch_size, len(short_mic_items)))
                    elif r_src < 0.36 or clean_zh_pool is None:
                        batch = rng.sample(v2_speech_items, min(cfg.micro_batch_size, len(v2_speech_items)))
                    elif r_src < 0.80 or en_qa_pool is None:
                        cand = clean_zh_pool.next_batch(cfg.micro_batch_size * 2)
                        good = [x for x in cand if not _is_stub_intro_answer(str(x.get("answer", "")))]
                        batch = good[: cfg.micro_batch_size] if len(good) >= cfg.micro_batch_size else cand[: cfg.micro_batch_size]
                    else:
                        batch = en_qa_pool.next_batch(cfg.micro_batch_size)
                    loss, kinfo = _compute_online_kl_distill_loss(
                        batch, rwkv_model=rwkv_model, bridge=bridge, tokenizer=tokenizer, device=device, dtype=dtype, cfg=cfg
                    )
                    step_kl_info = f"kl={kinfo['kl']:.3f}/ce={kinfo['ce']:.3f}/cos={kinfo['cos']:.3f}"
                elif u < nr_p and v2_noise_items:
                    batch = rng.sample(v2_noise_items, min(cfg.micro_batch_size, len(v2_noise_items)))
                    emb, lab = _build_noise_reject_batch(batch, rwkv_model=rwkv_model, bridge=bridge, tokenizer=tokenizer, device=device, dtype=dtype, max_seq_len=cfg.max_seq_len)
                    out = rwkv_model(inputs_embeds=emb, use_cache=False)
                    loss = _ce_loss(out.logits, lab)
                elif u < tp_p and topic_pivot_items:
                    dlgs = rng.sample(topic_pivot_items, min(max(1, cfg.micro_batch_size // 2), len(topic_pivot_items)))
                    turn_groups = [d["turns"] for d in dlgs]
                    emb, lab = _build_multiturn_qa_batch(
                        turn_groups,
                        rwkv_model=rwkv_model,
                        adapter=bridge_wrap,
                        tokenizer=tokenizer,
                        device=device,
                        dtype=dtype,
                        max_seq_len=min(512, cfg.max_seq_len),
                        barge_in_trunc_prob=0.0,
                        rng=rng,
                    )
                    out = rwkv_model(inputs_embeds=emb, use_cache=False)
                    loss = _ce_loss(out.logits, lab)
                elif u < ctx_p and ctx_pool is not None:
                    dlgs = ctx_pool.next_batch(max(1, cfg.micro_batch_size // 2))
                    turn_groups = [d["turns"] for d in dlgs]
                    if cfg.sanitize_apology_prefixes:
                        turn_groups = _sanitize_ctx_turn_groups(turn_groups, rng)
                    emb, lab = _build_multiturn_qa_batch(
                        turn_groups,
                        rwkv_model=rwkv_model,
                        adapter=bridge_wrap,
                        tokenizer=tokenizer,
                        device=device,
                        dtype=dtype,
                        max_seq_len=min(640, cfg.max_seq_len + 128),
                        barge_in_trunc_prob=0.15,
                        rng=rng,
                    )
                    out = rwkv_model(inputs_embeds=emb, use_cache=False)
                    loss = _ce_loss(out.logits, lab)
                elif u < mt_p and v2_speech_items:
                    pairs = []
                    for _k in range(max(1, cfg.micro_batch_size // 2)):
                        if nr_w > 0.0 and v2_noise_items and rng.random() < 0.5:
                            t1 = rng.choice(v2_noise_items)
                        elif short_mic_items and rng.random() < 0.25:
                            t1 = rng.choice(short_mic_items)
                        else:
                            t1 = clean_zh_pool.next_batch(1)[0] if (clean_zh_pool is not None and rng.random() < 0.6) else rng.choice(v2_speech_items)
                        t2 = clean_zh_pool.next_batch(1)[0] if (clean_zh_pool is not None and rng.random() < 0.6) else rng.choice(v2_speech_items)
                        pairs.append((t1, t2))
                    emb, lab = _build_2turn_recovery_batch(pairs, rwkv_model=rwkv_model, bridge=bridge, tokenizer=tokenizer, device=device, dtype=dtype, max_seq_len=cfg.max_seq_len)
                    out = rwkv_model(inputs_embeds=emb, use_cache=False)
                    loss = _ce_loss(out.logits, lab)
                elif u < asr_p or not cfg.use_lora:
                    batch = asr_pool.next_batch(cfg.micro_batch_size) if rng.random() < 0.65 or not v2_cs_tr_items else rng.sample(v2_cs_tr_items, min(cfg.micro_batch_size, len(v2_cs_tr_items)))
                    emb, lab = _build_asr_batch(batch, rwkv_model=rwkv_model, bridge=bridge, tokenizer=tokenizer, device=device, dtype=dtype, max_seq_len=cfg.max_seq_len)
                    out = rwkv_model(inputs_embeds=emb, use_cache=False)
                    loss = _ce_loss(out.logits, lab)
                else:
                    batch = rng.sample(text_replay, min(cfg.micro_batch_size, len(text_replay)))
                    loss = _compute_text_kl_anchor_loss(
                        batch, rwkv_model=rwkv_model, tokenizer=tokenizer, device=device, dtype=dtype, max_seq_len=cfg.max_seq_len, kl_temp=cfg.kl_temp
                    )

            (loss / float(cfg.grad_accum)).backward()
            step_loss_val += float(loss.item()) / float(cfg.grad_accum)

        all_trainable = list(bridge.parameters()) + ([p for p in rwkv_model.parameters() if p.requires_grad] if cfg.use_lora else [])
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, cfg.grad_clip).item())
        optimizer.step()

        running_loss += step_loss_val
        running_n += 1

        if step == 1:
            t_step2_start = time.time()
        if step == 1 or step % 20 == 0 or step == cfg.total_steps:
            avg_l = running_loss / max(1, running_n)
            if step > 1 and t_step2_start is not None:
                sps = (step - 1) / max(1e-3, time.time() - t_step2_start)
            else:
                sps = step / max(1e-3, time.time() - t_start)
            eta_m = (cfg.total_steps - step) / max(1e-4, sps) / 60.0
            vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"[{cfg.mode}] step {step:4d}/{cfg.total_steps} | loss={avg_l:.4f} | gnorm={gnorm:.2f} "
                f"| lr_b={lr_b:.2e} lr_l={lr_l:.2e} {step_kl_info} | vram={vram:.1f}GB | {sps:.2f} step/s | ETA {eta_m:.1f}m",
                flush=True,
            )
            running_loss, running_n = 0.0, 0

        if step % cfg.eval_every_steps == 0 or step == cfg.total_steps:
            metrics, samples = evaluate_v2(
                rwkv_model, bridge, tokenizer, shards_dir,
                mode=cfg.mode, device=device, dtype=dtype, max_asr_samples=cfg.eval_decode_samples,
            )
            row = {"step": step, "train_loss": round(step_loss_val, 4), **metrics}
            history.append(row)
            print(f"[eval v2 step={step}] {json.dumps(row, ensure_ascii=False)}", flush=True)

            if cfg.mode in ("frozen_gate", "s1_lora"):
                score = metrics.get("aishell_test_cer", 1.0) + 0.5 * metrics.get("v2_cs_tr_cer", 1.0) + 0.5 * metrics.get("libri_val_wer", 1.0)
            else:
                if cfg.noise_reject_ratio <= 0.0:
                    score = (
                        (1.0 - metrics.get("v2_short_mic_ok", 1.0)) * 2.0
                        + (1.0 - metrics.get("v2_topic_pivot_ok", 1.0)) * 2.0
                        + (1.0 - metrics.get("v2_translate_hit", 0.0)) * 0.5
                        + metrics.get("v2_ctx_recall_loss", 0.5) * 0.4
                        + metrics.get("aishell_test_cer", 0.5)
                        + max(0.0, metrics.get("text_iq_drift", 0.0)) * 4.0
                    )
                else:
                    score = (
                        (1.0 - metrics.get("v2_translate_hit", 0.0))
                        + (1.0 - metrics.get("v2_noise_reject_acc", 0.0))
                        + metrics.get("aishell_test_cer", 0.5)
                        + max(0.0, metrics.get("text_iq_drift", 0.0)) * 4.0
                    )

            (out_dir / "progress_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            (out_dir / "eval_samples.json").write_text(json.dumps({"step": step, **samples}, ensure_ascii=False, indent=2), encoding="utf-8")

            def _save_bundle(dst_dir: Path, with_onnx: bool) -> None:
                dst_dir.mkdir(parents=True, exist_ok=True)
                if cfg.bridge_arch == "adapter_v1":
                    bridge.save_checkpoint(dst_dir / "native_audio_adapter.pt", extra={"step": step, "metrics": row})
                    bridge.export_npz(dst_dir / "native_audio_adapter.npz", prompt_4_auto=prompt_4_auto, fp16_weights=False)
                else:
                    bridge.save_checkpoint(dst_dir / "native_audio_bridge_v2.pt", prompt_4_auto=prompt_4_auto)
                    if with_onnx:
                        try:
                            bridge.export_onnx(dst_dir / "native_audio_bridge_v2.onnx")
                        except Exception as exc:
                            print(f"[v2] ONNX export warning: {exc}", flush=True)
                if cfg.use_lora:
                    rwkv_model.save_pretrained(str(dst_dir / "peft_lora"))
                    pc = getattr(rwkv_model, "peft_config", {}).get("default", None)
                    actual_scale = (float(pc.lora_alpha) / float(pc.r)) if pc is not None else (float(cfg.lora_alpha) / float(cfg.lora_r))
                    export_lora_delta_npz(
                        rwkv_model,
                        Path(cfg.base_pth),
                        dst_dir / "native_audio_lora_delta.npz",
                        lora_scale=actual_scale,
                    )
                (dst_dir / "metrics.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
                (dst_dir / "eval_samples.json").write_text(json.dumps({"step": step, **samples}, ensure_ascii=False, indent=2), encoding="utf-8")

            # ALWAYS archive EVERY eval checkpoint (`step_XXXX/`) locally + to HF!
            step_tag = f"step_{step:04d}"
            step_dir = out_dir / step_tag
            _save_bundle(step_dir, with_onnx=(step == cfg.total_steps))
            print(f"[v2] Saved checkpoint {step_tag} (score={score:.4f}) -> {step_dir}", flush=True)

            is_best = score < best_score
            if is_best:
                best_score = score
                best_dir = out_dir / "best"
                _save_bundle(best_dir, with_onnx=True)
                print(f"[v2] Saved NEW BEST (score={score:.4f}) -> {best_dir}", flush=True)

            if cfg.hf_backup_repo and cfg.hf_backup_path and cfg.hf_token:
                _backup_dir_to_hf(
                    out_dir,
                    cfg.hf_backup_repo,
                    cfg.hf_backup_path,
                    cfg.hf_token,
                    step=step,
                    step_subdir=step_tag,
                    include_best=is_best,
                )

    summary = {
        "config": {**asdict(cfg), "hf_token": "***" if cfg.hf_token else ""},
        "best_score": round(best_score, 4),
        "final_metrics": history[-1] if history else {},
        "history": history,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if cfg.hf_backup_repo and cfg.hf_backup_path and cfg.hf_token:
        _backup_dir_to_hf(out_dir, cfg.hf_backup_repo, cfg.hf_backup_path, cfg.hf_token, step=cfg.total_steps, include_best=True)
    print(f"[v2] DONE in {summary['elapsed_min']}m! best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
