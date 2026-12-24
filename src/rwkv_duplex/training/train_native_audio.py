"""Stage 1 (ASR Alignment) & Stage 2 (Native Spoken QA + LoRA/Frozen) Trainer for RWKV-7 2.9B.

Aligns SenseVoiceSmall's continuous 4-prompt + 16.67Hz speech representations directly into
RWKV-7 2.9B (`inputs_embeds`, pre-`ln0`) WITHOUT any CTC text bottleneck, using exact official
BlinkDL RWKV-7 multi-turn formatting (`System: ...\n\nUser: <audio>\n\nAssistant: ...`).

Features:
  - Memory-bounded streaming shard-group loader (supports 250k+ utterances on any Colab VM)
  - Stage 1: 100% frozen RWKV-7 2.9B + NativeAudioAdapter (verifies true acoustic listening via
    real autoregressive greedy decoding CER/WER on unseen AISHELL-1 test, WenetSpeech & LibriSpeech!)
  - Stage 2: Native Spoken QA (audio-in -> direct conversational reply) with either frozen backbone
    or quality-first LoRA (r=32) + 15% ASR retention + 20% pure text QA replay to preserve 2.9B IQ
  - Clean export: `native_audio_adapter.npz` (pure numeric, C++20 Eigen ready) + optional
    `native_audio_lora_delta.npz` (`lora_A__`/`lora_B__` format compatible with `merge_l2_delta_to_pth.py`)
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Keep native Triton kernels in `fla` while bypassing slow inductor fullgraph re-compiles
torch.compile = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)  # type: ignore[assignment]

from rwkv_duplex.training.native_audio_adapter import NativeAudioAdapter, NativeAudioAdapterConfig
from rwkv_duplex.training.prepare_native_audio import make_synthetic_native_audio_smoke_shards
from rwkv_duplex.training.prepare_smoothconv import SimpleByteTrieTokenizer
from rwkv_duplex.training.rwkv7_convert import (
    fla_key_to_blinkdl,
    load_blinkdl_pth_into_fla,
)


VOICE_SYSTEM_PROMPT = (
    "你是一个自然、亲切、反应敏捷的实时全双工语音助手。"
    "请始终用口语化、简短精炼的语言直接回答（用户用中文就答中文，用英文就答英文），"
    "每次回复控制在1到3句以内，不要输出Markdown格式、列表符号、代码块或思考过程标签。"
)

ZH_ASR_PREFIXES = (
    "User: 请逐字转写下面的语音：\n",
    "User: 请转写下面的语音：\n",
)
EN_ASR_PREFIX = "User: Transcribe the speech below word for word:\n"
ASR_SUFFIX = "\n\nAssistant:"


@dataclass
class TrainNativeAudioConfig:
    base_pth: str
    vocab_path: str
    data_dir: str
    output_dir: str
    stage: str = "1"                    # "1" (ASR align) | "2" (Spoken QA)
    init_adapter_ckpt: str = ""         # Optional warm-start NativeAudioAdapter checkpoint
    init_peft_dir: str = ""             # Optional warm-start PEFT LoRA dir (e.g. Stage 1 best -> Stage 2)
    use_lora: bool = False              # Optional in Stage 1 (RNN acoustic gating); True in Stage 2
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    total_steps: int = 3000
    warmup_steps: int = 30              # Only for random-init Stage 1 Adapter; RWKV LoRA uses 0 warmup!
    lora_warmup_steps: int = 0          # Official RWKV style: LoRA starts directly at lr_lora -> cosine decay
    micro_batch_size: int = 8
    grad_accum: int = 4                 # eff batch = 32 utterances/step
    max_seq_len: int = 512
    lr_adapter: float = 3.0e-4
    lr_lora: float = 1.0e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    asr_retain_ratio: float = 0.15      # Stage 2 mix: 15% ASR retention
    text_replay_ratio: float = 0.20     # Stage 2 mix: 20% pure text QA replay
    ctx_multiturn_ratio: float = 0.0    # Stage 2 polish mix: structured contextual multi-turn shards (s3_ctx_*)
    multiturn_prob: float = 0.0         # Prob of packing 2..multiturn_max_turns QA turns per sequence
    multiturn_max_turns: int = 3        # Max turns packed into a single multi-turn audio sequence
    barge_in_trunc_prob: float = 0.25   # Prob of truncating prior assistant turn mid-sentence (rollback sim)
    eval_every_steps: int = 300
    save_every_steps: int = 500
    eval_decode_samples: int = 40       # Autoregressive greedy eval samples per split
    grad_checkpointing: bool | None = None
    hf_backup_repo: str = ""
    hf_backup_path: str = ""
    hf_token: str = ""
    smoke: bool = False
    seed: int = 2026


def _norm_zh_cer_chars(text: str) -> list[str]:
    s = re.sub(r"[\s\.,!?;:'\"`~\-_\(\)\[\]\{\}，。！？、；：（）【】《》“”‘’…—·]+", "", text.lower())
    return list(s)


def _norm_en_wer_words(text: str) -> list[str]:
    s = re.sub(r"[^a-z0-9'\s]+", " ", text.lower())
    return [w for w in s.split() if w]


def _edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def compute_cer(preds: Sequence[str], refs: Sequence[str]) -> float:
    errs, total = 0, 0
    for p, r in zip(preds, refs):
        rc = _norm_zh_cer_chars(r)
        pc = _norm_zh_cer_chars(p)
        errs += _edit_distance(pc, rc)
        total += max(1, len(rc))
    return errs / max(1, total)


def compute_wer(preds: Sequence[str], refs: Sequence[str]) -> float:
    errs, total = 0, 0
    for p, r in zip(preds, refs):
        rw = _norm_en_wer_words(r)
        pw = _norm_en_wer_words(p)
        errs += _edit_distance(pw, rw)
        total += max(1, len(rw))
    return errs / max(1, total)


class ShardedSamplePool:
    """Memory-bounded rotating shard pool (keeps <= `group_size` shards in RAM at once)."""

    def __init__(self, shard_paths: list[str], *, group_size: int = 16, seed: int = 2026) -> None:
        self.shard_paths = sorted(shard_paths)
        if not self.shard_paths:
            raise RuntimeError("ShardedSamplePool initialized with empty shard_paths")
        self.group_size = max(1, min(group_size, len(self.shard_paths)))
        self.rng = random.Random(seed)
        self._order: list[str] = []
        self._shard_cursor = 0
        self._buffer: list[dict[str, Any]] = []
        self._buf_cursor = 0
        self._reload_group()

    def _reload_group(self) -> None:
        if not self._order or self._shard_cursor >= len(self._order):
            self._order = list(self.shard_paths)
            self.rng.shuffle(self._order)
            self._shard_cursor = 0
        end = min(len(self._order), self._shard_cursor + self.group_size)
        chosen = self._order[self._shard_cursor : end]
        self._shard_cursor = end
        buf: list[dict[str, Any]] = []
        for sp in chosen:
            items = torch.load(sp, map_location="cpu", weights_only=False)
            buf.extend(items)
        self.rng.shuffle(buf)
        self._buffer = buf
        self._buf_cursor = 0

    def next_batch(self, batch_size: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        while len(out) < batch_size:
            if self._buf_cursor >= len(self._buffer):
                self._reload_group()
            take = min(batch_size - len(out), len(self._buffer) - self._buf_cursor)
            out.extend(self._buffer[self._buf_cursor : self._buf_cursor + take])
            self._buf_cursor += take
        return out


def _truncate_barge_in_answer(answer: str, rng: random.Random) -> str:
    """Simulate a real barge-in state rollback that leaves an unfinished clause ending mid-sentence."""
    ans = answer.strip()
    if len(ans) < 12:
        return ans
    # Prefer cutting right after a comma / clause separator in the first 75% of the reply
    cut_candidates = [
        i + 1
        for i, ch in enumerate(ans[: int(len(ans) * 0.78)])
        if i >= 4 and ch in ("，", ",", "、", "；", ";", "：", ":")
    ]
    if cut_candidates:
        return ans[: rng.choice(cut_candidates)]
    cut = rng.randint(max(4, int(len(ans) * 0.25)), max(5, int(len(ans) * 0.65)))
    return ans[:cut].rstrip()


def _build_multiturn_qa_batch(
    turn_groups: list[list[dict[str, Any]]],
    *,
    rwkv_model: nn.Module,
    adapter: NativeAudioAdapter,
    tokenizer: SimpleByteTrieTokenizer,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int,
    barge_in_trunc_prob: float,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack 2..K spoken QA turns into ONE continuous RNN sequence matching C++ `orchestrator.cpp` token-for-token.

    Exact sequence layout (zero `。\\n` boundary split mismatch with C++ `orchestrator.cpp`):
      encode("System: <prompt>")
      + encode("\\n\\nUser: ") + <audio_0> + encode("\\n\\nAssistant:") + encode(" <ans_0>")
      + encode("\\n\\nUser: ") + <audio_1> + encode("\\n\\nAssistant:") + encode(" <ans_1>")
      + ... + [261]
    When a prior turn is barge-in truncated, its truncated prefix is masked (`-100`) so the model
    never learns to emit EOT after a comma, while learning to immediately abandon the cut-off reply
    and answer the newly injected `<audio_{k+1}>`.
    """
    emb_layer = rwkv_model.get_input_embeddings()
    flat_items = [it for grp in turn_groups for it in grp]
    n_flat = len(flat_items)
    max_raw = max(int(it["speech"].shape[0]) for it in flat_items)
    d_enc = int(flat_items[0]["speech"].shape[1])

    headers_b = torch.stack([it["headers"] for it in flat_items], dim=0).to(device=device, dtype=dtype)
    speech_b = torch.zeros((n_flat, max_raw, d_enc), device=device, dtype=dtype)
    speech_lens = torch.zeros((n_flat,), device=device, dtype=torch.long)
    for i, it in enumerate(flat_items):
        t = int(it["speech"].shape[0])
        speech_b[i, :t] = it["speech"].to(device=device, dtype=dtype)
        speech_lens[i] = t

    audio_embeds_flat, audio_lens_flat = adapter(headers_b, speech_b, speech_lens)
    audio_lens_list = audio_lens_flat.tolist()

    sys_ids = tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}")
    user_open_ids = tokenizer.encode("\n\nUser: ")     # [261, 24281, 59, 33]
    asst_open_ids = tokenizer.encode("\n\nAssistant:")  # [261, 5585, 41693, 59]

    # Segment list per sample: tuple("tok", list[int], list[int]) | tuple("aud", flat_idx, a_len)
    assembled_seqs: list[tuple[list[tuple[str, Any, Any]], int]] = []
    flat_cursor = 0
    for grp in turn_groups:
        segs: list[tuple[str, Any, Any]] = [("tok", sys_ids, [-100] * len(sys_ids))]
        cur_len = len(sys_ids)
        n_turns = len(grp)
        prev_completed_cleanly = False
        for t_idx, it in enumerate(grp):
            f_idx = flat_cursor + t_idx
            a_len = int(audio_lens_list[f_idx])
            is_last = (t_idx == n_turns - 1)
            mask_this_turn = bool(it.get("mask_loss", False))
            is_trunc = (not is_last) and (not mask_this_turn) and (barge_in_trunc_prob > 0.0) and (rng.random() < barge_in_trunc_prob)
            ans_str = _truncate_barge_in_answer(str(it["answer"]), rng) if is_trunc else str(it["answer"]).strip()
            ans_ids = tokenizer.encode(f" {ans_str}")

            # Reserve space so at least 2 turns fit comfortably inside max_seq_len
            turn_min = len(user_open_ids) + a_len + len(asst_open_ids) + 12 + (1 if is_last else 0)
            if t_idx > 0 and cur_len + turn_min > max_seq_len:
                break
            rem_for_ans = max_seq_len - (cur_len + len(user_open_ids) + a_len + len(asst_open_ids) + (1 if is_last else 0))
            if rem_for_ans < 8:
                if t_idx == 0:
                    a_len = max(6, a_len - (8 - rem_for_ans))
                    rem_for_ans = max(8, max_seq_len - (cur_len + len(user_open_ids) + a_len + len(asst_open_ids) + 1))
                else:
                    break
            was_clipped = False
            if len(ans_ids) > rem_for_ans:
                ans_ids = ans_ids[:rem_for_ans]
                was_clipped = True

            # Supervise leading `261` ("\n\n") of next turn's `user_open_ids` when previous turn finished cleanly
            u_labels = [-100] * len(user_open_ids)
            if t_idx > 0 and prev_completed_cleanly:  # type: ignore[used-before-def]
                u_labels[0] = user_open_ids[0]  # Teach exact EOT token 261 right after previous sentence!
            segs.append(("tok", user_open_ids, u_labels))
            segs.append(("aud", f_idx, a_len))
            segs.append(("tok", asst_open_ids, [-100] * len(asst_open_ids)))
            if is_trunc or mask_this_turn:
                # Truncated mid-sentence rollback OR deliberate error/neutral-ack context: condition RNN state, mask loss!
                segs.append(("tok", ans_ids, [-100] * len(ans_ids)))
                prev_completed_cleanly = False
            else:
                segs.append(("tok", ans_ids, list(ans_ids)))
                prev_completed_cleanly = not was_clipped
            cur_len += len(user_open_ids) + a_len + len(asst_open_ids) + len(ans_ids)
        if prev_completed_cleanly and cur_len + 1 <= max_seq_len:
            segs.append(("tok", [261], [261]))
            cur_len += 1
        assembled_seqs.append((segs, cur_len))
        flat_cursor += n_turns

    bsz = len(assembled_seqs)
    max_l = max(length for _, length in assembled_seqs)
    d = emb_layer.weight.shape[1]
    embeds = torch.zeros((bsz, max_l, d), device=device, dtype=dtype)
    labels = torch.full((bsz, max_l), -100, device=device, dtype=torch.long)

    for i, (segs, _) in enumerate(assembled_seqs):
        pos = 0
        for kind, payload, meta in segs:
            if kind == "tok":
                ids_list: list[int] = payload
                lbl_list: list[int] = meta
                if not ids_list:
                    continue
                t_ids = torch.tensor(ids_list, device=device, dtype=torch.long)
                embeds[i, pos : pos + len(ids_list)] = emb_layer(t_ids).to(dtype=dtype)
                labels[i, pos : pos + len(ids_list)] = torch.tensor(lbl_list, device=device, dtype=torch.long)
                pos += len(ids_list)
            else:
                f_idx = int(payload)
                a_len = int(meta)
                embeds[i, pos : pos + a_len] = audio_embeds_flat[f_idx, :a_len].to(dtype=dtype)
                pos += a_len

    return embeds, labels


def _build_batch_tensors(
    batch_items: list[dict[str, Any]],
    *,
    mode: str,  # "asr" | "qa" | "text_qa"
    rwkv_model: nn.Module,
    adapter: NativeAudioAdapter,
    tokenizer: SimpleByteTrieTokenizer,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble batched `[B, L, D]` pre-ln0 embeddings and `[B, L]` target labels."""
    emb_layer = rwkv_model.get_input_embeddings()

    if mode == "text_qa":
        sys_ids = tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}")
        user_open = tokenizer.encode("\n\nUser: ")
        asst_open = tokenizer.encode("\n\nAssistant:")
        seqs: list[tuple[list[int], list[int]]] = []
        for it in batch_items:
            p_ids = sys_ids + user_open + tokenizer.encode(str(it["question"]).strip()) + asst_open
            t_ids = tokenizer.encode(f" {str(it['answer']).strip()}") + [261]
            if len(p_ids) + len(t_ids) > max_seq_len:
                t_ids = t_ids[: max(8, max_seq_len - len(p_ids))]
            seqs.append((p_ids, t_ids))

        max_l = max(len(p) + len(t) for p, t in seqs)
        bsz = len(seqs)
        d = emb_layer.weight.shape[1]
        embeds = torch.zeros((bsz, max_l, d), device=device, dtype=dtype)
        labels = torch.full((bsz, max_l), -100, device=device, dtype=torch.long)
        for i, (p_ids, t_ids) in enumerate(seqs):
            full_ids = p_ids + t_ids
            ids_t = torch.tensor(full_ids, device=device, dtype=torch.long)
            embeds[i, : len(full_ids)] = emb_layer(ids_t).to(dtype=dtype)
            labels[i, len(p_ids) : len(full_ids)] = ids_t[len(p_ids) :]
        return embeds, labels

    # Audio modes ("asr" or "qa"): batch-project all SenseVoice features through NativeAudioAdapter!
    bsz = len(batch_items)
    max_raw = max(int(it["speech"].shape[0]) for it in batch_items)
    d_enc = int(batch_items[0]["speech"].shape[1])

    headers_b = torch.stack([it["headers"] for it in batch_items], dim=0).to(device=device, dtype=dtype)
    speech_b = torch.zeros((bsz, max_raw, d_enc), device=device, dtype=dtype)
    speech_lens = torch.zeros((bsz,), device=device, dtype=torch.long)
    for i, it in enumerate(batch_items):
        t = int(it["speech"].shape[0])
        speech_b[i, :t] = it["speech"].to(device=device, dtype=dtype)
        speech_lens[i] = t

    audio_embeds_b, audio_lens_b = adapter(headers_b, speech_b, speech_lens)  # [B, 4+T_out, D]
    audio_lens_list = audio_lens_b.tolist()

    sys_ids = tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}")
    user_open = tokenizer.encode("\n\nUser: ")
    asst_open = tokenizer.encode("\n\nAssistant:")

    assembled: list[tuple[list[int], int, list[int], list[int]]] = []
    for i, it in enumerate(batch_items):
        lang = str(it.get("lang", "zh"))
        if mode == "asr":
            if lang == "en":
                pre_txt = EN_ASR_PREFIX
            else:
                pre_txt = ZH_ASR_PREFIXES[0] if rng.random() < 0.7 else ZH_ASR_PREFIXES[1]
            pre_ids = tokenizer.encode(pre_txt)
            suf_ids = tokenizer.encode(ASR_SUFFIX)
            tgt_ids = tokenizer.encode(f" {str(it['text']).strip()}") + [261]
        else:
            # Exact token-for-token parity with C++ `orchestrator.cpp` (`prefill_system_gpu` + `\n\nUser: `)
            pre_ids = sys_ids + user_open
            suf_ids = asst_open
            tgt_ids = tokenizer.encode(f" {str(it['answer']).strip()}") + [261]

        a_len = int(audio_lens_list[i])

        # Enforce max_seq_len without truncating audio/suffix if possible
        budget = max_seq_len - len(pre_ids) - len(suf_ids) - len(tgt_ids)
        if budget < a_len:
            if len(pre_ids) + a_len + len(suf_ids) + 8 <= max_seq_len:
                tgt_ids = tgt_ids[: max(8, max_seq_len - len(pre_ids) - a_len - len(suf_ids))]
            else:
                a_len = max(6, max_seq_len - len(pre_ids) - len(suf_ids) - min(len(tgt_ids), 64))
                tgt_ids = tgt_ids[: max(8, max_seq_len - len(pre_ids) - a_len - len(suf_ids))]
        assembled.append((pre_ids, a_len, suf_ids, tgt_ids))

    max_l = max(len(p) + a + len(s) + len(t) for p, a, s, t in assembled)
    d = emb_layer.weight.shape[1]
    embeds = torch.zeros((bsz, max_l, d), device=device, dtype=dtype)
    labels = torch.full((bsz, max_l), -100, device=device, dtype=torch.long)

    for i, (pre_ids, a_len, suf_ids, tgt_ids) in enumerate(assembled):
        pos = 0
        if pre_ids:
            pt = torch.tensor(pre_ids, device=device, dtype=torch.long)
            embeds[i, pos : pos + len(pre_ids)] = emb_layer(pt).to(dtype=dtype)
            pos += len(pre_ids)
        embeds[i, pos : pos + a_len] = audio_embeds_b[i, :a_len].to(dtype=dtype)
        pos += a_len
        if suf_ids:
            st = torch.tensor(suf_ids, device=device, dtype=torch.long)
            embeds[i, pos : pos + len(suf_ids)] = emb_layer(st).to(dtype=dtype)
            pos += len(suf_ids)
        if tgt_ids:
            tt = torch.tensor(tgt_ids, device=device, dtype=torch.long)
            embeds[i, pos : pos + len(tgt_ids)] = emb_layer(tt).to(dtype=dtype)
            labels[i, pos : pos + len(tgt_ids)] = tt
            pos += len(tgt_ids)

    return embeds, labels


def _ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != -100
    if not valid.any():
        return torch.zeros((), device=logits.device, dtype=torch.float32)
    return F.cross_entropy(
        shift_logits[valid].float(),
        shift_labels[valid],
        reduction="mean",
    )


@torch.no_grad()
def greedy_decode_audio_sample(
    rwkv_model: nn.Module,
    adapter: NativeAudioAdapter,
    tokenizer: SimpleByteTrieTokenizer,
    item: dict[str, Any],
    *,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int = 96,
) -> str:
    """Autoregressively decode RWKV-7 reply directly from audio embeddings (zero ASR!)."""
    # Temporarily pause gradient checkpointing if active so `use_cache=True` works cleanly in fla
    base_m = rwkv_model.get_base_model() if hasattr(rwkv_model, "get_base_model") else rwkv_model
    inner_m = getattr(base_m, "model", base_m)
    had_gc = bool(getattr(inner_m, "gradient_checkpointing", False))
    if had_gc:
        inner_m.gradient_checkpointing = False
    try:
        emb_layer = rwkv_model.get_input_embeddings()
        headers = item["headers"].unsqueeze(0).to(device=device, dtype=dtype)
        speech = item["speech"].unsqueeze(0).to(device=device, dtype=dtype)
        audio_emb, _ = adapter(headers, speech)

        lang = str(item.get("lang", "zh"))
        if mode == "asr":
            pre_txt = EN_ASR_PREFIX if lang == "en" else ZH_ASR_PREFIXES[0]
            pre_ids_list = tokenizer.encode(pre_txt)
            suf_ids_list = tokenizer.encode(ASR_SUFFIX)
        else:
            pre_ids_list = tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}") + tokenizer.encode("\n\nUser: ")
            suf_ids_list = tokenizer.encode("\n\nAssistant:")

        pre_ids = torch.tensor(pre_ids_list, device=device, dtype=torch.long)
        suf_ids = torch.tensor(suf_ids_list, device=device, dtype=torch.long)
        prefix = torch.cat(
            [
                emb_layer(pre_ids).unsqueeze(0).to(dtype=dtype),
                audio_emb.to(dtype=dtype),
                emb_layer(suf_ids).unsqueeze(0).to(dtype=dtype),
            ],
            dim=1,
        )

        out = rwkv_model(inputs_embeds=prefix, use_cache=True)
        pkv = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
        gen_ids: list[int] = []
        for _ in range(max_new_tokens):
            if next_tok == 0 or next_tok == 261:  # EOT or "\n\n"
                break
            gen_ids.append(next_tok)
            decoded_so_far = tokenizer.decode(gen_ids)
            if "\n\n" in decoded_so_far or "\nUser:" in decoded_so_far:
                break
            tok_t = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            out = rwkv_model(input_ids=tok_t, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax(dim=-1).item())

        text = tokenizer.decode(gen_ids)
        for stop in ("\n\n", "\nUser:"):
            pos = text.find(stop)
            if pos != -1:
                text = text[:pos]
        return text.strip()
    finally:
        if had_gc:
            inner_m.gradient_checkpointing = True


@torch.no_grad()
def evaluate_asr_split(
    rwkv_model: nn.Module,
    adapter: NativeAudioAdapter,
    tokenizer: SimpleByteTrieTokenizer,
    val_items: list[dict[str, Any]],
    *,
    metric_name: str,  # "cer" | "wer"
    device: torch.device,
    dtype: torch.dtype,
    max_samples: int = 40,
) -> tuple[float, list[dict[str, str]]]:
    rwkv_model.eval()
    adapter.eval()
    n = min(len(val_items), max_samples)
    preds, refs, examples = [], [], []
    for i in range(n):
        it = val_items[i]
        pred = greedy_decode_audio_sample(
            rwkv_model, adapter, tokenizer, it, mode="asr", device=device, dtype=dtype, max_new_tokens=80
        )
        ref = str(it["text"])
        preds.append(pred)
        refs.append(ref)
        if i < 6:
            examples.append({"ref": ref, "pred": pred})
    score = compute_cer(preds, refs) if metric_name == "cer" else compute_wer(preds, refs)
    rwkv_model.train()
    adapter.train()
    return score, examples


@torch.no_grad()
def evaluate_qa_split(
    rwkv_model: nn.Module,
    adapter: NativeAudioAdapter,
    tokenizer: SimpleByteTrieTokenizer,
    val_items: list[dict[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_loss_samples: int = 64,
    max_gen_samples: int = 10,
) -> tuple[float, list[dict[str, str]]]:
    rwkv_model.eval()
    adapter.eval()
    rng = random.Random(123)
    losses: list[float] = []
    n_loss = min(len(val_items), max_loss_samples)
    for start in range(0, n_loss, 4):
        batch = val_items[start : min(n_loss, start + 4)]
        embeds, labels = _build_batch_tensors(
            batch,
            mode="qa",
            rwkv_model=rwkv_model,
            adapter=adapter,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
            max_seq_len=512,
            rng=rng,
        )
        out = rwkv_model(inputs_embeds=embeds, use_cache=False)
        losses.append(float(_ce_loss(out.logits, labels).item()))

    examples: list[dict[str, str]] = []
    for i in range(min(len(val_items), max_gen_samples)):
        it = val_items[i]
        reply = greedy_decode_audio_sample(
            rwkv_model, adapter, tokenizer, it, mode="qa", device=device, dtype=dtype, max_new_tokens=96
        )
        examples.append({"audio_question_gt": str(it["text"]), "ref_answer": str(it["answer"]), "pred_reply": reply})

    rwkv_model.train()
    adapter.train()
    return sum(losses) / max(1, len(losses)), examples


@torch.no_grad()
def evaluate_multiturn_qa_split(
    rwkv_model: nn.Module,
    adapter: NativeAudioAdapter,
    tokenizer: SimpleByteTrieTokenizer,
    val_zh_items: list[dict[str, Any]],
    val_en_items: list[dict[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_groups: int = 16,
    max_gen_groups: int = 2,
) -> tuple[float, list[dict[str, Any]]]:
    """Evaluate 3-turn continuous audio QA (incl. barge-in truncation) for topic switching & zero repetition."""
    pool = list(val_zh_items[:60]) + list(val_en_items[:24])
    if len(pool) < 6:
        return 0.0, []
    rwkv_model.eval()
    adapter.eval()
    rng = random.Random(777)
    rng.shuffle(pool)

    groups: list[list[dict[str, Any]]] = []
    for i in range(0, min(len(pool) - 2, max_groups * 3), 3):
        groups.append(pool[i : i + 3])

    losses: list[float] = []
    for start in range(0, len(groups), 2):
        sub = groups[start : min(len(groups), start + 2)]
        embeds, labels = _build_multiturn_qa_batch(
            sub,
            rwkv_model=rwkv_model,
            adapter=adapter,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
            max_seq_len=768,
            barge_in_trunc_prob=0.33,
            rng=rng,
        )
        out = rwkv_model(inputs_embeds=embeds, use_cache=False)
        losses.append(float(_ce_loss(out.logits, labels).item()))

    # True autoregressive 3-turn decoding on one continuous RNN state (`use_cache=True`)
    base_m = rwkv_model.get_base_model() if hasattr(rwkv_model, "get_base_model") else rwkv_model
    inner_m = getattr(base_m, "model", base_m)
    had_gc = bool(getattr(inner_m, "gradient_checkpointing", False))
    if had_gc:
        inner_m.gradient_checkpointing = False
    mt_examples: list[dict[str, Any]] = []
    try:
        emb_layer = rwkv_model.get_input_embeddings()
        sys_ids = torch.tensor(tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}"), device=device, dtype=torch.long)
        user_open = torch.tensor(tokenizer.encode("\n\nUser: "), device=device, dtype=torch.long)
        asst_open = torch.tensor(tokenizer.encode("\n\nAssistant:"), device=device, dtype=torch.long)

        # Pick clean ZH+EN turns (avoiding garbled val_zh indices 1,4,6)
        clean_zh = [val_zh_items[i] for i in (0, 3, 5, 7) if i < len(val_zh_items)]
        clean_en = [val_en_items[i] for i in (1, 2) if i < len(val_en_items)]
        demo_groups: list[list[dict[str, Any]]] = []
        if len(clean_zh) >= 3:
            demo_groups.append([clean_zh[0], clean_zh[1], clean_zh[2]])
        if len(clean_zh) >= 4 and len(clean_en) >= 2:
            demo_groups.append([clean_zh[3], clean_en[0], clean_en[1]])

        for g_idx, grp in enumerate(demo_groups[:max_gen_groups]):
            out = rwkv_model(inputs_embeds=emb_layer(sys_ids).unsqueeze(0).to(dtype=dtype), use_cache=True)
            pkv = out.past_key_values
            turns_log: list[dict[str, str]] = []
            for t_idx, it in enumerate(grp):
                headers = it["headers"].unsqueeze(0).to(device=device, dtype=dtype)
                speech = it["speech"].unsqueeze(0).to(device=device, dtype=dtype)
                audio_emb, _ = adapter(headers, speech)
                turn_in = torch.cat(
                    [
                        emb_layer(user_open).unsqueeze(0).to(dtype=dtype),
                        audio_emb.to(dtype=dtype),
                        emb_layer(asst_open).unsqueeze(0).to(dtype=dtype),
                    ],
                    dim=1,
                )
                out = rwkv_model(inputs_embeds=turn_in, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
                gen_ids: list[int] = []
                for _ in range(72):
                    if next_tok == 0 or next_tok == 261:
                        break
                    gen_ids.append(next_tok)
                    dec_so_far = tokenizer.decode(gen_ids)
                    if "\n\n" in dec_so_far or "\nUser:" in dec_so_far:
                        break
                    tok_t = torch.tensor([[next_tok]], device=device, dtype=torch.long)
                    out = rwkv_model(input_ids=tok_t, past_key_values=pkv, use_cache=True)
                    pkv = out.past_key_values
                    next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
                reply = tokenizer.decode(gen_ids).split("\n\n")[0].split("\nUser:")[0].strip()
                turns_log.append(
                    {
                        "turn": str(t_idx + 1),
                        "audio_question_gt": str(it["text"]),
                        "pred_reply": reply,
                    }
                )
            mt_examples.append({"group": g_idx + 1, "turns": turns_log})
    finally:
        if had_gc:
            inner_m.gradient_checkpointing = True

    rwkv_model.train()
    adapter.train()
    return sum(losses) / max(1, len(losses)), mt_examples


@torch.no_grad()
def evaluate_ctx_multiturn_split(
    rwkv_model: nn.Module,
    adapter: NativeAudioAdapter,
    tokenizer: SimpleByteTrieTokenizer,
    val_ctx_dlgs: list[dict[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_dlgs: int = 48,
) -> tuple[float, list[dict[str, Any]]]:
    """Evaluate structured contextual multi-turn validation set (recall, math, correction, followup)."""
    if not val_ctx_dlgs:
        return 0.0, []
    rwkv_model.eval()
    adapter.eval()
    rng = random.Random(999)
    n = min(len(val_ctx_dlgs), max_dlgs)
    losses: list[float] = []
    for start in range(0, n, 2):
        sub_groups = [d["turns"] for d in val_ctx_dlgs[start : min(n, start + 2)]]
        embeds, labels = _build_multiturn_qa_batch(
            sub_groups,
            rwkv_model=rwkv_model,
            adapter=adapter,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
            max_seq_len=640,
            barge_in_trunc_prob=0.0,
            rng=rng,
        )
        out = rwkv_model(inputs_embeds=embeds, use_cache=False)
        losses.append(float(_ce_loss(out.logits, labels).item()))

    # Greedy multi-turn rollout on 2 examples per key category (recall / math / correction)
    base_m = rwkv_model.get_base_model() if hasattr(rwkv_model, "get_base_model") else rwkv_model
    inner_m = getattr(base_m, "model", base_m)
    had_gc = bool(getattr(inner_m, "gradient_checkpointing", False))
    if had_gc:
        inner_m.gradient_checkpointing = False
    examples: list[dict[str, Any]] = []
    try:
        emb_layer = rwkv_model.get_input_embeddings()
        sys_ids = torch.tensor(tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}"), device=device, dtype=torch.long)
        user_open = torch.tensor(tokenizer.encode("\n\nUser: "), device=device, dtype=torch.long)
        asst_open = torch.tensor(tokenizer.encode("\n\nAssistant:"), device=device, dtype=torch.long)

        picked: list[dict[str, Any]] = []
        for cat in ("ctx_recall", "ctx_math", "ctx_correction"):
            picked.extend([d for d in val_ctx_dlgs if d.get("category") == cat][:2])

        for dlg in picked:
            out = rwkv_model(inputs_embeds=emb_layer(sys_ids).unsqueeze(0).to(dtype=dtype), use_cache=True)
            pkv = out.past_key_values
            turns_log: list[dict[str, str]] = []
            for t_idx, it in enumerate(dlg["turns"]):
                headers = it["headers"].unsqueeze(0).to(device=device, dtype=dtype)
                speech = it["speech"].unsqueeze(0).to(device=device, dtype=dtype)
                audio_emb, _ = adapter(headers, speech)
                turn_in = torch.cat(
                    [
                        emb_layer(user_open).unsqueeze(0).to(dtype=dtype),
                        audio_emb.to(dtype=dtype),
                        emb_layer(asst_open).unsqueeze(0).to(dtype=dtype),
                    ],
                    dim=1,
                )
                out = rwkv_model(inputs_embeds=turn_in, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                if it.get("mask_loss", False):
                    # Teacher-force context setup turn (e.g. deliberate mistake or neutral ack) to test Turn-2 recovery!
                    tf_ids = torch.tensor([tokenizer.encode(f" {str(it['answer']).strip()}")], device=device, dtype=torch.long)
                    out = rwkv_model(input_ids=tf_ids, past_key_values=pkv, use_cache=True)
                    pkv = out.past_key_values
                    reply = f"[context-forced] {it['answer']}"
                else:
                    next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
                    gen_ids: list[int] = []
                    for _ in range(72):
                        if next_tok == 0 or next_tok == 261:
                            break
                        gen_ids.append(next_tok)
                        dec_so_far = tokenizer.decode(gen_ids)
                        if "\n\n" in dec_so_far or "\nUser:" in dec_so_far:
                            break
                        tok_t = torch.tensor([[next_tok]], device=device, dtype=torch.long)
                        out = rwkv_model(input_ids=tok_t, past_key_values=pkv, use_cache=True)
                        pkv = out.past_key_values
                        next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
                    reply = tokenizer.decode(gen_ids).split("\n\n")[0].split("\nUser:")[0].strip()
                turns_log.append(
                    {
                        "turn": str(t_idx + 1),
                        "user_gt": str(it["text"]),
                        "ref_answer": str(it["answer"]),
                        "pred_reply": reply,
                    }
                )
            examples.append({"category": dlg.get("category", ""), "turns": turns_log})
    finally:
        if had_gc:
            inner_m.gradient_checkpointing = True

    rwkv_model.train()
    adapter.train()
    return sum(losses) / max(1, len(losses)), examples


def export_lora_delta_npz(
    rwkv_model: nn.Module,
    base_pth: Path,
    out_npz: Path,
    lora_scale: float,
) -> Path:
    """Export PEFT LoRA weights into safe `lora_A__`/`lora_B__` `.npz` compatible with `merge_l2_delta_to_pth.py`."""
    import copy

    base_size = base_pth.stat().st_size
    with base_pth.open("rb") as bf:
        base_head_sha = hashlib.sha256(bf.read(1024 * 1024)).hexdigest()

    arrays: dict[str, np.ndarray] = {
        "lora_scale": np.array(lora_scale, dtype=np.float32),
        "row_start": np.array(0, dtype=np.int32),
        "row_end": np.array(0, dtype=np.int32),
        "emb_ctrl_bf16": np.zeros((0, 2560), dtype=np.uint16),
        "head_ctrl_bf16": np.zeros((0, 2560), dtype=np.uint16),
        "base_size": np.array(base_size, dtype=np.int64),
        "base_head_sha256": np.array(base_head_sha),
    }

    verify_meta: dict[str, dict[str, float]] = {}
    for mod_name, mod in rwkv_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "base_layer")):
            continue
        if "default" not in mod.lora_A:
            continue
        # Strip PEFT prefix "base_model.model." -> "model.layers.X..."
        fla_prefix = mod_name
        if fla_prefix.startswith("base_model.model."):
            fla_prefix = fla_prefix[len("base_model.model.") :]
        fla_w_key = f"{fla_prefix}.weight"
        blinkdl_key, transposed = fla_key_to_blinkdl(fla_w_key)

        a = mod.lora_A["default"].weight.detach().cpu().float().numpy()  # [r, in]
        b = mod.lora_B["default"].weight.detach().cpu().float().numpy()  # [out, r]
        base_w = mod.base_layer.weight.detach().cpu().float().numpy()    # [out, in]
        if transposed:
            # (base_w + (b @ a)*s)^T = base_w^T + (a^T @ b^T)*s
            a_exp = b.T.copy()
            b_exp = a.T.copy()
            merged_w = (base_w.T + (b_exp @ a_exp) * lora_scale)
        else:
            a_exp = a
            b_exp = b
            merged_w = base_w + (b_exp @ a_exp) * lora_scale

        # Quantize round-trip to BF16 to compute exact verification stats matching merge_l2_delta_to_pth.py
        m_u32 = merged_w.astype(np.float32).view(np.uint32)
        m_u16 = ((m_u32 + np.uint32(0x7FFF) + ((m_u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(
            np.uint16
        )
        m_bf16_f32 = (m_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

        arrays[f"lora_A__{blinkdl_key}"] = a_exp.astype(np.float16)
        arrays[f"lora_B__{blinkdl_key}"] = b_exp.astype(np.float16)
        verify_meta[blinkdl_key] = {
            "mean": float(m_bf16_f32.mean()),
            "std": float(m_bf16_f32.std()),
        }

    arrays["verify_meta_json"] = np.array(json.dumps(verify_meta))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_npz), **arrays)
    print(f"[export] Saved safe LoRA delta ({len(verify_meta)} matrices) -> {out_npz}", flush=True)
    return out_npz


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.08) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


def run_native_audio_training(cfg: TrainNativeAudioConfig) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        cc_major = torch.cuda.get_device_capability(0)[0]
        dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    else:
        dtype = torch.float32
    data_path = Path(cfg.data_dir)
    out_path = Path(cfg.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if cfg.smoke:
        make_synthetic_native_audio_smoke_shards(data_path)
        cfg.total_steps = min(cfg.total_steps, 25)
        cfg.warmup_steps = 4
        cfg.micro_batch_size = 2
        cfg.grad_accum = 2
        cfg.eval_every_steps = 12
        cfg.save_every_steps = 25
        cfg.eval_decode_samples = 4

    tokenizer = SimpleByteTrieTokenizer(cfg.vocab_path)

    # Load RWKV-7 2.9B into FLA
    t0 = time.time()
    print(f"[native_audio] Loading RWKV-7 backbone from {cfg.base_pth} (dtype={dtype})...", flush=True)
    rwkv_model, rwkv_cfg_dict, _orig_shapes = load_blinkdl_pth_into_fla(cfg.base_pth, dtype=dtype)
    rwkv_model.to(device)
    print(
        f"[native_audio] Backbone loaded in {time.time() - t0:.1f}s "
        f"(L={rwkv_cfg_dict['num_hidden_layers']}, C={rwkv_cfg_dict['hidden_size']})",
        flush=True,
    )

    # Auto-disable gradient checkpointing on >=38 GB A100/H100 for +35% throughput
    use_gc = cfg.grad_checkpointing
    if use_gc is None and device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        use_gc = vram_gb < 36.0
        print(f"[native_audio] GPU VRAM={vram_gb:.1f} GB -> grad_checkpointing={use_gc}", flush=True)
    if use_gc and hasattr(rwkv_model, "gradient_checkpointing_enable"):
        try:
            rwkv_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            rwkv_model.gradient_checkpointing_enable()

    # Freeze base model first
    for p in rwkv_model.parameters():
        p.requires_grad_(False)

    # Build or load NativeAudioAdapter
    if cfg.init_adapter_ckpt and Path(cfg.init_adapter_ckpt).exists():
        print(f"[native_audio] Loading initial NativeAudioAdapter from {cfg.init_adapter_ckpt}", flush=True)
        adapter, _ = NativeAudioAdapter.load_checkpoint(cfg.init_adapter_ckpt, map_location="cpu")
    else:
        acfg = NativeAudioAdapterConfig(rwkv_dim=int(rwkv_cfg_dict["hidden_size"]))
        adapter = NativeAudioAdapter(acfg)
    adapter.to(device=device, dtype=dtype)
    print(f"[native_audio] NativeAudioAdapter params: {adapter.num_parameters() / 1e6:.2f}M", flush=True)

    # Optional PEFT LoRA (either fresh or resumed from Stage 1 best/peft_lora)
    if cfg.use_lora:
        from peft import LoraConfig, PeftModel, get_peft_model

        if cfg.init_peft_dir and Path(cfg.init_peft_dir).exists():
            print(f"[native_audio] Resuming PEFT LoRA from {cfg.init_peft_dir}", flush=True)
            rwkv_model = PeftModel.from_pretrained(rwkv_model, cfg.init_peft_dir, is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["r_proj", "k_proj", "v_proj", "o_proj", "key", "value"],
            )
            rwkv_model = get_peft_model(rwkv_model, lora_cfg)
        n_lora = sum(p.numel() for p in rwkv_model.parameters() if p.requires_grad)
        print(f"[native_audio] Attached PEFT LoRA (r={cfg.lora_r}, trainable={n_lora / 1e6:.2f}M)", flush=True)

    # Discover shards & validation sets
    s1_shards = sorted(glob.glob(str(data_path / "s1_*_shard_*.pt")))
    s2_shards = sorted(glob.glob(str(data_path / "s2_*_shard_*.pt")))
    s3_shards = sorted(glob.glob(str(data_path / "s3_ctx_*_shard_*.pt")))
    val_dir = data_path / "val"

    def _load_val(name: str) -> list[dict[str, Any]]:
        p = val_dir / name
        return torch.load(str(p), map_location="cpu", weights_only=False) if p.exists() else []

    val_aishell = _load_val("val_aishell_test.pt")
    val_wenet = _load_val("val_wenet.pt")
    val_libri = _load_val("val_libri.pt")
    val_zh_qa = _load_val("val_zh_qa.pt")
    val_en_qa = _load_val("val_en_qa.pt")
    val_ctx_mt = _load_val("val_ctx_multiturn.pt")

    prompt_4_path = data_path / "prompt_4_auto.npy"
    prompt_4_auto = np.load(str(prompt_4_path)) if prompt_4_path.exists() else None

    text_replay: list[dict[str, str]] = []
    if cfg.stage == "2" or cfg.use_lora:
        for fn in ("text_replay_zh.json", "text_replay_en.json"):
            rp = data_path / fn
            if rp.exists():
                text_replay.extend(json.loads(rp.read_text(encoding="utf-8")))
        random.Random(cfg.seed).shuffle(text_replay)

    if cfg.stage == "1":
        asr_pool = ShardedSamplePool(s1_shards, group_size=16, seed=cfg.seed)
        qa_pool = None
        print(
            f"[native_audio] Stage 1 pools: s1_shards={len(s1_shards)}, text_replay={len(text_replay)}",
            flush=True,
        )
    else:
        qa_pool = ShardedSamplePool(s2_shards, group_size=16, seed=cfg.seed + 1)
        asr_pool = ShardedSamplePool(s1_shards, group_size=8, seed=cfg.seed + 2) if s1_shards else None
        ctx_pool = (
            ShardedSamplePool(s3_shards, group_size=8, seed=cfg.seed + 3)
            if (s3_shards and cfg.ctx_multiturn_ratio > 0.0)
            else None
        )
        print(
            f"[native_audio] Stage 2 pools: s2_shards={len(s2_shards)}, "
            f"s3_ctx_shards={len(s3_shards)}, s1_retain_shards={len(s1_shards)}, text_replay={len(text_replay)}",
            flush=True,
        )

    # Optimizer parameter groups
    param_groups: list[dict[str, Any]] = [
        {"params": list(adapter.parameters()), "lr": cfg.lr_adapter, "weight_decay": cfg.weight_decay, "name": "adapter"}
    ]
    if cfg.use_lora:
        lora_params = [p for p in rwkv_model.parameters() if p.requires_grad]
        param_groups.append(
            {"params": lora_params, "lr": cfg.lr_lora, "weight_decay": cfg.weight_decay, "name": "lora"}
        )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    def save_bundle(sub_dir: Path, step_i: int, metrics_obj: dict[str, Any]) -> None:
        sub_dir.mkdir(parents=True, exist_ok=True)
        adapter.save_checkpoint(sub_dir / "native_audio_adapter.pt", extra={"step": step_i, "metrics": metrics_obj})
        adapter.export_npz(sub_dir / "native_audio_adapter.npz", prompt_4_auto=prompt_4_auto, fp16_weights=False)
        if cfg.use_lora:
            rwkv_model.save_pretrained(str(sub_dir / "peft_lora"))
            export_lora_delta_npz(
                rwkv_model,
                Path(cfg.base_pth),
                sub_dir / "native_audio_lora_delta.npz",
                lora_scale=float(cfg.lora_alpha) / float(cfg.lora_r),
            )
        (sub_dir / "metrics.json").write_text(json.dumps(metrics_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    # Training loop
    rng = random.Random(cfg.seed + 99)
    text_cursor = 0
    best_metric = float("inf")
    history: list[dict[str, Any]] = []
    recent_losses: list[float] = []
    t_start = time.time()
    t_step2_start: float | None = None
    rwkv_model.train()
    adapter.train()

    def _sync_live_to_hf(tag: str) -> None:
        if not cfg.hf_backup_repo or not cfg.hf_token or not cfg.hf_backup_path:
            return
        try:
            from huggingface_hub import HfApi

            HfApi(token=cfg.hf_token).upload_folder(
                folder_path=str(out_path),
                repo_id=cfg.hf_backup_repo,
                repo_type="dataset",
                path_in_repo=cfg.hf_backup_path,
                allow_patterns=["best/*", "best/**/*", "eval_samples.json", "progress_history.json"],
                commit_message=f"{cfg.hf_backup_path}: {tag}",
            )
            print(f"  [HF_SYNC] Backed up {tag} -> {cfg.hf_backup_repo}/{cfg.hf_backup_path}", flush=True)
        except Exception as exc:
            print(f"  [HF_SYNC] Warning (non-fatal): {exc}", flush=True)

    for step in range(1, cfg.total_steps + 1):
        # Update cosine LR per group (RWKV LoRA uses official 0 warmup: 1e-5 -> 1e-6 cosine!)
        for g in optimizer.param_groups:
            if g["name"] == "lora":
                g["lr"] = _cosine_lr(step - 1, cfg.total_steps, cfg.lora_warmup_steps, cfg.lr_lora, min_ratio=0.10)
            else:
                adp_warmup = 0 if cfg.init_adapter_ckpt else cfg.warmup_steps
                g["lr"] = _cosine_lr(step - 1, cfg.total_steps, adp_warmup, cfg.lr_adapter, min_ratio=0.08)

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _acc in range(cfg.grad_accum):
            if cfg.stage == "1":
                if text_replay and rng.random() < 0.15:
                    mode = "text_qa"
                    batch = []
                    for _ in range(cfg.micro_batch_size):
                        batch.append(text_replay[text_cursor % len(text_replay)])
                        text_cursor += 1
                else:
                    mode = "asr"
                    batch = asr_pool.next_batch(cfg.micro_batch_size)
            else:
                r = rng.random()
                if text_replay and r < cfg.text_replay_ratio:
                    mode = "text_qa"
                    batch = []
                    for _ in range(cfg.micro_batch_size):
                        batch.append(text_replay[text_cursor % len(text_replay)])
                        text_cursor += 1
                elif asr_pool is not None and r < cfg.text_replay_ratio + cfg.asr_retain_ratio:
                    mode = "asr"
                    batch = asr_pool.next_batch(cfg.micro_batch_size)
                elif ctx_pool is not None and r < cfg.text_replay_ratio + cfg.asr_retain_ratio + cfg.ctx_multiturn_ratio:
                    mode = "ctx_mt"
                    dlgs = ctx_pool.next_batch(cfg.micro_batch_size)
                    batch = [d["turns"] for d in dlgs]  # type: ignore[assignment]
                else:
                    mode = "qa"
                    assert qa_pool is not None
                    if cfg.multiturn_prob > 0.0 and rng.random() < cfg.multiturn_prob:
                        mode = "mt_qa"
                        groups: list[list[dict[str, Any]]] = []
                        for _ in range(cfg.micro_batch_size):
                            k_turns = rng.randint(2, max(2, cfg.multiturn_max_turns))
                            groups.append(qa_pool.next_batch(k_turns))
                        batch = groups  # type: ignore[assignment]
                    else:
                        batch = qa_pool.next_batch(cfg.micro_batch_size)

            if mode in ("mt_qa", "ctx_mt"):
                embeds, labels = _build_multiturn_qa_batch(
                    batch,  # type: ignore[arg-type]
                    rwkv_model=rwkv_model,
                    adapter=adapter,
                    tokenizer=tokenizer,
                    device=device,
                    dtype=dtype,
                    max_seq_len=cfg.max_seq_len,
                    barge_in_trunc_prob=0.0 if mode == "ctx_mt" else cfg.barge_in_trunc_prob,
                    rng=rng,
                )
            else:
                embeds, labels = _build_batch_tensors(
                    batch,
                    mode=mode,
                    rwkv_model=rwkv_model,
                    adapter=adapter,
                    tokenizer=tokenizer,
                    device=device,
                    dtype=dtype,
                    max_seq_len=cfg.max_seq_len,
                    rng=rng,
                )
            out = rwkv_model(inputs_embeds=embeds, use_cache=False)
            loss = _ce_loss(out.logits, labels) / float(cfg.grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        all_trainable = [p for g in optimizer.param_groups for p in g["params"]]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, cfg.grad_clip).item())
        optimizer.step()

        recent_losses.append(step_loss)
        if len(recent_losses) > 20:
            recent_losses.pop(0)
        avg_loss = sum(recent_losses) / len(recent_losses)

        if step == 1:
            t_step2_start = time.time()
        if step == 1 or step % 20 == 0 or step == cfg.total_steps:
            if step > 1 and t_step2_start is not None:
                sps = (step - 1) / max(time.time() - t_step2_start, 1e-3)
            else:
                sps = step / max(time.time() - t_start, 1e-3)
            eta_m = (cfg.total_steps - step) / max(sps, 1e-6) / 60.0
            vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0
            lr_info = f"lr_adp={optimizer.param_groups[0]['lr']:.2e}"
            if len(optimizer.param_groups) > 1:
                lr_info += f" lr_lora={optimizer.param_groups[1]['lr']:.2e}"
            print(
                f"[stage{cfg.stage}] step {step:4d}/{cfg.total_steps} | loss={step_loss:.4f} (avg20={avg_loss:.4f}) | "
                f"gnorm={grad_norm:.2f} | {lr_info} | "
                f"vram={vram_gb:.1f}GB | {sps:.2f} step/s | ETA {eta_m:.1f}m",
                flush=True,
            )

        if step % cfg.eval_every_steps == 0 or step == cfg.total_steps:
            ev: dict[str, Any] = {"step": step, "train_loss": round(step_loss, 4)}
            samples_dump: dict[str, Any] = {"step": step}

            if val_aishell:
                cer_a, ex_a = evaluate_asr_split(
                    rwkv_model, adapter, tokenizer, val_aishell,
                    metric_name="cer", device=device, dtype=dtype, max_samples=cfg.eval_decode_samples,
                )
                ev["aishell_test_cer"] = round(cer_a, 4)
                samples_dump["aishell_test"] = ex_a
                print(f"  [EVAL] AISHELL-1 test CER = {cer_a * 100:.2f}%", flush=True)
                for ex in ex_a[:3]:
                    print(f"    REF : {ex['ref']}\n    PRED: {ex['pred']}", flush=True)

            if val_wenet:
                cer_w, ex_w = evaluate_asr_split(
                    rwkv_model, adapter, tokenizer, val_wenet,
                    metric_name="cer", device=device, dtype=dtype, max_samples=min(cfg.eval_decode_samples, 30),
                )
                ev["wenet_val_cer"] = round(cer_w, 4)
                samples_dump["wenet_val"] = ex_w
                print(f"  [EVAL] WenetSpeech val CER = {cer_w * 100:.2f}%", flush=True)
                for ex in ex_w[:2]:
                    print(f"    REF : {ex['ref']}\n    PRED: {ex['pred']}", flush=True)

            if val_libri:
                wer_l, ex_l = evaluate_asr_split(
                    rwkv_model, adapter, tokenizer, val_libri,
                    metric_name="wer", device=device, dtype=dtype, max_samples=min(cfg.eval_decode_samples, 25),
                )
                ev["libri_val_wer"] = round(wer_l, 4)
                samples_dump["libri_val"] = ex_l
                print(f"  [EVAL] LibriSpeech val WER = {wer_l * 100:.2f}%", flush=True)

            if cfg.stage == "2" and val_zh_qa:
                qa_loss, ex_qa = evaluate_qa_split(
                    rwkv_model, adapter, tokenizer, val_zh_qa, device=device, dtype=dtype, max_gen_samples=6
                )
                ev["zh_qa_val_loss"] = round(qa_loss, 4)
                samples_dump["zh_qa"] = ex_qa
                print(f"  [EVAL] ZH Spoken QA val_loss = {qa_loss:.4f}", flush=True)
                for ex in ex_qa[:4]:
                    print(
                        f"    Q(audio): {ex['audio_question_gt']}\n"
                        f"    REF     : {ex['ref_answer'][:80]}\n"
                        f"    RWKV-7  : {ex['pred_reply'][:120]}",
                        flush=True,
                    )

            if cfg.stage == "2" and val_en_qa:
                en_loss, ex_en = evaluate_qa_split(
                    rwkv_model, adapter, tokenizer, val_en_qa, device=device, dtype=dtype, max_gen_samples=3
                )
                ev["en_qa_val_loss"] = round(en_loss, 4)
                samples_dump["en_qa"] = ex_en
                print(f"  [EVAL] EN Spoken QA val_loss = {en_loss:.4f}", flush=True)

            if cfg.stage == "2" and cfg.multiturn_prob > 0.0 and val_zh_qa:
                mt_loss, ex_mt = evaluate_multiturn_qa_split(
                    rwkv_model, adapter, tokenizer, val_zh_qa, val_en_qa, device=device, dtype=dtype
                )
                ev["mt_qa_val_loss"] = round(mt_loss, 4)
                samples_dump["multiturn_qa"] = ex_mt
                print(f"  [EVAL] 3-Turn Continuous Audio QA val_loss = {mt_loss:.4f}", flush=True)
                for grp in ex_mt[:1]:
                    for t_ex in grp["turns"]:
                        print(
                            f"    [MT T{t_ex['turn']}] Q: {t_ex['audio_question_gt']} -> {t_ex['pred_reply'][:90]}",
                            flush=True,
                        )

            if cfg.stage == "2" and val_ctx_mt and cfg.ctx_multiturn_ratio > 0.0:
                ctx_loss, ex_ctx = evaluate_ctx_multiturn_split(
                    rwkv_model, adapter, tokenizer, val_ctx_mt, device=device, dtype=dtype
                )
                ev["ctx_mt_val_loss"] = round(ctx_loss, 4)
                samples_dump["ctx_multiturn"] = ex_ctx
                print(f"  [EVAL] Contextual Multi-Turn (Recall/Math/Correction) val_loss = {ctx_loss:.4f}", flush=True)
                for ex_d in ex_ctx[:3]:
                    print(f"    [{ex_d['category']}]", flush=True)
                    for tx in ex_d["turns"]:
                        print(f"      T{tx['turn']} U: {tx['user_gt']} -> A: {tx['pred_reply'][:90]}", flush=True)

            history.append(ev)
            (out_path / "eval_samples.json").write_text(
                json.dumps(samples_dump, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (out_path / "progress_history.json").write_text(
                json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            # Pick primary selection metric
            if cfg.stage == "1":
                score = ev.get("aishell_test_cer", ev.get("wenet_val_cer", step_loss))
            elif "ctx_mt_val_loss" in ev and "zh_qa_val_loss" in ev:
                mt_part = ev.get("mt_qa_val_loss", ev["zh_qa_val_loss"])
                score = 0.45 * ev["ctx_mt_val_loss"] + 0.30 * ev["zh_qa_val_loss"] + 0.25 * mt_part
            elif "mt_qa_val_loss" in ev and "zh_qa_val_loss" in ev:
                score = 0.5 * ev["zh_qa_val_loss"] + 0.5 * ev["mt_qa_val_loss"]
            else:
                score = ev.get("zh_qa_val_loss", step_loss)
            if score < best_metric:
                best_metric = score
                save_bundle(out_path / "best", step, ev)
                print(f"  [BEST] Saved new best bundle (score={score:.4f}) -> {out_path / 'best'}", flush=True)
                _sync_live_to_hf(f"step={step} best={score:.4f}")
            else:
                _sync_live_to_hf(f"step={step} eval={score:.4f}")

        if step % cfg.save_every_steps == 0 and step != cfg.total_steps:
            save_bundle(out_path / f"step_{step:05d}", step, {"step": step, "train_loss": round(step_loss, 4)})

    final_metrics = history[-1] if history else {"step": cfg.total_steps}
    save_bundle(out_path / "final", cfg.total_steps, final_metrics)
    cfg_dump = asdict(cfg)
    cfg_dump["hf_token"] = "***" if cfg_dump.get("hf_token") else ""
    summary = {
        "config": cfg_dump,
        "best_metric": round(best_metric, 4),
        "final_metrics": final_metrics,
        "history": history,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
