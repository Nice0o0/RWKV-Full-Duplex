"""Targeted Contextual Multi-Turn Audio Dataset Builder (Recall + Correction + Arithmetic + Follow-Up).

Generates ~4,600 train + 120 held-out validation truly context-dependent 3-4 turn spoken dialogues
encoded with exact SenseVoiceSmall 4-prompt (`prompt_4_auto`) FP16 features matching C++20 runtime:
  1. `ctx_recall`     (~1,600): Real human Turn-1 audio (from AISHELL/Wenet/Libri/S2 shards) +
                                synthesized multi-voice Turn-2 recall ("我刚才在说什么", "不是是我刚才在说什么",
                                "What did I just say?") + Turn-3 assistant-recall / topic switch.
  2. `ctx_math`       (~1,200): Spoken ZH & EN arithmetic (chained multiplication `1×2×3×4=24`,
                                order-of-ops `3+5×2=13`, basic `+-×÷`) + stateful multi-turn math
                                follow-ups ("那再乘以2呢？", "再加上5呢？", "What if you multiply that by 3?").
  3. `ctx_correction` (~1,200): Deliberate wrong assistant Turn-1 (loss masked!) -> user audio correction
                                ("不对，是1乘2乘3乘4", "我说的是乘不是加", "No, I meant multiplication")
                                -> immediate self-correction + optional stateful Turn-3 continuation.
  4. `ctx_followup`   (~600)  : Clean QA Turn-1 -> referential clarification / repeat / concise summary ->
                                clean Turn-3 topic switch.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import io
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rwkv_duplex.training.prepare_native_audio import (
    BatchedSenseVoiceUtteranceEncoder,
    _hf_sync_shards,
)

ZH_VOICES = [
    "zh-CN-YunxiNeural",
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-liaoning-XiaobeiNeural",
]
EN_VOICES = [
    "en-US-GuyNeural",
    "en-US-AriaNeural",
    "en-US-AndrewNeural",
    "en-US-JennyNeural",
]

ZH_USER_RECALL_PROMPTS = [
    "我刚才在说什么？",
    "不是，是我刚才在说什么？",
    "我上一句话说了什么？",
    "你记得我刚刚说了什么吗？",
    "我刚才问了什么问题？",
    "重复一下我刚才说的话。",
    "我说什么来着？",
    "不是，我刚才说的是什么内容？",
    "帮我复述一下我上一句说的话。",
    "我刚刚说的是哪句话？",
    "你听清我刚才说什么了吗？",
    "我说的是什么，你再说一遍。",
]
ZH_ASST_RECALL_PROMPTS = [
    "那你刚才在说什么？",
    "你刚才回答了什么？",
    "你上一句说了什么？",
    "把你刚才说的话再重复一遍。",
    "你刚刚告诉我的是什么？",
]
EN_USER_RECALL_PROMPTS = [
    "What did I just say?",
    "No, what was I just talking about?",
    "What did I just ask you?",
    "Can you repeat what I just said?",
    "What was my previous question?",
]
EN_ASST_RECALL_PROMPTS = [
    "What did you just say?",
    "Can you repeat your last answer?",
    "What were you just talking about?",
]

ZH_NEUTRAL_ACKS = [
    "好的，我听到了。",
    "明白了，请继续说。",
    "嗯，我记住了。",
    "收到，接着说吧。",
]
EN_NEUTRAL_ACKS = [
    "Got it, I heard you.",
    "Okay, please go ahead.",
    "Understood, I am listening.",
]

ZH_DIGITS = {
    0: "零", 1: "一", 2: "二", 3: "三", 4: "四",
    5: "五", 6: "六", 7: "七", 8: "八", 9: "九",
    10: "十", 11: "十一", 12: "十二", 15: "十五", 20: "二十",
}


def _zh_num(n: int) -> str:
    if n in ZH_DIGITS:
        return ZH_DIGITS[n]
    if 10 < n < 20:
        return "十" + ZH_DIGITS[n - 10]
    if 20 <= n < 100:
        t, u = divmod(n, 10)
        return ZH_DIGITS[t] + "十" + (ZH_DIGITS[u] if u else "")
    return str(n)


def _first_sentence(text: str) -> str:
    s = str(text or "").strip()
    for sep in ("。", "！", "？", ".", "!", "?"):
        idx = s.find(sep)
        if 4 <= idx <= 90:
            return s[: idx + 1]
    return s[:70].strip()


# Curated entity-correction facts: (q_zh, wrong_ans_zh, corr_prompt_zh, right_ans_zh)
ENTITY_CORRECTIONS_ZH = [
    ("中国的首都是哪里？", "中国的首都是上海。", "不对，中国的首都是北京吧？", "抱歉，刚才说错了，中国的首都是北京。"),
    ("中国的首都是哪里？", "法国的首都是巴黎。", "不是，我问的是中国的首都。", "不好意思，听岔了，中国的首都是北京。"),
    ("日本的首都是哪里？", "日本的首都是大阪。", "不对，应该是东京才对。", "抱歉，刚才说错了，日本的首都是东京。"),
    ("日本的首都是哪里？", "中国的首都是北京。", "不是，我问的是日本的首都，不是中国。", "不好意思，听错了，日本的首都是东京。"),
    ("法国的首都是哪里？", "英国的首都是伦敦。", "不是，我问的是法国的首都。", "抱歉，听错了，法国的首都是巴黎。"),
    ("一年有几个季节？", "一年有三个季节。", "不对，一年有四个季节吧？", "对不起，说错了，一年有春、夏、秋、冬四个季节。"),
    ("一周有几天？", "一周有五天。", "不对，一周是七天。", "抱歉，说错了，一周有七天。"),
    ("太阳系最大的行星是哪颗？", "太阳系最大的行星是火星。", "不对，应该是木星吧？", "对不起，刚才答错了，太阳系最大的行星是木星。"),
    ("水的化学式是什么？", "水的化学式是二氧化碳。", "不对，水是H2O。", "抱歉，说错了，水的化学式是H2O。"),
    ("冰变成水叫什么现象？", "叫凝固。", "不对，那是融化吧？", "不好意思，说反了，冰变成水叫融化。"),
    ("地球绕着什么转？", "地球绕着月亮转。", "不对，地球是绕着太阳转的。", "抱歉，刚才说错了，地球是绕着太阳公转的。"),
    ("人体最大的器官是什么？", "是心脏。", "不对，皮肤才是最大的器官。", "不好意思，答错了，人体最大的器官是皮肤。"),
]
ENTITY_CORRECTIONS_EN = [
    ("What is the capital of Japan?", "The capital of Japan is Osaka.", "No, the capital of Japan is Tokyo.", "Sorry about that, my mistake. The capital of Japan is Tokyo."),
    ("What is the capital of France?", "The capital of England is London.", "No, I asked about France, not England.", "Sorry, I misheard. The capital of France is Paris."),
    ("What is the largest planet in our solar system?", "The largest planet is Mars.", "No, that's wrong, isn't it Jupiter?", "My apologies, you're right. The largest planet in our solar system is Jupiter."),
    ("How many days are in a week?", "There are five days in a week.", "No, there are seven days in a week.", "Sorry, I misspoke. There are seven days in a week."),
    ("What is the chemical formula for water?", "It is CO2.", "No, water is H2O.", "Sorry about that, water is indeed H2O."),
]


async def _synth_edge_tts_pcm(text: str, voice: str, sem: asyncio.Semaphore) -> np.ndarray | None:
    import av
    import edge_tts

    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text, voice)
                mp3 = bytearray()
                async for ch in comm.stream():
                    if ch["type"] == "audio":
                        mp3.extend(ch["data"])
                if not mp3:
                    continue
                container = av.open(io.BytesIO(bytes(mp3)))
                resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=16000)
                parts = []
                for frame in container.decode(audio=0):
                    for rf in resampler.resample(frame):
                        parts.append(rf.to_ndarray().reshape(-1))
                for rf in resampler.resample(None):
                    parts.append(rf.to_ndarray().reshape(-1))
                if not parts:
                    continue
                pcm = np.concatenate(parts).astype(np.float32)
                if pcm.size >= 4000 and np.isfinite(pcm).all():
                    return np.ascontiguousarray(pcm, dtype=np.float32)
            except Exception:
                await asyncio.sleep(0.4 * (attempt + 1))
    return None


async def _batch_synthesize_all(tasks: list[tuple[str, str, str]], concurrency: int = 20) -> dict[str, np.ndarray]:
    """Synthesize `(key, text, voice)` tuples in parallel -> `key -> 16kHz float32 PCM`."""
    sem = asyncio.Semaphore(concurrency)
    results: dict[str, np.ndarray] = {}
    t0 = time.time()
    done_cnt = 0
    total = len(tasks)

    async def _worker(key: str, text: str, voice: str) -> None:
        nonlocal done_cnt
        pcm = await _synth_edge_tts_pcm(text, voice, sem)
        if pcm is not None:
            results[key] = pcm
        done_cnt += 1
        if done_cnt % 250 == 0 or done_cnt == total:
            rate = done_cnt / max(time.time() - t0, 1e-3)
            print(f"[ctx_tts] {done_cnt}/{total} synthesized ({len(results)} ok, {rate:.1f}/s)", flush=True)

    await asyncio.gather(*(_worker(k, t, v) for k, t, v in tasks))
    return results


def _encode_pcm_dict(
    encoder: BatchedSenseVoiceUtteranceEncoder,
    pcm_map: dict[str, np.ndarray],
    batch_size: int = 64,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    keys = sorted(pcm_map.keys(), key=lambda k: len(pcm_map[k]))
    encoded: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    t0 = time.time()
    for start in range(0, len(keys), batch_size):
        sub_keys = keys[start : start + batch_size]
        wavs = [pcm_map[k] for k in sub_keys]
        pairs = encoder.encode_batch(wavs)
        for k, (h, s) in zip(sub_keys, pairs):
            encoded[k] = (torch.from_numpy(h), torch.from_numpy(s))
    print(f"[ctx_enc] Encoded {len(encoded)} clips via SenseVoiceSmall GPU in {time.time() - t0:.1f}s", flush=True)
    return encoded


def _load_real_items(shards_dir: Path, pattern: str, max_shards: int, rng: random.Random) -> list[dict[str, Any]]:
    paths = sorted(glob.glob(str(shards_dir / pattern)))
    if not paths:
        return []
    rng.shuffle(paths)
    out: list[dict[str, Any]] = []
    for sp in paths[:max_shards]:
        out.extend(torch.load(sp, map_location="cpu", weights_only=False))
    rng.shuffle(out)
    return out


def prepare_contextual_multiturn_shards(
    shards_dir: str | Path,
    *,
    device: str = "cuda",
    seed: int = 202612,
    hf_repo_id: str = "",
    hf_token: str = "",
) -> dict[str, Any]:
    shards_path = Path(shards_dir)
    val_dir = shards_path / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # -------------------------------------------------------------------------
    # 1. Plan all unique TTS clips (~1,900 clips across 10 diverse ZH+EN voices)
    # -------------------------------------------------------------------------
    tts_plan: list[tuple[str, str, str]] = []  # (key, spoken_text, voice)
    meta: dict[str, dict[str, Any]] = {}

    def add_clip(key: str, spoken_text: str, lang: str, extra: dict[str, Any]) -> None:
        voice = rng.choice(ZH_VOICES if lang == "zh" else EN_VOICES)
        tts_plan.append((key, spoken_text, voice))
        meta[key] = {"spoken": spoken_text, "lang": lang, **extra}

    # 1A. Recall prompts (multiple voice variations per prompt, separate train/val pools)
    for i, p in enumerate(ZH_USER_RECALL_PROMPTS):
        for v_idx in range(4):
            add_clip(f"rec_u_zh_{i}_{v_idx}", p, "zh", {"prompt": p, "split": "val" if v_idx == 3 else "train"})
    for i, p in enumerate(ZH_ASST_RECALL_PROMPTS):
        for v_idx in range(4):
            add_clip(f"rec_a_zh_{i}_{v_idx}", p, "zh", {"prompt": p, "split": "val" if v_idx == 3 else "train"})
    for i, p in enumerate(EN_USER_RECALL_PROMPTS):
        for v_idx in range(3):
            add_clip(f"rec_u_en_{i}_{v_idx}", p, "en", {"prompt": p, "split": "val" if v_idx == 2 else "train"})
    for i, p in enumerate(EN_ASST_RECALL_PROMPTS):
        for v_idx in range(3):
            add_clip(f"rec_a_en_{i}_{v_idx}", p, "en", {"prompt": p, "split": "val" if v_idx == 2 else "train"})

    # 1B. Generic math follow-ups ("那再乘以k呢？", "再加上k呢？", "减掉k呢？")
    zh_fu_ops: list[tuple[str, str, int]] = []
    for k in (2, 3, 4, 5, 6, 8, 10):
        for tmpl in (f"那再乘以{_zh_num(k)}呢？", f"再乘{_zh_num(k)}等于多少？"):
            zh_fu_ops.append((tmpl, "mul", k))
        for tmpl in (f"再加上{_zh_num(k)}呢？", f"再加{_zh_num(k)}等于几？"):
            zh_fu_ops.append((tmpl, "add", k))
        for tmpl in (f"减去{_zh_num(k)}呢？", f"再减{_zh_num(k)}等于多少？"):
            zh_fu_ops.append((tmpl, "sub", k))
    for k in (2, 3, 4, 5):
        zh_fu_ops.append((f"除以{_zh_num(k)}等于多少？", "div", k))
    for idx, (txt, op, k) in enumerate(zh_fu_ops):
        for v_idx in range(2):
            add_clip(f"mfu_zh_{idx}_{v_idx}", txt, "zh", {"op": op, "k": k, "text": txt})

    en_fu_ops: list[tuple[str, str, int]] = []
    for k in (2, 3, 4, 5, 10):
        en_fu_ops.append((f"What if you multiply that by {k}?", "mul", k))
        en_fu_ops.append((f"Now add {k} to that.", "add", k))
        en_fu_ops.append((f"Now subtract {k}.", "sub", k))
    for idx, (txt, op, k) in enumerate(en_fu_ops):
        add_clip(f"mfu_en_{idx}", txt, "en", {"op": op, "k": k, "text": txt})

    # 1C. Generic correction prompts ("不对，我说的是乘不是加", "你算错了，再算一遍")
    zh_gen_mul_corr = [
        "不对，我说的是乘不是加。",
        "不是加法，是乘法，重新算一下。",
        "你算成加法了，应该是乘法。",
        "错了，我说的是乘，不是加。",
        "不对吧，你再仔细算一遍。",
        "算错了，重新算一下。",
    ]
    for i, p in enumerate(zh_gen_mul_corr):
        for v_idx in range(4):
            add_clip(f"gcorr_zh_{i}_{v_idx}", p, "zh", {"prompt": p})
    en_gen_mul_corr = [
        "No, I said multiplication, not addition.",
        "That's wrong, I meant times, not plus.",
        "No, you added them. Please multiply instead.",
        "That's not right, try calculating again.",
    ]
    for i, p in enumerate(en_gen_mul_corr):
        for v_idx in range(3):
            add_clip(f"gcorr_en_{i}_{v_idx}", p, "en", {"prompt": p})

    # 1D. Clarification / follow-up prompts
    zh_clarify = [
        ("没听清，能再说一遍吗？", "repeat"),
        ("刚才没听清，再重复一遍。", "repeat"),
        ("能用一句话简短总结一下吗？", "short"),
        ("说得太长了，简短一点说。", "short"),
    ]
    for i, (p, kind) in enumerate(zh_clarify):
        for v_idx in range(3):
            add_clip(f"clar_zh_{i}_{v_idx}", p, "zh", {"prompt": p, "kind": kind})
    en_clarify = [
        ("Sorry, I missed that, can you say it again?", "repeat"),
        ("Can you summarize that in one short sentence?", "short"),
    ]
    for i, (p, kind) in enumerate(en_clarify):
        for v_idx in range(2):
            add_clip(f"clar_en_{i}_{v_idx}", p, "en", {"prompt": p, "kind": kind})

    # 1E. Concrete spoken math questions (ZH & EN): chained mul, order-of-ops, basic ops + explicit corrections!
    math_specs: list[dict[str, Any]] = []

    # (i) Chained 4-factor multiplication (including exact 1x2x3x4 and diverse combos!)
    chain4_tuples = [
        (1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 4, 5), (2, 2, 3, 4), (1, 3, 2, 4),
        (2, 3, 2, 5), (1, 2, 2, 3), (2, 2, 2, 2), (2, 2, 2, 3), (1, 2, 5, 3),
        (1, 4, 2, 3), (2, 3, 4, 5), (1, 2, 3, 6), (2, 2, 5, 3), (1, 5, 2, 4),
        (3, 2, 2, 4), (1, 3, 3, 2), (2, 1, 3, 4), (1, 2, 3, 4), (1, 2, 3, 4),  # extra voice diversity on 1x2x3x4
    ]
    for idx, (a, b, c, d) in enumerate(chain4_tuples):
        ab = a * b
        abc = ab * c
        ans = abc * d
        wrong_sum = a + b + c + d
        q_spoken = rng.choice([
            f"{_zh_num(a)}乘{_zh_num(b)}乘{_zh_num(c)}乘{_zh_num(d)}等于多少？",
            f"请问{_zh_num(a)}乘以{_zh_num(b)}乘以{_zh_num(c)}乘以{_zh_num(d)}等于几？",
            f"呃{_zh_num(a)}乘{_zh_num(b)}乘{_zh_num(c)}乘{_zh_num(d)}等于多少？",
        ])
        corr_spoken = rng.choice([
            f"不是，是{_zh_num(a)}乘{_zh_num(b)}乘{_zh_num(c)}乘{_zh_num(d)}。",
            f"是{_zh_num(a)}乘{_zh_num(b)}乘{_zh_num(c)}乘{_zh_num(d)}，不是加。",
        ])
        ans_zh = f"{a}乘{b}等于{ab}，再乘{c}等于{abc}，再乘{d}等于{ans}，所以结果是{ans}。"
        wrong_zh = f"{a} + {b} + {c} + {d} = {wrong_sum}"
        corr_ans_zh = f"抱歉，刚才算成加法了。{a}乘{b}等于{ab}，再乘{c}等于{abc}，再乘{d}等于{ans}，正确答案是{ans}。"
        is_val = (idx in (16, 17))
        k_q = f"m4_zh_q_{idx}"
        k_c = f"m4_zh_c_{idx}"
        add_clip(k_q, q_spoken, "zh", {"split": "val" if is_val else "train"})
        add_clip(k_c, corr_spoken, "zh", {"split": "val" if is_val else "train"})
        math_specs.append({
            "kind": "chain4", "lang": "zh", "q_key": k_q, "c_key": k_c,
            "q_txt": q_spoken, "ans": ans_zh, "val_num": ans,
            "wrong_ans": wrong_zh, "corr_ans": corr_ans_zh, "split": "val" if is_val else "train",
        })

    # (ii) Chained 3-factor multiplication (ZH + EN)
    for idx in range(110):
        a, b, c = rng.randint(1, 6), rng.randint(2, 6), rng.randint(2, 6)
        ab, ans, wsum = a * b, a * b * c, a + b + c
        is_val = idx >= 100
        if idx < 85 or (100 <= idx < 107):
            q_spoken = rng.choice([
                f"{_zh_num(a)}乘{_zh_num(b)}乘{_zh_num(c)}等于多少？",
                f"{_zh_num(a)}乘以{_zh_num(b)}再乘以{_zh_num(c)}等于几？",
            ])
            corr_spoken = f"是{_zh_num(a)}乘{_zh_num(b)}乘{_zh_num(c)}。"
            ans_s = f"{a}乘{b}等于{ab}，再乘{c}等于{ans}。"
            wrong_s = f"{a} + {b} + {c} = {wsum}"
            corr_ans = f"抱歉，刚才算成加法了。{a}乘{b}等于{ab}，再乘{c}等于{ans}。"
            lang = "zh"
        else:
            q_spoken = f"What is {a} times {b} times {c}?"
            corr_spoken = f"No, it is {a} times {b} times {c}."
            ans_s = f"{a} times {b} is {ab}, and {ab} times {c} is {ans}."
            wrong_s = f"{a} + {b} + {c} = {wsum}."
            corr_ans = f"Sorry about that, {a} times {b} is {ab}, times {c} gives {ans}."
            lang = "en"
        k_q = f"m3_{lang}_q_{idx}"
        k_c = f"m3_{lang}_c_{idx}"
        add_clip(k_q, q_spoken, lang, {"split": "val" if is_val else "train"})
        if idx % 2 == 0 or is_val:
            add_clip(k_c, corr_spoken, lang, {"split": "val" if is_val else "train"})
        else:
            k_c = ""
        math_specs.append({
            "kind": "chain3", "lang": lang, "q_key": k_q, "c_key": k_c,
            "q_txt": q_spoken, "ans": ans_s, "val_num": ans,
            "wrong_ans": wrong_s, "corr_ans": corr_ans, "split": "val" if is_val else "train",
        })

    # (iii) Order of operations: a + b * c and a * b + c (ZH + EN)
    for idx in range(110):
        a, b, c = rng.randint(1, 12), rng.randint(2, 9), rng.randint(2, 9)
        is_val = idx >= 100
        mode_op = idx % 2  # 0: a + b*c, 1: a*b + c
        if idx < 85 or (100 <= idx < 107):
            lang = "zh"
            if mode_op == 0:
                prod = b * c
                ans = a + prod
                wrong_val = (a + b) * c
                q_spoken = f"{_zh_num(a)}加{_zh_num(b)}乘以{_zh_num(c)}等于多少？"
                ans_s = f"先算乘法，{b}乘{c}等于{prod}，再加{a}等于{ans}。"
                wrong_s = f"结果是{wrong_val}。"
                corr_ans = f"抱歉，应该先算乘法再算加法。{b}乘{c}等于{prod}，加上{a}等于{ans}。"
            else:
                prod = a * b
                ans = prod + c
                wrong_val = a * (b + c)
                q_spoken = f"{_zh_num(a)}乘以{_zh_num(b)}加{_zh_num(c)}等于几？"
                ans_s = f"先算{a}乘{b}等于{prod}，再加上{c}等于{ans}。"
                wrong_s = f"结果是{wrong_val}。"
                corr_ans = f"抱歉算错了，先算{a}乘{b}等于{prod}，加{c}等于{ans}。"
        else:
            lang = "en"
            prod = b * c
            ans = a + prod
            wrong_val = (a + b) * c
            q_spoken = f"What is {a} plus {b} times {c}?"
            ans_s = f"First multiply {b} by {c} to get {prod}, then add {a} to get {ans}."
            wrong_s = f"That equals {wrong_val}."
            corr_ans = f"Sorry, following order of operations, {b} times {c} is {prod}, plus {a} equals {ans}."
        k_q = f"moop_{lang}_q_{idx}"
        add_clip(k_q, q_spoken, lang, {"split": "val" if is_val else "train"})
        math_specs.append({
            "kind": "oop", "lang": lang, "q_key": k_q, "c_key": "",
            "q_txt": q_spoken, "ans": ans_s, "val_num": ans,
            "wrong_ans": wrong_s, "corr_ans": corr_ans, "split": "val" if is_val else "train",
        })

    # (iv) Crisp 2-operand +, -, *, / (ZH + EN, incl. 2x2, 3x4, 7x8, 12/3...)
    for idx in range(180):
        is_val = idx >= 165
        op = ("mul", "mul", "add", "sub", "div")[idx % 5]
        lang = "zh" if (idx < 140 or (165 <= idx < 175)) else "en"
        if op == "mul":
            a, b = rng.randint(1, 12), rng.randint(1, 12)
            ans, wval = a * b, a + b
            q_spoken = (f"{_zh_num(a)}乘{_zh_num(b)}等于几？" if idx % 2 == 0 else f"{_zh_num(a)}乘以{_zh_num(b)}等于多少？") if lang == "zh" else f"What is {a} times {b}?"
            ans_s = f"{a}乘以{b}等于{ans}。" if lang == "zh" else f"{a} times {b} is {ans}."
            wrong_s = f"{a}加{b}等于{wval}。" if lang == "zh" else f"{a} plus {b} is {wval}."
            corr_ans = f"抱歉，刚才算成加法了，{a}乘以{b}等于{ans}。" if lang == "zh" else f"Sorry, {a} times {b} equals {ans}."
        elif op == "add":
            a, b = rng.randint(2, 45), rng.randint(2, 45)
            ans, wval = a + b, a + b + rng.choice([-2, 2, 10])
            q_spoken = f"{_zh_num(a)}加{_zh_num(b)}等于多少？" if lang == "zh" else f"What is {a} plus {b}?"
            ans_s = f"{a}加{b}等于{ans}。" if lang == "zh" else f"{a} plus {b} is {ans}."
            wrong_s = f"等于{wval}。" if lang == "zh" else f"It is {wval}."
            corr_ans = f"抱歉算错了，{a}加{b}等于{ans}。" if lang == "zh" else f"Sorry, {a} plus {b} is actually {ans}."
        elif op == "sub":
            b = rng.randint(2, 30)
            ans = rng.randint(1, 40)
            a = ans + b
            wval = ans + rng.choice([-1, 1, 2])
            q_spoken = f"{_zh_num(a)}减{_zh_num(b)}等于几？" if lang == "zh" else f"What is {a} minus {b}?"
            ans_s = f"{a}减{b}等于{ans}。" if lang == "zh" else f"{a} minus {b} is {ans}."
            wrong_s = f"等于{wval}。" if lang == "zh" else f"It is {wval}."
            corr_ans = f"抱歉算错了，{a}减{b}等于{ans}。" if lang == "zh" else f"Sorry, {a} minus {b} is {ans}."
        else:
            b = rng.randint(2, 9)
            ans = rng.randint(2, 12)
            a = b * ans
            wval = ans + 1
            q_spoken = f"{_zh_num(a)}除以{_zh_num(b)}等于多少？" if lang == "zh" else f"What is {a} divided by {b}?"
            ans_s = f"{a}除以{b}等于{ans}。" if lang == "zh" else f"{a} divided by {b} is {ans}."
            wrong_s = f"等于{wval}。" if lang == "zh" else f"It is {wval}."
            corr_ans = f"抱歉算错了，{a}除以{b}等于{ans}。" if lang == "zh" else f"Sorry, {a} divided by {b} is {ans}."
        k_q = f"m2_{op}_{lang}_{idx}"
        add_clip(k_q, q_spoken, lang, {"split": "val" if is_val else "train"})
        math_specs.append({
            "kind": f"basic_{op}", "lang": lang, "q_key": k_q, "c_key": "",
            "q_txt": q_spoken, "ans": ans_s, "val_num": ans,
            "wrong_ans": wrong_s, "corr_ans": corr_ans, "split": "val" if is_val else "train",
        })

    # 1F. Entity correction clips (3 voices per fact!)
    ent_specs: list[dict[str, Any]] = []
    for idx, (q, wa, cp, ra) in enumerate(ENTITY_CORRECTIONS_ZH):
        for v_idx in range(3):
            kq, kc = f"ent_zh_q_{idx}_{v_idx}", f"ent_zh_c_{idx}_{v_idx}"
            sp = "val" if (idx >= 10 and v_idx == 2) else "train"
            add_clip(kq, q, "zh", {"split": sp})
            add_clip(kc, cp, "zh", {"split": sp})
            ent_specs.append({"lang": "zh", "q_key": kq, "c_key": kc, "q_txt": q, "wrong_ans": wa, "corr_txt": cp, "corr_ans": ra, "split": sp})
    for idx, (q, wa, cp, ra) in enumerate(ENTITY_CORRECTIONS_EN):
        for v_idx in range(3):
            kq, kc = f"ent_en_q_{idx}_{v_idx}", f"ent_en_c_{idx}_{v_idx}"
            sp = "val" if (idx >= 4 and v_idx == 2) else "train"
            add_clip(kq, q, "en", {"split": sp})
            add_clip(kc, cp, "en", {"split": sp})
            ent_specs.append({"lang": "en", "q_key": kq, "c_key": kc, "q_txt": q, "wrong_ans": wa, "corr_txt": cp, "corr_ans": ra, "split": sp})

    print(f"[ctx_prep] Synthesizing {len(tts_plan)} unique diverse multi-voice audio clips...", flush=True)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _ex:
        pcm_map = _ex.submit(asyncio.run, _batch_synthesize_all(tts_plan, concurrency=24)).result()
    encoder = BatchedSenseVoiceUtteranceEncoder(device=device)
    enc_map = _encode_pcm_dict(encoder, pcm_map, batch_size=64)
    del pcm_map

    def clip_turn(key: str, text: str, answer: str, mask_loss: bool = False) -> dict[str, Any] | None:
        if key not in enc_map:
            return None
        h, s = enc_map[key]
        return {"headers": h, "speech": s, "text": text, "answer": answer, "mask_loss": mask_loss}

    def real_turn(it: dict[str, Any], answer: str, mask_loss: bool = False) -> dict[str, Any]:
        return {
            "headers": it["headers"],
            "speech": it["speech"],
            "text": str(it["text"]),
            "answer": answer,
            "mask_loss": mask_loss,
        }

    # -------------------------------------------------------------------------
    # 2. Load real human voice shards for Turn-1 grounding (disjoint train vs val!)
    # -------------------------------------------------------------------------
    tr_aishell = _load_real_items(shards_path, "s1_aishell_shard_*.pt", 8, rng)
    tr_wenet = _load_real_items(shards_path, "s1_wenet_shard_*.pt", 6, rng)
    tr_libri = _load_real_items(shards_path, "s1_libri_shard_*.pt", 4, rng)
    tr_zh_qa = _load_real_items(shards_path, "s2_zh_qa_shard_*.pt", 8, rng)
    tr_en_qa = _load_real_items(shards_path, "s2_en_qa_shard_*.pt", 4, rng)

    va_aishell = torch.load(str(val_dir / "val_aishell_test.pt"), map_location="cpu", weights_only=False)
    va_libri = torch.load(str(val_dir / "val_libri.pt"), map_location="cpu", weights_only=False)
    va_zh_qa = torch.load(str(val_dir / "val_zh_qa.pt"), map_location="cpu", weights_only=False)
    va_en_qa = torch.load(str(val_dir / "val_en_qa.pt"), map_location="cpu", weights_only=False)

    def keys_matching(prefix: str, split: str | None = None) -> list[str]:
        out = []
        for k in enc_map:
            if k.startswith(prefix):
                if split is None or meta[k].get("split", "train") == split:
                    out.append(k)
        return out

    # -------------------------------------------------------------------------
    # 3. Assemble 4,600 train + 120 val contextual 3-4 turn dialogues
    # -------------------------------------------------------------------------
    def build_split(split: str, n_recall: int, n_math: int, n_corr: int, n_fup: int) -> list[dict[str, Any]]:
        dialogues: list[dict[str, Any]] = []
        zh_real_asr = (tr_aishell + tr_wenet) if split == "train" else va_aishell
        en_real_asr = tr_libri if split == "train" else va_libri
        zh_real_qa = tr_zh_qa if split == "train" else va_zh_qa
        en_real_qa = tr_en_qa if split == "train" else va_en_qa

        rec_u_zh = keys_matching("rec_u_zh_", split) or keys_matching("rec_u_zh_")
        rec_a_zh = keys_matching("rec_a_zh_", split) or keys_matching("rec_a_zh_")
        rec_u_en = keys_matching("rec_u_en_", split) or keys_matching("rec_u_en_")
        rec_a_en = keys_matching("rec_a_en_", split) or keys_matching("rec_a_en_")
        mfu_zh_keys = keys_matching("mfu_zh_")
        mfu_en_keys = keys_matching("mfu_en_")
        gcorr_zh_keys = keys_matching("gcorr_zh_")
        gcorr_en_keys = keys_matching("gcorr_en_")
        clar_zh_keys = keys_matching("clar_zh_")
        clar_en_keys = keys_matching("clar_en_")

        sp_math = [m for m in math_specs if m["split"] == split and m["q_key"] in enc_map]
        sp_ent = [e for e in ent_specs if e["split"] == split and e["q_key"] in enc_map and e["c_key"] in enc_map]

        # --- Category 1: Real-Voice Cross-Turn Recall ---
        for i in range(n_recall):
            is_en = (i % 5 == 4)
            if not is_en:
                use_qa = (i % 2 == 0) and bool(zh_real_qa)
                src = rng.choice(zh_real_qa if use_qa else zh_real_asr)
                t1_txt = str(src["text"]).strip()
                if use_qa and rng.random() < 0.55:
                    t1_ans = str(src["answer"]).strip()
                    t1_mask = False
                else:
                    # Neutral ack forces RWKV to remember Turn-1 AUDIO, not Turn-1 text!
                    t1_ans = rng.choice(ZH_NEUTRAL_ACKS)
                    t1_mask = True
                rk = rng.choice(rec_u_zh)
                t2_ans = rng.choice([
                    f"你刚才说的是：{t1_txt}。",
                    f"你上一句话说的是“{t1_txt}”。",
                    f"我记得，你刚才说的是：{t1_txt}。",
                ])
                turns = [real_turn(src, t1_ans, mask_loss=t1_mask), clip_turn(rk, meta[rk]["prompt"], t2_ans)]
                if rng.random() < 0.5 and rec_a_zh:
                    ak = rng.choice(rec_a_zh)
                    prev_a = _first_sentence(t1_ans if not t1_mask else t2_ans)
                    turns.append(clip_turn(ak, meta[ak]["prompt"], f"我刚才说的是：{prev_a}"))
                elif zh_real_qa:
                    nxt = rng.choice(zh_real_qa)
                    turns.append(real_turn(nxt, str(nxt["answer"]).strip()))
            else:
                use_qa = (i % 2 == 0) and bool(en_real_qa)
                src = rng.choice(en_real_qa if use_qa else en_real_asr)
                t1_txt = str(src["text"]).strip()
                if use_qa and rng.random() < 0.55:
                    t1_ans = str(src["answer"]).strip()
                    t1_mask = False
                else:
                    t1_ans = rng.choice(EN_NEUTRAL_ACKS)
                    t1_mask = True
                rk = rng.choice(rec_u_en)
                t2_ans = f"You just said: {t1_txt}."
                turns = [real_turn(src, t1_ans, mask_loss=t1_mask), clip_turn(rk, meta[rk]["prompt"], t2_ans)]
                if rng.random() < 0.5 and rec_a_en:
                    ak = rng.choice(rec_a_en)
                    prev_a = _first_sentence(t1_ans if not t1_mask else t2_ans)
                    turns.append(clip_turn(ak, meta[ak]["prompt"], f"I just said: {prev_a}"))
            if all(t is not None for t in turns):
                dialogues.append({"turns": turns, "category": "ctx_recall", "lang": "en" if is_en else "zh"})

        # --- Category 2: Spoken Arithmetic + Stateful Multi-Turn Math ---
        for i in range(n_math):
            ms = rng.choice(sp_math)
            lang = ms["lang"]
            t1 = clip_turn(ms["q_key"], ms["q_txt"], ms["ans"])
            if t1 is None:
                continue
            turns = [t1]
            cur_val = int(ms["val_num"])
            # Add 1-2 stateful follow-up arithmetic operations ("那再乘以2呢？", "再加上5呢？")
            fu_pool = mfu_zh_keys if lang == "zh" else mfu_en_keys
            n_fu = rng.choice([1, 2])
            for _ in range(n_fu):
                fk = rng.choice(fu_pool)
                op, k = meta[fk]["op"], int(meta[fk]["k"])
                if op == "div" and (cur_val == 0 or cur_val % k != 0):
                    op = "mul"
                    cand_mul = [x for x in fu_pool if meta[x]["op"] == "mul"]
                    fk = rng.choice(cand_mul)
                    k = int(meta[fk]["k"])
                if op == "mul":
                    nxt_val = cur_val * k
                    ans_fu = f"{cur_val}乘以{k}等于{nxt_val}。" if lang == "zh" else f"{cur_val} times {k} is {nxt_val}."
                elif op == "add":
                    nxt_val = cur_val + k
                    ans_fu = f"{cur_val}加{k}等于{nxt_val}。" if lang == "zh" else f"{cur_val} plus {k} is {nxt_val}."
                elif op == "sub":
                    nxt_val = cur_val - k
                    ans_fu = f"{cur_val}减{k}等于{nxt_val}。" if lang == "zh" else f"{cur_val} minus {k} is {nxt_val}."
                else:
                    nxt_val = cur_val // k
                    ans_fu = f"{cur_val}除以{k}等于{nxt_val}。" if lang == "zh" else f"{cur_val} divided by {k} is {nxt_val}."
                t_fu = clip_turn(fk, meta[fk]["text"], ans_fu)
                if t_fu is not None:
                    turns.append(t_fu)
                    cur_val = nxt_val
            # Optionally append a 2nd independent math question to ensure zero penalty/topic lock!
            if len(turns) < 3:
                ms2 = rng.choice(sp_math)
                t_extra = clip_turn(ms2["q_key"], ms2["q_txt"], ms2["ans"])
                if t_extra is not None:
                    turns.append(t_extra)
            dialogues.append({"turns": turns, "category": "ctx_math", "lang": lang})

        # --- Category 3: User Correction & Override (mask_loss=True on Turn-1 deliberate error!) ---
        for i in range(n_corr):
            if i % 4 == 3 and sp_ent:
                es = rng.choice(sp_ent)
                t1 = clip_turn(es["q_key"], es["q_txt"], es["wrong_ans"], mask_loss=True)
                t2 = clip_turn(es["c_key"], es["corr_txt"], es["corr_ans"], mask_loss=False)
                turns = [t1, t2]
                # Turn 3: fresh follow-up math or QA
                ms_after = rng.choice(sp_math)
                t3 = clip_turn(ms_after["q_key"], ms_after["q_txt"], ms_after["ans"])
                if t3 is not None:
                    turns.append(t3)
                if all(t is not None for t in turns):
                    dialogues.append({"turns": turns, "category": "ctx_correction", "lang": es["lang"]})
            else:
                ms = rng.choice(sp_math)
                lang = ms["lang"]
                t1 = clip_turn(ms["q_key"], ms["q_txt"], ms["wrong_ans"], mask_loss=True)
                if ms["c_key"] and ms["c_key"] in enc_map and rng.random() < 0.65:
                    ck = ms["c_key"]
                    c_txt = meta[ck]["spoken"]
                else:
                    ck = rng.choice(gcorr_zh_keys if lang == "zh" else gcorr_en_keys)
                    c_txt = meta[ck]["prompt"]
                t2 = clip_turn(ck, c_txt, ms["corr_ans"], mask_loss=False)
                turns = [t1, t2]
                # Turn 3: stateful math follow-up from the CORRECTED answer!
                fu_pool = [x for x in (mfu_zh_keys if lang == "zh" else mfu_en_keys) if meta[x]["op"] in ("mul", "add")]
                fk = rng.choice(fu_pool)
                cur_val = int(ms["val_num"])
                k = int(meta[fk]["k"])
                if meta[fk]["op"] == "mul":
                    nv = cur_val * k
                    a3 = f"{cur_val}乘以{k}等于{nv}。" if lang == "zh" else f"{cur_val} times {k} is {nv}."
                else:
                    nv = cur_val + k
                    a3 = f"{cur_val}加{k}等于{nv}。" if lang == "zh" else f"{cur_val} plus {k} is {nv}."
                t3 = clip_turn(fk, meta[fk]["text"], a3)
                if t3 is not None:
                    turns.append(t3)
                if all(t is not None for t in turns):
                    dialogues.append({"turns": turns, "category": "ctx_correction", "lang": lang})

        # --- Category 4: Contextual Clarification / Repeat / Concise Summary ---
        for i in range(n_fup):
            is_en = (i % 4 == 3)
            qa_src = en_real_qa if is_en else zh_real_qa
            if not qa_src:
                continue
            s1 = rng.choice(qa_src)
            ans1 = str(s1["answer"]).strip()
            ck = rng.choice(clar_en_keys if is_en else clar_zh_keys)
            kind = meta[ck]["kind"]
            if kind == "short":
                ans2 = _first_sentence(ans1)
            else:
                ans2 = (f"好的，我再说一遍：{ans1}" if not is_en else f"Sure, let me repeat that: {ans1}")
            turns = [real_turn(s1, ans1), clip_turn(ck, meta[ck]["prompt"], ans2)]
            if len(qa_src) > 1:
                s3 = rng.choice(qa_src)
                turns.append(real_turn(s3, str(s3["answer"]).strip()))
            if all(t is not None for t in turns):
                dialogues.append({"turns": turns, "category": "ctx_followup", "lang": "en" if is_en else "zh"})

        rng.shuffle(dialogues)
        return dialogues

    train_dlgs = build_split("train", n_recall=1600, n_math=1200, n_corr=1200, n_fup=600)
    val_dlgs = build_split("val", n_recall=40, n_math=30, n_corr=30, n_fup=20)

    # Save into compact shards (1,600 dialogues/shard)
    shard_size = 1600
    saved_shards: list[str] = []
    for idx, start in enumerate(range(0, len(train_dlgs), shard_size)):
        sub = train_dlgs[start : start + shard_size]
        fn = f"s3_ctx_multiturn_shard_{idx:04d}.pt"
        torch.save(sub, str(shards_path / fn))
        saved_shards.append(fn)
    torch.save(val_dlgs, str(val_dir / "val_ctx_multiturn.pt"))

    manifest = {
        "train_dialogues": len(train_dlgs),
        "val_dialogues": len(val_dlgs),
        "unique_tts_clips_encoded": len(enc_map),
        "shards": saved_shards,
        "categories_train": {
            cat: sum(1 for d in train_dlgs if d["category"] == cat)
            for cat in ("ctx_recall", "ctx_math", "ctx_correction", "ctx_followup")
        },
    }
    (shards_path / "manifest_ctx_multiturn.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[ctx_prep] DONE! {json.dumps(manifest, ensure_ascii=False)}", flush=True)

    if hf_repo_id and hf_token:
        _hf_sync_shards(
            shards_path,
            hf_repo_id,
            hf_token,
            ["s3_ctx_multiturn_shard_*.pt", "val/val_ctx_multiturn.pt", "manifest_ctx_multiturn.json"],
            f"Add contextual multi-turn shards ({len(train_dlgs)} train / {len(val_dlgs)} val)",
        )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build targeted contextual multi-turn audio shards")
    p.add_argument("--shards-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--hf-repo-id", type=str, default="")
    p.add_argument("--hf-token", type=str, default="")
    args = p.parse_args()
    prepare_contextual_multiturn_shards(
        args.shards_dir, device=args.device, hf_repo_id=args.hf_repo_id, hf_token=args.hf_token
    )


if __name__ == "__main__":
    main()
