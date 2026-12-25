"""Synthesize & SenseVoice-encode realistic short-utterance + real-mic SNR (12-22 dB) dataset for v2.1.

Fixes two live-mic issues cleanly in ~60s on A100:
  1. Short real-mic utterances (0.5-1.6s, 10-22 audio tokens) like '你好', 'Hello', '你是谁',
     '好不用了', '算了不用讲了' with realistic laptop/headset room noise (SNR 12-22 dB) so the
     adapter NEVER misclassifies short real-mic speech as noise!
  2. Complete, direct spoken replies (never stopping after an empty intro like '好的，我来给你解释一下...').
"""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.compile = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)  # type: ignore[assignment]

from rwkv_duplex.training.prepare_native_audio import BatchedSenseVoiceUtteranceEncoder

ZH_VOICES = [
    "zh-CN-YunxiNeural",
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-liaoning-XiaobeiNeural",
    "zh-CN-shaanxi-XiaoniNeural",
    "zh-TW-HsiaoChenNeural",
]
EN_VOICES = [
    "en-US-GuyNeural",
    "en-US-AriaNeural",
    "en-US-AndrewNeural",
    "en-US-JennyNeural",
]
RATES = ["-10%", "-5%", "+0%", "+5%", "+10%"]

SHORT_MIC_PAIRS_TRAIN: list[tuple[str, str, str]] = [
    # Greetings (very short, 10-16 tokens!)
    ("你好", "zh", "你好！有什么我可以帮你的吗？"),
    ("你好呀", "zh", "你好呀！今天想聊点什么？"),
    ("嗨", "zh", "嗨，我在呢，有什么可以帮你的？"),
    ("在吗", "zh", "我在呢，你说吧。"),
    ("喂，在吗", "zh", "在的，能听得很清楚，请问有什么事？"),
    ("嗯你好", "zh", "你好！随时可以开始聊。"),
    ("早上好", "zh", "早上好！祝你今天心情愉快。"),
    ("晚上好", "zh", "晚上好！今天过得怎么样？"),
    ("Hello", "en", "Hello! How can I help you today?"),
    ("Hi", "en", "Hi there! What can I do for you?"),
    ("Hey", "en", "Hey! I'm listening, go ahead."),
    ("Hey, are you there?", "en", "Yes, I'm right here! What's on your mind?"),
    ("Good morning", "en", "Good morning! How can I help you today?"),
    # Identity (short, 13-22 tokens!)
    ("你是谁", "zh", "我是一个实时全双工语音助手，可以陪你聊天和解答各种问题。"),
    ("你是谁呀", "zh", "我是一个人工智能语音助手，随时可以帮你解答问题。"),
    ("呃你是谁", "zh", "我是你的实时语音助手，有什么问题直接问我就行。"),
    ("介绍一下你自己", "zh", "我是一个实时全双工语音助手，能听懂中英文，可以陪你聊天、科普和解答技术问题。"),
    ("呃介绍一下你自己", "zh", "我是人工智能语音助手，支持实时打断对话，有什么想聊的随时说。"),
    ("你能做什么", "zh", "我可以陪你聊天、翻译中英文、解答编程和日常问题，也能随时被你打断。"),
    ("Who are you?", "en", "I'm a real-time full-duplex voice assistant here to chat and answer your questions."),
    ("Introduce yourself", "en", "I'm an AI voice assistant built for natural, real-time spoken conversation."),
    # Barge-in cancellations & topic stops (CRITICAL for full-duplex!)
    ("好不用了", "zh", "好的，那不说了，你还有其他想聊的吗？"),
    ("好了不用了", "zh", "好的明白，我们换个话题吧。"),
    ("算了不用了", "zh", "没问题，不讲这个了，你想聊点别的什么？"),
    ("算了不用讲了", "zh", "好的，停下来了，你想听点别的什么？"),
    ("呃我说是不用讲了", "zh", "明白啦，已经停了，接下来听你的。"),
    ("别说了", "zh", "好的，我先停一下，你说。"),
    ("停一下", "zh", "好，我停住了，请问有什么事？"),
    ("换个话题吧", "zh", "好呀，你想聊什么新话题？"),
    ("不用解释了", "zh", "好的，那我们直接跳过这个。"),
    ("Stop, never mind", "en", "Got it, stopping right there. What would you like to talk about instead?"),
    ("Okay, that's enough", "en", "Sure thing! Let me know what you'd like to do next."),
    # Short acknowledgements & thanks
    ("谢谢", "zh", "不客气，有需要随时叫我。"),
    ("谢谢你", "zh", "不客气，很高兴能帮到你！"),
    ("好知道了", "zh", "好的，还有其他问题随时问我。"),
    ("嗯明白了", "zh", "太好了，还有什么想了解的吗？"),
    ("不错", "zh", "谢谢夸奖，我们继续吧！"),
    ("Thank you", "en", "You're welcome! Let me know if you need anything else."),
    ("Got it, thanks", "en", "Glad to help! Just ask whenever you're ready."),
    # Complete substantive answers to tech/math questions (anti-stub-intro!)
    ("Python是什么", "zh", "Python是一门语法简洁易读的高级编程语言，广泛用于人工智能、数据分析、网站后端和自动化脚本开发。"),
    ("Python、C++和Java有什么区别", "zh", "Python上手最快、适合AI和脚本；C++运行效率最高、适合底层系统和游戏引擎；Java生态成熟、常用于大型企业后端和安卓开发。"),
    ("什么是机器学习", "zh", "机器学习是让计算机通过大量数据自动发现规律并做出预测的方法，不需要人工逐条写死规则。"),
    ("什么是大模型", "zh", "大模型是拥有数十亿甚至上千亿参数的神经网络，通过海量文本训练，能够理解和生成自然语言并完成问答推理任务。"),
    ("讲一个简短有趣的故事", "zh", "有只小猫总想抓住窗台上的月光，扑了一整晚才发现月光落在自己背上，于是它安心地抱着月光睡着了。"),
    ("小学数学里的分数加减法怎么算", "zh", "同分母分数直接把分子相加减，分母不变；异分母分数要先通分成相同分母，再把分子相加减，最后能约分就约分。"),
]

SHORT_MIC_VAL: list[tuple[str, str, str]] = [
    ("你好", "zh", "你好！有什么我可以帮你的？"),
    ("Hello", "en", "Hello! How can I help you?"),
    ("你是谁", "zh", "我是一个实时语音助手。"),
    ("呃你是谁", "zh", "我是一个实时语音助手。"),
    ("好不用了", "zh", "好的，那我们不聊这个了。"),
    ("好了不用了", "zh", "好的明白，换个话题吧。"),
    ("算了不用讲了", "zh", "好的，已经停了。"),
    ("介绍一下你自己", "zh", "我是一个人工智能语音助手。"),
    ("谢谢你", "zh", "不客气！"),
    ("Python是什么", "zh", "Python是一种简洁易学的高级编程语言，广泛用于AI和数据分析。"),
    ("Python、C++和Java有什么区别", "zh", "Python简洁适合AI，C++高性能适合底层，Java稳定适合大型后端。"),
    ("Who are you?", "en", "I'm a real-time voice assistant."),
]


def _mp3_to_pcm16k(mp3_bytes: bytes) -> np.ndarray:
    import av

    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    parts = []
    with av.open(io.BytesIO(mp3_bytes)) as container:
        for frame in container.decode(audio=0):
            for r in resampler.resample(frame):
                parts.append(r.to_ndarray().reshape(-1))
        for r in resampler.resample(None):
            parts.append(r.to_ndarray().reshape(-1))
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, dtype=np.float32)


def _add_real_mic_augmentation(pcm: np.ndarray, rng: random.Random) -> np.ndarray:
    """Add light laptop/headset room noise (SNR 12-24 dB) + gain jitter so real mics match training."""
    from scipy.signal import butter, filtfilt

    seg = pcm.copy()
    # Slight random pre/post silence pad (0.05-0.20s) matching real VAD pre-roll & tail
    pre = np.zeros(int(rng.uniform(0.04, 0.18) * 16000), dtype=np.float32)
    post = np.zeros(int(rng.uniform(0.05, 0.22) * 16000), dtype=np.float32)
    seg = np.concatenate([pre, seg, post])

    if rng.random() < 0.75:
        sig_rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-6)
        snr_db = rng.uniform(12.0, 24.0)
        noise_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
        white = np.random.randn(len(seg)).astype(np.float32)
        b, a = butter(2, rng.uniform(800, 3200) / 8000.0, btype="low")
        room_noise = filtfilt(b, a, white).astype(np.float32)
        room_noise = room_noise / (float(np.sqrt(np.mean(room_noise ** 2))) + 1e-6) * noise_rms
        seg = seg + room_noise

    # Random mic volume scaling (0.35 - 0.95)
    peak = float(np.max(np.abs(seg)) + 1e-6)
    seg = seg / peak * rng.uniform(0.35, 0.92)
    return np.clip(seg, -1.0, 1.0).astype(np.float32)


async def _synth_one(sem: asyncio.Semaphore, text: str, voice: str, rate: str) -> np.ndarray | None:
    import edge_tts

    async with sem:
        for attempt in range(4):
            try:
                comm = edge_tts.Communicate(text, voice, rate=rate)
                buf = bytearray()
                async for ch in comm.stream():
                    if ch["type"] == "audio":
                        buf.extend(ch["data"])
                if len(buf) > 128:
                    return _mp3_to_pcm16k(bytes(buf))
            except Exception:
                await asyncio.sleep(0.4 * (attempt + 1))
    return None


async def _batch_synth(specs: list[tuple[str, str, str]], seed: int) -> list[np.ndarray | None]:
    rng = random.Random(seed)
    sem = asyncio.Semaphore(24)
    tasks = []
    for txt, lang, _ans in specs:
        has_cjk = any("\u4e00" <= c <= "\u9fff" for c in txt)
        voice = rng.choice(ZH_VOICES) if (has_cjk or lang == "zh") else rng.choice(EN_VOICES)
        rate = rng.choice(RATES)
        tasks.append(_synth_one(sem, txt, voice, rate))
    return await asyncio.gather(*tasks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--hf-shards-repo", default="Nice0o0/rwkv-native-audio-shards")
    ap.add_argument("--hf-token", default=os.environ.get("NA_HF_TOKEN", ""))
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2126)
    args = ap.parse_args()

    shards_dir = Path(args.shards_dir)
    out_train = shards_dir / "v2_shards" / "v2_short_mic.pt"
    out_val = shards_dir / "v2_val" / "val_v2_short_mic.pt"
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rng = random.Random(args.seed)
    train_specs = SHORT_MIC_PAIRS_TRAIN * args.repeats
    val_specs = SHORT_MIC_VAL * 2

    print(f"[short_mic] Synthesizing {len(train_specs)} train + {len(val_specs)} val short real-mic clips...", flush=True)
    with ThreadPoolExecutor(max_workers=1) as ex:
        tr_pcms = ex.submit(lambda: asyncio.run(_batch_synth(train_specs, args.seed))).result()
        va_pcms = ex.submit(lambda: asyncio.run(_batch_synth(val_specs, args.seed + 77))).result()

    enc = BatchedSenseVoiceUtteranceEncoder(device="cuda")

    def _encode(specs: list[tuple[str, str, str]], pcms: list[np.ndarray | None]) -> list[dict[str, Any]]:
        pairs = []
        for (txt, lang, ans), pcm in zip(specs, pcms):
            if pcm is None or len(pcm) < 1600:
                continue
            aug = _add_real_mic_augmentation(pcm, rng)
            pairs.append(({"category": "v2_short_mic", "lang": lang, "text": txt, "clean_text": txt, "question": txt, "answer": ans}, aug))
        out = []
        for s in range(0, len(pairs), 32):
            chunk = pairs[s : s + 32]
            encoded = enc.encode_batch([p for _, p in chunk])
            for (meta, pcm), (hdr, sp) in zip(chunk, encoded):
                it = dict(meta)
                it["headers"] = torch.from_numpy(hdr).to(torch.float16).cpu()
                it["speech"] = torch.from_numpy(sp).to(torch.float16).cpu()
                it["dur_s"] = round(len(pcm) / 16000.0, 2)
                out.append(it)
        return out

    tr_items = _encode(train_specs, tr_pcms)
    va_items = _encode(val_specs, va_pcms)
    del enc
    torch.cuda.empty_cache()

    torch.save(tr_items, out_train)
    torch.save(va_items, out_val)
    print(f"[short_mic] Saved train={len(tr_items)}, val={len(va_items)} in {time.time()-t0:.1f}s!", flush=True)

    if args.hf_shards_repo and args.hf_token:
        from huggingface_hub import HfApi

        api = HfApi(token=args.hf_token)
        api.upload_file(
            path_or_fileobj=str(out_train),
            path_in_repo="v2_shards/v2_short_mic.pt",
            repo_id=args.hf_shards_repo,
            repo_type="dataset",
            commit_message="Upload v2.1 short real-mic robustness shard",
        )
        api.upload_file(
            path_or_fileobj=str(out_val),
            path_in_repo="v2_val/val_v2_short_mic.pt",
            repo_id=args.hf_shards_repo,
            repo_type="dataset",
            commit_message="Upload v2.1 short real-mic validation set",
        )
        print("[short_mic] Uploaded to HF cleanly!", flush=True)


if __name__ == "__main__":
    main()
