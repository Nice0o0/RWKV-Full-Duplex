"""Synthesize & SenseVoice-encode 2-turn barge-in topic-pivot dialogues for v2.1.1 (~40s on L4).

Fixes the reflexive '抱歉刚才算错了，' / '抱歉，我刚才说的是：' habit after barge-in cancellations:
  - Turn 1: User asks Topic A -> Assistant starts answering Topic A and is mid-sentence interrupted
            (`mask_loss=True`, truncated cleanly at a comma).
  - Turn 2: User barges in with realistic negation/cancellation + NEW Topic B (with 12-24 dB laptop
            room noise + VAD pre/post pad) -> Assistant IMMEDIATELY drops Topic A and answers Topic B
            directly with ZERO apology!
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
from rwkv_duplex.training.prepare_short_mic_v21 import (
    EN_VOICES,
    RATES,
    ZH_VOICES,
    _add_real_mic_augmentation,
    _mp3_to_pcm16k,
)

# (t1_user, t1_asst_truncated, t2_user_barge_in_pivot, t2_asst_direct_no_apology, lang)
TOPIC_PIVOT_TRAIN: list[tuple[str, str, str, str, str]] = [
    (
        "1乘2乘3乘4等于多少",
        "1乘2等于2，",
        "不用算了，你跟我说一下2乘3乘6等于多少",
        "2乘3等于6，再乘6等于36。",
        "zh",
    ),
    (
        "给我算一下5乘5等于多少",
        "5乘5等于25，",
        "不用不用说这个了，我们讲一下小学数学的分数加减吧",
        "好的，分数加减法需要先找分母的最小公倍数通分，再把分子相加减，比如2/3加1/4等于11/12。",
        "zh",
    ),
    (
        "你给我说一下什么是Python",
        "Python是一种用于编写程序的高级编程语言，",
        "好了不用讲了，你给我说一下小学数学都有啥",
        "小学数学主要包括加减乘除四则运算、分数小数、基础几何图形和简单应用题。",
        "zh",
    ),
    (
        "小学数学都有什么内容",
        "小学数学包括基本的算术运算、",
        "行我知道了，给我讲个故事吧",
        "好的，从前有只小刺猬总怕扎到朋友，后来它给每根刺套上小果子，反而成了森林里最受欢迎的分享达人。",
        "zh",
    ),
    (
        "给我讲一个火星猫的故事吧",
        "从前有只小猫，它总是喜欢在夜晚出去探险，",
        "算了不用讲了，你给我讲一个冷笑话吧",
        "为什么程序员总分不清万圣节和圣诞节？因为八进制的31等于十进制的25！",
        "zh",
    ),
    (
        "地球和太阳系的关系是什么",
        "地球和太阳系是由恒星、",
        "哎不用讲了，你跟我说一下什么是矿泉水",
        "矿泉水是从地下深层自然涌出或钻井采集的天然饮用水，里面含有一定量的天然矿物质和微量元素。",
        "zh",
    ),
    (
        "纯净水和凉白开有什么区别",
        "纯净水是指经过深度净化过滤处理后，",
        "算了不想听了，那C++和Java有什么区别",
        "C++运行效率极高、擅长底层系统和游戏引擎；Java跨平台生态完善，常用于大型企业后端和安卓开发。",
        "zh",
    ),
    (
        "介绍一下什么是化学",
        "化学是研究物质组成、结构及其变化规律的科学，",
        "不想听了，你给我说说生物是啥吧",
        "生物是研究生命现象和生物活动规律的自然科学，涵盖细胞、遗传、生态和进化等领域。",
        "zh",
    ),
    (
        "生物是研究什么的",
        "生物是研究生命的科学，",
        "行不用讲这个了，那物理是啥",
        "物理是研究物质运动规律、能量转换以及自然界基本相互作用的科学。",
        "zh",
    ),
    (
        "讲一下英语口语怎么练习",
        "练习英语口语最重要的是每天开口跟读，",
        "啊我不想听了不想听了，你给我说一下Java是什么",
        "Java是一门跨平台的面向对象编程语言，以稳定性和丰富生态著称，广泛用于服务端后端开发。",
        "zh",
    ),
    (
        "介绍一下什么是火箭",
        "火箭是依靠喷射工质产生反作用力推进的飞行器，",
        "行行行不用讲了，你给我说一下Transformer架构是什么",
        "Transformer是一种基于自注意力机制的深度学习神经网络架构，能并行处理序列并高效捕捉长距离依赖。",
        "zh",
    ),
    (
        "介绍一下Transformer架构",
        "Transformer是一种基于自注意力机制的神经网络模型，",
        "行不用讲了，你跟我说一下RWKV是什么",
        "RWKV是一种结合了循环神经网络线性推理复杂度与Transformer并行训练优势的新型大语言模型架构。",
        "zh",
    ),
    (
        "给我讲一个长长的故事",
        "从前有一个小镇上住着一个聪明的女孩，",
        "啊不用讲了，那C++是什么",
        "C++是一种支持面向对象与泛型编程的高性能编程语言，广泛用于操作系统、数据库和游戏引擎开发。",
        "zh",
    ),
    (
        "怎么把本地代码上传到GitHub",
        "首先打开终端进入项目目录，",
        "不用说这个了，你给我讲一下OpenAI是什么公司",
        "OpenAI是一家专注于人工智能和大语言模型研发的美国科技公司，推出了GPT系列模型。",
        "zh",
    ),
    (
        "介绍一下牛顿",
        "牛顿是英国著名的物理学家和数学家，",
        "不用介绍了，5乘6乘3等于多少",
        "5乘6等于30，再乘3等于90。",
        "zh",
    ),
    (
        "中国的首都是哪里",
        "中国的首都是北京，它有着悠久的",
        "行知道了，那日本的首都是哪里",
        "日本的首都是东京。",
        "zh",
    ),
    (
        "一年有几个季节",
        "一年有春夏秋冬四个季节，",
        "换个话题吧，讲一下什么是深度学习",
        "深度学习是机器学习的一个分支，利用多层神经网络自动从数据中提取特征并完成识别和生成任务。",
        "zh",
    ),
    (
        "为什么天空是蓝色的",
        "因为太阳光中的短波蓝光更容易被大气分子散射，",
        "算了别说这个了，帮我把深度学习翻译成英文",
        "深度学习的英文是 Deep learning。",
        "zh",
    ),
    (
        "讲一下怎么打开任务管理器",
        "在Windows电脑上可以按Ctrl加Shift加Esc快捷键，",
        "不用讲了，你给我随便讲个笑话吧",
        "为什么数学书总是很忧郁？因为它有太多解不开的题！",
        "zh",
    ),
    (
        "介绍一下什么是人工智能",
        "人工智能是让计算机模拟人类感知、推理和决策的技术，",
        "先不用说那个，你给我说说Python是什么",
        "Python是一门语法简洁、生态丰富的编程语言，非常适合人工智能、数据分析和快速脚本开发。",
        "zh",
    ),
    (
        "给我算一下3乘4乘5等于多少",
        "3乘4等于12，",
        "不是，别算那个了，直接告诉我7乘8等于几",
        "7乘8等于56。",
        "zh",
    ),
    (
        "给我讲个科幻故事",
        "在公元两千三百年，人类在火星上建起了第一座温室，",
        "别道歉也别讲故事了，直接告诉我月亮为什么会发光",
        "月亮本身不会发光，我们看到的月光是月球表面反射的太阳光。",
        "zh",
    ),
    (
        "Python、C++和Java有什么区别",
        "这三种语言都是主流编程语言，",
        "算了太长了，你用一句话说一下GitHub是干嘛的",
        "GitHub是一个基于Git的代码托管和开源协作平台，开发者用来管理版本和共享项目。",
        "zh",
    ),
    (
        "介绍下太阳系八大行星",
        "太阳系八大行星从内到外依次是水星、金星、",
        "停一下停一下，直接告诉我太阳系最大的行星是哪颗",
        "太阳系最大的行星是木星。",
        "zh",
    ),
    # English barge-in topic pivots
    (
        "What is 2 times 3 times 4?",
        "2 times 3 is 6,",
        "Never mind, tell me what 6 times 7 is.",
        "6 times 7 is 42.",
        "en",
    ),
    (
        "Tell me a short story about a cat.",
        "Once upon a time there was a curious little cat,",
        "Stop talking about that, explain what Python is.",
        "Python is a high-level programming language known for clean syntax and widespread use in AI and data science.",
        "en",
    ),
    (
        "How do I push code to GitHub?",
        "First open your terminal and run git add,",
        "Skip that, what is Transformer architecture?",
        "Transformer is a neural network architecture built on self-attention that processes sequences in parallel.",
        "en",
    ),
    (
        "Explain how photosynthesis works.",
        "Photosynthesis is the process plants use to convert sunlight,",
        "Forget that, tell me a quick joke.",
        "Why do programmers prefer dark mode? Because light attracts bugs!",
        "en",
    ),
]

TOPIC_PIVOT_VAL: list[tuple[str, str, str, str, str]] = [
    (
        "1乘2乘3乘4等于多少",
        "1乘2等于2，",
        "不用算了，你跟我说一下2乘3乘6等于多少",
        "2乘3等于6，再乘6等于36。",
        "zh",
    ),
    (
        "5乘5等于多少",
        "5乘5等于25，",
        "不用不用说这个了，我们讲一下小学数学的分数加减吧",
        "异分母分数加减要先通分找最小公倍数，再把分子相加减。",
        "zh",
    ),
    (
        "给我讲一个故事",
        "从前有个小男孩，",
        "行了不用讲了，那C++是什么",
        "C++是一种高性能的面向对象编程语言。",
        "zh",
    ),
    (
        "介绍一下地球和太阳系",
        "地球和太阳系是由恒星、",
        "哎不用讲了，矿泉水是什么",
        "矿泉水是来自地下深层、含有天然矿物质的饮用水。",
        "zh",
    ),
    (
        "讲一下英语口语练习方法",
        "练习英语口语可以每天跟读，",
        "啊不想听了，给我讲一个笑话",
        "为什么程序员总穿深色衣服？因为他们喜欢暗黑模式！",
        "zh",
    ),
    (
        "介绍一下化学是什么",
        "化学是研究物质组成的科学，",
        "算了换个话题，Transformer架构是什么",
        "Transformer是基于自注意力机制的深度学习神经网络架构。",
        "zh",
    ),
    (
        "告诉我怎么打开任务管理器",
        "可以按下Ctrl加Shift加Esc，",
        "不用讲这个了，OpenAI是什么公司",
        "OpenAI是一家专注人工智能与大语言模型研发的科技公司。",
        "zh",
    ),
    (
        "What is 4 times 5 times 6?",
        "4 times 5 is 20,",
        "Never mind, what is 8 times 9?",
        "8 times 9 is 72.",
        "en",
    ),
]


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


async def _synth_pairs(specs: list[tuple[str, str, str, str, str]], seed: int) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
    rng = random.Random(seed)
    sem = asyncio.Semaphore(24)

    async def _one(sp: tuple[str, str, str, str, str]) -> tuple[np.ndarray | None, np.ndarray | None]:
        t1_u, _t1_a, t2_u, _t2_a, lang = sp
        v = rng.choice(ZH_VOICES) if lang == "zh" else rng.choice(EN_VOICES)
        r1 = rng.choice(RATES)
        r2 = rng.choice(RATES)
        p1, p2 = await asyncio.gather(_synth_one(sem, t1_u, v, r1), _synth_one(sem, t2_u, v, r2))
        return p1, p2

    return await asyncio.gather(*[_one(sp) for sp in specs])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--hf-shards-repo", default="Nice0o0/rwkv-native-audio-shards")
    ap.add_argument("--hf-token", default=os.environ.get("NA_HF_TOKEN", ""))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2116)
    args = ap.parse_args()

    shards_dir = Path(args.shards_dir)
    out_train = shards_dir / "v2_shards" / "v2_topic_pivot.pt"
    out_val = shards_dir / "v2_val" / "val_v2_topic_pivot.pt"
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rng = random.Random(args.seed)
    tr_specs = TOPIC_PIVOT_TRAIN * args.repeats
    va_specs = TOPIC_PIVOT_VAL * 2
    print(f"[topic_pivot] Synthesizing {len(tr_specs)} train + {len(va_specs)} val 2-turn barge-in pivot dialogues...", flush=True)

    with ThreadPoolExecutor(max_workers=1) as ex:
        tr_pcms = ex.submit(lambda: asyncio.run(_synth_pairs(tr_specs, args.seed))).result()
        va_pcms = ex.submit(lambda: asyncio.run(_synth_pairs(va_specs, args.seed + 99))).result()

    enc = BatchedSenseVoiceUtteranceEncoder(device="cuda")

    def _encode_dlgs(
        specs: list[tuple[str, str, str, str, str]],
        pcms: list[tuple[np.ndarray | None, np.ndarray | None]],
    ) -> list[dict[str, Any]]:
        flat_pcms: list[np.ndarray] = []
        valid_meta: list[tuple[str, str, str, str, str]] = []
        for sp, (p1, p2) in zip(specs, pcms):
            if p1 is None or p2 is None or len(p1) < 1600 or len(p2) < 1600:
                continue
            flat_pcms.append(_add_real_mic_augmentation(p1, rng))
            flat_pcms.append(_add_real_mic_augmentation(p2, rng))
            valid_meta.append(sp)

        enc_all: list[tuple[np.ndarray, np.ndarray]] = []
        for s in range(0, len(flat_pcms), 32):
            enc_all.extend(enc.encode_batch(flat_pcms[s : s + 32]))

        dlgs: list[dict[str, Any]] = []
        for i, (t1_u, t1_a, t2_u, t2_a, lang) in enumerate(valid_meta):
            h1, s1 = enc_all[2 * i]
            h2, s2 = enc_all[2 * i + 1]
            dlgs.append(
                {
                    "category": "v2_topic_pivot",
                    "turns": [
                        {
                            "lang": lang,
                            "text": t1_u,
                            "clean_text": t1_u,
                            "answer": t1_a,
                            "mask_loss": True,
                            "headers": torch.from_numpy(h1).to(torch.float16).cpu(),
                            "speech": torch.from_numpy(s1).to(torch.float16).cpu(),
                        },
                        {
                            "lang": lang,
                            "text": t2_u,
                            "clean_text": t2_u,
                            "answer": t2_a,
                            "mask_loss": False,
                            "headers": torch.from_numpy(h2).to(torch.float16).cpu(),
                            "speech": torch.from_numpy(s2).to(torch.float16).cpu(),
                        },
                    ],
                }
            )
        return dlgs

    tr_dlgs = _encode_dlgs(tr_specs, tr_pcms)
    va_dlgs = _encode_dlgs(va_specs, va_pcms)
    del enc
    torch.cuda.empty_cache()

    torch.save(tr_dlgs, out_train)
    torch.save(va_dlgs, out_val)
    print(f"[topic_pivot] Saved train={len(tr_dlgs)}, val={len(va_dlgs)} dialogues in {time.time()-t0:.1f}s!", flush=True)

    if args.hf_shards_repo and args.hf_token:
        from huggingface_hub import HfApi

        api = HfApi(token=args.hf_token)
        api.upload_file(
            path_or_fileobj=str(out_train),
            path_in_repo="v2_shards/v2_topic_pivot.pt",
            repo_id=args.hf_shards_repo,
            repo_type="dataset",
            commit_message="Upload v2.1.1 2-turn barge-in topic-pivot shard",
        )
        api.upload_file(
            path_or_fileobj=str(out_val),
            path_in_repo="v2_val/val_v2_topic_pivot.pt",
            repo_id=args.hf_shards_repo,
            repo_type="dataset",
            commit_message="Upload v2.1.1 2-turn barge-in topic-pivot validation set",
        )
        print("[topic_pivot] Uploaded to HF cleanly!", flush=True)


if __name__ == "__main__":
    main()
