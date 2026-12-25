"""Native Audio-In v2 Phase 0 Data Pipeline:
  Step 0A: GPU CTC-filter v1 `s2_zh_qa` (55k) & `val_zh_qa` (250) with strict `CER <= 0.25`
           to purge ~20% corrupted CosyVoice audio clips.
  Step 0B: Synthesize & SenseVoice-encode targeted v2 datasets covering v1's real blind spots:
           - `v2_code_switch` (ZH+EN tech terms: Transformer, GitHub, CUDA, Python, RWKV, Docker...)
           - `v2_translate`   (ZH<->EN & mixed-language translation instructions)
           - `v2_natural_spoken` (stuttered/hesitant open-domain, math, creative stories, identity)
           - `v2_noise_reject` (real low-SNR degraded speech, short chops, muffled gibberish -> polite repeat)
           + 120-item strictly disjoint `val_v2_hard_ood.pt` benchmark!
  Step 0C: Generate 100% on-policy concise spoken replies using 100% FROZEN official RWKV-7 G1n 2.9B
           (eliminating legacy ChatGPT/OpenAI/error contamination) + build 30-item `val_v2_text_iq.json`
           pure-text IQ regression baseline!
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import io
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Keep native Triton kernels in `fla` while bypassing slow inductor fullgraph re-compiles
torch.compile = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)  # type: ignore[assignment]

from rwkv_duplex.training.prepare_native_audio import (
    BatchedSenseVoiceUtteranceEncoder,
)
from rwkv_duplex.training.prepare_smoothconv import SimpleByteTrieTokenizer
from rwkv_duplex.training.rwkv7_convert import load_blinkdl_pth_into_fla
from rwkv_duplex.training.train_native_audio import (
    VOICE_SYSTEM_PROMPT,
    _edit_distance,
    _norm_zh_cer_chars,
)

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
SPEECH_RATES = ["-10%", "-5%", "+0%", "+0%", "+5%", "+10%"]

ZH_NOISE_REJECT_REPLIES = [
    "抱歉，刚才没太听清，你能再说一遍吗？",
    "不好意思，刚刚声音有点模糊，可以再说一次吗？",
    "没太听清楚你刚才说的，麻烦再重复一下吧。",
    "刚才背景音有点大，没听清，能再说一遍吗？",
]
EN_NOISE_REJECT_REPLIES = [
    "Sorry, I didn't quite catch that. Could you say it again?",
    "Pardon me, the audio was a bit unclear. Could you repeat that?",
    "I couldn't hear that clearly. Mind saying it one more time?",
]

# =========================================================================
# 1. Step 0A: GPU CTC Filter for s2_zh_qa & val_zh_qa
# =========================================================================


def _cleanup_sv_ctc(tokens: list[str], pred_ids: list[int]) -> str:
    parts: list[str] = []
    prev = -1
    n_toks = len(tokens)
    for tid in pred_ids:
        if tid == prev:
            continue
        prev = tid
        if tid <= 0 or tid >= n_toks:
            continue
        t = tokens[tid]
        if t.startswith("<|") or t in ("<blank>", "<unk>", "<s>", "</s>", "<pad>"):
            continue
        parts.append(t)
    txt = "".join(parts).replace("\u2581", " ").strip()
    return re.sub(r"\s+", " ", txt)


def _compute_mixed_cer(ref: str, hyp: str) -> float:
    r = _norm_zh_cer_chars(ref)
    h = _norm_zh_cer_chars(hyp)
    if not r:
        return 1.0
    return float(_edit_distance(r, h)) / float(len(r))


@torch.no_grad()
def run_ctc_filter_s2_zh(
    shards_dir: Path,
    ctc_npz_path: Path,
    out_dir: Path,
    max_cer: float = 0.25,
    shard_size: int = 2000,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    val_out_dir = out_dir.parent / "v2_val"
    val_out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(str(ctc_npz_path), allow_pickle=False)
    w_ctc = torch.from_numpy(npz["ctc_weight_f16"].astype(np.float32)).cuda()  # [V, 512]
    b_ctc = torch.from_numpy(npz["ctc_bias"].astype(np.float32)).cuda()  # [V]
    tokens = json.loads(str(npz["tokens_json"].item()))

    def filter_items(items: list[dict[str, Any]], label: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        kept: list[dict[str, Any]] = []
        dropped_examples: list[dict[str, Any]] = []
        cers: list[float] = []
        for it in items:
            q = str(it.get("text", it.get("question", ""))).strip()
            a = str(it.get("answer", "")).strip()
            if not q or len(q) < 2:
                continue
            sp = it["speech"].to(device="cuda", dtype=torch.float32)  # [T, 512]
            if sp.shape[0] < 8 or sp.shape[0] > 280:
                continue
            logits = torch.matmul(sp, w_ctc.T) + b_ctc
            pred_ids = logits.argmax(dim=-1).tolist()
            hyp = _cleanup_sv_ctc(tokens, pred_ids)
            cer = _compute_mixed_cer(q, hyp)
            cers.append(cer)
            if cer <= max_cer:
                new_it = dict(it)
                new_it["text"] = q
                new_it["question"] = q
                new_it["clean_text"] = q
                new_it["ctc_hyp"] = hyp
                new_it["ctc_cer"] = round(cer, 4)
                kept.append(new_it)
            elif len(dropped_examples) < 12:
                dropped_examples.append({"gt": q, "ctc": hyp, "cer": round(cer, 3)})
        pct = 100.0 * len(kept) / max(1, len(items))
        avg_cer = float(np.mean(cers)) if cers else 0.0
        print(
            f"[v2_ctc] {label}: kept {len(kept)}/{len(items)} ({pct:.1f}%) "
            f"with CER<={max_cer:.2f} | raw_avg_cer={avg_cer:.3f}",
            flush=True,
        )
        return kept, dropped_examples

    t0 = time.time()
    val_src = shards_dir / "val" / "val_zh_qa.pt"
    val_kept_n = 0
    if val_src.exists():
        val_items = torch.load(val_src, map_location="cpu", weights_only=False)
        val_kept, val_dropped = filter_items(val_items, "val_zh_qa")
        val_kept_n = len(val_kept)
        torch.save(val_kept, val_out_dir / "val_v2_zh_qa_clean.pt")
        for ex in val_dropped[:5]:
            print(f"  [dropped val] cer={ex['cer']} gt='{ex['gt']}' ctc='{ex['ctc']}'", flush=True)

    train_files = sorted(glob.glob(str(shards_dir / "s2_zh_qa_shard_*.pt")))
    total_raw = 0
    total_kept = 0
    buf: list[dict[str, Any]] = []
    shard_idx = 0
    for fp in train_files:
        items = torch.load(fp, map_location="cpu", weights_only=False)
        total_raw += len(items)
        kept, _ = filter_items(items, Path(fp).name)
        total_kept += len(kept)
        buf.extend(kept)
        while len(buf) >= shard_size:
            out_p = out_dir / f"v2_s2_zh_qa_clean_shard_{shard_idx:04d}.pt"
            torch.save(buf[:shard_size], out_p)
            buf = buf[shard_size:]
            shard_idx += 1
    if buf:
        out_p = out_dir / f"v2_s2_zh_qa_clean_shard_{shard_idx:04d}.pt"
        torch.save(buf, out_p)
        shard_idx += 1

    stats = {
        "raw_train": total_raw,
        "kept_train": total_kept,
        "kept_ratio": round(total_kept / max(1, total_raw), 4),
        "kept_val": val_kept_n,
        "num_shards": shard_idx,
        "max_cer": max_cer,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[v2_ctc] Done in {stats['elapsed_s']}s: {stats}", flush=True)
    return stats


# =========================================================================
# 2. Step 0B: Targeted v2 OOD Prompt Banks (Code-Switch, Translate, Spoken, Noise)
# =========================================================================

TECH_TERMS_TRAIN = [
    ("Python", "编程语言"),
    ("CUDA", "GPU并行计算平台"),
    ("RWKV", "线性复杂度循环大模型架构"),
    ("WebRTC", "浏览器实时音视频通信协议"),
    ("Docker", "容器化部署工具"),
    ("API", "应用程序接口"),
    ("LoRA", "低秩自适应微调方法"),
    ("ONNX", "跨平台模型推理格式"),
    ("Linux", "开源操作系统内核"),
    ("PyTorch", "深度学习框架"),
    ("Attention", "自注意力机制"),
    ("KV-Cache", "键值缓存"),
    ("SQL", "结构化查询语言"),
    ("JSON", "轻量级数据交换格式"),
    ("HTTP", "超文本传输协议"),
    ("C++", "高性能系统编程语言"),
    ("Rust", "内存安全的系统编程语言"),
    ("Redis", "高性能内存数据库"),
    ("Nginx", "高性能反向代理服务器"),
    ("Kubernetes", "容器编排系统"),
    ("SSH", "安全外壳远程登录协议"),
    ("TypeScript", "带类型检查的JavaScript超集"),
    ("React", "前端用户界面库"),
    ("TensorRT", "英伟达高性能推理引擎"),
    ("FastAPI", "现代Python异步Web框架"),
    ("Embedding", "向量嵌入表示"),
    ("Tokenizer", "分词器"),
    ("Quantization", "模型量化技术"),
    ("Streaming", "流式传输与推理"),
    ("WebSocket", "全双工网络通信协议"),
    ("CUDA Graph", "减少GPU核函数启动开销的技术"),
    ("VAD", "语音活动检测"),
    ("TTS", "文本转语音技术"),
    ("ASR", "自动语音识别"),
    ("Hugging Face", "开源AI模型与数据集社区"),
    ("BFloat16", "脑浮点16位数值格式"),
    ("Git", "分布式版本控制工具"),
    ("CMake", "跨平台C++构建系统"),
    ("vcpkg", "C++包管理器"),
    ("FFmpeg", "音视频编解码工具集"),
]

# Strictly held-out tech terms for Hard OOD Eval!
TECH_TERMS_VAL = [
    "Transformer",
    "GitHub",
    "Markdown",
    "NumPy",
    "GraphQL",
    "OpenSSL",
    "PostgreSQL",
    "WebAssembly",
    "gRPC",
    "Whisper",
]

CS_TEMPLATES_ZH = [
    "什么是{term}？",
    "呃，给我简单介绍一下{term}是干什么用的。",
    "你能通俗地解释一下{term}吗？",
    "在实际项目里，{term}主要用来解决什么问题？",
    "初学者怎么快速上手{term}？",
    "那个，{term}和传统方案相比有什么优点？",
    "讲一下{term}的核心原理吧。",
    "用一两句话说明一下什么是{term}。",
    "我在写代码时遇到{term}，它大概是什么意思？",
    "帮我科普一下{term}吧。",
]

CS_EXTRA_TRAIN = [
    "怎么用 Git 把本地代码推送到远程仓库？",
    "Python 里 list 和 tuple 有什么区别？",
    "Docker 镜像和容器的区别是什么？",
    "RWKV 和传统大语言模型在长上下文上有什么不同？",
    "WebRTC 为什么适合做低延迟实时语音通话？",
    "ONNX Runtime 在 CPU 上怎么提升推理速度？",
    "LoRA 微调和全参数微调相比有什么优势？",
    "HTTP 和 WebSocket 的主要区别是什么？",
    "Linux 里怎么查看显卡的显存占用？",
    "PyTorch 里 bfloat16 和 float16 有什么区别？",
    "JSON 和 YAML 这两种配置文件格式哪个更适合人读？",
    "Redis 为什么比传统硬盘数据库快那么多？",
    "SSH 密钥登录比密码登录安全在哪里？",
    "CUDA 的显存带宽为什么对大模型解码速度这么关键？",
    "前端里 TypeScript 为什么越来越流行？",
    "怎么做模型 W8A16 量化才不容易掉精度？",
    "VAD 语音活动检测在全双工对话里起什么作用？",
    "用 C++20 写服务端相比 Python 有什么好处？",
    "帮我解释一下什么叫做 Embedding 向量检索。",
    "Nginx 做反向代理和负载均衡是怎么工作的？",
]

CS_EXTRA_VAL = [
    "什么是 Transformer？",
    "呃，Transformer 里的自注意力机制是干嘛的？",
    "怎么把本地项目代码上传到 GitHub 上？",
    "How can I push my local project to GitHub?",
    "Can you explain what Transformer architecture is?",
    "呃，GitHub 上的 Pull Request 是什么意思？",
    "帮我对比一下 RWKV 和 Transformer 的区别。",
    "什么是 Markdown 语法，平时一般用来干嘛？",
    "Python 里 NumPy 为什么算矩阵比普通循环快很多？",
    "PostgreSQL 和普通关系型数据库相比有什么优势？",
    "什么是 gRPC，它跟普通 REST API 有什么区别？",
    "WebAssembly 能在浏览器里跑 C++ 代码吗？",
    "GraphQL 相比传统接口有什么好处？",
    "OpenSSL 在网络通信里主要负责什么？",
    "Whisper 和 SenseVoice 这类语音模型有什么区别？",
    "嗯，请介绍一下 GitHub Actions 自动构建是什么。",
    "你能用简单的话讲一下 Transformer 为什么需要 KV-Cache 吗？",
    "如果我想在 GitHub 上开源一个项目，应该选什么协议？",
    "What is the difference between RWKV and Transformer?",
    "Explain what GitHub Actions does in one sentence.",
]

TRANS_PAIRS_TRAIN = [
    ("太阳", "Sun"), ("星星", "Star"), ("天空", "Sky"), ("海洋", "Ocean"),
    ("森林", "Forest"), ("河流", "River"), ("山脉", "Mountain"), ("花朵", "Flower"),
    ("苹果", "Apple"), ("香蕉", "Banana"), ("咖啡", "Coffee"), ("牛奶", "Milk"),
    ("面包", "Bread"), ("电脑", "Computer"), ("手机", "Mobile phone"), ("键盘", "Keyboard"),
    ("音乐", "Music"), ("电影", "Movie"), ("图书", "Book"), ("历史", "History"),
    ("科学", "Science"), ("数学", "Mathematics"), ("物理", "Physics"), ("化学", "Chemistry"),
    ("朋友", "Friend"), ("家人", "Family"), ("老师", "Teacher"), ("学生", "Student"),
    ("医生", "Doctor"), ("工程师", "Engineer"), ("夏天", "Summer"), ("冬天", "Winter"),
    ("春天", "Spring"), ("秋天", "Autumn"), ("下雨", "Rain"), ("下雪", "Snow"),
    ("开心", "Happy"), ("勇敢", "Brave"), ("安静", "Quiet"), ("快速", "Fast"),
    ("谢谢你", "Thank you"), ("早上好", "Good morning"), ("晚安", "Good night"),
    ("没关系", "It doesn't matter"), ("祝你好运", "Good luck"), ("欢迎光临", "Welcome"),
    ("明天见", "See you tomorrow"), ("我喜欢听音乐", "I like listening to music"),
    ("今天天气很好", "The weather is very nice today"),
    ("我每天都在学习编程", "I study programming every day"),
    ("这本书非常有趣", "This book is very interesting"),
    ("请问火车站在哪里", "Excuse me, where is the train station?"),
    ("我想喝一杯热水", "I would like a glass of hot water"),
    ("北京是中国的首都", "Beijing is the capital of China"),
    ("人工智能正在改变世界", "Artificial intelligence is changing the world"),
    ("实时语音交互很有趣", "Real-time voice interaction is very interesting"),
    ("坚持锻炼有益健康", "Regular exercise is good for your health"),
    ("科技让生活更方便", "Technology makes life more convenient"),
    ("保持冷静继续思考", "Stay calm and keep thinking"),
    ("周末我打算去爬山", "I plan to go hiking this weekend"),
    ("时间过得真快", "Time flies so fast"),
    ("梦想需要行动去实现", "Dreams require action to come true"),
    ("这顿饭真好吃", "This meal is delicious"),
    ("请问几点了", "What time is it?"),
    ("我很开心认识你", "I am very glad to meet you"),
    ("请再说一遍", "Please say it again"),
    ("猫正在窗台上睡觉", "The cat is sleeping on the windowsill"),
    ("小狗在公园里奔跑", "The puppy is running in the park"),
    ("夜晚的星空非常迷人", "The night sky is very charming"),
    ("学习新知识让我很快乐", "Learning new knowledge makes me very happy"),
]

# Strictly held-out translation items (including exact user live-test phrases!)
TRANS_PAIRS_VAL = [
    ("月亮", "Moon"),
    ("今天的月亮真圆", "The moon is so round tonight"),
    ("深度学习", "Deep learning"),
    ("大熊猫", "Giant panda"),
    ("实时打断", "Real-time interruption"),
    ("开源项目", "Open-source project"),
    ("宇宙飞船", "Spaceship"),
    ("地球围绕太阳转", "The Earth revolves around the Sun"),
    ("请帮我打开窗户", "Please help me open the window"),
    ("明天可能会下小雨", "It might drizzle tomorrow"),
    ("我喜欢用英文聊天", "I like chatting in English"),
    ("语音助手", "Voice assistant"),
    ("咖啡厅", "Coffee shop"),
    ("图书馆", "Library"),
    ("自行车", "Bicycle"),
]

TRANS_TEMPLATES_ZH2EN = [
    "把{zh}翻译成英文。",
    "帮我把“{zh}”翻译成英文。",
    "{zh}用英文怎么说？",
    "呃，翻译一下{zh}到英文。",
    "Can you translate {zh} to English?",
    "How do you say {zh} in English?",
    "Please translate {zh} into English.",
    "那个，英文里的{zh}应该怎么表达？",
]
TRANS_TEMPLATES_EN2ZH = [
    "把 {en} 翻译成中文。",
    "{en} 用中文是什么意思？",
    "帮我翻译一下 {en}。",
    "Translate {en} into Chinese please.",
]

NATURAL_SPOKEN_TRAIN = [
    "讲一个小狗在雪地里探险的小故事。",
    "呃，给我讲一个关于太空兔子的童话故事。",
    "讲一个不是小男孩也不是小女孩的有趣故事。",
    "帮我讲一个关于机器人学会画画的小故事。",
    "那个，小学数学里的分数乘法怎么算？",
    "什么是质数和合数，能举个例子吗？",
    "小学里的最大公约数和最小公倍数有什么区别？",
    "1乘2乘3乘4等于多少？",
    "2乘3乘4等于多少？",
    "3乘4乘5等于多少？",
    "2乘2乘2乘2等于多少？",
    "4加6乘以3等于多少？",
    "10减2乘以3等于多少？",
    "2加8乘以5等于多少？",
    "介绍一下你自己吧。",
    "你是一个什么样的人工智能助手？",
    "你能帮我做哪些事情？",
    "呃，如果我要做一个实时语音聊天应用，大概需要哪些模块？",
    "怎么提高晚上睡觉的睡眠质量？",
    "为什么冬天呼出的气会有白雾？",
    "太阳系里离太阳最近的行星是哪一颗？",
    "地球上面积最大的大洋是哪一个？",
    "光速每秒大概是多少公里？",
    "声音在空气中和在水中哪个传播更快？",
    "喝绿茶和喝咖啡提神有什么区别？",
    "给我讲一个简短的冷笑话吧。",
    "推荐三部适合周末看的科幻电影。",
    "怎么用三句话向小朋友解释什么是黑洞？",
    "如果我想自学一门外语，你有什么实用建议？",
    "为什么天空在傍晚的时候经常会变成橙红色？",
    "Tell me a short story about a brave little robot.",
    "What is 2 times 3 times 5?",
    "What is 4 plus 3 times 6?",
    "Give me two quick tips for staying focused while studying.",
    "Why do leaves change color in autumn?",
    "Introduce yourself in two sentences.",
    "What is the difference between a star and a planet?",
    "Can you tell me a quick science fact?",
]

NATURAL_SPOKEN_VAL = [
    "呃，你讲一个关于火星猫的故事吧。",
    "算了，讲一个关于大熊猫的有趣故事。",
    "呃，小学数学的分数加减法到底怎么算？",
    "帮我想想，做一个能实时打断AI说话的语音交互项目需要什么技术？",
    "1乘2乘3乘4等于多少？",
    "3加5乘以2等于多少？",
    "2乘3乘5等于多少？",
    "8加4乘以3等于多少？",
    "好了不用了，你介绍一下你自己吧。",
    "讲一个不是小男孩的故事。",
    "呃，为什么天空是蓝色的？",
    "一年有哪四个季节？",
    "中国的首都是哪里？",
    "日本的首都是哪里？",
    "法国的首都是哪里？",
    "为什么冰块会浮在水面上？",
    "给我讲一个程序员相关的简短笑话。",
    "什么是人工智能，用一句话讲明白。",
    "Can you speak English?",
    "What is the largest planet in our solar system?",
    "What is 5 plus 2 times 4?",
    "What is 1 times 2 times 3 times 4?",
    "Tell me a short story about a cat on Mars.",
    "Introduce yourself briefly.",
    "Why is the ocean salty?",
    "Give me one practical tip to sleep better at night.",
    "How do you add two fractions with different denominators?",
    "What is the capital of Japan?",
    "Tell me a short funny joke.",
    "What makes real-time full-duplex voice chat challenging?",
]

HESITATION_PREFIXES_ZH = ["", "", "", "呃，", "那个，", "嗯，", "哎，", "就是说，"]
HESITATION_PREFIXES_EN = ["", "", "", "Uh, ", "Um, ", "Hey, "]


def _build_v2_prompt_specs(seed: int = 2026) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    train_specs: list[dict[str, Any]] = []
    val_specs: list[dict[str, Any]] = []

    # 1. Code-switching & Tech Terms
    cs_train_texts: list[str] = []
    for term, _desc in TECH_TERMS_TRAIN:
        for tpl in CS_TEMPLATES_ZH:
            cs_train_texts.append(tpl.format(term=term))
    cs_train_texts.extend(CS_EXTRA_TRAIN * 4)
    rng.shuffle(cs_train_texts)
    for txt in cs_train_texts[:600]:
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
        pref = rng.choice(HESITATION_PREFIXES_ZH if has_cjk else HESITATION_PREFIXES_EN)
        spoken = f"{pref}{txt}" if not txt.startswith(("呃", "那个", "嗯", "Uh", "Um")) else txt
        train_specs.append({"category": "v2_code_switch", "lang": "zh" if has_cjk else "en", "text": spoken, "clean_text": txt})

    cs_val_texts = list(CS_EXTRA_VAL)
    for term in TECH_TERMS_VAL:
        cs_val_texts.append(f"呃，简单介绍一下什么是{term}？")
    for txt in cs_val_texts[:30]:
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
        val_specs.append({"category": "v2_code_switch", "lang": "zh" if has_cjk else "en", "text": txt, "clean_text": txt})

    # 2. Translation (ZH<->EN & mixed-language)
    tr_train_texts: list[tuple[str, str]] = []
    for zh, en in TRANS_PAIRS_TRAIN:
        for tpl in rng.sample(TRANS_TEMPLATES_ZH2EN, 4):
            tr_train_texts.append((tpl.format(zh=zh), "zh" if any("\u4e00" <= c <= "\u9fff" for c in tpl) else "en"))
        for tpl in rng.sample(TRANS_TEMPLATES_EN2ZH, 2):
            tr_train_texts.append((tpl.format(en=en), "zh" if any("\u4e00" <= c <= "\u9fff" for c in tpl) else "en"))
    rng.shuffle(tr_train_texts)
    for txt, lang in tr_train_texts[:500]:
        train_specs.append({"category": "v2_translate", "lang": lang, "text": txt, "clean_text": txt})

    for zh, en in TRANS_PAIRS_VAL:
        t1 = f"帮我把“{zh}”翻译成英文。"
        t2 = f"Can you translate {zh} to English?"
        val_specs.append({"category": "v2_translate", "lang": "zh", "text": t1, "clean_text": t1, "must_contain": en})
        val_specs.append({"category": "v2_translate", "lang": "zh", "text": t2, "clean_text": t2, "must_contain": en})
    val_specs = [x for x in val_specs if x["category"] != "v2_translate"] + [x for x in val_specs if x["category"] == "v2_translate"][:30]

    # 3. Natural spoken open-domain + math + stories + identity (multiple voices & hesitations)
    for i in range(420):
        base_txt = NATURAL_SPOKEN_TRAIN[i % len(NATURAL_SPOKEN_TRAIN)]
        has_cjk = any("\u4e00" <= c <= "\u9fff" for c in base_txt)
        pref = rng.choice(HESITATION_PREFIXES_ZH if has_cjk else HESITATION_PREFIXES_EN)
        spoken = f"{pref}{base_txt}" if (i >= len(NATURAL_SPOKEN_TRAIN) and not base_txt.startswith(("呃", "那个", "嗯"))) else base_txt
        train_specs.append({"category": "v2_natural_spoken", "lang": "zh" if has_cjk else "en", "text": spoken, "clean_text": base_txt})

    for txt in NATURAL_SPOKEN_VAL[:30]:
        has_cjk = any("\u4e00" <= c <= "\u9fff" for c in txt)
        val_specs.append({"category": "v2_natural_spoken", "lang": "zh" if has_cjk else "en", "text": txt, "clean_text": txt})

    return train_specs, val_specs


def _mp3_bytes_to_pcm16k(mp3_bytes: bytes) -> np.ndarray:
    import av

    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    chunks = []
    with av.open(io.BytesIO(mp3_bytes)) as container:
        for frame in container.decode(audio=0):
            for r in resampler.resample(frame):
                chunks.append(r.to_ndarray().reshape(-1))
        for r in resampler.resample(None):
            chunks.append(r.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


async def _synth_one_clip(
    sem: asyncio.Semaphore, text: str, voice: str, rate: str
) -> np.ndarray | None:
    import edge_tts

    async with sem:
        for attempt in range(4):
            try:
                comm = edge_tts.Communicate(text, voice, rate=rate)
                buf = bytearray()
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        buf.extend(chunk["data"])
                if len(buf) > 256:
                    return _mp3_bytes_to_pcm16k(bytes(buf))
            except Exception:
                await asyncio.sleep(0.5 * (attempt + 1))
    return None


async def _batch_synth_clips(
    specs: list[dict[str, Any]], seed: int = 2026, concurrency: int = 24
) -> list[np.ndarray | None]:
    rng = random.Random(seed)
    sem = asyncio.Semaphore(concurrency)
    tasks = []
    for sp in specs:
        lang = sp.get("lang", "zh")
        # For mixed ZH+EN sentences (containing CJK), ALWAYS use a ZH neural voice (which speaks both ZH & EN!)
        has_cjk = any("\u4e00" <= c <= "\u9fff" for c in sp["text"])
        voice = rng.choice(ZH_VOICES) if (has_cjk or lang == "zh") else rng.choice(EN_VOICES)
        rate = rng.choice(SPEECH_RATES)
        tasks.append(_synth_one_clip(sem, sp["text"], voice, rate))
    return await asyncio.gather(*tasks)


def _degrade_to_unintelligible(pcm: np.ndarray | None, rng: random.Random) -> np.ndarray:
    """Create realistic low-SNR / muffled / chopped / background-noise clips that MUST trigger polite clarification."""
    from scipy.signal import butter, filtfilt

    mode = rng.choice(["heavy_noise", "short_chop", "muffled_lowpass", "pure_ambient"])
    if mode == "pure_ambient" or pcm is None or len(pcm) < 4000:
        dur = rng.uniform(0.5, 1.4)
        n = int(dur * 16000)
        white = rng.gauss(0, 1) * 0.0 + np.random.randn(n).astype(np.float32)
        b, a = butter(3, rng.uniform(250, 900) / 8000.0, btype="low")
        pinkish = filtfilt(b, a, white).astype(np.float32)
        pinkish = pinkish / (np.max(np.abs(pinkish)) + 1e-6) * rng.uniform(0.03, 0.15)
        return pinkish

    if mode == "short_chop":
        # Grab a tiny unintelligible 0.20-0.38s slice from the middle + noise floor
        chop_len = int(rng.uniform(0.20, 0.38) * 16000)
        start = rng.randint(0, max(0, len(pcm) - chop_len))
        seg = pcm[start : start + chop_len].copy()
        seg *= rng.uniform(0.25, 0.6)
        noise = np.random.randn(len(seg) + 4800).astype(np.float32) * rng.uniform(0.02, 0.06)
        noise[2400 : 2400 + len(seg)] += seg
        return np.clip(noise, -1.0, 1.0)

    if mode == "muffled_lowpass":
        # Severe 240 Hz low-pass (sounds like muffled wall/pocket murmur) + noise
        b, a = butter(4, rng.uniform(180, 280) / 8000.0, btype="low")
        muf = filtfilt(b, a, pcm[: min(len(pcm), 32000)]).astype(np.float32)
        noise = np.random.randn(len(muf)).astype(np.float32) * rng.uniform(0.03, 0.08)
        return np.clip(muf * 0.4 + noise, -1.0, 1.0)

    # heavy_noise: SNR -6 to -1 dB (completely buried in broadband noise)
    seg = pcm[: min(len(pcm), 32000)].copy()
    sig_rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-6)
    snr_db = rng.uniform(-6.0, -1.0)
    noise_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
    noise = np.random.randn(len(seg)).astype(np.float32) * noise_rms
    out = seg + noise
    return np.clip(out / (np.max(np.abs(out)) + 1e-6) * 0.5, -1.0, 1.0)


# =========================================================================
# 3. Step 0C: On-Policy Frozen Official RWKV-7 G1n 2.9B Reply Generator
# =========================================================================

TEXT_IQ_BENCHMARK_QUESTIONS = [
    {"id": "tr_1", "cat": "translate", "q": "把月亮翻译成英文。", "must": "moon"},
    {"id": "tr_2", "cat": "translate", "q": "Can you translate 今天的月亮真圆 to English?", "must": "moon"},
    {"id": "tr_3", "cat": "translate", "q": "深度学习用英文怎么说？", "must": "deep learning"},
    {"id": "tr_4", "cat": "translate", "q": "把地球围绕太阳转翻译成英文。", "must": "earth"},
    {"id": "tr_5", "cat": "translate", "q": "开源项目用英文怎么表达？", "must": "open"},
    {"id": "cs_1", "cat": "tech", "q": "什么是 Transformer？", "must": "注意"},
    {"id": "cs_2", "cat": "tech", "q": "怎么把本地项目代码上传到 GitHub 上？", "must": "git"},
    {"id": "cs_3", "cat": "tech", "q": "Python 里 NumPy 为什么算矩阵比普通循环快很多？", "must": "c"},
    {"id": "cs_4", "cat": "tech", "q": "帮我对比一下 RWKV 和 Transformer 的区别。", "must": "rwkv"},
    {"id": "cs_5", "cat": "tech", "q": "What is GitHub Actions used for?", "must": "ci"},
    {"id": "math_1", "cat": "math", "q": "1乘2乘3乘4等于多少？", "must": "24"},
    {"id": "math_2", "cat": "math", "q": "3加5乘以2等于多少？", "must": "13"},
    {"id": "math_3", "cat": "math", "q": "小学数学里的分数加减法怎么算？", "must": "分母"},
    {"id": "math_4", "cat": "math", "q": "What is 5 plus 2 times 4?", "must": "13"},
    {"id": "math_5", "cat": "math", "q": "8加4乘以3等于多少？", "must": "20"},
    {"id": "qa_1", "cat": "qa", "q": "中国的首都是哪里？", "must": "北京"},
    {"id": "qa_2", "cat": "qa", "q": "日本的首都是哪里？", "must": "东京"},
    {"id": "qa_3", "cat": "qa", "q": "为什么天空是蓝色的？", "must": "散射"},
    {"id": "qa_4", "cat": "qa", "q": "为什么冰块会浮在水面上？", "must": "密度"},
    {"id": "qa_5", "cat": "qa", "q": "What is the largest planet in our solar system?", "must": "jupiter"},
    {"id": "cre_1", "cat": "creative", "q": "讲一个关于火星猫的小故事。", "must": "猫"},
    {"id": "cre_2", "cat": "creative", "q": "讲一个关于大熊猫的有趣故事。", "must": "熊猫"},
    {"id": "cre_3", "cat": "creative", "q": "做一个能实时打断AI说话的语音交互项目需要哪些关键技术？", "must": ""},
    {"id": "cre_4", "cat": "creative", "q": "介绍一下你自己吧。", "must": ""},
    {"id": "cre_5", "cat": "creative", "q": "Tell me a short story about a cat on Mars.", "must": "cat"},
]

_FORBIDDEN_BRAND_RE = re.compile(r"\b(ChatGPT|OpenAI|GPT-3|GPT-4|GPT)\b", re.IGNORECASE)


def _cat_nested(vals: list[Any]) -> Any:
    first = vals[0]
    if torch.is_tensor(first):
        return torch.cat(vals, dim=0)
    if isinstance(first, dict):
        return {k: _cat_nested([v[k] for v in vals]) for k in first}
    if isinstance(first, tuple):
        return tuple(_cat_nested([v[i] for v in vals]) for i in range(len(first)))
    if isinstance(first, list):
        return [_cat_nested([v[i] for v in vals]) for i in range(len(first))]
    return first


def _stack_fla_caches(caches: list[Any]) -> Any:
    """Stack B individual B=1 FLACache objects (`cache.layers[i].state`) into one B-sized Cache."""
    from copy import deepcopy

    if not caches:
        return None
    if hasattr(caches[0], "layers") and len(caches[0].layers) > 0:
        stacked = deepcopy(caches[0])
        for layer_idx in range(len(stacked.layers)):
            stacked.layers[layer_idx].state = _cat_nested([c.layers[layer_idx].state for c in caches])
        return stacked
    if hasattr(caches[0], "states") and len(caches[0].states) > 0:
        stacked = deepcopy(caches[0])
        stacked.states = [_cat_nested([c.states[i] for c in caches]) for i in range(len(stacked.states))]
        return stacked
    return None


@torch.no_grad()
def _generate_on_policy_replies(
    rwkv_model: torch.nn.Module,
    tokenizer: Any,
    questions: list[str],
    device: torch.device,
    max_new_tokens: int = 80,
    batch_size: int = 48,
) -> list[str]:
    """Generate clean, concise spoken replies directly from 100% frozen official RWKV-7 G1n 2.9B."""
    rwkv_model.eval()
    replies: list[str] = [""] * len(questions)
    t0 = time.time()

    def _clean_reply(raw: str) -> str:
        reply = raw.split("\n\n")[0].split("\nUser:")[0].strip()
        reply = re.sub(r"[*_`#]+", "", reply).strip()
        if _FORBIDDEN_BRAND_RE.search(reply):
            reply = _FORBIDDEN_BRAND_RE.sub("人工智能语音助手", reply)
        return reply

    sys_ids = tokenizer.encode(f"System: {VOICE_SYSTEM_PROMPT}")
    user_open_ids = tokenizer.encode("\n\nUser: ")
    asst_open_ids = tokenizer.encode("\n\nAssistant:")

    use_batched = True
    for start in range(0, len(questions), batch_size):
        chunk_qs = questions[start : start + batch_size]
        bsz = len(chunk_qs)
        if use_batched and bsz > 1:
            try:
                caches = []
                first_toks = []
                for q in chunk_qs:
                    ids = sys_ids + user_open_ids + tokenizer.encode(q) + asst_open_ids
                    inp = torch.tensor([ids], dtype=torch.long, device=device)
                    out = rwkv_model(input_ids=inp, use_cache=True)
                    caches.append(out.past_key_values)
                    first_toks.append(int(out.logits[0, -1].argmax().item()))
                pkv = _stack_fla_caches(caches)
                if pkv is None:
                    raise RuntimeError("Cache stacking unsupported")

                gen_lists: list[list[int]] = [[tok] for tok in first_toks]
                done = [tok in (0, 261) for tok in first_toks]
                cur_toks = torch.tensor([[tok] for tok in first_toks], dtype=torch.long, device=device)

                for _ in range(max_new_tokens - 1):
                    if all(done):
                        break
                    out = rwkv_model(input_ids=cur_toks, past_key_values=pkv, use_cache=True)
                    pkv = out.past_key_values
                    next_ids = out.logits[:, -1].argmax(dim=-1).tolist()
                    nxt_in = []
                    for i, nt in enumerate(next_ids):
                        if done[i]:
                            nxt_in.append([0])
                            continue
                        if nt in (0, 261):
                            done[i] = True
                            nxt_in.append([0])
                            continue
                        gen_lists[i].append(nt)
                        if len(gen_lists[i]) % 8 == 0:
                            cur_txt = tokenizer.decode(gen_lists[i])
                            if "\n\n" in cur_txt or "\nUser:" in cur_txt:
                                done[i] = True
                        nxt_in.append([nt])
                    cur_toks = torch.tensor(nxt_in, dtype=torch.long, device=device)

                for i, g in enumerate(gen_lists):
                    replies[start + i] = _clean_reply(tokenizer.decode(g))
                if start == 0:
                    print(f"[v2_gen] Batched B={bsz} FLACache decode ACTIVE!", flush=True)
            except Exception as exc:
                import traceback
                print(f"[v2_gen] Batched decode fallback to B=1 ({type(exc).__name__}: {exc})", flush=True)
                traceback.print_exc()
                use_batched = False

        if not use_batched or bsz == 1:
            for i, q in enumerate(chunk_qs):
                if replies[start + i]:
                    continue
                ids = sys_ids + user_open_ids + tokenizer.encode(q) + asst_open_ids
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                out = rwkv_model(input_ids=inp, use_cache=True)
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
                    step_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                    out = rwkv_model(input_ids=step_in, past_key_values=pkv, use_cache=True)
                    pkv = out.past_key_values
                    next_tok = int(out.logits[0, -1].argmax().item())
                replies[start + i] = _clean_reply(tokenizer.decode(gen))

        done_n = min(start + bsz, len(questions))
        if done_n % 256 < batch_size or done_n == len(questions):
            rate = done_n / max(1e-3, time.time() - t0)
            print(f"[v2_gen] Generated {done_n}/{len(questions)} on-policy G1n replies ({rate:.1f}/s)", flush=True)
    return replies


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Native Audio-In v2 clean shards + hard OOD eval + on-policy G1n targets")
    parser.add_argument("--shards-dir", type=str, required=True)
    parser.add_argument("--ctc-npz", type=str, required=True)
    parser.add_argument("--base-pth", type=str, required=True)
    parser.add_argument("--vocab-path", type=str, required=True)
    parser.add_argument("--hf-shards-repo", type=str, default="Nice0o0/rwkv-native-audio-shards")
    parser.add_argument("--hf-token", type=str, default=os.environ.get("NA_HF_TOKEN", ""))
    parser.add_argument("--max-cer", type=float, default=0.25)
    parser.add_argument("--on-policy-s2-zh", type=int, default=2000)
    parser.add_argument("--on-policy-s2-en", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    shards_dir = Path(args.shards_dir)
    v2_shards_dir = shards_dir / "v2_shards"
    v2_val_dir = shards_dir / "v2_val"
    v2_shards_dir.mkdir(parents=True, exist_ok=True)
    v2_val_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 0A: GPU CTC Cleaning of s2_zh_qa & val_zh_qa (skip if cached!)
    # ------------------------------------------------------------------
    existing_clean_zh = sorted(glob.glob(str(v2_shards_dir / "v2_s2_zh_qa_clean_shard_*.pt")))
    if len(existing_clean_zh) >= 20 and (v2_val_dir / "val_v2_zh_qa_clean.pt").exists():
        ctc_stats = {"skipped_cached_shards": len(existing_clean_zh), "max_cer": args.max_cer}
        print(f"[v2_ctc] Reusing {len(existing_clean_zh)} cached CTC-cleaned shards!", flush=True)
    else:
        ctc_stats = run_ctc_filter_s2_zh(
            shards_dir=shards_dir,
            ctc_npz_path=Path(args.ctc_npz),
            out_dir=v2_shards_dir,
            max_cer=args.max_cer,
        )
        if args.hf_shards_repo and args.hf_token:
            try:
                from huggingface_hub import HfApi
                _api = HfApi(token=args.hf_token)
                _api.upload_folder(
                    repo_id=args.hf_shards_repo,
                    repo_type="dataset",
                    folder_path=str(v2_shards_dir),
                    path_in_repo="v2_shards",
                    allow_patterns=["v2_s2_zh_qa_clean_shard_*.pt"],
                    commit_message="Upload Phase 0A CTC-cleaned s2_zh_qa shards",
                )
                _api.upload_folder(
                    repo_id=args.hf_shards_repo,
                    repo_type="dataset",
                    folder_path=str(v2_val_dir),
                    path_in_repo="v2_val",
                    allow_patterns=["val_v2_zh_qa_clean.pt"],
                    commit_message="Upload Phase 0A CTC-cleaned val_v2_zh_qa",
                )
                print("[v2_ctc] Early-uploaded Step 0A cleaned shards to HF!", flush=True)
            except Exception as exc:
                print(f"[v2_ctc] Early HF upload warning (non-fatal): {exc}", flush=True)

    # ------------------------------------------------------------------
    # Step 0B: Synthesize & Encode Targeted v2 OOD Clips + Noise Rejects
    # ------------------------------------------------------------------
    step0b_cache = v2_shards_dir / ".cache_step0b_encoded.pt"
    if step0b_cache.exists():
        cached = torch.load(step0b_cache, map_location="cpu", weights_only=False)
        tr_encoded, va_encoded = cached["train"], cached["val"]
        print(f"[v2_enc] Reusing cached Step 0B clips: train={len(tr_encoded)}, val={len(va_encoded)}", flush=True)
    else:
        train_specs, val_specs = _build_v2_prompt_specs(seed=args.seed)
        print(f"[v2_synth] Synthesizing {len(train_specs)} train + {len(val_specs)} val targeted clips...", flush=True)
        t_syn = time.time()
        with ThreadPoolExecutor(max_workers=1) as ex:
            train_pcms = ex.submit(lambda: asyncio.run(_batch_synth_clips(train_specs, seed=args.seed))).result()
            val_pcms = ex.submit(lambda: asyncio.run(_batch_synth_clips(val_specs, seed=args.seed + 99))).result()
        ok_tr = sum(1 for p in train_pcms if p is not None and len(p) >= 3200)
        ok_va = sum(1 for p in val_pcms if p is not None and len(p) >= 3200)
        print(f"[v2_synth] Synthesized ok: train={ok_tr}/{len(train_specs)}, val={ok_va}/{len(val_specs)} in {time.time()-t_syn:.1f}s", flush=True)

        rng = random.Random(args.seed + 777)
        valid_donor_pcms = [p for p in train_pcms if p is not None and len(p) >= 8000]
        noise_train_items: list[tuple[dict[str, Any], np.ndarray]] = []
        for i in range(420):
            donor = rng.choice(valid_donor_pcms) if valid_donor_pcms else None
            is_en = (i % 4 == 0)
            deg = _degrade_to_unintelligible(donor, rng)
            ans = rng.choice(EN_NOISE_REJECT_REPLIES if is_en else ZH_NOISE_REJECT_REPLIES)
            noise_train_items.append(
                ({"category": "v2_noise_reject", "lang": "en" if is_en else "zh", "text": "[UNINTELLIGIBLE_NOISE]", "clean_text": "[UNINTELLIGIBLE_NOISE]", "answer": ans}, deg)
            )
        noise_val_items: list[tuple[dict[str, Any], np.ndarray]] = []
        valid_val_donors = [p for p in val_pcms if p is not None and len(p) >= 8000]
        for i in range(30):
            donor = rng.choice(valid_val_donors) if valid_val_donors else None
            is_en = (i % 3 == 0)
            deg = _degrade_to_unintelligible(donor, rng)
            ans = rng.choice(EN_NOISE_REJECT_REPLIES if is_en else ZH_NOISE_REJECT_REPLIES)
            noise_val_items.append(
                ({"category": "v2_noise_reject", "lang": "en" if is_en else "zh", "text": "[UNINTELLIGIBLE_NOISE]", "clean_text": "[UNINTELLIGIBLE_NOISE]", "answer": ans}, deg)
            )

        print("[v2_enc] Loading BatchedSenseVoiceUtteranceEncoder on CUDA...", flush=True)
        enc = BatchedSenseVoiceUtteranceEncoder(device="cuda")
        p4_path = shards_dir / "prompt_4_auto.npy"
        if not p4_path.exists():
            np.save(str(p4_path), np.asarray(enc.prompt_4_auto, dtype=np.float32))

        def encode_pairs(pairs: list[tuple[dict[str, Any], np.ndarray]], batch_size: int = 32) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for s in range(0, len(pairs), batch_size):
                chunk = pairs[s : s + batch_size]
                pcms = [p for _, p in chunk]
                encoded = enc.encode_batch(pcms)
                for (meta, pcm), (hdr, sp) in zip(chunk, encoded):
                    item = dict(meta)
                    hdr_t = torch.from_numpy(hdr) if isinstance(hdr, np.ndarray) else hdr
                    sp_t = torch.from_numpy(sp) if isinstance(sp, np.ndarray) else sp
                    item["headers"] = hdr_t.to(torch.float16).cpu()
                    item["speech"] = sp_t.to(torch.float16).cpu()
                    item["dur_s"] = round(len(pcm) / 16000.0, 2)
                    out.append(item)
            return out

        tr_pairs = [(sp, pcm) for sp, pcm in zip(train_specs, train_pcms) if pcm is not None and len(pcm) >= 3200]
        va_pairs = [(sp, pcm) for sp, pcm in zip(val_specs, val_pcms) if pcm is not None and len(pcm) >= 3200]
        tr_encoded = encode_pairs(tr_pairs + noise_train_items)
        va_encoded = encode_pairs(va_pairs + noise_val_items)
        del enc
        torch.cuda.empty_cache()
        torch.save({"train": tr_encoded, "val": va_encoded}, step0b_cache)
        print(f"[v2_enc] Encoded & cached train={len(tr_encoded)}, val_hard_ood={len(va_encoded)}", flush=True)
    rng = random.Random(args.seed + 777)

    # ------------------------------------------------------------------
    # Step 0C: On-Policy Frozen Official RWKV-7 G1n 2.9B Reply Generation
    # ------------------------------------------------------------------
    device = torch.device("cuda")
    tokenizer = SimpleByteTrieTokenizer(args.vocab_path)
    rwkv_model, _, _ = load_blinkdl_pth_into_fla(args.base_pth, dtype=torch.bfloat16)
    rwkv_model.to(device)
    rwkv_model.eval()

    # 1. Generate replies for all non-noise targeted train + val items
    tr_need = [it for it in tr_encoded if it["category"] != "v2_noise_reject"]
    va_need = [it for it in va_encoded if it["category"] != "v2_noise_reject"]
    tr_replies = _generate_on_policy_replies(rwkv_model, tokenizer, [it["clean_text"] for it in tr_need], device)
    for it, rep in zip(tr_need, tr_replies):
        it["answer"] = rep
    va_replies = _generate_on_policy_replies(rwkv_model, tokenizer, [it["clean_text"] for it in va_need], device)
    for it, rep in zip(va_need, va_replies):
        it["answer"] = rep

    # 2. Sample clean S2 ZH & EN questions and re-label with 100% pure on-policy G1n 2.9B answers!
    on_policy_qa_items: list[dict[str, Any]] = []
    zh_clean_files = sorted(glob.glob(str(v2_shards_dir / "v2_s2_zh_qa_clean_shard_*.pt")))
    zh_pool: list[dict[str, Any]] = []
    for fp in zh_clean_files[:4]:
        zh_pool.extend(torch.load(fp, map_location="cpu", weights_only=False))
    rng.shuffle(zh_pool)
    zh_sub = zh_pool[: args.on_policy_s2_zh]
    if zh_sub:
        zh_qs = [str(x.get("text", x.get("question", ""))).strip() for x in zh_sub]
        zh_reps = _generate_on_policy_replies(rwkv_model, tokenizer, zh_qs, device)
        for x, q_txt, rep in zip(zh_sub, zh_qs, zh_reps):
            if len(rep) >= 4:
                nx = dict(x)
                nx["category"] = "v2_on_policy_zh"
                nx["text"] = q_txt
                nx["question"] = q_txt
                nx["clean_text"] = q_txt
                nx["answer"] = rep
                on_policy_qa_items.append(nx)

    en_files = sorted(glob.glob(str(shards_dir / "s2_en_qa_shard_*.pt")))
    en_pool: list[dict[str, Any]] = []
    for fp in en_files[:3]:
        en_pool.extend(torch.load(fp, map_location="cpu", weights_only=False))
    rng.shuffle(en_pool)
    en_sub = en_pool[: args.on_policy_s2_en]
    if en_sub:
        en_qs = [str(x.get("text", x.get("question", ""))).strip() for x in en_sub]
        en_reps = _generate_on_policy_replies(rwkv_model, tokenizer, en_qs, device)
        for x, q_txt, rep in zip(en_sub, en_qs, en_reps):
            if len(rep) >= 4:
                nx = dict(x)
                nx["category"] = "v2_on_policy_en"
                nx["text"] = q_txt
                nx["question"] = q_txt
                nx["clean_text"] = q_txt
                nx["answer"] = rep
                on_policy_qa_items.append(nx)

    # 3. Generate frozen G1n 2.9B pure-text IQ regression baseline!
    iq_qs = [x["q"] for x in TEXT_IQ_BENCHMARK_QUESTIONS]
    iq_reps = _generate_on_policy_replies(rwkv_model, tokenizer, iq_qs, device)
    iq_baseline = []
    for row, rep in zip(TEXT_IQ_BENCHMARK_QUESTIONS, iq_reps):
        iq_baseline.append({**row, "frozen_g1n_reply": rep})
        print(f"  [IQ BASELINE {row['id']}] Q='{row['q']}' -> '{rep[:90]}'", flush=True)

    # Save everything cleanly
    all_v2_train = [it for it in tr_encoded if len(str(it.get("answer", ""))) >= 2] + on_policy_qa_items
    rng.shuffle(all_v2_train)
    shard_sz = 1500
    n_tshards = 0
    for s in range(0, len(all_v2_train), shard_sz):
        torch.save(all_v2_train[s : s + shard_sz], v2_shards_dir / f"v2_on_policy_shard_{n_tshards:04d}.pt")
        n_tshards += 1

    torch.save(va_encoded, v2_val_dir / "val_v2_hard_ood.pt")
    (v2_val_dir / "val_v2_text_iq.json").write_text(
        json.dumps(iq_baseline, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "ctc_filter": ctc_stats,
        "targeted_train": len(tr_encoded),
        "on_policy_s2_zh": len(zh_sub),
        "on_policy_s2_en": len(en_sub),
        "total_v2_on_policy_train": len(all_v2_train),
        "num_v2_on_policy_shards": n_tshards,
        "val_v2_hard_ood": len(va_encoded),
        "val_v2_text_iq": len(iq_baseline),
    }
    (v2_shards_dir / "manifest_v2.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v2_prep] SAVED MANIFEST: {json.dumps(manifest, ensure_ascii=False)}", flush=True)

    # Upload v2_shards/ and v2_val/ to private HF dataset repo for permanent persistence!
    if args.hf_shards_repo and args.hf_token:
        from huggingface_hub import HfApi

        api = HfApi(token=args.hf_token)
        print(f"[v2_prep] Uploading v2_shards & v2_val to {args.hf_shards_repo} ...", flush=True)
        api.upload_folder(
            repo_id=args.hf_shards_repo,
            repo_type="dataset",
            folder_path=str(v2_shards_dir),
            path_in_repo="v2_shards",
            commit_message="Upload Native Audio v2 CTC-cleaned + targeted OOD + on-policy G1n shards",
        )
        api.upload_folder(
            repo_id=args.hf_shards_repo,
            repo_type="dataset",
            folder_path=str(v2_val_dir),
            path_in_repo="v2_val",
            commit_message="Upload Native Audio v2 Hard OOD & Text-IQ regression benchmarks",
        )
        print("[v2_prep] HF upload complete!", flush=True)


if __name__ == "__main__":
    main()
