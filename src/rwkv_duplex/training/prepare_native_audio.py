"""Parquet-streaming SenseVoiceSmall 4-prompt feature extractor for RWKV-7 Native Audio Training.

Extracts compact FP16 shards directly from ungated Hugging Face Parquet datasets:
  - Stage 1 (ASR Alignment):
      * knoveleng/aishell1-mandarin    (clean Mandarin train + official test CER split)
      * pengyizhou/wenetspeech-subset-S (diverse real-world Mandarin)
      * openslr/librispeech_asr        (clean English for bilingual preservation)
  - Stage 2 (Native Spoken QA + Pure Text Replay):
      * JerryAGENDD/chinese_speech_sft_cosy_audio (Chinese spoken QA + disjoint text replay)
      * gpt-omni/VoiceAssistant-400K              (English spoken QA + disjoint text replay)

All audio is decoded via `Audio(decode=False)` + `soundfile` (zero `torchcodec` fragility)
and encoded through SenseVoiceSmall with exact `[auto, emo, event, withitn]` 4-prompt headers
so training matches C++20 `SenseVoiceFrontend` bit-for-bit.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from rwkv_duplex.training.prepare_smoothconv import SenseVoiceFeatureExtractor


def _clean_zh_text(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    # Collapse spaces between CJK characters (common in AISHELL transcripts)
    s = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff])", r"\1\2", s)
    s = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff])", r"\1\2", s)
    return s.strip()


def _clean_en_asr_text(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if s and s.isupper():
        s = s.lower()
        s = s[0].upper() + s[1:]
        s = re.sub(r"\bi\b", "I", s)
        s = re.sub(r"\bi'([a-z]+)\b", r"I'\1", s)
    return s


def _clean_spoken_answer(answer: str, lang: str) -> str | None:
    """Filter & lightly sanitize an SFT answer so it fits natural spoken voice-assistant style."""
    s = str(answer or "").strip()
    if not s:
        return None
    # Drop code blocks, URLs, tables, HTML, or Omni self-identity leaks
    bad_markers = ("```", "http://", "https://", "<html", "<div", "|---", "OpenAI", "ChatGPT")
    if any(m in s for m in bad_markers):
        return None
    if lang == "en" and ("I'm Omni" in s or "am Omni" in s or "Omni," in s):
        return None

    # Strip lightweight markdown emphasis & heading markers into clean spoken prose
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"^\s*#{1,6}\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*[-*•]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"\n{2,}", "\n", s)
    s = re.sub(r"[ \t]+", " ", s).strip()

    if lang == "zh":
        if len(s) < 4 or len(s) > 260:
            return None
    else:
        if len(s) < 6 or len(s) > 380:
            return None
    return s


def _decode_audio_entry_to_16k(audio_obj: Any) -> tuple[np.ndarray, float] | None:
    """Decode HF `Audio(decode=False)` dict (bytes or path) into 16kHz mono float32 PCM."""
    import soundfile as sf
    from scipy.signal import resample_poly

    if not isinstance(audio_obj, dict):
        return None
    raw_bytes = audio_obj.get("bytes")
    raw_path = audio_obj.get("path")
    try:
        if raw_bytes is not None:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        elif raw_path:
            wav, sr = sf.read(raw_path, dtype="float32", always_2d=False)
        else:
            return None
    except Exception:
        return None

    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if wav.size == 0 or sr <= 0:
        return None
    if sr != 16000:
        g = math.gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    dur = float(len(wav)) / 16000.0
    if not np.isfinite(wav).all():
        return None
    return np.ascontiguousarray(wav, dtype=np.float32), dur


class BatchedSenseVoiceUtteranceEncoder:
    """Fast GPU-batched SenseVoiceSmall whole-utterance encoder with exact 4-prompt headers."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.extractor = SenseVoiceFeatureExtractor(device=device)
        self.prompt_4_auto = self.extractor.get_prompt_4_auto()  # [4, 560] fp32

    def encode_batch(self, wavs_16k: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Encode a batch of 16kHz mono float32 waveforms -> list of `(headers [4,512], speech [T,512])` fp16."""
        import torch

        if not wavs_16k:
            return []
        assert self.extractor._model is not None and self.extractor._frontend is not None
        dev = self.device
        p4_t = torch.from_numpy(self.prompt_4_auto).to(dev)

        feats_list: list[torch.Tensor] = []
        lens_list: list[int] = []
        for wav in wavs_16k:
            t_wav = torch.from_numpy(wav).unsqueeze(0)
            fbank, fbank_len = self.extractor._frontend(
                t_wav, torch.tensor([len(wav)], dtype=torch.int32)
            )
            feats_list.append(fbank[0])
            lens_list.append(int(fbank_len[0].item()) + 4)

        max_t = max(lens_list)
        d_in = feats_list[0].shape[1]
        batch_in = torch.zeros((len(feats_list), max_t, d_in), dtype=torch.float32, device=dev)
        for idx, f in enumerate(feats_list):
            batch_in[idx, :4] = p4_t
            batch_in[idx, 4 : 4 + f.shape[0]] = f.to(dev, non_blocking=True)
        batch_lens = torch.tensor(lens_list, dtype=torch.int32, device=dev)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                enc_out, enc_lens = self.extractor._model.encoder(batch_in, batch_lens)

        enc_fp16 = enc_out.to(dtype=torch.float16).cpu().numpy()
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for idx, elen in enumerate(enc_lens.cpu().tolist()):
            headers = np.ascontiguousarray(enc_fp16[idx, :4])
            speech = np.ascontiguousarray(enc_fp16[idx, 4:elen])
            out.append((headers, speech))
        return out


def _hf_sync_shards(
    out_dir: Path,
    hf_repo_id: str,
    hf_token: str,
    allow_patterns: list[str],
    commit_message: str,
) -> None:
    if not hf_repo_id or not hf_token:
        return
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    t0 = time.time()
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=hf_repo_id,
        repo_type="dataset",
        allow_patterns=allow_patterns,
        commit_message=commit_message,
    )
    print(f"[hf_sync] Uploaded {commit_message} -> {hf_repo_id} in {time.time() - t0:.1f}s", flush=True)


def _hf_list_files(hf_repo_id: str, hf_token: str) -> set[str]:
    if not hf_repo_id or not hf_token:
        return set()
    try:
        from huggingface_hub import HfApi

        return set(HfApi(token=hf_token).list_repo_files(repo_id=hf_repo_id, repo_type="dataset"))
    except Exception:
        return set()


def _hf_has_file(hf_repo_id: str, hf_token: str, filename: str) -> bool:
    return filename in _hf_list_files(hf_repo_id, hf_token)


def _stream_and_extract_shards(
    encoder: BatchedSenseVoiceUtteranceEncoder,
    row_iter: Iterator[dict[str, Any]],
    *,
    out_dir: Path,
    shard_prefix: str,
    max_samples: int,
    val_holdout: int = 0,
    val_out_path: Path | None = None,
    shard_size: int = 2000,
    batch_size: int = 64,
    min_dur_s: float = 0.6,
    max_dur_s: float = 16.0,
    hf_repo_id: str = "",
    hf_token: str = "",
    hf_sync_every_shards: int = 5,
    hf_root_dir: Path | None = None,
) -> dict[str, Any]:
    """Stream normalized rows, GPU-encode in length-sorted batches, and write compact `.pt` shards."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    sync_root = hf_root_dir or out_dir
    t0 = time.time()

    # Check if already completed locally or in private HF shards repo
    marker = out_dir / f".done_{shard_prefix}.json"
    rel_marker = str(marker.relative_to(sync_root)).replace("\\", "/")
    if marker.exists():
        info = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[prepare] Skipping {shard_prefix}: already extracted locally ({info})", flush=True)
        return info
    remote_files = _hf_list_files(hf_repo_id, hf_token)
    if rel_marker in remote_files:
        print(f"[prepare] Skipping {shard_prefix}: already uploaded to {hf_repo_id} ({rel_marker})", flush=True)
        return {"prefix": shard_prefix, "skipped_remote_done": True}

    # Per-shard resume: detect already-uploaded shards on HF so we NEVER re-encode completed shards!
    rel_dir_prefix = str(out_dir.relative_to(sync_root)).replace("\\", "/")
    if rel_dir_prefix == ".":
        rel_dir_prefix = ""
    else:
        rel_dir_prefix += "/"
    shard_pat = f"{rel_dir_prefix}{shard_prefix}_shard_"
    existing_remote_shards = sorted(f for f in remote_files if f.startswith(shard_pat) and f.endswith(".pt"))
    resume_shards = len(existing_remote_shards)
    val_already_remote = (
        val_out_path is not None
        and str(val_out_path.relative_to(sync_root)).replace("\\", "/") in remote_files
    )
    skip_valid_audio = resume_shards * shard_size + (val_holdout if val_already_remote else 0)
    if resume_shards > 0:
        print(
            f"[prepare:{shard_prefix}] RESUMING from shard #{resume_shards} "
            f"(skipping first {skip_valid_audio} rows already in {hf_repo_id})",
            flush=True,
        )

    pending_wavs: list[np.ndarray] = []
    pending_meta: list[dict[str, Any]] = []
    cur_shard: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    unsynced_shards: list[str] = []

    shard_idx = resume_shards
    total_train = resume_shards * shard_size
    total_sec = 0.0
    skipped = 0

    def _sync_pending_shards(force: bool = False) -> None:
        if not hf_repo_id or not hf_token:
            return
        if not force and len(unsynced_shards) < hf_sync_every_shards:
            return
        patterns = list(unsynced_shards)
        if force:
            patterns.append(rel_marker)
            if val_out_path is not None and val_out_path.exists():
                patterns.append(str(val_out_path.relative_to(sync_root)).replace("\\", "/"))
            if (sync_root / "prompt_4_auto.npy").exists():
                patterns.append("prompt_4_auto.npy")
        if not patterns:
            return
        _hf_sync_shards(
            sync_root,
            hf_repo_id,
            hf_token,
            allow_patterns=patterns,
            commit_message=f"Add {shard_prefix} shards (up to #{shard_idx - 1}, train={total_train})",
        )
        unsynced_shards.clear()

    def flush_batch() -> None:
        nonlocal shard_idx, total_train, total_sec
        if not pending_wavs:
            return
        # Sort by waveform length inside batch to minimize encoder padding waste
        order = sorted(range(len(pending_wavs)), key=lambda i: len(pending_wavs[i]))
        sorted_wavs = [pending_wavs[i] for i in order]
        encoded = encoder.encode_batch(sorted_wavs)
        for rank, orig_i in enumerate(order):
            headers, speech = encoded[rank]
            if speech.shape[0] < 2:
                continue
            meta = pending_meta[orig_i]
            item = {
                "headers": torch.from_numpy(headers),  # [4, 512] fp16
                "speech": torch.from_numpy(speech),    # [T_lfr, 512] fp16
                "text": meta["text"],
                "lang": meta["lang"],
                "source": meta["source"],
                "duration": float(meta["duration"]),
            }
            if "answer" in meta:
                item["answer"] = meta["answer"]

            total_sec += float(meta["duration"])
            if val_out_path is not None and not val_already_remote and len(val_items) < val_holdout:
                val_items.append(item)
            else:
                cur_shard.append(item)
                total_train += 1
                if len(cur_shard) >= shard_size:
                    sp = out_dir / f"{shard_prefix}_shard_{shard_idx:04d}.pt"
                    torch.save(cur_shard, str(sp))
                    unsynced_shards.append(str(sp.relative_to(sync_root)).replace("\\", "/"))
                    cur_shard.clear()
                    shard_idx += 1
                    elapsed = time.time() - t0
                    hrs = total_sec / 3600.0
                    print(
                        f"[prepare:{shard_prefix}] saved shard #{shard_idx - 1} | "
                        f"train={total_train} ({hrs:.2f}h new) val={len(val_items)} skipped={skipped} "
                        f"elapsed={elapsed:.0f}s ({total_sec / max(elapsed, 1e-3):.1f}x RT)",
                        flush=True,
                    )
                    _sync_pending_shards(force=False)
        pending_wavs.clear()
        pending_meta.clear()

    target_total = max_samples + (val_holdout if val_out_path is not None else 0)
    accepted = 0
    fast_skipped = 0
    for row in row_iter:
        if accepted >= target_total:
            break
        # Fast-skip rows already extracted & uploaded on a prior run (zero audio decode / GPU cost!)
        if fast_skipped < skip_valid_audio:
            fast_skipped += 1
            accepted += 1
            continue
        dec = _decode_audio_entry_to_16k(row["audio"])
        if dec is None:
            skipped += 1
            continue
        wav, dur = dec
        if dur < min_dur_s or dur > max_dur_s:
            skipped += 1
            continue
        meta = {
            "text": row["text"],
            "lang": row["lang"],
            "source": row["source"],
            "duration": dur,
        }
        if "answer" in row:
            meta["answer"] = row["answer"]
        pending_wavs.append(wav)
        pending_meta.append(meta)
        accepted += 1
        if len(pending_wavs) >= batch_size:
            flush_batch()

    flush_batch()
    if cur_shard:
        sp = out_dir / f"{shard_prefix}_shard_{shard_idx:04d}.pt"
        torch.save(cur_shard, str(sp))
        unsynced_shards.append(str(sp.relative_to(sync_root)).replace("\\", "/"))
        cur_shard.clear()
        shard_idx += 1

    if val_out_path is not None and val_items:
        val_out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(val_items, str(val_out_path))

    info = {
        "prefix": shard_prefix,
        "train_samples": total_train,
        "val_samples": len(val_items),
        "num_shards": shard_idx,
        "total_hours": round(total_sec / 3600.0, 3),
        "skipped": skipped,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    marker.write_text(json.dumps(info, indent=2), encoding="utf-8")
    _sync_pending_shards(force=True)
    print(f"[prepare:{shard_prefix}] DONE -> {info}", flush=True)
    return info


def prepare_stage1_asr_shards(
    out_dir: str | Path,
    *,
    max_aishell: int = 120000,
    max_wenet: int = 80000,
    max_libri: int = 15000,
    val_aishell: int = 400,
    val_wenet: int = 250,
    val_libri: int = 200,
    shard_size: int = 2000,
    batch_size: int = 64,
    device: str = "cuda",
    hf_repo_id: str = "",
    hf_token: str = "",
) -> dict[str, Any]:
    """Stream & pre-extract Stage 1 Chinese + English ASR SenseVoice features into `.pt` shards."""
    from datasets import Audio, load_dataset

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    val_dir = out_path / "val"
    val_dir.mkdir(parents=True, exist_ok=True)

    encoder = BatchedSenseVoiceUtteranceEncoder(device=device)
    np.save(str(out_path / "prompt_4_auto.npy"), encoder.prompt_4_auto)

    summary: dict[str, Any] = {}

    # 1. AISHELL-1 official test split -> val_aishell_test.pt (for reproducible CER!)
    if val_aishell > 0 and not (val_dir / "val_aishell_test.pt").exists() and not _hf_has_file(hf_repo_id, hf_token, "val/val_aishell_test.pt"):
        print("[prepare] Streaming knoveleng/aishell1-mandarin [test] for official CER eval...", flush=True)
        ds_test = load_dataset("knoveleng/aishell1-mandarin", split="test", streaming=True)
        ds_test = ds_test.cast_column("audio", Audio(decode=False))

        def _iter_aishell_test() -> Iterator[dict[str, Any]]:
            for r in ds_test:
                t = _clean_zh_text(r.get("text", ""))
                if len(t) >= 2:
                    yield {"audio": r["audio"], "text": t, "lang": "zh", "source": "aishell1_test"}

        summary["aishell1_test"] = _stream_and_extract_shards(
            encoder,
            _iter_aishell_test(),
            out_dir=val_dir,
            shard_prefix="tmp_aishell_test",
            max_samples=0,
            val_holdout=val_aishell,
            val_out_path=val_dir / "val_aishell_test.pt",
            batch_size=batch_size,
            hf_repo_id=hf_repo_id,
            hf_token=hf_token,
            hf_root_dir=out_path,
        )

    # 2. AISHELL-1 train (~120k utterances, ~150h clean Mandarin)
    if max_aishell > 0:
        print(f"[prepare] Streaming knoveleng/aishell1-mandarin [train] (max={max_aishell})...", flush=True)
        ds = load_dataset("knoveleng/aishell1-mandarin", split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))

        def _iter_aishell() -> Iterator[dict[str, Any]]:
            for r in ds:
                t = _clean_zh_text(r.get("text", ""))
                if 2 <= len(t) <= 100:
                    yield {"audio": r["audio"], "text": t, "lang": "zh", "source": "aishell1"}

        summary["aishell1_train"] = _stream_and_extract_shards(
            encoder,
            _iter_aishell(),
            out_dir=out_path,
            shard_prefix="s1_aishell",
            max_samples=max_aishell,
            shard_size=shard_size,
            batch_size=batch_size,
            hf_repo_id=hf_repo_id,
            hf_token=hf_token,
            hf_root_dir=out_path,
        )

    # 3. WenetSpeech-S (~80k utterances, ~70h diverse real-world Chinese)
    if max_wenet > 0:
        print(f"[prepare] Streaming pengyizhou/wenetspeech-subset-S [train] (max={max_wenet})...", flush=True)
        ds = load_dataset("pengyizhou/wenetspeech-subset-S", split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))

        def _iter_wenet() -> Iterator[dict[str, Any]]:
            for r in ds:
                t = _clean_zh_text(r.get("text", ""))
                if 2 <= len(t) <= 110:
                    yield {"audio": r["audio"], "text": t, "lang": "zh", "source": "wenetspeech_s"}

        summary["wenetspeech_s"] = _stream_and_extract_shards(
            encoder,
            _iter_wenet(),
            out_dir=out_path,
            shard_prefix="s1_wenet",
            max_samples=max_wenet,
            val_holdout=val_wenet,
            val_out_path=val_dir / "val_wenet.pt",
            shard_size=shard_size,
            batch_size=batch_size,
            hf_repo_id=hf_repo_id,
            hf_token=hf_token,
            hf_root_dir=out_path,
        )

    # 4. LibriSpeech train.clean.100 + validation.clean (English bilingual preservation)
    if max_libri > 0:
        if val_libri > 0 and not (val_dir / "val_libri.pt").exists() and not _hf_has_file(hf_repo_id, hf_token, "val/val_libri.pt"):
            print("[prepare] Streaming openslr/librispeech_asr [validation.clean]...", flush=True)
            ds_lv = load_dataset("openslr/librispeech_asr", "all", split="validation.clean", streaming=True)
            ds_lv = ds_lv.cast_column("audio", Audio(decode=False))

            def _iter_libri_val() -> Iterator[dict[str, Any]]:
                for r in ds_lv:
                    t = _clean_en_asr_text(r.get("text", ""))
                    if len(t) >= 4:
                        yield {"audio": r["audio"], "text": t, "lang": "en", "source": "librispeech_val"}

            summary["libri_val"] = _stream_and_extract_shards(
                encoder,
                _iter_libri_val(),
                out_dir=val_dir,
                shard_prefix="tmp_libri_val",
                max_samples=0,
                val_holdout=val_libri,
                val_out_path=val_dir / "val_libri.pt",
                batch_size=batch_size,
                hf_repo_id=hf_repo_id,
                hf_token=hf_token,
                hf_root_dir=out_path,
            )

        print(f"[prepare] Streaming openslr/librispeech_asr [train.clean.100] (max={max_libri})...", flush=True)
        ds_l = load_dataset("openslr/librispeech_asr", "all", split="train.clean.100", streaming=True)
        ds_l = ds_l.cast_column("audio", Audio(decode=False))

        def _iter_libri() -> Iterator[dict[str, Any]]:
            for r in ds_l:
                t = _clean_en_asr_text(r.get("text", ""))
                if 4 <= len(t) <= 220:
                    yield {"audio": r["audio"], "text": t, "lang": "en", "source": "librispeech"}

        summary["libri_train"] = _stream_and_extract_shards(
            encoder,
            _iter_libri(),
            out_dir=out_path,
            shard_prefix="s1_libri",
            max_samples=max_libri,
            shard_size=shard_size,
            batch_size=batch_size,
            hf_repo_id=hf_repo_id,
            hf_token=hf_token,
            hf_root_dir=out_path,
        )

    (out_path / "manifest_stage1.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _hf_sync_shards(out_path, hf_repo_id, hf_token, ["manifest_stage1.json", "prompt_4_auto.npy"], "Update Stage 1 manifest")
    return summary


def prepare_stage2_qa_shards(
    out_dir: str | Path,
    *,
    max_zh_qa: int = 55000,
    max_en_qa: int = 15000,
    val_zh_qa: int = 250,
    val_en_qa: int = 150,
    text_replay_zh: int = 25000,
    text_replay_en: int = 6000,
    shard_size: int = 2000,
    batch_size: int = 64,
    device: str = "cuda",
    hf_repo_id: str = "",
    hf_token: str = "",
) -> dict[str, Any]:
    """Stream & pre-extract Stage 2 Chinese + English Native Spoken QA shards & single-pass text replay."""
    from datasets import Audio, load_dataset

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    val_dir = out_path / "val"
    val_dir.mkdir(parents=True, exist_ok=True)

    encoder = BatchedSenseVoiceUtteranceEncoder(device=device)
    np.save(str(out_path / "prompt_4_auto.npy"), encoder.prompt_4_auto)
    summary: dict[str, Any] = {}

    # 1. Chinese Spoken QA: JerryAGENDD/chinese_speech_sft_cosy_audio (single pass: first N -> text replay, next M -> audio!)
    if max_zh_qa > 0:
        print(
            f"[prepare] Streaming JerryAGENDD/chinese_speech_sft_cosy_audio "
            f"(text_replay={text_replay_zh}, max_audio={max_zh_qa})...",
            flush=True,
        )
        ds = load_dataset("JerryAGENDD/chinese_speech_sft_cosy_audio", split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        replay_pairs_zh: list[dict[str, str]] = []
        replay_path_zh = out_path / "text_replay_zh.json"
        need_replay_zh = not replay_path_zh.exists() and not _hf_has_file(hf_repo_id, hf_token, "text_replay_zh.json") and text_replay_zh > 0

        def _iter_zh_qa() -> Iterator[dict[str, Any]]:
            for r in ds:
                q = _clean_zh_text(r.get("transcript", ""))
                a = _clean_spoken_answer(r.get("answer", ""), "zh")
                if not q or len(q) < 2 or len(q) > 120 or a is None:
                    continue
                if need_replay_zh and len(replay_pairs_zh) < text_replay_zh:
                    replay_pairs_zh.append({"question": q, "answer": a, "lang": "zh"})
                    if len(replay_pairs_zh) == text_replay_zh:
                        replay_path_zh.write_text(json.dumps(replay_pairs_zh, ensure_ascii=False), encoding="utf-8")
                        _hf_sync_shards(out_path, hf_repo_id, hf_token, ["text_replay_zh.json"], "Add Chinese text replay")
                        print(f"[prepare] Saved {len(replay_pairs_zh)} disjoint ZH text replay pairs", flush=True)
                    continue
                yield {
                    "audio": r["audio"],
                    "text": q,
                    "answer": a,
                    "lang": "zh",
                    "source": "chinese_speech_sft",
                }

        summary["zh_qa"] = _stream_and_extract_shards(
            encoder,
            _iter_zh_qa(),
            out_dir=out_path,
            shard_prefix="s2_zh_qa",
            max_samples=max_zh_qa,
            val_holdout=val_zh_qa,
            val_out_path=val_dir / "val_zh_qa.pt",
            shard_size=shard_size,
            batch_size=batch_size,
            hf_repo_id=hf_repo_id,
            hf_token=hf_token,
            hf_root_dir=out_path,
        )
        if need_replay_zh and replay_pairs_zh and not replay_path_zh.exists():
            replay_path_zh.write_text(json.dumps(replay_pairs_zh, ensure_ascii=False), encoding="utf-8")
            _hf_sync_shards(out_path, hf_repo_id, hf_token, ["text_replay_zh.json"], "Add Chinese text replay")
        summary["text_replay_zh_count"] = len(replay_pairs_zh)

    # 2. English Spoken QA: gpt-omni/VoiceAssistant-400K (single pass: first N -> text replay, next M -> audio!)
    if max_en_qa > 0:
        print(f"[prepare] Streaming gpt-omni/VoiceAssistant-400K (text_replay={text_replay_en}, max_audio={max_en_qa})...", flush=True)
        ds_en = load_dataset("gpt-omni/VoiceAssistant-400K", split="train", streaming=True)
        ds_en = ds_en.cast_column("question_audio", Audio(decode=False))
        replay_pairs_en: list[dict[str, str]] = []
        replay_path_en = out_path / "text_replay_en.json"
        need_replay_en = not replay_path_en.exists() and not _hf_has_file(hf_repo_id, hf_token, "text_replay_en.json") and text_replay_en > 0

        def _iter_en_qa() -> Iterator[dict[str, Any]]:
            for r in ds_en:
                if str(r.get("split_name", "")).lower() == "identity":
                    continue
                q = re.sub(r"\s+", " ", str(r.get("question", ""))).strip()
                a = _clean_spoken_answer(r.get("answer", ""), "en")
                if not q or len(q) < 4 or len(q) > 200 or a is None:
                    continue
                if need_replay_en and len(replay_pairs_en) < text_replay_en:
                    replay_pairs_en.append({"question": q, "answer": a, "lang": "en"})
                    if len(replay_pairs_en) == text_replay_en:
                        replay_path_en.write_text(json.dumps(replay_pairs_en, ensure_ascii=False), encoding="utf-8")
                        _hf_sync_shards(out_path, hf_repo_id, hf_token, ["text_replay_en.json"], "Add English text replay")
                        print(f"[prepare] Saved {len(replay_pairs_en)} disjoint EN text replay pairs", flush=True)
                    continue
                yield {
                    "audio": r["question_audio"],
                    "text": q,
                    "answer": a,
                    "lang": "en",
                    "source": "voiceassistant_400k",
                }

        summary["en_qa"] = _stream_and_extract_shards(
            encoder,
            _iter_en_qa(),
            out_dir=out_path,
            shard_prefix="s2_en_qa",
            max_samples=max_en_qa,
            val_holdout=val_en_qa,
            val_out_path=val_dir / "val_en_qa.pt",
            shard_size=shard_size,
            batch_size=batch_size,
            hf_repo_id=hf_repo_id,
            hf_token=hf_token,
            hf_root_dir=out_path,
        )
        if need_replay_en and replay_pairs_en and not replay_path_en.exists():
            replay_path_en.write_text(json.dumps(replay_pairs_en, ensure_ascii=False), encoding="utf-8")
            _hf_sync_shards(out_path, hf_repo_id, hf_token, ["text_replay_en.json"], "Add English text replay")
        summary["text_replay_en_count"] = len(replay_pairs_en)

    (out_path / "manifest_stage2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _hf_sync_shards(out_path, hf_repo_id, hf_token, ["manifest_stage2.json"], "Update Stage 2 manifest")
    return summary


def make_synthetic_native_audio_smoke_shards(out_dir: str | Path, num_samples: int = 64) -> Path:
    """Create tiny synthetic Stage 1 & Stage 2 shards with learnable audio->text mappings for <2min smoke tests."""
    import torch

    out_path = Path(out_dir)
    val_dir = out_path / "val"
    out_path.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    gen = torch.Generator().manual_seed(2026)
    phrases = [
        ("今天天气真不错", "是的，今天阳光明媚，很适合出去散步。", "zh"),
        ("帮我查一下北京的时间", "现在是北京时间晚上七点半。", "zh"),
        ("一加一等于几", "一加一等于二。", "zh"),
        ("What is two plus two?", "Two plus two is four.", "en"),
    ]
    protos_h = [torch.randn(4, 512, generator=gen) * 0.6 for _ in phrases]
    protos_s = [torch.randn(16, 512, generator=gen) * 0.6 for _ in phrases]

    s1_items = []
    s2_items = []
    for i in range(num_samples):
        k = i % len(phrases)
        txt, ans, lang = phrases[k]
        h = (protos_h[k] + 0.05 * torch.randn(4, 512, generator=gen)).to(torch.float16)
        s = (protos_s[k] + 0.05 * torch.randn(16, 512, generator=gen)).to(torch.float16)
        s1_items.append({"headers": h, "speech": s, "text": txt, "lang": lang, "source": "smoke", "duration": 1.0})
        s2_items.append(
            {"headers": h, "speech": s, "text": txt, "answer": ans, "lang": lang, "source": "smoke", "duration": 1.0}
        )

    torch.save(s1_items, str(out_path / "s1_smoke_shard_0000.pt"))
    torch.save(s2_items, str(out_path / "s2_smoke_shard_0000.pt"))
    torch.save(s1_items[:8], str(val_dir / "val_aishell_test.pt"))
    torch.save(s2_items[:8], str(val_dir / "val_zh_qa.pt"))
    np.save(str(out_path / "prompt_4_auto.npy"), np.zeros((4, 560), dtype=np.float32))
    (out_path / "text_replay_zh.json").write_text(
        json.dumps([{"question": t, "answer": a, "lang": l} for t, a, l in phrases], ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path
