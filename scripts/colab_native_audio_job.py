"""Remote Colab GPU bootstrapper for RWKV-7 Native Audio Modality training (Stage 1 ASR -> Stage 2 Spoken QA)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

if not os.environ.get("NA_HF_TOKEN"):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
else:
    os.environ["HF_TOKEN"] = os.environ["NA_HF_TOKEN"]
os.environ.pop("TORCH_COMPILE_DISABLE", None)

import torch as _torch

_torch.compile = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)  # type: ignore[assignment]


def _run(cmd: list[str]) -> None:
    print(f"[colab_native] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def ensure_colab_dependencies() -> None:
    needed = []
    for mod, pkg in (
        ("einops", "einops"),
        ("fla", "flash-linear-attention"),
        ("funasr", "funasr"),
        ("soundfile", "soundfile"),
        ("datasets", "datasets"),
        ("peft", "peft"),
        ("huggingface_hub", "huggingface_hub"),
        ("transformers", "transformers>=4.48.0"),
        ("scipy", "scipy"),
    ):
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        _run([sys.executable, "-m", "pip", "install", "-q", *needed])


def download_base_pth(model_file: str, work_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"[colab_native] Ensuring BlinkDL/rwkv7-g1/{model_file} ...", flush=True)
    return Path(
        hf_hub_download(
            repo_id="BlinkDL/rwkv7-g1",
            filename=model_file,
            local_dir=str(models_dir),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Native Audio Modality Training Job")
    parser.add_argument(
        "--mode",
        choices=["smoke", "prepare_s1", "prepare_s2", "prepare_all", "train_s1", "all_s1", "train_s2", "all_s2"],
        default=os.environ.get("NA_MODE", "smoke"),
    )
    parser.add_argument("--hf-shards-repo", type=str, default=os.environ.get("NA_HF_SHARDS_REPO", ""))
    parser.add_argument("--hf-token", type=str, default=os.environ.get("NA_HF_TOKEN", ""))
    parser.add_argument(
        "--model-file",
        type=str,
        default=os.environ.get("NA_MODEL_FILE", "rwkv7-g1n-2.9b-20261212-ctx65536.pth"),
    )
    parser.add_argument("--work-dir", type=str, default=os.environ.get("NA_WORK_DIR", "/content/rwkv_native_audio"))
    parser.add_argument("--run-name", type=str, default=os.environ.get("NA_RUN_NAME", "stage1_v1"))
    # Data sizes
    parser.add_argument("--max-aishell", type=int, default=int(os.environ.get("NA_MAX_AISHELL", "120000")))
    parser.add_argument("--max-wenet", type=int, default=int(os.environ.get("NA_MAX_WENET", "80000")))
    parser.add_argument("--max-libri", type=int, default=int(os.environ.get("NA_MAX_LIBRI", "15000")))
    parser.add_argument("--max-zh-qa", type=int, default=int(os.environ.get("NA_MAX_ZH_QA", "55000")))
    parser.add_argument("--max-en-qa", type=int, default=int(os.environ.get("NA_MAX_EN_QA", "15000")))
    # Training hyperparams
    parser.add_argument("--steps", type=int, default=int(os.environ.get("NA_STEPS", "3000")))
    parser.add_argument("--micro-batch", type=int, default=int(os.environ.get("NA_MICRO_BATCH", "8")))
    parser.add_argument("--grad-accum", type=int, default=int(os.environ.get("NA_GRAD_ACCUM", "4")))
    parser.add_argument("--lr-adapter", type=float, default=float(os.environ.get("NA_LR_ADAPTER", "3e-4")))
    parser.add_argument("--lr-lora", type=float, default=float(os.environ.get("NA_LR_LORA", "1e-5")))
    parser.add_argument("--use-lora", type=int, default=int(os.environ.get("NA_USE_LORA", "0")))
    parser.add_argument("--lora-r", type=int, default=int(os.environ.get("NA_LORA_R", "32")))
    parser.add_argument("--init-adapter", type=str, default=os.environ.get("NA_INIT_ADAPTER", ""))
    parser.add_argument("--init-peft", type=str, default=os.environ.get("NA_INIT_PEFT", ""))
    parser.add_argument("--eval-every", type=int, default=int(os.environ.get("NA_EVAL_EVERY", "300")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("NA_SAVE_EVERY", "500")))
    parser.add_argument("--eval-samples", type=int, default=int(os.environ.get("NA_EVAL_SAMPLES", "40")))
    parser.add_argument("--max-seq-len", type=int, default=int(os.environ.get("NA_MAX_SEQ_LEN", "512")))
    parser.add_argument("--ctx-multiturn-ratio", type=float, default=float(os.environ.get("NA_CTX_MULTITURN_RATIO", "0.0")))
    parser.add_argument("--text-replay-ratio", type=float, default=float(os.environ.get("NA_TEXT_REPLAY_RATIO", "0.20")))
    parser.add_argument("--asr-retain-ratio", type=float, default=float(os.environ.get("NA_ASR_RETAIN_RATIO", "0.15")))
    parser.add_argument("--multiturn-prob", type=float, default=float(os.environ.get("NA_MULTITURN_PROB", "0.0")))
    parser.add_argument("--multiturn-max-turns", type=int, default=int(os.environ.get("NA_MULTITURN_MAX_TURNS", "3")))
    parser.add_argument("--barge-in-trunc-prob", type=float, default=float(os.environ.get("NA_BARGE_IN_TRUNC_PROB", "0.25")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("NA_SEED", "2026")))
    args, _unknown = parser.parse_known_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tar_src = Path("/content/rwkv_duplex_src.tar.gz")
    src_dir = Path("/content/rwkv_duplex_src")
    if tar_src.exists():
        import tarfile

        src_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_src, "r:gz") as tf:
            tf.extractall(src_dir)
    if src_dir.exists() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    for _mod_name in list(sys.modules):
        if _mod_name == "rwkv_duplex" or _mod_name.startswith("rwkv_duplex."):
            del sys.modules[_mod_name]

    _run(["nvidia-smi"])
    ensure_colab_dependencies()

    needs_backbone = args.mode not in ("prepare_s1", "prepare_s2", "prepare_all")
    pth_path = download_base_pth(args.model_file, work_dir) if needs_backbone else Path("")
    vocab_path = Path("/content/rwkv_vocab_v20230424.txt")
    if not vocab_path.exists():
        cand = src_dir / "rwkv_vocab_v20230424.txt"
        if cand.exists():
            vocab_path = cand
    if needs_backbone and not vocab_path.exists():
        raise FileNotFoundError("rwkv_vocab_v20230424.txt not uploaded to /content/")

    shards_dir = work_dir / "shards"
    out_dir = work_dir / "outputs" / args.run_name

    if args.mode == "smoke":
        import numpy as np
        import torch
        from rwkv_duplex.training.native_audio_adapter import (
            NativeAudioAdapter,
            NativeAudioAdapterConfig,
            numpy_forward_native_audio_adapter,
        )
        from rwkv_duplex.training.train_native_audio import TrainNativeAudioConfig, run_native_audio_training

        # 0) Verify NativeAudioAdapter B>1 masked batch == B=1 == pure-NumPy .npz parity!
        adp = NativeAudioAdapter(NativeAudioAdapterConfig()).eval()
        h = torch.randn(2, 4, 512)
        s = torch.randn(2, 19, 512)
        s[0, 13:] = 99.0  # Poison padding beyond lens[0]=13 to prove mask isolates padding 100%!
        lens = torch.tensor([13, 19], dtype=torch.long)
        with torch.no_grad():
            y_batched, out_lens = adp(h, s, lens)
            y_single0, _ = adp(h[:1], s[:1, :13])
        diff_b = float((y_batched[0, : int(out_lens[0])] - y_single0[0]).abs().max().item())
        npz_tmp = work_dir / "smoke_parity.npz"
        adp.export_npz(npz_tmp)
        y_np0 = numpy_forward_native_audio_adapter(npz_tmp, h[0].numpy(), s[0, :13].numpy())
        diff_np = float(np.abs(y_single0[0].numpy() - y_np0).max())
        print(f"[SMOKE PARITY] B>1 vs B=1 max_abs_diff={diff_b:.2e} | PyTorch vs NumPy max_abs_diff={diff_np:.2e}", flush=True)
        assert diff_b < 1e-5, f"Batch masking leak: {diff_b}"
        assert diff_np < 1e-4, f"NumPy parity mismatch: {diff_np}"

        smoke_data = work_dir / "smoke_shards"
        # 1) Test Stage 1 frozen adapter + autoregressive CER eval
        cfg1 = TrainNativeAudioConfig(
            base_pth=str(pth_path),
            vocab_path=str(vocab_path),
            data_dir=str(smoke_data),
            output_dir=str(work_dir / "outputs" / "smoke_s1"),
            stage="1",
            use_lora=False,
            smoke=True,
        )
        res1 = run_native_audio_training(cfg1)
        print("[SMOKE S1 OK]", res1["final_metrics"], flush=True)
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2) Test Stage 2 LoRA + Spoken QA + safe lora_A__/lora_B__ delta export
        cfg2 = TrainNativeAudioConfig(
            base_pth=str(pth_path),
            vocab_path=str(vocab_path),
            data_dir=str(smoke_data),
            output_dir=str(work_dir / "outputs" / "smoke_s2"),
            stage="2",
            init_adapter_ckpt=str(work_dir / "outputs" / "smoke_s1" / "best" / "native_audio_adapter.pt"),
            use_lora=True,
            lora_r=16,
            lr_adapter=2e-4,
            lr_lora=5e-5,
            smoke=True,
        )
        res2 = run_native_audio_training(cfg2)
        print("[SMOKE S2 OK]", res2["final_metrics"], flush=True)
        return

    if args.mode in ("prepare_s1", "prepare_all", "all_s1"):
        from rwkv_duplex.training.prepare_native_audio import prepare_stage1_asr_shards

        prepare_stage1_asr_shards(
            shards_dir,
            max_aishell=args.max_aishell,
            max_wenet=args.max_wenet,
            max_libri=args.max_libri,
            val_aishell=min(400, max(5, args.max_aishell)),
            val_wenet=min(250, max(5, args.max_wenet)),
            val_libri=min(200, max(5, args.max_libri)),
            device="cuda",
            hf_repo_id=args.hf_shards_repo,
            hf_token=args.hf_token,
        )

    if args.mode in ("prepare_s2", "prepare_all", "all_s2"):
        from rwkv_duplex.training.prepare_native_audio import prepare_stage2_qa_shards

        prepare_stage2_qa_shards(
            shards_dir,
            max_zh_qa=args.max_zh_qa,
            max_en_qa=args.max_en_qa,
            val_zh_qa=min(250, max(5, args.max_zh_qa)),
            val_en_qa=min(150, max(5, args.max_en_qa)),
            text_replay_zh=min(25000, max(5, args.max_zh_qa)),
            text_replay_en=min(6000, max(5, args.max_en_qa)),
            device="cuda",
            hf_repo_id=args.hf_shards_repo,
            hf_token=args.hf_token,
        )

    if args.mode in ("train_s1", "all_s1"):
        if args.hf_shards_repo and args.hf_token:
            from huggingface_hub import snapshot_download

            print(f"[colab_native] Syncing Stage 1 shards from private HF repo {args.hf_shards_repo}...", flush=True)
            snapshot_download(
                repo_id=args.hf_shards_repo,
                repo_type="dataset",
                local_dir=str(shards_dir),
                token=args.hf_token,
                allow_patterns=["s1_*", "val/*", "text_replay_*.json", "prompt_4_auto.npy"],
            )
        from rwkv_duplex.training.train_native_audio import TrainNativeAudioConfig, run_native_audio_training

        cfg = TrainNativeAudioConfig(
            base_pth=str(pth_path),
            vocab_path=str(vocab_path),
            data_dir=str(shards_dir),
            output_dir=str(out_dir),
            stage="1",
            init_adapter_ckpt=args.init_adapter,
            init_peft_dir=args.init_peft,
            use_lora=bool(args.use_lora),
            lora_r=args.lora_r,
            total_steps=args.steps,
            micro_batch_size=args.micro_batch,
            grad_accum=args.grad_accum,
            max_seq_len=args.max_seq_len,
            lr_adapter=args.lr_adapter,
            lr_lora=args.lr_lora,
            asr_retain_ratio=args.asr_retain_ratio,
            text_replay_ratio=args.text_replay_ratio,
            ctx_multiturn_ratio=args.ctx_multiturn_ratio,
            multiturn_prob=args.multiturn_prob,
            multiturn_max_turns=args.multiturn_max_turns,
            barge_in_trunc_prob=args.barge_in_trunc_prob,
            eval_every_steps=args.eval_every,
            save_every_steps=args.save_every,
            eval_decode_samples=args.eval_samples,
            seed=args.seed,
            hf_backup_repo=args.hf_shards_repo,
            hf_backup_path=f"checkpoints/{args.run_name}",
            hf_token=args.hf_token,
        )
        run_native_audio_training(cfg)
        if args.hf_shards_repo and args.hf_token and (out_dir / "best").exists():
            from huggingface_hub import HfApi

            HfApi(token=args.hf_token).upload_folder(
                folder_path=str(out_dir),
                repo_id=args.hf_shards_repo,
                repo_type="dataset",
                path_in_repo=f"checkpoints/{args.run_name}",
                allow_patterns=["best/*", "best/**/*", "summary.json", "eval_samples.json"],
                commit_message=f"Upload {args.run_name} best checkpoint",
            )

    if args.mode in ("train_s2", "all_s2"):
        if args.hf_shards_repo and args.hf_token:
            from huggingface_hub import snapshot_download

            print(f"[colab_native] Syncing Stage 1+2 shards & Stage 1 best from {args.hf_shards_repo}...", flush=True)
            snapshot_download(
                repo_id=args.hf_shards_repo,
                repo_type="dataset",
                local_dir=str(shards_dir),
                token=args.hf_token,
                allow_patterns=["s1_*", "s2_*", "s3_ctx_*", "val/*", "text_replay_*.json", "prompt_4_auto.npy"],
            )
            if not args.init_adapter:
                snapshot_download(
                    repo_id=args.hf_shards_repo,
                    repo_type="dataset",
                    local_dir=str(work_dir / "outputs"),
                    token=args.hf_token,
                    allow_patterns=["checkpoints/stage1_v1/best/*"],
                )
        from rwkv_duplex.training.train_native_audio import TrainNativeAudioConfig, run_native_audio_training

        init_ckpt = args.init_adapter
        if not init_ckpt:
            for cand in (
                work_dir / "outputs" / "stage1_v2" / "best" / "native_audio_adapter.pt",
                work_dir / "outputs" / "stage1_v1" / "best" / "native_audio_adapter.pt",
                work_dir / "outputs" / "checkpoints" / "stage1_v2" / "best" / "native_audio_adapter.pt",
                work_dir / "outputs" / "checkpoints" / "stage1_v1" / "best" / "native_audio_adapter.pt",
            ):
                if cand.exists():
                    init_ckpt = str(cand)
                    break
        init_peft = args.init_peft
        if not init_peft:
            for cand in (
                work_dir / "outputs" / "stage1_v2" / "best" / "peft_lora",
                work_dir / "outputs" / "stage1_v1" / "best" / "peft_lora",
                work_dir / "outputs" / "checkpoints" / "stage1_v2" / "best" / "peft_lora",
            ):
                if cand.exists():
                    init_peft = str(cand)
                    break
        cfg = TrainNativeAudioConfig(
            base_pth=str(pth_path),
            vocab_path=str(vocab_path),
            data_dir=str(shards_dir),
            output_dir=str(out_dir),
            stage="2",
            init_adapter_ckpt=init_ckpt,
            init_peft_dir=init_peft,
            use_lora=bool(args.use_lora),
            lora_r=args.lora_r,
            total_steps=args.steps,
            micro_batch_size=args.micro_batch,
            grad_accum=args.grad_accum,
            max_seq_len=args.max_seq_len,
            lr_adapter=args.lr_adapter,
            lr_lora=args.lr_lora,
            asr_retain_ratio=args.asr_retain_ratio,
            text_replay_ratio=args.text_replay_ratio,
            ctx_multiturn_ratio=args.ctx_multiturn_ratio,
            multiturn_prob=args.multiturn_prob,
            multiturn_max_turns=args.multiturn_max_turns,
            barge_in_trunc_prob=args.barge_in_trunc_prob,
            eval_every_steps=args.eval_every,
            save_every_steps=args.save_every,
            eval_decode_samples=args.eval_samples,
            seed=args.seed,
            hf_backup_repo=args.hf_shards_repo,
            hf_backup_path=f"checkpoints/{args.run_name}",
            hf_token=args.hf_token,
        )
        run_native_audio_training(cfg)
        if args.hf_shards_repo and args.hf_token and (out_dir / "best").exists():
            from huggingface_hub import HfApi

            HfApi(token=args.hf_token).upload_folder(
                folder_path=str(out_dir),
                repo_id=args.hf_shards_repo,
                repo_type="dataset",
                path_in_repo=f"checkpoints/{args.run_name}",
                allow_patterns=["best/*", "best/**/*", "summary.json", "eval_samples.json"],
                commit_message=f"Upload {args.run_name} best checkpoint",
            )


if __name__ == "__main__":
    main()
