"""Remote Colab L4 bootstrapper for Hot-Pluggable RWKV-7 L2 Control Plugin training.

Freezes 100% of official RWKV-7 2.9B weights and trains ONLY:
  - CausalAudioProjector (with SenseVoice [emo_vec, event_vec] rich conditioning)
  - 15 KB Linear(2560 -> 3) ctrl_head
  - 10 MB BF16 RWKV-7 State Tuning `ctrl_init_state.pth`

Outputs a compact ~45 MB hot-pluggable plugin bundle under:
  `<work_dir>/outputs/<run_name>/best/` (and `final/`).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("TORCH_COMPILE_DISABLE", None)

import torch as _torch

_torch.compile = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)  # type: ignore[assignment]


def _run(cmd: list[str]) -> None:
    print(f"[colab_plugin] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def ensure_colab_dependencies() -> None:
    needed = []
    for mod, pkg in (
        ("einops", "einops"),
        ("fla", "flash-linear-attention"),
        ("funasr", "funasr"),
        ("soundfile", "soundfile"),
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
    print(f"[colab_plugin] Ensuring BlinkDL/rwkv7-g1/{model_file} ...", flush=True)
    return Path(
        hf_hub_download(
            repo_id="BlinkDL/rwkv7-g1",
            filename=model_file,
            local_dir=str(models_dir),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab L4 Hot-Pluggable L2 Plugin Training Job")
    parser.add_argument(
        "--mode",
        choices=["smoke", "prepare", "train", "all"],
        default=os.environ.get("PLUGIN_MODE", "smoke"),
    )
    parser.add_argument(
        "--model-file",
        type=str,
        default=os.environ.get("PLUGIN_MODEL_FILE", "rwkv7-g1n-2.9b-20261212-ctx65536.pth"),
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=int(os.environ.get("PLUGIN_MAX_CLIPS", "350")),
        help="SmoothConv dual-channel clips (350 clips ~= 55h raw = 110h dual perspective)",
    )
    parser.add_argument("--max-slices", type=int, default=int(os.environ.get("PLUGIN_MAX_SLICES", "160")))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("PLUGIN_STEPS", "1200")))
    parser.add_argument("--micro-batch", type=int, default=int(os.environ.get("PLUGIN_MICRO_BATCH", "2")))
    parser.add_argument("--grad-accum", type=int, default=int(os.environ.get("PLUGIN_GRAD_ACCUM", "8")))
    parser.add_argument("--lr-projector", type=float, default=float(os.environ.get("PLUGIN_LR_PROJ", "3e-4")))
    parser.add_argument("--lr-head", type=float, default=float(os.environ.get("PLUGIN_LR_HEAD", "5e-4")))
    parser.add_argument("--lr-state", type=float, default=float(os.environ.get("PLUGIN_LR_STATE", "5e-3")))
    parser.add_argument("--response-weight", type=float, default=float(os.environ.get("PLUGIN_RES_WEIGHT", "3.0")))
    parser.add_argument("--pid-weight", type=float, default=float(os.environ.get("PLUGIN_PID_WEIGHT", "0.2")))
    parser.add_argument("--work-dir", type=str, default=os.environ.get("PLUGIN_WORK_DIR", "/content/rwkv_l2_plugin"))
    parser.add_argument("--run-name", type=str, default=os.environ.get("PLUGIN_RUN_NAME", "plugin_v1"))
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
    # Purge any stale modules cached by a long-lived Colab IPython kernel after tar extraction
    for _mod_name in list(sys.modules):
        if _mod_name == "rwkv_duplex" or _mod_name.startswith("rwkv_duplex."):
            del sys.modules[_mod_name]

    _run(["nvidia-smi"])
    ensure_colab_dependencies()

    pth_path = download_base_pth(args.model_file, work_dir)
    shards_dir = work_dir / "plugin_shards"
    out_dir = work_dir / "outputs"

    if args.mode == "smoke":
        from rwkv_duplex.training.train_l2_plugin import TrainPluginConfig, run_plugin_training

        cfg = TrainPluginConfig(
            base_pth=str(pth_path),
            data_dir=str(shards_dir),
            output_dir=str(out_dir / "smoke"),
            smoke=True,
        )
        run_plugin_training(cfg)
        return

    if args.mode in ("prepare", "all"):
        from rwkv_duplex.training.prepare_smoothconv import prepare_smoothconv_plugin_shards

        prepare_smoothconv_plugin_shards(
            out_dir=shards_dir,
            max_clips=args.max_clips,
            max_slices=args.max_slices,
            device="cuda",
            cache_dir=work_dir / "hf_cache",
        )

    if args.mode in ("train", "all"):
        from rwkv_duplex.training.train_l2_plugin import TrainPluginConfig, run_plugin_training

        cfg = TrainPluginConfig(
            base_pth=str(pth_path),
            data_dir=str(shards_dir),
            output_dir=str(out_dir / args.run_name),
            max_slices=args.max_slices,
            total_steps=args.steps,
            micro_batch_size=args.micro_batch,
            grad_accum=args.grad_accum,
            lr_projector=args.lr_projector,
            lr_head=args.lr_head,
            lr_state=args.lr_state,
            class_weight_response=args.response_weight,
            pid_loss_weight=args.pid_weight,
        )
        run_plugin_training(cfg)


if __name__ == "__main__":
    main()
