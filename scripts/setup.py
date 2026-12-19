"""One-stop cross-platform setup wizard, preflight doctor, and model downloader.

Usage:
  # 1. Check what is ready vs missing for Phase 1 or Phase 2 L2-Hybrid:
  python scripts/setup.py --check
  python scripts/setup.py --check --config configs/phase2_l2.yaml

  # 2. Configure machine-local paths cleanly into gitignored `configs/<profile>.local.yaml`:
  python scripts/setup.py --model /path/to/rwkv7-2.9b-w8a16.rwkvq
  python scripts/setup.py --config configs/phase2_l2.yaml --model /path/to/l2.rwkvq --bundle-dir /path/to/local_bundle

  # 3. Interactive wizard (asks for paths with auto-detected defaults & writes local override):
  python scripts/setup.py

  # 4. Download pre-trained Phase 2 L2 weights or 44MB Hot-Pluggable Plugin from HuggingFace:
  python scripts/setup.py --config configs/phase2_plugin.yaml --download-l2 --l2-variant plugin
  python scripts/setup.py --config configs/phase2_l2.yaml --download-l2
  python scripts/setup.py --config configs/phase2_l2.yaml --download-l2 --l2-variant lora

  # 5. Download optional offline speech assets (Silero VAD / SenseVoice CTC head):
  python scripts/setup.py --download-vad --download-ctc
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import yaml

DEFAULT_HF_L2_REPO = "Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex"
L2_SENSEVOICE_FILES = [
    "local_bundle/sensevoice_frontend.npz",
    "local_bundle/sensevoice_encoder.onnx",
    "local_bundle/sensevoice_ctc.npz",
]
L2_BUNDLE_FILES = [
    "summary.json",
    "local_bundle/audio_projector.npz",
] + L2_SENSEVOICE_FILES
L2_PLUGIN_FILES = [
    "plugin_v1/summary.json",
    "plugin_v1/audio_projector.npz",
    "plugin_v1/ctrl_head.npz",
    "plugin_v1/ctrl_init_state.pth",
] + L2_SENSEVOICE_FILES


def get_l2_download_files(variant: str = "w8a16") -> list[str]:
    """Return exact HuggingFace repo relative paths for each L2 download variant."""
    v = variant.strip().lower()
    if v == "plugin":
        return list(L2_PLUGIN_FILES)
    if v == "w8a16":
        return ["rwkv7-g1n-2.9b-l2-w8a16.rwkvq"] + L2_BUNDLE_FILES
    if v == "lora":
        return ["l2_delta.npz", "audio_projector.pt"] + L2_BUNDLE_FILES
    if v == "fp16":
        return ["rwkv7_l2_duplex_merged.pth"] + L2_BUNDLE_FILES
    if v == "all":
        return [
            "rwkv7-g1n-2.9b-l2-w8a16.rwkvq",
            "rwkv7_l2_duplex_merged.pth",
            "l2_delta.npz",
            "audio_projector.pt",
        ] + L2_BUNDLE_FILES + [
            "plugin_v1/summary.json",
            "plugin_v1/audio_projector.npz",
            "plugin_v1/audio_projector.pt",
            "plugin_v1/ctrl_head.npz",
            "plugin_v1/ctrl_init_state.pth",
        ]
    raise ValueError(f"Unknown --l2-variant: {variant!r} (expected plugin|w8a16|lora|fp16|all)")


def _download_hf_file(repo_id: str, rel_path: str, dst: Path, endpoint: str = "") -> None:
    """Download a single file from HuggingFace Hub with resumable streaming & zero extra deps."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    base = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    url = f"{base}/{repo_id}/resolve/main/{rel_path}"

    # Support resumable download into `.part` file
    part = dst.with_suffix(dst.suffix + ".part")
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  [skip] {rel_path} already exists ({dst.stat().st_size / (1024**2):.1f} MB)")
        return

    existing_bytes = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "RWKV-Full-Duplex-Setup/1.0"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        status = getattr(resp, "status", 200)
        if status == 206:
            mode = "ab"
            total_size = existing_bytes + int(resp.headers.get("Content-Length", "0"))
        else:
            mode = "wb"
            existing_bytes = 0
            total_size = int(resp.headers.get("Content-Length", "0"))

        downloaded = existing_bytes
        last_pct = -1
        with part.open(mode) as f:
            while True:
                buf = resp.read(4 * 1024 * 1024)
                if not buf:
                    break
                f.write(buf)
                downloaded += len(buf)
                if total_size > 0:
                    pct = int(downloaded * 100 // total_size)
                    if pct >= last_pct + 5 or downloaded == total_size:
                        last_pct = pct
                        print(
                            f"\r  [get ] {rel_path}: {downloaded / (1024**2):.1f} / {total_size / (1024**2):.1f} MB ({pct}%)",
                            end="",
                            flush=True,
                        )
        print()
    part.replace(dst)


def download_l2_weights(
    target_dir: Path,
    *,
    variant: str = "w8a16",
    repo_id: str = DEFAULT_HF_L2_REPO,
    endpoint: str = "",
) -> None:
    files = get_l2_download_files(variant)
    print(f"[setup] Downloading Phase 2 L2 weights ({variant}) from {repo_id} -> {target_dir}")
    for rel in files:
        if variant.strip().lower() == "plugin":
            # Stage all 6 runtime files directly into <target_dir>/local_bundle/ for phase2_plugin.yaml
            if rel == "plugin_v1/summary.json":
                dst = target_dir / "summary.json"
            elif rel.startswith("plugin_v1/"):
                dst = target_dir / "local_bundle" / Path(rel).name
            else:
                dst = target_dir / rel
        else:
            dst = target_dir / rel
        _download_hf_file(repo_id, rel, dst, endpoint=endpoint)
    print(f"[setup] Completed Phase 2 L2 download ({variant}) into {target_dir}")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rwkv_duplex.config import (  # noqa: E402
    AppConfig,
    resolve_bridge_lib_path,
    resolve_bundle_dir,
    resolve_model_path,
    resolve_path,
    resolve_vocab_path,
)


def _fmt_status(ok: bool, required: bool = True) -> str:
    if ok:
        return "[  OK  ]"
    return "[MISS!!]" if required else "[ OPT  ]"


def run_check(config_path: str) -> bool:
    """Print a complete preflight report for the given YAML profile."""
    cfg = AppConfig.load(config_path)
    bridge = resolve_bridge_lib_path(cfg.rwkv.dll_path)
    model = resolve_model_path(cfg.rwkv.model_path, phase=cfg.duplex.phase)
    vocab = resolve_vocab_path(cfg.rwkv.vocab_path)
    tcd = resolve_path(cfg.rwkv.tune_cache_dir) if cfg.rwkv.tune_cache_dir else None
    silero = resolve_path(cfg.speech.silero_onnx_path)
    sherpa = resolve_path(cfg.speech.sherpa_model_dir)
    kokoro = resolve_path(cfg.speech.kokoro_model_dir)

    print(f"\n=== RWKV-Full-Duplex Preflight Check ({config_path}, phase={cfg.duplex.phase}) ===")
    rows: list[tuple[bool, bool, str, str]] = [
        (bridge.exists(), True, "Native Bridge (.dll/.so)", str(bridge)),
        (model.exists(), True, "RWKV Model (.rwkvq/.pth)", str(model)),
        (vocab.exists(), True, "RWKV World Vocab", str(vocab)),
        (True, False, "Tune Cache Dir", str(tcd) if tcd else "(disabled)"),
        (silero.exists(), False, "Silero VAD ONNX (opt)", f"{silero} (fallback: RMS-VAD)"),
        (kokoro.exists(), False, "Kokoro Local TTS (opt)", f"{kokoro} (fallback: Edge-TTS)"),
    ]

    if cfg.duplex.phase == 1:
        rows.append(
            (sherpa.exists(), False, "Sherpa Zipformer ASR (opt)", f"{sherpa} (fallback: Browser ASR)")
        )
    else:
        bundle = resolve_bundle_dir(cfg.duplex.phase2_bundle_dir)
        enc_ok = (bundle / "sensevoice_encoder.onnx").exists()
        fe_ok = (bundle / "sensevoice_frontend.npz").exists()
        proj_ok = (bundle / "audio_projector.npz").exists()
        ctc_ok = (bundle / "sensevoice_ctc.npz").exists()
        head_ok = (bundle / "ctrl_head.npz").exists()
        state_ok = (bundle / "ctrl_init_state.pth").exists()
        is_plugin_profile = "plugin" in str(config_path).lower()
        rows.extend(
            [
                (enc_ok, True, "L2 SenseVoice Encoder ONNX", str(bundle / "sensevoice_encoder.onnx")),
                (fe_ok, True, "L2 SenseVoice Frontend NPZ", str(bundle / "sensevoice_frontend.npz")),
                (proj_ok, True, "L2 Audio Projector NPZ", str(bundle / "audio_projector.npz")),
                (
                    ctc_ok,
                    cfg.duplex.phase2_mode == "hybrid",
                    "L2 SenseVoice CTC ASR Head",
                    str(bundle / "sensevoice_ctc.npz"),
                ),
                (head_ok, is_plugin_profile, "L2-Plugin Control Head (15KB)", str(bundle / "ctrl_head.npz")),
                (state_ok, is_plugin_profile, "L2-Plugin State Tuning (10MB)", str(bundle / "ctrl_init_state.pth")),
            ]
        )

    all_required_ok = True
    for ok, req, label, detail in rows:
        if req and not ok:
            all_required_ok = False
        print(f"  {_fmt_status(ok, req)} {label:<28} {detail}")

    print()
    if all_required_ok:
        print("READY! Start the server with:")
        if sys.platform == "win32":
            print(f"  .\\scripts\\run_server.ps1 -Config {config_path}")
        else:
            print(f"  ./scripts/run_server.sh --config {config_path}")
    else:
        print("Missing required items marked [MISS!!]. Quick fixes:")
        if not bridge.exists():
            print("  - Build native bridge: cmake -S native -B native/build -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA && cmake --build native/build --config Release")
        if not model.exists():
            print("  - Download trained L2 weights (W8A16 + audio bundle, ~3.3GB) from HuggingFace:")
            print("      python scripts/setup.py --config configs/phase2_l2.yaml --download-l2")
            print("  - Or put any RWKV-7 .rwkvq/.pth into models/ (auto-detected) / pass --model:")
            print(f"      python scripts/setup.py --config {config_path} --model /path/to/your_model.rwkvq")
        if cfg.duplex.phase == 2:
            bundle = resolve_bundle_dir(cfg.duplex.phase2_bundle_dir)
            if not (bundle / "sensevoice_ctc.npz").exists():
                print(f"  - Extract SenseVoice CTC head (25MB): python scripts/extract_sensevoice_ctc.py --out-npz \"{bundle / 'sensevoice_ctc.npz'}\"")
        print("  - Or preview the WebRTC UI right now without GPU/models: python -m rwkv_duplex.server.app --mock")
    return all_required_ok


def _update_yaml_file(target: Path, patch: dict[str, Any]) -> None:
    existing: dict[str, Any] = {}
    if target.exists():
        with target.open("r", encoding="utf-8") as f:
            existing = yaml.safe_load(f) or {}

    def _merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                _merge(dst[k], v)
            else:
                dst[k] = v
        return dst

    merged = _merge(existing, patch)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = "# Machine-local overrides generated by scripts/setup.py (gitignored)\n"
    target.write_text(
        header + yaml.safe_dump(merged, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"[setup] Updated {target}")


def _to_portable_str(path_str: str) -> str:
    """Store relative POSIX path if inside repo root, else normalized POSIX absolute path."""
    p = Path(path_str).expanduser()
    try:
        rel = p.resolve().relative_to(REPO_ROOT.resolve())
        return rel.as_posix()
    except Exception:
        return p.as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description="RWKV-Full-Duplex portable setup & preflight doctor")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Target profile YAML")
    parser.add_argument("--check", action="store_true", help="Run preflight check only (no files modified)")
    parser.add_argument("--model", type=str, default="", help="Path to RWKV-7 .rwkvq or .pth weight file")
    parser.add_argument("--vocab", type=str, default="", help="Optional custom RWKV vocab file path")
    parser.add_argument("--bridge-lib", type=str, default="", help="Optional path to rwkv_duplex_bridge.dll/.so")
    parser.add_argument("--tune-cache-dir", type=str, default="", help="Optional directory for W8A16 .tune cache")
    parser.add_argument("--bundle-dir", type=str, default="", help="Optional Phase 2 local_bundle directory")
    parser.add_argument("--download-l2", action="store_true", help="Download trained Phase 2 L2 weights & audio bundle from HuggingFace")
    parser.add_argument(
        "--l2-variant",
        type=str,
        default="auto",
        choices=["auto", "plugin", "w8a16", "lora", "fp16", "all"],
        help="Which L2 package to download: plugin (~284MB incl. SenseVoice; 44MB plugin itself for any official 2.9B), w8a16 (~3.3GB), lora (~378MB), fp16 (~5.9GB), all, or auto (infers from --config)",
    )
    parser.add_argument("--hf-repo", type=str, default=DEFAULT_HF_L2_REPO, help="HuggingFace model repo ID")
    parser.add_argument("--hf-endpoint", type=str, default="", help="Optional HF mirror URL (e.g. https://hf-mirror.com)")
    parser.add_argument("--download-vad", action="store_true", help="Download local Silero VAD ONNX (~2MB)")
    parser.add_argument("--download-ctc", action="store_true", help="Extract SenseVoiceSmall CTC head (25MB)")
    parser.add_argument("--download-speech", action="store_true", help="Download Silero VAD + Zipformer ASR + Kokoro TTS")
    args = parser.parse_args()

    cfg_path = resolve_path(args.config)
    profile_local = cfg_path.with_name(f"{cfg_path.stem}.local.yaml")
    shared_local = REPO_ROOT / "configs" / "local.yaml"

    if args.download_l2:
        variant = args.l2_variant
        if variant == "auto":
            variant = "plugin" if "plugin" in str(args.config).lower() else "w8a16"
        l2_dir = REPO_ROOT / "checkpoints" / ("g1n-2.9b-l2-plugin" if variant == "plugin" else "g1n-2.9b-l2")
        download_l2_weights(
            l2_dir,
            variant=variant,
            repo_id=args.hf_repo,
            endpoint=args.hf_endpoint,
        )

    if args.download_speech:
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "download_speech_models.py"), "--only", "all"],
            check=True,
        )
    elif args.download_vad:
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "download_speech_models.py"), "--only", "vad"],
            check=True,
        )

    if args.download_ctc:
        cfg_cur = AppConfig.load(args.config)
        bundle = resolve_bundle_dir(args.bundle_dir or cfg_cur.duplex.phase2_bundle_dir)
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "extract_sensevoice_ctc.py"),
                "--out-npz",
                str(bundle / "sensevoice_ctc.npz"),
            ],
            check=True,
        )

    has_explicit_writes = any(
        [args.model, args.vocab, args.bridge_lib, args.tune_cache_dir, args.bundle_dir]
    )

    if not args.check and not has_explicit_writes and not any(
        [args.download_l2, args.download_vad, args.download_ctc, args.download_speech]
    ):
        # Interactive wizard
        print(f"=== RWKV-Full-Duplex Interactive Setup ({args.config}) ===")
        print("Press Enter to keep the detected default.\n")
        cur = AppConfig.load(args.config)
        cur_model = resolve_model_path(cur.rwkv.model_path, phase=cur.duplex.phase)
        m_in = input(f"RWKV model path (.rwkvq / .pth) [{cur_model}]: ").strip().strip('"').strip("'")
        if m_in:
            args.model = m_in
        tc_in = input(f"Tune cache directory [{cur.rwkv.tune_cache_dir}]: ").strip().strip('"').strip("'")
        if tc_in:
            args.tune_cache_dir = tc_in
        if cur.duplex.phase == 2:
            cur_b = resolve_bundle_dir(cur.duplex.phase2_bundle_dir)
            b_in = input(f"Phase 2 local_bundle dir [{cur_b}]: ").strip().strip('"').strip("'")
            if b_in:
                args.bundle_dir = b_in
        has_explicit_writes = any([args.model, args.tune_cache_dir, args.bundle_dir])

    if has_explicit_writes:
        shared_patch: dict[str, Any] = {}
        profile_patch: dict[str, Any] = {}

        if args.bridge_lib:
            shared_patch.setdefault("rwkv", {})["dll_path"] = _to_portable_str(args.bridge_lib)
        if args.vocab:
            shared_patch.setdefault("rwkv", {})["vocab_path"] = _to_portable_str(args.vocab)
        if args.tune_cache_dir:
            shared_patch.setdefault("rwkv", {})["tune_cache_dir"] = _to_portable_str(args.tune_cache_dir)

        if args.model:
            profile_patch.setdefault("rwkv", {})["model_path"] = _to_portable_str(args.model)
        if args.bundle_dir:
            profile_patch.setdefault("duplex", {})["phase2_bundle_dir"] = _to_portable_str(args.bundle_dir)

        if shared_patch:
            _update_yaml_file(shared_local, shared_patch)
        if profile_patch:
            _update_yaml_file(profile_local, profile_patch)

    ok = run_check(args.config)
    if args.check and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
