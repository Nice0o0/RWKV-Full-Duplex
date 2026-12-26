"""Configuration schema and portable YAML/env loader for RWKV-Full-Duplex.

Path resolution supports:
1. Relative paths (resolved against repository root) and `~` home expansion.
2. `${VAR}` and `${VAR:-default}` environment-variable interpolation in YAML strings.
3. Optional gitignored local overrides (`configs/local.yaml` shared + `configs/<name>.local.yaml` per-profile).
4. Cross-platform auto-discovery for the native bridge library (`.dll` / `.so` / `.dylib`)
   and RWKV World vocabulary file.
5. Direct environment variable overrides (`RWKV_MODEL_PATH`, `RWKV_VOCAB_PATH`,
   `RWKV_BRIDGE_LIB`, `RWKV_TUNE_CACHE`, `RWKV_TUNE_CACHE_DIR`, `RWKV_PHASE2_BUNDLE_DIR`).
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def expand_env_vars(value: str) -> str:
    """Expand `${VAR}`, `${VAR:-default}`, and `~` in configuration strings."""

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2)
        env_val = os.environ.get(name)
        if env_val is not None and env_val != "":
            return env_val
        return default if default is not None else ""

    expanded = _ENV_VAR_RE.sub(_replace, value)
    if expanded.startswith("~"):
        expanded = os.path.expanduser(expanded)
    return expanded


def _expand_tree(obj: Any) -> Any:
    if isinstance(obj, str):
        return expand_env_vars(obj)
    if isinstance(obj, dict):
        return {k: _expand_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_tree(x) for x in obj]
    return obj


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def resolve_path(path_str: str | Path, base_dir: Path | None = None) -> Path:
    """Expand env vars / `~` and resolve relative paths against the repository root."""
    cleaned = expand_env_vars(os.fspath(path_str))
    p = Path(cleaned)
    if p.is_absolute():
        return p
    return (base_dir or repo_root()) / p


def resolve_cli_path(path_str: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a CLI or env path: expand env/`~`, check CWD first, then fall back to repo root."""
    cleaned = expand_env_vars(os.fspath(path_str))
    p = Path(cleaned)
    if not cleaned or p.is_absolute():
        return p
    cwd_cand = Path.cwd() / p
    if cwd_cand.exists():
        return cwd_cand
    root_cand = (base_dir or repo_root()) / p
    if root_cand.exists():
        return root_cand
    return cwd_cand


def resolve_bridge_lib_path(configured: str = "") -> Path:
    """Resolve the native RWKV-Infer4CUDA bridge library across Windows/Linux/macOS."""
    env_override = os.environ.get("RWKV_BRIDGE_LIB", "").strip()
    raw = env_override or expand_env_vars(configured).strip()
    if raw and raw.lower() != "auto":
        return resolve_cli_path(raw) if env_override else resolve_path(raw)

    root = repo_root()
    if sys.platform == "win32":
        candidates = [
            root / "native" / "build" / "Release" / "rwkv_duplex_bridge.dll",
            root / "native" / "build" / "RelWithDebInfo" / "rwkv_duplex_bridge.dll",
            root / "native" / "build" / "rwkv_duplex_bridge.dll",
        ]
    elif sys.platform == "darwin":
        candidates = [
            root / "native" / "build" / "librwkv_duplex_bridge.dylib",
            root / "native" / "build" / "Release" / "librwkv_duplex_bridge.dylib",
        ]
    else:
        candidates = [
            root / "native" / "build" / "librwkv_duplex_bridge.so",
            root / "native" / "build" / "Release" / "librwkv_duplex_bridge.so",
            root / "native" / "build" / "RelWithDebInfo" / "librwkv_duplex_bridge.so",
        ]

    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def resolve_vocab_path(configured: str = "") -> Path:
    """Resolve RWKV World vocabulary path with portable fallbacks."""
    env_override = os.environ.get("RWKV_VOCAB_PATH", "").strip()
    raw = env_override or expand_env_vars(configured).strip()
    candidates: list[Path] = []
    if raw and raw.lower() != "auto":
        candidates.append(resolve_cli_path(raw) if env_override else resolve_path(raw))
    root = repo_root()
    candidates.append(root / "assets" / "rwkv_vocab_v20230424.txt")
    infer_root = os.environ.get("RWKV_INFER_ROOT", "").strip()
    if infer_root:
        candidates.append(Path(infer_root) / "assets" / "rwkv_vocab_v20230424.txt")
    candidates.append(root.parent / "RWKV-Infer4CUDA" / "assets" / "rwkv_vocab_v20230424.txt")

    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


_DEFAULT_MODEL_PLACEHOLDERS = {
    "",
    "auto",
    "models/rwkv7-2.9b-w8a16.rwkvq",
    "checkpoints/g1n-2.9b-l2/rwkv7-g1n-2.9b-l2-w8a16.rwkvq",
    "checkpoints/g1n-2.9b-native-audio/rwkv7-g1n-2.9b-native-audio-v2.1.1-w8a16.rwkvq",
}


def resolve_model_path(configured: str = "", *, phase: int = 1) -> Path:
    """Resolve RWKV model weight path (`.rwkvq` / `.pth`) with profile-scoped auto-discovery.

    Order:
      1. Explicit `RWKV_MODEL_PATH` env var or configured path if it exists on disk.
      2. When using a default placeholder (or `"auto"`), auto-discover any `.rwkvq` (preferred)
         or `.pth` (>= 100 MB) in the mode's matching directory (`models/`, `checkpoints/g1n-2.9b-l2/`,
         or `checkpoints/g1n-2.9b-native-audio/`), without silently crossing incompatible modes.
      3. Return the configured path so callers can raise an actionable FileNotFoundError.
    """
    env_override = os.environ.get("RWKV_MODEL_PATH", "").strip()
    raw = env_override or expand_env_vars(configured).strip()
    norm_raw = raw.replace("\\", "/")
    if raw and raw.lower() != "auto":
        explicit = resolve_cli_path(raw) if env_override else resolve_path(raw)
        if explicit.exists():
            return explicit
        # If user passed a custom non-default path that does not exist, fail loudly instead of silently picking another file
        if env_override or norm_raw not in _DEFAULT_MODEL_PLACEHOLDERS:
            return explicit
    else:
        explicit = repo_root() / "models" / "rwkv7-2.9b-w8a16.rwkvq"

    root = repo_root()
    is_native_placeholder = norm_raw.startswith("checkpoints/g1n-2.9b-native-audio/")
    is_l2_placeholder = norm_raw.startswith("checkpoints/g1n-2.9b-l2/")
    is_models_placeholder = norm_raw == "models/rwkv7-2.9b-w8a16.rwkvq"

    if is_native_placeholder:
        search_roots = [root / "checkpoints" / "g1n-2.9b-native-audio"]
    elif is_l2_placeholder:
        search_roots = [root / "checkpoints" / "g1n-2.9b-l2"]
    elif is_models_placeholder:
        search_roots = [root / "models"]
    elif phase == 2:
        search_roots = [root / "models", root / "checkpoints" / "g1n-2.9b-l2"]
    else:
        search_roots = [root / "models"]

    found: list[tuple[int, Path]] = []
    for di, base in enumerate(search_roots):
        if not base.is_dir():
            continue
        for ext in ("*.rwkvq", "*.pth"):
            for p in sorted(base.glob(ext)):
                try:
                    if p.is_file() and p.stat().st_size >= 100 * 1024 * 1024:
                        found.append((di, p))
                except OSError:
                    continue

    if found:
        def _rank(item: tuple[int, Path]) -> tuple[int, int, int, str]:
            di, p = item
            is_rwkvq = 0 if p.suffix.lower() == ".rwkvq" else 1
            name_l = p.name.lower()
            ver_pref = 0 if (is_native_placeholder and "v2" in name_l) else 1
            return (di, is_rwkvq, ver_pref, p.name)

        if is_native_placeholder:
            found.sort(key=lambda item: (item[0], 0 if item[1].suffix.lower() == ".rwkvq" else 1, 0 if "v2" in item[1].name.lower() else 1))
            # Tie-break within the same (dir, ext, ver) group by descending filename so v2.2 > v2.1.1
            best_group = (
                found[0][0],
                0 if found[0][1].suffix.lower() == ".rwkvq" else 1,
                0 if "v2" in found[0][1].name.lower() else 1,
            )
            group = [p for di, p in found if (di, 0 if p.suffix.lower() == ".rwkvq" else 1, 0 if "v2" in p.name.lower() else 1) == best_group]
            return sorted(group, key=lambda p: p.name, reverse=True)[0]

        found.sort(key=_rank)
        return found[0][1]

    return explicit


def resolve_bundle_dir(configured: str = "") -> Path:
    """Resolve Phase 2 `local_bundle` directory containing SenseVoice ONNX + Projector + CTC."""
    env_override = os.environ.get("RWKV_PHASE2_BUNDLE_DIR", "").strip()
    raw = env_override or expand_env_vars(configured).strip()
    candidates: list[Path] = []
    if raw and raw.lower() != "auto":
        candidates.append(resolve_path(raw))
    root = repo_root()
    candidates.extend(
        [
            root / "checkpoints" / "g1n-2.9b-l2" / "local_bundle",
            root / "models" / "l2_bundle",
            root / "models" / "local_bundle",
        ]
    )
    for cand in candidates:
        if (cand / "sensevoice_encoder.onnx").exists() and (cand / "audio_projector.npz").exists():
            return cand
    return candidates[0]


class RWKVConfig(BaseModel):
    backend: Literal["native", "mock"] = "native"
    dll_path: str = "auto"
    model_path: str = "models/rwkv7-2.9b-w8a16.rwkvq"
    vocab_path: str = "assets/rwkv_vocab_v20230424.txt"
    tune_cache: str = ""
    tune_cache_dir: str = "cache/tune"
    use_wkv32: bool = False
    chunk_load: bool = False
    cmix_sparse: str = "no-fc"
    cuda_graph: bool = True
    initial_state_pth: str = ""
    prefill_chunk_size: int = 128


class SamplingConfig(BaseModel):
    temperature: float = 0.7
    top_k: int = 20
    top_p: float = 0.35
    alpha_presence: float = 0.4
    alpha_frequency: float = 0.2
    alpha_decay: float = 0.996
    max_tokens_per_turn: int = 256
    # Only stop on true EOS (0); paragraph breaks (261 = '\n\n') are normal in RWKV-7 G1!
    stop_tokens: list[int] = Field(default_factory=lambda: [0])


class PIDGateConfig(BaseModel):
    enabled: bool = True
    silence_freeze_ms: int = 300
    pre_roll_ms: int = 240


class TurnTakingConfig(BaseModel):
    vad_speech_threshold: float = 0.55
    barge_in_vad_threshold: float = 0.78
    rms_speech_threshold: float = 0.032
    nearfield_rms_threshold: float = 0.018
    end_of_turn_silence_ms: int = 480
    browser_endpoint_silence_ms: int = 750
    browser_partial_timeout_ms: int = 1600
    max_listening_ms: int = 12000
    barge_in_min_speech_ms: int = 180
    barge_in_confirm_ms: int = 400
    playback_jitter_compensation_ms: int = 60


class DuplexConfig(BaseModel):
    phase: Literal[1, 2] = 1
    timeslice_ms: int = 360
    ring_buffer_capacity: int = 64
    snapshot_interval_chars: int = 4
    phase2_bundle_dir: str = "checkpoints/g1n-2.9b-l2/local_bundle"
    phase2_native_adapter_path: str = ""
    phase2_mode: Literal["hybrid", "pure_l2"] = "hybrid"
    phase2_asr_language: str = "auto"
    phase2_use_rich_tags: bool = True
    phase2_response_threshold: float = 0.45
    phase2_max_tokens_per_slice: int = 8
    system_prompt: str = (
        "你是一个自然、亲切、反应敏捷的实时语音助手。"
        "请始终用口语化、简短精炼的中文直接回答，每次回复控制在1到3句以内，"
        "不要输出Markdown格式、列表符号、代码块或思考过程标签。"
    )
    pid_gate: PIDGateConfig = Field(default_factory=PIDGateConfig)
    turn_taking: TurnTakingConfig = Field(default_factory=TurnTakingConfig)


class SpeechConfig(BaseModel):
    sample_rate_in: int = 16000
    sample_rate_out: int = 24000
    vad_backend: Literal["silero", "rms", "auto"] = "auto"
    silero_onnx_path: str = "models/silero_vad.onnx"
    asr_backend: Literal["sherpa", "mock", "auto"] = "auto"
    sherpa_model_dir: str = "models/sherpa-onnx-streaming-zipformer-bilingual-zh-en"
    tts_backend: Literal["kokoro", "edge", "tone", "auto"] = "auto"
    kokoro_model_dir: str = "models/kokoro-v1.1-zh"
    edge_tts_voice: str = "zh-CN-XiaoxiaoNeural"
    edge_tts_voice_en: str = "en-US-AriaNeural"


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765


class AppConfig(BaseModel):
    rwkv: RWKVConfig = Field(default_factory=RWKVConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    duplex: DuplexConfig = Field(default_factory=DuplexConfig)
    speech: SpeechConfig = Field(default_factory=SpeechConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    @classmethod
    def load(
        cls,
        config_path: str | Path | None = None,
        *,
        load_local_overrides: bool = True,
    ) -> "AppConfig":
        """Load YAML config with optional gitignored local overrides and env overrides.

        Merge order (lowest -> highest precedence):
          1. Pydantic defaults
          2. Selected YAML config (`configs/default.yaml` or `--config <path>`)
          3. Optional shared `configs/local.yaml` (machine-wide overrides such as `tune_cache_dir`)
          4. Optional per-config override `<stem>.local.yaml` (e.g. `default.local.yaml`)
          5. Explicit environment variables (`RWKV_MODEL_PATH`, `RWKV_VOCAB_PATH`, ...)
        """
        path = (
            resolve_cli_path(str(config_path))
            if config_path is not None
            else repo_root() / "configs" / "default.yaml"
        )
        merged: dict[str, Any] = {}

        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                merged = _deep_merge(merged, yaml.safe_load(f) or {})

        if load_local_overrides:
            shared_local = repo_root() / "configs" / "local.yaml"
            if shared_local.exists() and shared_local.resolve() != path.resolve():
                with shared_local.open("r", encoding="utf-8") as f:
                    merged = _deep_merge(merged, yaml.safe_load(f) or {})

        if load_local_overrides and not path.name.endswith(".local.yaml"):
            per_profile_local = path.with_name(f"{path.stem}.local.yaml")
            if per_profile_local.exists():
                with per_profile_local.open("r", encoding="utf-8") as f:
                    merged = _deep_merge(merged, yaml.safe_load(f) or {})

        merged = _expand_tree(merged)
        cfg = cls.model_validate(merged)

        # Apply explicit environment variable overrides last so env vars always win
        if env_model := os.environ.get("RWKV_MODEL_PATH", "").strip():
            cfg.rwkv.model_path = expand_env_vars(env_model)
        if env_vocab := os.environ.get("RWKV_VOCAB_PATH", "").strip():
            cfg.rwkv.vocab_path = expand_env_vars(env_vocab)
        if env_lib := os.environ.get("RWKV_BRIDGE_LIB", "").strip():
            cfg.rwkv.dll_path = expand_env_vars(env_lib)
        if env_tc := os.environ.get("RWKV_TUNE_CACHE", "").strip():
            cfg.rwkv.tune_cache = expand_env_vars(env_tc)
        if env_tcd := os.environ.get("RWKV_TUNE_CACHE_DIR", "").strip():
            cfg.rwkv.tune_cache_dir = expand_env_vars(env_tcd)
        if env_bundle := os.environ.get("RWKV_PHASE2_BUNDLE_DIR", "").strip():
            cfg.duplex.phase2_bundle_dir = expand_env_vars(env_bundle)
        if env_na := os.environ.get("RWKV_NATIVE_ADAPTER_PATH", "").strip():
            cfg.duplex.phase2_native_adapter_path = expand_env_vars(env_na)
        return cfg
