"""Configuration schema and YAML loader for RWKV-Full-Duplex."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


def repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path_str: str, base_dir: Path | None = None) -> Path:
    """Resolve relative paths against the repository root (or base_dir)."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (base_dir or repo_root()) / p


class RWKVConfig(BaseModel):
    backend: Literal["native", "mock"] = "native"
    dll_path: str = "native/build/Release/rwkv_duplex_bridge.dll"
    model_path: str = "G:/models/rwkv7-2.9b-g1m/g1m-2.9b-w8a16.rwkvq"
    vocab_path: str = "G:/RWKV-Infra/RWKV-Infer4CUDA/assets/rwkv_vocab_v20230424.txt"
    tune_cache: str = (
        "G:/RWKV-Infra/g1m-2.9b-w8a16.NVIDIA_GeForce_RTX_5070_Ti_Laptop_GPU.w8a16.tune"
    )
    tune_cache_dir: str = "G:/RWKV-Infra"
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
    pre_roll_ms: int = 160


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
    phase2_mode: Literal["hybrid", "pure_l2"] = "hybrid"
    phase2_asr_language: str = "zh"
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
    def load(cls, config_path: str | Path | None = None) -> "AppConfig":
        path = (
            Path(config_path)
            if config_path is not None
            else repo_root() / "configs" / "default.yaml"
        )
        if not path.exists():
            return cls()
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)
