"""Causal Audio Projector bridging SenseVoiceSmall (512d @ 16.67Hz) to RWKV-7 (2048/2560d @ 8.33Hz).

Strictly causal downsampling (stride=2 -> 360ms = 6 raw frames -> 3 audio tokens)
so offline Colab training and online real-time streaming inference produce
bit-for-bit identical embeddings with zero future lookahead.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class AudioProjectorConfig:
    encoder_dim: int = 512      # SenseVoiceSmall SAN-M output_size=512 (Whisper-small=768)
    rwkv_dim: int = 2560        # RWKV-7 2.9B hidden_size=2560 (1.5B=2048)
    downsample_stride: int = 2  # 16.67Hz / 2 = 8.33Hz (360ms = 6 frames -> 3 tokens)
    mlp_hidden_dim: int = 2560
    dropout: float = 0.05
    include_rich_ctx: bool = False  # Fuse SenseVoice [emo_vec, event_vec] (2*encoder_dim -> encoder_dim)


class CausalAudioProjector(nn.Module):
    """Causal strided Conv1d downsampler + 2-layer GELU MLP aligned to RWKV-7 embedding space."""

    def __init__(self, config: AudioProjectorConfig | None = None) -> None:
        super().__init__()
        self.config = config or AudioProjectorConfig()
        k = self.config.downsample_stride
        self.conv = nn.Conv1d(
            in_channels=self.config.encoder_dim,
            out_channels=self.config.encoder_dim,
            kernel_size=k,
            stride=k,
            padding=0,
            bias=True,
        )
        self.rich_proj: nn.Linear | None = None
        if self.config.include_rich_ctx:
            self.rich_proj = nn.Linear(self.config.encoder_dim * 2, self.config.encoder_dim)
            nn.init.zeros_(self.rich_proj.weight)
            nn.init.zeros_(self.rich_proj.bias)
        self.in_norm = nn.LayerNorm(self.config.encoder_dim)
        self.fc1 = nn.Linear(self.config.encoder_dim, self.config.mlp_hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.config.dropout)
        self.fc2 = nn.Linear(self.config.mlp_hidden_dim, self.config.rwkv_dim)
        self.out_scale = nn.Parameter(torch.tensor(0.15))

    def forward(
        self,
        encoder_frames: torch.Tensor,
        rich_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project encoder features `[B, T_raw, D_enc]` -> `[B, T_raw // stride, D_rwkv]`.

        Args:
            encoder_frames: `[B, T_raw, D_enc]` speech encoder frames (6 frames per 360ms slice).
            rich_ctx: optional `[B, 2*D_enc]` or `[B, T_out, 2*D_enc]` concatenated SenseVoice
                `[emotion_vec, event_vec]` context fused residually when `include_rich_ctx=True`.
        """
        b, t_raw, d_enc = encoder_frames.shape
        s = self.config.downsample_stride
        rem = t_raw % s
        if rem != 0:
            encoder_frames = F.pad(encoder_frames, (0, 0, 0, s - rem))
        x = encoder_frames.transpose(1, 2)  # [B, D_enc, T_pad]
        x = self.conv(x)                    # [B, D_enc, T_out]
        x = x.transpose(1, 2)               # [B, T_out, D_enc]
        if self.rich_proj is not None and rich_ctx is not None:
            ctx = rich_ctx
            if ctx.ndim == 2:
                ctx = ctx.unsqueeze(1)      # [B, 1, 2*D_enc] broadcasts across T_out
            x = x + self.rich_proj(ctx)
        x = self.in_norm(x)
        x = self.fc2(self.drop(self.act(self.fc1(x))))
        return x * self.out_scale

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "config": asdict(self.config),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        if extra:
            payload["extra"] = extra
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(path))

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, map_location: str | torch.device = "cpu"
    ) -> tuple["CausalAudioProjector", dict[str, Any]]:
        ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
        cfg = AudioProjectorConfig(**ckpt["config"])
        mod = cls(cfg)
        mod.load_state_dict(ckpt["state_dict"])
        return mod, ckpt.get("extra", {})
