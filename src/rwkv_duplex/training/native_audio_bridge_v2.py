"""NativeAudioBridgeV2: 4-Layer Pre-LN Transformer Audio Bridge (SenseVoice 512d -> RWKV-7 2560d).

Designed for TWO key v2 goals:
  1. Strong global acoustic-to-semantic alignment (4-layer Transformer over 8.33 Hz speech frames)
     capable of aligning to a 100% FROZEN official RWKV-7 2.9B backbone (zero catastrophic forgetting)
     or pairing with ultra-gentle r=16 KL self-distilled LoRA.
  2. Clean, standard-op ONNX export (zero custom kernels) so pure C++20 `rwkv-duplex` can run it
     directly via existing `onnxruntime.dll` with bit-exact `B=1` vs `B>1` parity.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class NativeAudioBridgeV2Config:
    encoder_dim: int = 512
    bridge_dim: int = 768
    rwkv_dim: int = 2560
    downsample_stride: int = 2
    num_header_tokens: int = 4
    header_hidden_dim: int = 1024
    num_layers: int = 4
    num_heads: int = 12
    ffn_dim: int = 3072
    mlp_hidden_dim: int = 2560
    max_pos_len: int = 512
    dropout: float = 0.05
    init_scale: float = 0.15


def _build_sinusoidal_pos_emb(max_len: int, dim: int) -> torch.Tensor:
    pe = torch.zeros(max_len, dim, dtype=torch.float32)
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TransformerBridgeBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + GELU FFN with explicit additive mask (ONNX-friendly)."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)
        self.ffn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, D], valid_mask: [B, T] bool (True = valid, False = pad)
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T, T]
        if valid_mask is not None:
            # Mask padded key positions with -1e4 (FP16/BF16 safe, zero NaN)
            key_invalid = (~valid_mask).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            scores = scores.masked_fill(key_invalid, -1e4)
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.resid_drop(self.proj(ctx))

        h2 = self.norm2(x)
        h2 = self.fc2(self.ffn_drop(F.gelu(self.fc1(h2), approximate="none")))
        x = x + self.resid_drop(h2)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class NativeAudioBridgeV2(nn.Module):
    """Maps SenseVoiceSmall 4-prompt (`[B,4,512]`) + speech (`[B,T_raw,512]`) -> RWKV-7 pre-ln0 `[B,4+T_out,2560]`."""

    def __init__(self, cfg: NativeAudioBridgeV2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or NativeAudioBridgeV2Config()
        c = self.cfg

        # 1. Global 4-header branch
        self.header_norm = nn.LayerNorm(c.encoder_dim)
        self.header_fc1 = nn.Linear(c.encoder_dim, c.header_hidden_dim)
        self.header_fc2 = nn.Linear(c.header_hidden_dim, c.rwkv_dim)
        self.header_scale = nn.Parameter(torch.tensor(float(c.init_scale)))

        # 2. Speech stride-2 Conv1d + 4-layer Transformer Bridge
        self.down_conv = nn.Conv1d(
            c.encoder_dim,
            c.bridge_dim,
            kernel_size=3,
            stride=c.downsample_stride,
            padding=1,
            bias=True,
        )
        self.down_norm = nn.LayerNorm(c.bridge_dim)
        self.register_buffer("pos_emb", _build_sinusoidal_pos_emb(c.max_pos_len, c.bridge_dim), persistent=False)
        self.blocks = nn.ModuleList(
            [
                TransformerBridgeBlock(c.bridge_dim, c.num_heads, c.ffn_dim, c.dropout)
                for _ in range(c.num_layers)
            ]
        )

        # 3. Output projection into RWKV-7 pre-ln0 embedding space
        self.out_norm = nn.LayerNorm(c.bridge_dim)
        self.fc1 = nn.Linear(c.bridge_dim, c.mlp_hidden_dim)
        self.fc2 = nn.Linear(c.mlp_hidden_dim, c.rwkv_dim)
        self.out_scale = nn.Parameter(torch.tensor(float(c.init_scale)))

    def output_length(self, speech_lens: torch.Tensor) -> torch.Tensor:
        s = self.cfg.downsample_stride
        t_out = (speech_lens + s - 1) // s
        return self.cfg.num_header_tokens + t_out

    def forward(
        self,
        headers: torch.Tensor,
        speech: torch.Tensor,
        speech_lens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, t_raw, _ = speech.shape
        s = self.cfg.downsample_stride
        if speech_lens is None:
            speech_lens = torch.full((bsz,), t_raw, device=speech.device, dtype=torch.long)

        # 1. Global headers [B, 4, 512] -> [B, 4, 2560]
        h = self.header_norm(headers)
        h = F.gelu(self.header_fc1(h), approximate="none")
        hdr_emb = self.header_fc2(h) * self.header_scale

        # 2. Zero invalid input frames BEFORE Conv1d(k=3, pad=1) so B>1 matches B=1 bit-for-bit!
        in_idx = torch.arange(t_raw, device=speech.device).unsqueeze(0)
        in_mask = in_idx < speech_lens.unsqueeze(1)
        x = speech * in_mask.unsqueeze(-1).to(speech.dtype)

        # Pad dynamically (works for both even and odd t_raw in exported ONNX without TracerWarning!)
        pad_r = (s - (t_raw % s)) % s
        x = F.pad(x, (0, 0, 0, pad_r))
        x = self.down_conv(x.transpose(1, 2)).transpose(1, 2)  # [B, T_out, D_bridge]
        t_out = x.shape[1]
        out_speech_lens = (speech_lens + s - 1) // s
        valid_mask = torch.arange(t_out, device=speech.device).unsqueeze(0) < out_speech_lens.unsqueeze(1)

        x = self.down_norm(x)
        pe = self.pos_emb[:t_out].unsqueeze(0).to(dtype=x.dtype, device=x.device)
        x = (x + pe) * valid_mask.unsqueeze(-1).to(x.dtype)

        for blk in self.blocks:
            x = blk(x, valid_mask=valid_mask)

        x = self.out_norm(x)
        x = F.gelu(self.fc1(x), approximate="none")
        sp_emb = self.fc2(x) * self.out_scale
        sp_emb = sp_emb * valid_mask.unsqueeze(-1).to(sp_emb.dtype)

        full_emb = torch.cat([hdr_emb, sp_emb], dim=1)
        total_lens = self.cfg.num_header_tokens + out_speech_lens
        return full_emb, total_lens

    def save_checkpoint(self, path: str | Path, prompt_4_auto: np.ndarray | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "arch": "NativeAudioBridgeV2",
            "config": asdict(self.cfg),
            "state_dict": {k: v.detach().cpu().float() for k, v in self.state_dict().items()},
        }
        if prompt_4_auto is not None:
            payload["prompt_4_auto"] = np.asarray(prompt_4_auto, dtype=np.float32)
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, map_location: str = "cpu"
    ) -> tuple["NativeAudioBridgeV2", np.ndarray | None]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        cfg = NativeAudioBridgeV2Config(**ckpt["config"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        p4 = ckpt.get("prompt_4_auto", None)
        return model, (np.asarray(p4, dtype=np.float32) if p4 is not None else None)

    def export_onnx(self, onnx_path: str | Path) -> None:
        """Export B=1 dynamic-length ONNX graph for zero-Python C++20 ONNX Runtime inference."""
        onnx_path = Path(onnx_path)
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        was_training = self.training
        self.eval()

        class _SingleUttWrapper(nn.Module):
            def __init__(self, inner: NativeAudioBridgeV2) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, headers: torch.Tensor, speech: torch.Tensor) -> torch.Tensor:
                emb, _ = self.inner(headers, speech, None)
                return emb

        wrapper = _SingleUttWrapper(copy.deepcopy(self).cpu().float().eval())
        dummy_h = torch.randn(1, self.cfg.num_header_tokens, self.cfg.encoder_dim, dtype=torch.float32)
        dummy_s = torch.randn(1, 25, self.cfg.encoder_dim, dtype=torch.float32)
        export_kwargs: dict[str, Any] = dict(
            input_names=["headers", "speech"],
            output_names=["rwkv_embeds"],
            dynamic_axes={"speech": {1: "t_raw"}, "rwkv_embeds": {1: "t_total"}},
            opset_version=17,
            do_constant_folding=True,
        )
        try:
            torch.onnx.export(wrapper, (dummy_h, dummy_s), str(onnx_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, (dummy_h, dummy_s), str(onnx_path), **export_kwargs)
        if was_training:
            self.train()
