"""Native Audio Adapter bridging SenseVoiceSmall (4 headers + 16.67Hz speech) -> RWKV-7 2.9B.

Maps SenseVoice's 4-prompt contextualized encoder output (`enc_full = [4 + T_speech, 512]`):
  - `headers = enc_full[:, 0:4, :]`  -> 4 global `[lang, emo, event, itn]` prefix embeddings `[4, 2560]`
  - `speech  = enc_full[:, 4:, :]`   -> Conv1d stride-2 (8.33Hz) + 2x TemporalResBlock + MLP -> `[T_out, 2560]`

Uses ONLY Conv1d, LayerNorm, GELU, and Linear layers with explicit padding masks so:
  1) Batched GPU training (`B > 1`) is mathematically identical to `B = 1` inference.
  2) Exports cleanly to flat numeric `.npz` (zero pickle, HF-safe) for <2ms C++20 Eigen inference.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class NativeAudioAdapterConfig:
    encoder_dim: int = 512
    rwkv_dim: int = 2560
    downsample_stride: int = 2        # 16.67Hz -> 8.33Hz (~2-3 tokens per Chinese char)
    num_res_blocks: int = 2
    res_kernel_size: int = 5          # +/- 240ms temporal receptive field per block
    res_ffn_dim: int = 1024
    header_hidden_dim: int = 1024
    mlp_hidden_dim: int = 2560
    num_header_tokens: int = 4        # SenseVoice [lang, emo, event, itn]
    dropout: float = 0.05


class TemporalResBlock(nn.Module):
    """Lightweight masked depthwise temporal Conv1d + pointwise FFN residual block."""

    def __init__(self, dim: int, kernel_size: int = 5, ffn_dim: int = 1024, dropout: float = 0.05) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd for symmetric same-padding"
        self.norm = nn.LayerNorm(dim)
        self.dw_conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
            bias=True,
        )
        self.pw_fc1 = nn.Linear(dim, ffn_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.pw_fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, D], mask: [B, T, 1] float/bool (1=valid, 0=pad)
        h = self.norm(x)
        if mask is not None:
            h = h * mask
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.pw_fc2(self.drop(self.act(self.pw_fc1(h))))
        out = x + h
        if mask is not None:
            out = out * mask
        return out


class NativeAudioAdapter(nn.Module):
    """End-to-end SenseVoice 4-header + speech adapter into RWKV-7 pre-ln0 embedding space."""

    def __init__(self, config: NativeAudioAdapterConfig | None = None) -> None:
        super().__init__()
        self.config = config or NativeAudioAdapterConfig()
        c = self.config

        # Global acoustic context branch: 4 SenseVoice headers [lang, emo, event, itn] -> [4, rwkv_dim]
        self.header_norm = nn.LayerNorm(c.encoder_dim)
        self.header_fc1 = nn.Linear(c.encoder_dim, c.header_hidden_dim)
        self.header_act = nn.GELU()
        self.header_drop = nn.Dropout(c.dropout)
        self.header_fc2 = nn.Linear(c.header_hidden_dim, c.rwkv_dim)
        self.header_scale = nn.Parameter(torch.tensor(0.15))

        # Speech sequence branch: stride-2 Conv1d -> N x TemporalResBlock -> 2-layer MLP
        self.down_conv = nn.Conv1d(
            in_channels=c.encoder_dim,
            out_channels=c.encoder_dim,
            kernel_size=c.downsample_stride,
            stride=c.downsample_stride,
            padding=0,
            bias=True,
        )
        self.res_blocks = nn.ModuleList(
            [
                TemporalResBlock(
                    dim=c.encoder_dim,
                    kernel_size=c.res_kernel_size,
                    ffn_dim=c.res_ffn_dim,
                    dropout=c.dropout,
                )
                for _ in range(c.num_res_blocks)
            ]
        )
        self.out_norm = nn.LayerNorm(c.encoder_dim)
        self.fc1 = nn.Linear(c.encoder_dim, c.mlp_hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(c.dropout)
        self.fc2 = nn.Linear(c.mlp_hidden_dim, c.rwkv_dim)
        self.out_scale = nn.Parameter(torch.tensor(0.15))

    def output_speech_len(self, raw_len: int) -> int:
        s = self.config.downsample_stride
        return (raw_len + s - 1) // s

    def forward(
        self,
        headers: torch.Tensor,
        speech: torch.Tensor,
        speech_lens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project SenseVoice encoder outputs into RWKV-7 embedding space.

        Args:
            headers: `[B, 4, D_enc]` global SenseVoice header vectors `[lang, emo, event, itn]`.
            speech: `[B, T_raw, D_enc]` speech encoder frames (16.67Hz), zero-padded on right.
            speech_lens: optional `[B]` int64 lengths of valid raw speech frames.

        Returns:
            embeds: `[B, 4 + T_out, D_rwkv]` ready for RWKV-7 `inputs_embeds` (pre-`ln0`).
            out_lens: `[B]` int64 total valid audio token lengths (`4 + ceil(speech_lens / stride)`).
        """
        b, t_raw, _ = speech.shape
        s = self.config.downsample_stride
        rem = t_raw % s
        if rem != 0:
            speech = F.pad(speech, (0, 0, 0, s - rem))

        if speech_lens is None:
            speech_lens = torch.full((b,), t_raw, dtype=torch.long, device=speech.device)
        out_speech_lens = (speech_lens + s - 1) // s

        # Zero strictly beyond valid raw speech length (so odd-length frame N gets 0 pad, matching B=1!)
        t_padded = speech.shape[1]
        raw_mask = (
            torch.arange(t_padded, device=speech.device).unsqueeze(0) < speech_lens.unsqueeze(1)
        ).unsqueeze(-1).to(dtype=speech.dtype)
        x = self.down_conv((speech * raw_mask).transpose(1, 2)).transpose(1, 2)  # [B, T_out, D_enc]

        t_out = x.shape[1]
        mask = (
            torch.arange(t_out, device=speech.device).unsqueeze(0) < out_speech_lens.unsqueeze(1)
        ).unsqueeze(-1).to(dtype=x.dtype)
        x = x * mask

        for blk in self.res_blocks:
            x = blk(x, mask=mask)

        speech_emb = self.fc2(self.drop(self.act(self.fc1(self.out_norm(x))))) * self.out_scale
        speech_emb = speech_emb * mask

        hdr_emb = (
            self.header_fc2(self.header_drop(self.header_act(self.header_fc1(self.header_norm(headers)))))
            * self.header_scale
        )

        embeds = torch.cat([hdr_emb, speech_emb], dim=1)  # [B, 4 + T_out, D_rwkv]
        total_lens = out_speech_lens + headers.shape[1]
        return embeds, total_lens

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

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
    ) -> tuple["NativeAudioAdapter", dict[str, Any]]:
        ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
        cfg = NativeAudioAdapterConfig(**ckpt["config"])
        mod = cls(cfg)
        mod.load_state_dict(ckpt["state_dict"])
        return mod, ckpt.get("extra", {})

    def export_npz(
        self,
        path: str | Path,
        *,
        prompt_4_auto: np.ndarray | None = None,
        fp16_weights: bool = False,
    ) -> Path:
        """Export adapter weights as pure numeric flat `.npz` (zero pickle, C++20 Eigen ready)."""
        arrays: dict[str, np.ndarray] = {
            "config_json": np.frombuffer(json.dumps(asdict(self.config)).encode("utf-8"), dtype=np.uint8),
        }
        w_dtype = np.float16 if fp16_weights else np.float32
        for k, v in self.state_dict().items():
            arr = v.detach().cpu().float().numpy()
            # Keep LayerNorm, bias, and scalar scales in FP32 for numerical accuracy
            if fp16_weights and arr.ndim >= 2:
                arrays[k] = arr.astype(w_dtype)
            else:
                arrays[k] = arr.astype(np.float32)
        if prompt_4_auto is not None:
            arrays["prompt_4_auto"] = np.ascontiguousarray(prompt_4_auto, dtype=np.float32)

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(out), **arrays)
        return out


def _np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _np_gelu(x: np.ndarray) -> np.ndarray:
    # Exact PyTorch nn.GELU(approximate='none') using erf
    from math import erf, sqrt

    inv_sqrt2 = 1.0 / sqrt(2.0)
    v_erf = np.vectorize(erf, otypes=[np.float32])
    return 0.5 * x * (1.0 + v_erf(x * inv_sqrt2))


def numpy_forward_native_audio_adapter(
    npz_path: str | Path,
    headers: np.ndarray,
    speech: np.ndarray,
) -> np.ndarray:
    """Reference single-utterance (`B=1`) pure-NumPy forward matching C++20 Eigen bit-for-bit.

    Args:
        headers: `[4, 512]` float32/float16 SenseVoice header vectors.
        speech:  `[T_raw, 512]` float32/float16 SenseVoice speech frames.

    Returns:
        `[4 + ceil(T_raw / stride), rwkv_dim]` float32 embeddings (pre-`ln0`).
    """
    z = np.load(str(npz_path), allow_pickle=False)
    cfg = json.loads(bytes(z["config_json"].tolist()).decode("utf-8"))
    stride = int(cfg["downsample_stride"])
    n_res = int(cfg["num_res_blocks"])

    def W(key: str) -> np.ndarray:
        return z[key].astype(np.float32)

    # 1. Global headers [4, 512] -> [4, rwkv_dim]
    h = _np_layernorm(headers.astype(np.float32), W("header_norm.weight"), W("header_norm.bias"))
    h = _np_gelu(h @ W("header_fc1.weight").T + W("header_fc1.bias"))
    hdr_emb = (h @ W("header_fc2.weight").T + W("header_fc2.bias")) * float(W("header_scale").item())

    # 2. Speech stride-2 Conv1d [T_raw, 512] -> [T_out, 512]
    sp = speech.astype(np.float32)
    t_raw, d = sp.shape
    rem = t_raw % stride
    if rem != 0:
        sp = np.pad(sp, ((0, stride - rem), (0, 0)), mode="constant")
    t_out = sp.shape[0] // stride
    # Reshape [T_out, stride, D] -> transpose to match Conv1d weight [D_out, D_in, K]
    sp_chunks = sp.reshape(t_out, stride, d)
    conv_w = W("down_conv.weight")  # [D_out, D_in, K]
    conv_b = W("down_conv.bias")
    # x[t, o] = sum_{i, k} sp_chunks[t, k, i] * conv_w[o, i, k] + conv_b[o]
    x = np.einsum("tki,oik->to", sp_chunks, conv_w) + conv_b

    # 3. TemporalResBlocks
    for idx in range(n_res):
        p = f"res_blocks.{idx}."
        r = _np_layernorm(x, W(p + "norm.weight"), W(p + "norm.bias"))
        dw_w = W(p + "dw_conv.weight")[:, 0, :]  # [D, K]
        dw_b = W(p + "dw_conv.bias")             # [D]
        k = dw_w.shape[1]
        pad = k // 2
        r_pad = np.pad(r, ((pad, pad), (0, 0)), mode="constant")
        dw_out = np.zeros_like(r)
        for j in range(k):
            dw_out += r_pad[j : j + t_out] * dw_w[:, j]
        dw_out += dw_b
        r = _np_gelu(dw_out @ W(p + "pw_fc1.weight").T + W(p + "pw_fc1.bias"))
        r = r @ W(p + "pw_fc2.weight").T + W(p + "pw_fc2.bias")
        x = x + r

    # 4. Speech MLP projection
    x = _np_layernorm(x, W("out_norm.weight"), W("out_norm.bias"))
    x = _np_gelu(x @ W("fc1.weight").T + W("fc1.bias"))
    sp_emb = (x @ W("fc2.weight").T + W("fc2.bias")) * float(W("out_scale").item())

    return np.concatenate([hdr_emb, sp_emb], axis=0).astype(np.float32)
