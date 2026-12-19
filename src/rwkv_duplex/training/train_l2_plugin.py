"""Single-Stage Hot-Pluggable L2 Control Plugin Trainer for Frozen RWKV-7 2.9B.

Freezes 100% of official RWKV-7 2.9B weights (ZERO LoRA, ZERO vocab modification,
ZERO `.pth` merging, ZERO `.rwkvq` re-quantization, 0.00% text intelligence loss)
and trains ONLY 3 lightweight hot-pluggable modules (~13.6M params, ~45 MB bundle):
  1. `CausalAudioProjector(include_rich_ctx=True)` (~8.4M params): fuses causal
     6x512 SenseVoice speech frames + `[emo_vec, event_vec]` (1024d) -> 3x2560 embeds.
  2. `ctrl_init_state` (RWKV-7 State Tuning, `[L, H, 64, 64]` = 5.24M params, 10 MB BF16):
     reprograms frozen RWKV-7 initial recurrent state into an acoustic turn-taking brain.
  3. `ctrl_head` (`Linear(2560 -> 3)`, 15 KB): reads post-`ln_out` hidden vector at every
     3rd audio token (`hidden[:, 2::3, :]`) -> `[incomplete, ignore, response]`.

Training sequence layout is 100% identical to `L2TimeSliceEngine.step_control_only`
in Plugin Mode: pure 3 audio embeddings per 360ms slice (160 slices = 57.6s in 480 tokens!).
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Keep native Triton kernels in `fla` while bypassing slow inductor fullgraph re-compiles
torch.compile = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)  # type: ignore[assignment]

from rwkv_duplex.training.audio_projector import AudioProjectorConfig, CausalAudioProjector
from rwkv_duplex.training.pid_loss import compute_pid_regularization_torch
from rwkv_duplex.training.rwkv7_convert import load_blinkdl_pth_into_fla
from rwkv_duplex.training.train_l2 import PIDDecayHookTracker


CLASS_NAMES = ("incomplete", "ignore", "response")


@dataclass
class TrainPluginConfig:
    base_pth: str
    data_dir: str
    output_dir: str
    encoder_dim: int = 512
    downsample_stride: int = 2
    include_rich_ctx: bool = True
    use_state_tuning: bool = True
    max_slices: int = 160            # 160 * 360ms = 57.6s continuous audio (480 RWKV tokens)
    total_steps: int = 1200
    warmup_steps: int = 60
    micro_batch_size: int = 2
    grad_accum: int = 8              # eff batch = 16 windows (~2,400 slices / step!)
    lr_projector: float = 3.0e-4
    lr_head: float = 5.0e-4
    lr_state: float = 5.0e-3
    weight_decay: float = 0.01
    state_weight_decay: float = 1e-4
    class_weight_incomplete: float = 1.0
    class_weight_ignore: float = 1.0
    class_weight_response: float = 3.0
    label_smoothing: float = 0.02
    pid_loss_weight: float = 0.2
    grad_clip: float = 1.0
    eval_every_steps: int = 100
    save_every_steps: int = 200
    val_ratio: float = 0.05
    smoke: bool = False
    seed: int = 2026


class PluginShardDataset:
    """Loads pre-extracted `plugin_shard_*.pt` windows into host RAM."""

    def __init__(self, shard_paths: list[str], max_slices: int = 160) -> None:
        self.samples: list[dict[str, Any]] = []
        self.max_slices = max_slices
        for sp in sorted(shard_paths):
            items = torch.load(sp, map_location="cpu", weights_only=False)
            self.samples.extend(items)
        if not self.samples:
            raise RuntimeError(f"No plugin windows found in shards: {shard_paths}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        n = min(int(s["ctrl_labels"].shape[0]), self.max_slices)
        return {
            "audio_feats": s["audio_feats"][:n],              # [N, 6, 512] fp16
            "rich_ctx": s["rich_ctx"][:n],                    # [N, 1024] fp16
            "ctrl_labels": s["ctrl_labels"][:n].long(),       # [N] int64 in {0,1,2}
            "idle_mask": s["idle_mask"][:n].bool(),           # [N] bool
        }


def make_synthetic_plugin_smoke_shards(
    out_dir: str | Path,
    *,
    num_windows: int = 48,
    encoder_dim: int = 512,
    num_slices: int = 32,
) -> list[str]:
    """Create tiny synthetic rich-ctx plugin shards with separable patterns for <2min smoke tests."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(42)
    items: list[dict[str, Any]] = []

    # Create 3 distinct acoustic prototypes so loss & Macro-F1 visibly improve during smoke test
    proto_speech = torch.randn(3, 6, encoder_dim, generator=gen) * 0.4
    proto_rich = torch.randn(3, encoder_dim * 2, generator=gen) * 0.4

    for i in range(num_windows):
        feats = torch.zeros(num_slices, 6, encoder_dim, dtype=torch.float16)
        rich = torch.zeros(num_slices, encoder_dim * 2, dtype=torch.float16)
        lbls = torch.zeros(num_slices, dtype=torch.int8)
        idle = torch.zeros(num_slices, dtype=torch.uint8)
        for s in range(num_slices):
            # Realistic cycle: 4x INCOMPLETE -> 1x RESPONSE -> 3x IGNORE
            phase = (i + s) % 8
            if phase < 4:
                c = 0
            elif phase == 4:
                c = 2
            else:
                c = 1
                idle[s] = 1
            noise_scale = 0.05 if c == 1 else 0.15
            feats[s] = (proto_speech[c] + noise_scale * torch.randn(6, encoder_dim, generator=gen)).to(
                torch.float16
            )
            rich[s] = (proto_rich[c] + noise_scale * torch.randn(encoder_dim * 2, generator=gen)).to(
                torch.float16
            )
            lbls[s] = c
        items.append(
            {
                "audio_feats": feats,
                "rich_ctx": rich,
                "ctrl_labels": lbls,
                "idle_mask": idle,
                "source_id": f"smoke_{i}",
                "perspective": 0,
            }
        )
    sp = out_path / "plugin_shard_0000.pt"
    torch.save(items, str(sp))
    np.save(str(out_path / "prompt_4_auto.npy"), np.zeros((4, 560), dtype=np.float32))
    return [str(sp)]


def _collate_plugin_batch(
    samples: list[dict[str, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    fixed_slices: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad micro-batch to ONE fixed slice count so Triton autotunes only once per run."""
    max_s = max(int(x["ctrl_labels"].shape[0]) for x in samples)
    target_s = max(max_s, fixed_slices) if fixed_slices is not None else max_s

    bsz = len(samples)
    f_shape = samples[0]["audio_feats"].shape[1:]  # (6, 512)
    r_dim = int(samples[0]["rich_ctx"].shape[-1])  # 1024

    feats_b = torch.zeros((bsz, target_s, *f_shape), dtype=dtype, device=device)
    rich_b = torch.zeros((bsz, target_s, r_dim), dtype=dtype, device=device)
    lbls_b = torch.full((bsz, target_s), -100, dtype=torch.long, device=device)
    idle_b = torch.zeros((bsz, target_s), dtype=torch.bool, device=device)

    for i, s in enumerate(samples):
        n = int(s["ctrl_labels"].shape[0])
        feats_b[i, :n] = s["audio_feats"].to(device=device, dtype=dtype)
        rich_b[i, :n] = s["rich_ctx"].to(device=device, dtype=dtype)
        lbls_b[i, :n] = s["ctrl_labels"].to(device=device)
        idle_b[i, :n] = s["idle_mask"].to(device=device)
    return feats_b, rich_b, lbls_b, idle_b


def _probe_fla_state_kv_orientation(device: torch.device) -> tuple[str, bool]:
    """Mathematically verify whether `fla`'s RWKV7 `initial_state` is `[K, V]` or `[V, K]`.

    In `RWKV-Infer4CUDA`, `load_state_from_pth` expects BlinkDL `[V, K]` on disk and
    transposes it to GPU runtime `[K, V]`. Therefore:
      - If `fla` `initial_state` is `[K, V]`: export MUST transpose (`needs_transpose_for_pth=True`).
      - If `fla` `initial_state` is `[V, K]`: export MUST NOT transpose (`needs_transpose_for_pth=False`).
    """
    from fla.ops.rwkv7 import chunk_rwkv7

    p_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    r = torch.zeros(1, 1, 1, 64, device=device, dtype=p_dtype)
    r[0, 0, 0, 0] = 1.0
    w = torch.zeros(1, 1, 1, 64, device=device, dtype=p_dtype)
    k = torch.zeros(1, 1, 1, 64, device=device, dtype=p_dtype)
    v = torch.zeros(1, 1, 1, 64, device=device, dtype=p_dtype)
    a = torch.zeros(1, 1, 1, 64, device=device, dtype=p_dtype)
    b = torch.zeros(1, 1, 1, 64, device=device, dtype=p_dtype)

    h_kv = torch.zeros(1, 1, 64, 64, device=device, dtype=torch.float32)
    h_kv[0, 0, 0, 1] = 1.0  # row=0, col=1

    o_kv, _ = chunk_rwkv7(r=r, w=w, k=k, v=v, a=a, b=b, initial_state=h_kv)
    val_kv = float(o_kv[0, 0, 0, 1].item())

    h_vk = torch.zeros(1, 1, 64, 64, device=device, dtype=torch.float32)
    h_vk[0, 0, 1, 0] = 1.0  # row=1, col=0
    o_vk, _ = chunk_rwkv7(r=r, w=w, k=k, v=v, a=a, b=b, initial_state=h_vk)
    val_vk = float(o_vk[0, 0, 0, 1].item())

    if abs(val_kv - 1.0) < 1e-2 and abs(val_vk) < 1e-2:
        return "KV", True
    if abs(val_vk - 1.0) < 1e-2 and abs(val_kv) < 1e-2:
        return "VK", False
    raise RuntimeError(
        f"Unexpected fla chunk_rwkv7 state layout probe results: val_kv={val_kv:.6f}, val_vk={val_vk:.6f}"
    )


class FlaStateTuningCacheFactory:
    """Zero-overhead builder for differentiable `fla` RWKV-7 initial state `Cache` objects.

    Constructs a fresh `fla.models.cache_utils.Cache` (falling back to `fla.models.utils.Cache`)
    with `recurrent_state=h0`, `conv_state=None`, `ffn_state=None` (matching `RWKV-Infer4CUDA`'s
    `load_state_from_pth` zero-shift init) without triggering any extra T=1 Triton compile.
    """

    def __init__(self, base_model: nn.Module) -> None:
        try:
            from fla.models.cache_utils import Cache as _FlaCache
        except ImportError:
            from fla.models.utils import Cache as _FlaCache  # type: ignore[no-redef]

        self._cache_cls = _FlaCache
        layers = getattr(base_model, "layers", None)
        if layers is None or len(layers) == 0:
            raise RuntimeError("RWKV7Model missing .layers")
        self._num_layers = len(layers)
        attn0 = layers[0].attn
        self.num_heads = int(getattr(attn0, "num_heads", 40))
        self.head_size = int(getattr(attn0, "head_dim", 64))
        self.rec_dtype = torch.float32

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def build_cache(self, ctrl_init_state: torch.Tensor, batch_size: int) -> Any:
        """Build a brand-new `fla` Cache holding live differentiable `ctrl_init_state`."""
        cache = self._cache_cls()
        for layer_idx in range(self._num_layers):
            h0 = (
                ctrl_init_state[layer_idx]
                .to(dtype=self.rec_dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1, -1)
                .contiguous()
            )
            cache.update(
                recurrent_state=h0,
                conv_state=None,
                ffn_state=None,
                layer_idx=layer_idx,
                offset=0,
            )
        return cache


def compute_control_metrics(
    preds: list[int],
    targets: list[int],
    slice_positions: list[int],
) -> dict[str, Any]:
    """Compute overall accuracy, per-class recall/precision/F1, Macro-F1, and early-vs-late acc."""
    if not targets:
        return {"overall_acc": 0.0, "macro_f1": 0.0, "per_class": {}, "early_acc": 0.0, "late_acc": 0.0}

    p = np.asarray(preds, dtype=np.int64)
    y = np.asarray(targets, dtype=np.int64)
    pos = np.asarray(slice_positions, dtype=np.int64)

    overall_acc = float((p == y).mean())
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for cid, cname in enumerate(CLASS_NAMES):
        tp = int(((p == cid) & (y == cid)).sum())
        fp = int(((p == cid) & (y != cid)).sum())
        fn = int(((p != cid) & (y == cid)).sum())
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[cname] = {
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "support": int(tp + fn),
        }

    early_mask = pos < 32
    late_mask = pos >= 64
    early_acc = float((p[early_mask] == y[early_mask]).mean()) if early_mask.any() else overall_acc
    late_acc = float((p[late_mask] == y[late_mask]).mean()) if late_mask.any() else overall_acc
    return {
        "overall_acc": round(overall_acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
        "early_acc": round(early_acc, 4),
        "late_acc": round(late_acc, 4),
    }


def export_plugin_bundle(
    out_dir: str | Path,
    *,
    projector: CausalAudioProjector,
    ctrl_head: nn.Linear,
    ctrl_init_state: nn.Parameter | None,
    needs_transpose_for_pth: bool,
    prompt_4_auto: np.ndarray | None,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Export compact (~45 MB) zero-PyTorch runtime plugin bundle + PyTorch checkpoints."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. PyTorch projector checkpoint
    extra = dict(extra_meta or {})
    if prompt_4_auto is not None:
        extra["prompt_4_auto"] = np.asarray(prompt_4_auto, dtype=np.float32)
    projector.save_checkpoint(out_path / "audio_projector.pt", extra=extra)

    # 2. Pure-NumPy audio_projector.npz (with prompt_4_auto baked in!)
    proj_arrays: dict[str, Any] = {
        "config_json": np.array(json.dumps(asdict(projector.config))),
    }
    for k, v in projector.state_dict().items():
        proj_arrays[k] = v.detach().float().cpu().numpy()
    if prompt_4_auto is not None:
        proj_arrays["prompt_4_auto"] = np.asarray(prompt_4_auto, dtype=np.float32)
    np.savez(str(out_path / "audio_projector.npz"), **proj_arrays)

    # 3. 15 KB ctrl_head.npz (`weight [3, C]` FP16 + `bias [3]` FP32)
    np.savez(
        str(out_path / "ctrl_head.npz"),
        weight=ctrl_head.weight.detach().cpu().to(torch.float16).numpy(),
        bias=ctrl_head.bias.detach().float().cpu().numpy(),
    )

    # 4. 10 MB BF16 ctrl_init_state.pth (BlinkDL `[V, K]` format for RWKV-Infer4CUDA `load_state_from_pth`)
    if ctrl_init_state is not None:
        state_sd: dict[str, torch.Tensor] = {}
        raw = ctrl_init_state.detach().cpu().float()  # [L, H, 64, 64]
        for layer_idx in range(raw.shape[0]):
            t = raw[layer_idx]  # [H, 64, 64]
            if needs_transpose_for_pth:
                t = t.transpose(1, 2).contiguous()
            state_sd[f"blocks.{layer_idx}.att.time_state"] = t.to(torch.bfloat16).contiguous()
        torch.save(state_sd, str(out_path / "ctrl_init_state.pth"))

    return out_path


def _forward_plugin_batch(
    base_model: nn.Module,
    projector: CausalAudioProjector,
    ctrl_head: nn.Linear,
    ctrl_init_state: nn.Parameter | None,
    cache_factory: FlaStateTuningCacheFactory | None,
    feats_b: torch.Tensor,
    rich_b: torch.Tensor,
    lbls_b: torch.Tensor,
    idle_b: torch.Tensor,
    class_weights: torch.Tensor,
    label_smoothing: float,
    pid_tracker: PIDDecayHookTracker,
    pid_weight: float,
    dtype: torch.dtype,
    state_use_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 3-token/slice frozen RWKV-7 forward -> post-ln_out hidden -> 3-way CE + L_PID."""
    bsz, n_slices = lbls_b.shape
    # Project [B*N, 6, 512] + [B*N, 1024] -> [B*N, 3, C] -> [B, N*3, C]
    f_flat = feats_b.reshape(bsz * n_slices, feats_b.shape[2], feats_b.shape[3])
    r_flat = rich_b.reshape(bsz * n_slices, rich_b.shape[2]) if projector.config.include_rich_ctx else None
    embeds_flat = projector(f_flat.float(), r_flat.float() if r_flat is not None else None)  # [B*N, 3, C]
    embeds_bt = embeds_flat.reshape(bsz, n_slices * 3, projector.config.rwkv_dim).to(dtype)

    past_kv = (
        cache_factory.build_cache(ctrl_init_state, bsz)
        if (ctrl_init_state is not None and cache_factory is not None)
        else None
    )

    pid_tracker.clear()
    pid_tracker.enabled = pid_weight > 0.0
    out = base_model(
        inputs_embeds=embeds_bt,
        past_key_values=past_kv,
        use_cache=state_use_cache if past_kv is not None else False,
        output_hidden_states=False,
        return_dict=True,
    )
    pid_tracker.enabled = False

    # Post-ln_out hidden vector at the 3rd audio token of every 360ms slice (matches forward_embeds_hidden_f16!)
    h_slice = out.last_hidden_state[:, 2::3, :]  # [B, N_slices, C]
    logits = ctrl_head(h_slice.float())          # [B, N_slices, 3]

    ce_loss = F.cross_entropy(
        logits.reshape(-1, 3),
        lbls_b.reshape(-1),
        weight=class_weights,
        ignore_index=-100,
        label_smoothing=label_smoothing,
    )

    if pid_weight > 0.0:
        idle_tok = idle_b.unsqueeze(-1).expand(bsz, n_slices, 3).reshape(bsz, n_slices * 3)
        pid_loss = pid_tracker.compute_loss(idle_tok)
    else:
        pid_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    pid_tracker.clear()
    total_loss = ce_loss + pid_weight * pid_loss
    return total_loss, ce_loss, pid_loss, logits


@torch.no_grad()
def _evaluate_plugin(
    base_model: nn.Module,
    projector: CausalAudioProjector,
    ctrl_head: nn.Linear,
    ctrl_init_state: nn.Parameter | None,
    cache_factory: FlaStateTuningCacheFactory | None,
    val_samples: list[dict[str, torch.Tensor]],
    class_weights: torch.Tensor,
    pid_tracker: PIDDecayHookTracker,
    pid_weight: float,
    micro_batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    fixed_slices: int | None = None,
    state_use_cache: bool = False,
    max_batches: int = 24,
) -> dict[str, Any]:
    projector.eval()
    ctrl_head.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []
    all_pos: list[int] = []
    ce_sum = 0.0
    pid_sum = 0.0
    n_batches = 0

    for start in range(0, min(len(val_samples), max_batches * micro_batch_size), micro_batch_size):
        batch = val_samples[start : start + micro_batch_size]
        feats_b, rich_b, lbls_b, idle_b = _collate_plugin_batch(
            batch, device, dtype, fixed_slices=fixed_slices
        )
        _tot, ce, pid, logits = _forward_plugin_batch(
            base_model,
            projector,
            ctrl_head,
            ctrl_init_state,
            cache_factory,
            feats_b,
            rich_b,
            lbls_b,
            idle_b,
            class_weights,
            0.0,
            pid_tracker,
            pid_weight,
            dtype,
            state_use_cache=state_use_cache,
        )
        ce_sum += float(ce.item())
        pid_sum += float(pid.item())
        n_batches += 1

        pred_ids = logits.argmax(dim=-1).cpu()
        lbls_cpu = lbls_b.cpu()
        for bi in range(lbls_cpu.shape[0]):
            valid = lbls_cpu[bi] != -100
            idxs = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            all_preds.extend(pred_ids[bi, idxs].tolist())
            all_targets.extend(lbls_cpu[bi, idxs].tolist())
            all_pos.extend(idxs.tolist())

    projector.train()
    ctrl_head.train()
    metrics = compute_control_metrics(all_preds, all_targets, all_pos)
    metrics["val_ce"] = round(ce_sum / max(1, n_batches), 4)
    metrics["val_pid"] = round(pid_sum / max(1, n_batches), 4)
    return metrics


def run_plugin_training(cfg: TrainPluginConfig) -> dict[str, Any]:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load or synthesize shards
    if cfg.smoke:
        shard_paths = make_synthetic_plugin_smoke_shards(out_dir / "smoke_shards", encoder_dim=cfg.encoder_dim)
        cfg.max_slices = 32
        cfg.total_steps = min(cfg.total_steps, 40)
        cfg.warmup_steps = min(cfg.warmup_steps, 5)
        cfg.eval_every_steps = 20
        cfg.save_every_steps = 40
        cfg.micro_batch_size = 2
        cfg.grad_accum = 2
        prompt_4_path = out_dir / "smoke_shards" / "prompt_4_auto.npy"
    else:
        shard_paths = sorted(glob.glob(str(Path(cfg.data_dir) / "plugin_shard_*.pt")))
        if not shard_paths:
            raise FileNotFoundError(f"No `plugin_shard_*.pt` found under {cfg.data_dir}")
        prompt_4_path = Path(cfg.data_dir) / "prompt_4_auto.npy"

    prompt_4_auto = np.load(str(prompt_4_path)) if prompt_4_path.exists() else None
    dataset = PluginShardDataset(shard_paths, max_slices=cfg.max_slices)
    indices = list(range(len(dataset)))
    random.Random(cfg.seed).shuffle(indices)
    n_val = max(4, int(len(indices) * cfg.val_ratio))
    val_samples = [dataset[i] for i in indices[:n_val]]
    train_indices = indices[n_val:] if len(indices) > n_val else indices
    print(
        f"[train_plugin] Loaded {len(dataset)} windows ({len(train_indices)} train / {len(val_samples)} val) "
        f"| prompt_4_auto={'yes' if prompt_4_auto is not None else 'no'}",
        flush=True,
    )

    # 2. Load 100% FROZEN official RWKV-7 2.9B backbone (drop unused lm_head to save VRAM!)
    t_load0 = time.perf_counter()
    rwkv_causal, rwkv_cfg_dict, _orig_shapes = load_blinkdl_pth_into_fla(cfg.base_pth, dtype=dtype)
    base_model = rwkv_causal.model
    del rwkv_causal
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model = base_model.to(device=device, dtype=dtype)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    hidden_size = int(rwkv_cfg_dict["hidden_size"])
    print(
        f"[train_plugin] Frozen RWKV-7 backbone loaded in {time.perf_counter() - t_load0:.1f}s "
        f"(L={rwkv_cfg_dict['num_hidden_layers']}, C={hidden_size}, 0 backbone trainable params)",
        flush=True,
    )

    # 3. Probe state orientation & build State Tuning cache factory
    fla_layout, needs_transpose_for_pth = _probe_fla_state_kv_orientation(device)
    print(
        f"[train_plugin] FLA WKV7 initial_state probe: layout=[{fla_layout}] "
        f"-> export needs_transpose_for_pth={needs_transpose_for_pth}",
        flush=True,
    )

    cache_factory: FlaStateTuningCacheFactory | None = None
    ctrl_init_state: nn.Parameter | None = None
    state_use_cache = False
    if cfg.use_state_tuning:
        cache_factory = FlaStateTuningCacheFactory(base_model)
        ctrl_init_state = nn.Parameter(
            torch.zeros(
                (cache_factory.num_layers, cache_factory.num_heads, cache_factory.head_size, cache_factory.head_size),
                dtype=torch.float32,
                device=device,
            )
        )
        print(
            f"[train_plugin] State Tuning initialized: shape={tuple(ctrl_init_state.shape)} "
            f"(fixed_slices={cfg.max_slices} -> T={cfg.max_slices * 3} tokens, single Triton autotune)",
            flush=True,
        )

    # 4. Initialize trainable plugin modules: CausalAudioProjector + 15 KB ctrl_head
    proj_cfg = AudioProjectorConfig(
        encoder_dim=cfg.encoder_dim,
        rwkv_dim=hidden_size,
        downsample_stride=cfg.downsample_stride,
        mlp_hidden_dim=hidden_size,
        dropout=0.05,
        include_rich_ctx=cfg.include_rich_ctx,
    )
    projector = CausalAudioProjector(proj_cfg).to(device=device, dtype=torch.float32)
    ctrl_head = nn.Linear(hidden_size, 3).to(device=device, dtype=torch.float32)
    nn.init.normal_(ctrl_head.weight, mean=0.0, std=0.02)
    nn.init.zeros_(ctrl_head.bias)

    n_proj = sum(p.numel() for p in projector.parameters())
    n_head = sum(p.numel() for p in ctrl_head.parameters())
    n_state = ctrl_init_state.numel() if ctrl_init_state is not None else 0
    print(
        f"[train_plugin] Trainable plugin params: projector={n_proj:,} | ctrl_head={n_head:,} | "
        f"ctrl_init_state={n_state:,} | TOTAL={n_proj + n_head + n_state:,}",
        flush=True,
    )

    param_groups: list[dict[str, Any]] = [
        {"params": list(projector.parameters()), "lr": cfg.lr_projector, "weight_decay": cfg.weight_decay},
        {"params": list(ctrl_head.parameters()), "lr": cfg.lr_head, "weight_decay": cfg.weight_decay},
    ]
    if ctrl_init_state is not None:
        param_groups.append(
            {"params": [ctrl_init_state], "lr": cfg.lr_state, "weight_decay": cfg.state_weight_decay}
        )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    def _lr_lambda(step: int) -> float:
        if step < cfg.warmup_steps:
            return float(step + 1) / float(max(1, cfg.warmup_steps))
        prog = float(step - cfg.warmup_steps) / float(max(1, cfg.total_steps - cfg.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    class_weights = torch.tensor(
        [cfg.class_weight_incomplete, cfg.class_weight_ignore, cfg.class_weight_response],
        dtype=torch.float32,
        device=device,
    )
    pid_tracker = PIDDecayHookTracker(base_model, layer_stride=4)

    # 5. Single-stage training loop
    t_train0 = time.perf_counter()
    rng = random.Random(cfg.seed + 1)
    cursor = 0
    rng.shuffle(train_indices)

    def _next_micro_batch() -> list[dict[str, torch.Tensor]]:
        nonlocal cursor
        batch: list[dict[str, torch.Tensor]] = []
        for _ in range(cfg.micro_batch_size):
            if cursor >= len(train_indices):
                cursor = 0
                rng.shuffle(train_indices)
            batch.append(dataset[train_indices[cursor]])
            cursor += 1
        return batch

    best_macro_f1 = -1.0
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    all_trainable = list(projector.parameters()) + list(ctrl_head.parameters()) + (
        [ctrl_init_state] if ctrl_init_state is not None else []
    )

    for step in range(1, cfg.total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        ce_acc = 0.0
        pid_acc = 0.0

        for _ in range(cfg.grad_accum):
            batch = _next_micro_batch()
            feats_b, rich_b, lbls_b, idle_b = _collate_plugin_batch(
                batch, device, dtype, fixed_slices=cfg.max_slices
            )
            tot_loss, ce_loss, pid_loss, _logits = _forward_plugin_batch(
                base_model,
                projector,
                ctrl_head,
                ctrl_init_state,
                cache_factory,
                feats_b,
                rich_b,
                lbls_b,
                idle_b,
                class_weights,
                cfg.label_smoothing,
                pid_tracker,
                cfg.pid_loss_weight,
                dtype,
                state_use_cache=state_use_cache,
            )
            (tot_loss / float(cfg.grad_accum)).backward()
            ce_acc += float(ce_loss.item()) / float(cfg.grad_accum)
            pid_acc += float(pid_loss.item()) / float(cfg.grad_accum)

        if step == 1 and ctrl_init_state is not None:
            sg = float(ctrl_init_state.grad.norm().item()) if ctrl_init_state.grad is not None else 0.0
            if sg <= 0.0 or not math.isfinite(sg):
                raise RuntimeError(f"Step 1 State Tuning gradient check FAILED: state_grad_norm={sg}")
            print(f"[train_plugin] Step 1 State Tuning autograd VERIFIED: state_grad_norm={sg:.4f}", flush=True)

        grad_norm = float(nn.utils.clip_grad_norm_(all_trainable, cfg.grad_clip).item())
        optimizer.step()
        scheduler.step()

        # Keep ctrl_init_state bounded inside safe FP16/BF16 numerical range
        if ctrl_init_state is not None:
            with torch.no_grad():
                ctrl_init_state.clamp_(-16.0, 16.0)

        if step == 1 or step % 20 == 0 or step == cfg.total_steps:
            elapsed = time.perf_counter() - t_train0
            st_rms = float(ctrl_init_state.detach().pow(2).mean().sqrt().item()) if ctrl_init_state is not None else 0.0
            st_max = float(ctrl_init_state.detach().abs().max().item()) if ctrl_init_state is not None else 0.0
            vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            print(
                f"[plugin step {step:4d}/{cfg.total_steps}] ce={ce_acc:.4f} pid={pid_acc:.4f} "
                f"gnorm={grad_norm:.2f} lr_p={scheduler.get_last_lr()[0]:.2e} "
                f"state_rms={st_rms:.4f} max={st_max:.3f} vram={vram_gb:.1f}GB ({elapsed:.0f}s)",
                flush=True,
            )

        if step % cfg.eval_every_steps == 0 or step == cfg.total_steps:
            val_m = _evaluate_plugin(
                base_model,
                projector,
                ctrl_head,
                ctrl_init_state,
                cache_factory,
                val_samples,
                class_weights,
                pid_tracker,
                cfg.pid_loss_weight,
                cfg.micro_batch_size,
                device,
                dtype,
                fixed_slices=cfg.max_slices,
                state_use_cache=state_use_cache,
            )
            val_m["step"] = step
            history.append(val_m)
            pc = val_m["per_class"]
            print(
                f"  >>> [VAL step {step}] ce={val_m['val_ce']:.4f} pid={val_m['val_pid']:.4f} "
                f"overall={val_m['overall_acc']*100:.1f}% macro_f1={val_m['macro_f1']*100:.1f}% | "
                f"inc(R={pc['incomplete']['recall']*100:.1f}%/P={pc['incomplete']['precision']*100:.1f}%) "
                f"ign(R={pc['ignore']['recall']*100:.1f}%/P={pc['ignore']['precision']*100:.1f}%) "
                f"res(R={pc['response']['recall']*100:.1f}%/P={pc['response']['precision']*100:.1f}%) | "
                f"early={val_m['early_acc']*100:.1f}% late={val_m['late_acc']*100:.1f}%",
                flush=True,
            )
            if val_m["macro_f1"] > best_macro_f1:
                best_macro_f1 = val_m["macro_f1"]
                best_metrics = dict(val_m)
                export_plugin_bundle(
                    out_dir / "best",
                    projector=projector,
                    ctrl_head=ctrl_head,
                    ctrl_init_state=ctrl_init_state,
                    needs_transpose_for_pth=needs_transpose_for_pth,
                    prompt_4_auto=prompt_4_auto,
                    extra_meta={"step": step, "val_metrics": val_m, "fla_layout": fla_layout},
                )
                print(f"  >>> Saved NEW BEST plugin bundle (macro_f1={best_macro_f1*100:.2f}%) -> {out_dir / 'best'}", flush=True)

        if step % cfg.save_every_steps == 0 and step < cfg.total_steps:
            export_plugin_bundle(
                out_dir / f"ckpt_{step:04d}",
                projector=projector,
                ctrl_head=ctrl_head,
                ctrl_init_state=ctrl_init_state,
                needs_transpose_for_pth=needs_transpose_for_pth,
                prompt_4_auto=prompt_4_auto,
                extra_meta={"step": step, "fla_layout": fla_layout},
            )

    pid_tracker.remove()

    # Export final bundle
    export_plugin_bundle(
        out_dir / "final",
        projector=projector,
        ctrl_head=ctrl_head,
        ctrl_init_state=ctrl_init_state,
        needs_transpose_for_pth=needs_transpose_for_pth,
        prompt_4_auto=prompt_4_auto,
        extra_meta={"step": cfg.total_steps, "best_metrics": best_metrics, "fla_layout": fla_layout},
    )

    summary = {
        "config": asdict(cfg),
        "fla_state_layout": fla_layout,
        "needs_transpose_for_pth": needs_transpose_for_pth,
        "trainable_params": {
            "projector": n_proj,
            "ctrl_head": n_head,
            "ctrl_init_state": n_state,
            "total": n_proj + n_head + n_state,
        },
        "best_metrics": best_metrics,
        "history": history,
        "elapsed_sec": round(time.perf_counter() - t_train0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "best" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_plugin] DONE in {summary['elapsed_sec']:.1f}s | best_macro_f1={best_macro_f1*100:.2f}%", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Hot-Pluggable RWKV-7 L2 Control Plugin")
    parser.add_argument("--base-pth", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-slices", type=int, default=160)
    parser.add_argument("--lr-projector", type=float, default=3e-4)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--lr-state", type=float, default=5e-3)
    parser.add_argument("--response-weight", type=float, default=3.0)
    parser.add_argument("--pid-weight", type=float, default=0.2)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--no-state-tuning", action="store_true")
    parser.add_argument("--no-rich-ctx", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = TrainPluginConfig(
        base_pth=args.base_pth,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        include_rich_ctx=not args.no_rich_ctx,
        use_state_tuning=not args.no_state_tuning,
        max_slices=args.max_slices,
        total_steps=args.steps,
        warmup_steps=args.warmup_steps,
        micro_batch_size=args.micro_batch,
        grad_accum=args.grad_accum,
        lr_projector=args.lr_projector,
        lr_head=args.lr_head,
        lr_state=args.lr_state,
        class_weight_response=args.response_weight,
        pid_loss_weight=args.pid_weight,
        eval_every_steps=args.eval_every,
        smoke=args.smoke,
    )
    run_plugin_training(cfg)


if __name__ == "__main__":
    main()
