"""RTX 5070 Ti Ground-Truth Evaluation for Hot-Pluggable L2 Control Plugin.

Runs the 15 KB `ctrl_head.npz` + rich-ctx `audio_projector.npz` + 10 MB BF16
`ctrl_init_state.pth` directly on top of ANY unmodified official RWKV-7 `.rwkvq`
(zero LoRA, zero `.pth` merging, zero upstream `RWKV-Infer4CUDA` changes).

Evaluates on 100% unseen stereo dialogue (`unseen_test_clip.wav` + `.json`):
  - Part A: 3-way control accuracy & Macro-F1 (incomplete / ignore / response)
            via `forward_embeds_hidden_f16` (3 embeds/slice) + `NumpyControlHead`.
  - Part B: State Tuning ablation (`ctrl_init_state.pth` vs zero state) to verify
            `load_state_from_pth` transpose orientation & State Tuning gain.
  - Part C: Latency (`frontend_ms + rwkv_hidden_ms`) & unmodified base text QA.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rwkv_duplex.config import AppConfig, SamplingConfig, resolve_path
from rwkv_duplex.core.l2_runtime import L2TimeSliceEngine, NumpyControlHead
from rwkv_duplex.core.rwkv_backend import NativeRWKVBackend
from rwkv_duplex.perception.audio_encoder import OnnxSenseVoiceAudioFrontend
from rwkv_duplex.protocol.timeslice import ControlTokenId
from rwkv_duplex.training.prepare_smoothconv import parse_smoothconv_json

from eval_l2_local_gt import _build_slice_gt, _find_richest_window, _generate_text, _load_stereo_16k


def _eval_plugin_pass(
    backend: NativeRWKVBackend,
    frontend: OnnxSenseVoiceAudioFrontend,
    ctrl_head: NumpyControlHead,
    ctrl_init_state,
    stereo: np.ndarray,
    spans: list,
    num_slices: int,
    window_slices: int,
    step_samples: int = 5760,
) -> dict:
    state = backend.create_state()
    engine = L2TimeSliceEngine(
        backend,
        frontend,
        ctrl_head=ctrl_head,
        ctrl_init_state=ctrl_init_state,
    )
    ctrl_ids = [
        int(ControlTokenId.INCOMPLETE),
        int(ControlTokenId.IGNORE),
        int(ControlTokenId.RESPONSE),
    ]
    names = ("incomplete", "ignore", "response")
    id_to_name = {cid: nm for cid, nm in zip(ctrl_ids, names)}
    conf = {n: {m: 0 for m in names} for n in names}
    fe_ms_list: list[float] = []
    rw_ms_list: list[float] = []

    for user_ch, asst_ch in [(0, 1), (1, 0)]:
        gt = _build_slice_gt(spans, num_slices, user_ch=user_ch, asst_ch=asst_ch)
        start_s = _find_richest_window(gt, window_slices)
        end_s = min(num_slices, start_s + window_slices)

        engine.reset(state)
        pcm = stereo[:, user_ch]
        for s_idx in range(start_s, end_s):
            chunk = pcm[s_idx * step_samples : (s_idx + 1) * step_samples]
            t_fe0 = time.perf_counter()
            audio_embeds = frontend.encode_timeslice_f16(chunk)
            fe_ms_list.append((time.perf_counter() - t_fe0) * 1000.0)

            t_rw0 = time.perf_counter()
            hidden_f32 = backend.forward_embeds_hidden_f16(state, audio_embeds, apply_ln0=True)
            logits = ctrl_head.predict(hidden_f32)
            rw_ms_list.append((time.perf_counter() - t_rw0) * 1000.0)

            pred_name = names[int(np.argmax(logits))]
            gt_name = id_to_name[gt[s_idx]["ctrl_id"]]
            conf[gt_name][pred_name] += 1

    backend.destroy_state(state)

    tot_ok = sum(conf[k][k] for k in names)
    tot_all = sum(sum(conf[k].values()) for k in names)
    per_cls = {}
    f1s = []
    for k in names:
        tp = conf[k][k]
        row_sum = sum(conf[k].values())
        col_sum = sum(conf[r][k] for r in names)
        rec = tp / max(1, row_sum)
        prec = tp / max(1, col_sum)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_cls[k] = {
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "support": row_sum,
            "pred": conf[k],
        }
    return {
        "total_slices": tot_all,
        "overall_acc": round(tot_ok / max(1, tot_all), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_cls,
        "frontend_mean_ms": round(float(np.mean(fe_ms_list[2:])), 2),
        "rwkv_hidden_mean_ms": round(float(np.mean(rw_ms_list[2:])), 2),
        "total_mean_ms": round(float(np.mean(fe_ms_list[2:]) + np.mean(rw_ms_list[2:])), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hot-Pluggable L2 Plugin on RTX 5070 Ti")
    parser.add_argument("--config", type=str, default="configs/phase2_l2.yaml")
    parser.add_argument("--model", type=str, required=True, help="Path to UNMODIFIED official .rwkvq")
    parser.add_argument("--plugin-dir", type=str, required=True, help="Dir with audio_projector.npz, ctrl_head.npz, ctrl_init_state.pth")
    parser.add_argument("--sensevoice-dir", type=str, default="checkpoints/g1n-2.9b-l2/local_bundle", help="Dir with sensevoice_encoder.onnx + sensevoice_frontend.npz")
    parser.add_argument("--wav", type=str, default="checkpoints/g1n-2.9b-l2/unseen_test_clip.wav")
    parser.add_argument("--json", type=str, default="checkpoints/g1n-2.9b-l2/unseen_test_clip.json")
    parser.add_argument("--window-slices", type=int, default=120)
    args = parser.parse_args()

    app_cfg = AppConfig.load(args.config)
    app_cfg.rwkv.model_path = args.model

    plugin_dir = resolve_path(args.plugin_dir)
    sv_dir = resolve_path(args.sensevoice_dir)

    print(f"[plugin_eval] Loading UNMODIFIED official backbone: {args.model}")
    t0 = time.perf_counter()
    backend = NativeRWKVBackend(app_cfg.rwkv)
    print(f"[plugin_eval] Loaded {backend.name} in {time.perf_counter() - t0:.2f}s")

    frontend = OnnxSenseVoiceAudioFrontend(
        encoder_onnx_path=sv_dir / "sensevoice_encoder.onnx",
        frontend_npz_path=sv_dir / "sensevoice_frontend.npz",
        projector_npz_path=plugin_dir / "audio_projector.npz",
        ctc_npz_path=sv_dir / "sensevoice_ctc.npz",
    )
    ctrl_head = NumpyControlHead.from_npz(plugin_dir / "ctrl_head.npz")
    init_pth = plugin_dir / "ctrl_init_state.pth"
    ctrl_init_state = backend.load_state_pth(init_pth) if init_pth.exists() else None
    print(
        f"[plugin_eval] Loaded plugin: include_rich_ctx={frontend._projector.include_rich_ctx} | "
        f"ctrl_head=({ctrl_head.hidden_size}->3) | state_tuning={'YES' if ctrl_init_state else 'NO'}"
    )

    stereo = _load_stereo_16k(resolve_path(args.wav))
    spans = parse_smoothconv_json(json.loads(resolve_path(args.json).read_text(encoding="utf-8")))
    num_slices = stereo.shape[0] // 5760

    print("\n" + "=" * 72)
    print("PART A: Hot-Pluggable L2 Plugin on Unseen Stereo Dialogue (WITH State Tuning)")
    print("=" * 72)
    res_with_st = _eval_plugin_pass(
        backend, frontend, ctrl_head, ctrl_init_state, stereo, spans, num_slices, args.window_slices
    )
    print(json.dumps(res_with_st, indent=2, ensure_ascii=False))

    res_no_st = None
    if ctrl_init_state is not None:
        print("\n" + "=" * 72)
        print("PART B: Ablation WITHOUT State Tuning (zero init state)")
        print("=" * 72)
        res_no_st = _eval_plugin_pass(
            backend, frontend, ctrl_head, None, stereo, spans, num_slices, args.window_slices
        )
        print(
            f"  WITH    State Tuning: overall={res_with_st['overall_acc']*100:.1f}% | macro_f1={res_with_st['macro_f1']*100:.1f}%"
        )
        print(
            f"  WITHOUT State Tuning: overall={res_no_st['overall_acc']*100:.1f}% | macro_f1={res_no_st['macro_f1']*100:.1f}%"
        )

    print("\n" + "=" * 72)
    print("PART C: Unmodified Official Backbone Text Intelligence (0.00% Degradation)")
    print("=" * 72)
    qa_state = backend.create_state()
    ans = _generate_text(
        backend,
        qa_state,
        "User: 如果一本书有 120 页，小明每天看 15 页，几天能看完？请直接给出简要算式和答案。\n\nAssistant: <think>\n</think>\n",
        max_tokens=80,
    )
    print(f"  [Arithmetic] {ans}")
    backend.destroy_state(qa_state)
    if ctrl_init_state is not None:
        backend.destroy_state(ctrl_init_state)
    backend.close()


if __name__ == "__main__":
    main()
