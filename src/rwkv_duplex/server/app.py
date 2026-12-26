"""FastAPI WebRTC signaling server and browser UI host."""

from __future__ import annotations

import argparse
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rwkv_duplex.config import AppConfig, repo_root
from rwkv_duplex.core.rwkv_backend import RWKVBackend, create_rwkv_backend
from rwkv_duplex.server.webrtc_session import WebRTCSession

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rwkv_duplex.server")


class OfferRequest(BaseModel):
    sdp: str
    type: str = "offer"
    tts_backend: str | None = None


class TtsSwitchRequest(BaseModel):
    tts_backend: str


def create_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or AppConfig.load()
    sessions: dict[str, WebRTCSession] = {}
    state_holder: dict[str, RWKVBackend] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info("Loading RWKV backend (%s)...", cfg.rwkv.backend)
        backend = create_rwkv_backend(cfg.rwkv)
        state_holder["backend"] = backend
        info = backend.info
        logger.info(
            "Loaded %s | L=%d C=%d V=%d state=%.2f MB/slot",
            backend.name,
            info.num_layers,
            info.hidden_size,
            info.vocab_size,
            info.total_state_bytes / (1024 * 1024),
        )
        try:
            yield
        finally:
            for sid, sess in list(sessions.items()):
                await sess.close()
                sessions.pop(sid, None)
            backend.close()

    app = FastAPI(title="RWKV-Full-Duplex", version="0.1.0", lifespan=lifespan)

    web_dir = repo_root() / "web"
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        index_html = web_dir / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=404, detail="web/index.html not found")
        return FileResponse(str(index_html))

    def _cleanup_closed_sessions() -> None:
        for sid, sess in list(sessions.items()):
            if getattr(sess, "_closed", False):
                sessions.pop(sid, None)

    def _build_tts_options() -> list[dict[str, object]]:
        from rwkv_duplex.config import resolve_path

        kokoro_dir = resolve_path(cfg.speech.kokoro_model_dir)
        has_kokoro = False
        if kokoro_dir.exists():
            try:
                import sherpa_onnx  # noqa: F401
                has_kokoro = True
            except Exception:
                has_kokoro = False
        return [
            {"id": "matcha", "label": "Matcha-zh-en (本地 · 极速 ~50ms)", "available": False},
            {"id": "kokoro", "label": "Kokoro-v1.1-zh (本地 · 24kHz)", "available": has_kokoro},
            {"id": "edge", "label": "Edge-TTS (云端 · 音质佳)", "available": True},
        ]

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        _cleanup_closed_sessions()
        backend = state_holder.get("backend")
        if backend is None:
            return {"status": "initializing"}
        info = backend.info
        vram = backend.vram_info_mb()
        cur_mode = cfg.speech.tts_backend
        if cur_mode not in ("kokoro", "edge", "tone"):
            cur_mode = "edge"
        return {
            "status": "ok",
            "backend": backend.name,
            "tts_backend": cur_mode,
            "tts_name": cur_mode,
            "tts_options": _build_tts_options(),
            "num_layers": info.num_layers,
            "hidden_size": info.hidden_size,
            "vocab_size": info.vocab_size,
            "state_bytes": info.total_state_bytes,
            "active_sessions": len(sessions),
            "vram_used_mb": round(vram[0], 1) if vram else None,
            "vram_total_mb": round(vram[1], 1) if vram else None,
        }

    @app.post("/api/tts")
    async def switch_tts(req: TtsSwitchRequest) -> dict[str, object]:
        from rwkv_duplex.speech.tts import create_tts

        mode = req.tts_backend.strip().lower()
        if mode == "matcha":
            raise HTTPException(status_code=400, detail="Matcha TTS is only available in the C++20 runtime")
        test_cfg = cfg.speech.model_copy(update={"tts_backend": mode})
        try:
            tts_obj = create_tts(test_cfg)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        cfg.speech.tts_backend = mode
        return {
            "ok": True,
            "tts_backend": mode,
            "tts_name": tts_obj.name,
            "tts_options": _build_tts_options(),
        }

    @app.post("/api/offer")
    async def webrtc_offer(req: OfferRequest) -> dict[str, str]:
        _cleanup_closed_sessions()
        backend = state_holder.get("backend")
        if backend is None:
            raise HTTPException(status_code=503, detail="RWKV backend not ready")
        sid = uuid.uuid4().hex[:12]
        session_cfg = cfg.model_copy(deep=True)
        if req.tts_backend and req.tts_backend.strip().lower() in ("kokoro", "edge", "tone", "auto"):
            session_cfg.speech.tts_backend = req.tts_backend.strip().lower()
        session = WebRTCSession(sid, session_cfg, backend)
        sessions[sid] = session
        try:
            return await session.accept_offer(req.sdp, req.type)
        except Exception as exc:
            sessions.pop(sid, None)
            await session.close()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.delete("/api/sessions/{session_id}")
    async def close_session(session_id: str) -> dict[str, bool]:
        sess = sessions.pop(session_id, None)
        if sess is not None:
            await sess.close()
            return {"closed": True}
        return {"closed": False}

    return app


def main() -> None:
    import os
    from rwkv_duplex.config import resolve_cli_path

    parser = argparse.ArgumentParser(description="RWKV-Full-Duplex WebRTC Server")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--model", type=str, default=None, help="Override RWKV model path (.rwkvq / .pth)")
    parser.add_argument("--vocab", type=str, default=None, help="Override RWKV vocabulary path")
    parser.add_argument("--bridge-lib", type=str, default=None, help="Override native bridge .dll/.so path")
    parser.add_argument("--bundle-dir", type=str, default=None, help="Override Phase 2 local_bundle directory")
    parser.add_argument("--host", type=str, default=None, help="Override bind host")
    parser.add_argument("--port", type=int, default=None, help="Override bind port")
    parser.add_argument(
        "--mock", action="store_true", help="Run with MockRWKVBackend (no GPU required)"
    )
    args = parser.parse_args()

    config_path: Path | None = None
    if args.config is not None:
        config_path = resolve_cli_path(args.config)
        if not config_path.exists():
            parser.error(f"Config file not found: {config_path}")

    cfg = AppConfig.load(config_path)
    if args.mock:
        cfg.rwkv.backend = "mock"
    if args.model:
        resolved_model = str(resolve_cli_path(args.model))
        cfg.rwkv.model_path = resolved_model
        os.environ["RWKV_MODEL_PATH"] = resolved_model
    if args.vocab:
        resolved_vocab = str(resolve_cli_path(args.vocab))
        cfg.rwkv.vocab_path = resolved_vocab
        os.environ["RWKV_VOCAB_PATH"] = resolved_vocab
    if args.bridge_lib:
        resolved_lib = str(resolve_cli_path(args.bridge_lib))
        cfg.rwkv.dll_path = resolved_lib
        os.environ["RWKV_BRIDGE_LIB"] = resolved_lib
    if args.bundle_dir:
        resolved_bundle = str(resolve_cli_path(args.bundle_dir))
        cfg.duplex.phase2_bundle_dir = resolved_bundle
        os.environ["RWKV_PHASE2_BUNDLE_DIR"] = resolved_bundle
    if args.host:
        cfg.server.host = args.host
    if args.port:
        cfg.server.port = args.port

    app = create_app(cfg)
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port)


if __name__ == "__main__":
    main()
