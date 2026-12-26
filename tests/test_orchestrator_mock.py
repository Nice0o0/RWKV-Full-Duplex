"""End-to-end async orchestrator & FastAPI WebRTC signaling tests (CPU mock backend)."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from aiortc import RTCPeerConnection

from rwkv_duplex.config import AppConfig
from rwkv_duplex.core.fsm import DuplexState
from rwkv_duplex.core.orchestrator import DuplexOrchestrator, NullAudioOutputSink
from rwkv_duplex.core.rwkv_backend import MockRWKVBackend
from rwkv_duplex.perception.asr import NullOrInjectedASR
from rwkv_duplex.perception.vad import RMSVad
from rwkv_duplex.protocol.events import RollbackEvent, TelemetryEvent
from rwkv_duplex.server.app import create_app
from rwkv_duplex.speech.tts import ToneTestTTS


@pytest.mark.asyncio
async def test_orchestrator_turn_backchannel_and_barge_in_rollback() -> None:
    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    backend = MockRWKVBackend()
    backend.set_scripted_reply(
        "第一句内容已经播出了，第二句内容正在缓冲中，第三句内容完全还没来得及说出来。"
    )
    vad = RMSVad()
    asr = NullOrInjectedASR()
    tts = ToneTestTTS(target_sr=24000, ms_per_char=120.0)
    sink = NullAudioOutputSink()
    events: list[TelemetryEvent] = []

    orch = DuplexOrchestrator(
        config=cfg,
        backend=backend,
        vad=vad,
        asr=asr,
        tts=tts,
        audio_sink=sink,
        emit_event=events.append,
    )
    await orch.initialize()

    # 1. Start an assistant turn
    await orch.handle_browser_asr_transcript("请详细解释一下方案", is_final=True)
    # Wait until at least 2 TTS clauses have been synthesized and PTS-bound
    for _ in range(50):
        if len(sink.enqueued_chunks) >= 2:
            break
        await asyncio.sleep(0.02)
    assert len(sink.enqueued_chunks) >= 2
    assert orch.fsm_state == DuplexState.SPEAKING

    # 2. Send a backchannel ("嗯，对") while speaking -> must NOT interrupt or rollback!
    flushes_before = len(sink.flushed_events)
    await orch.handle_browser_asr_transcript("嗯，对", is_final=True)
    assert len(sink.flushed_events) == flushes_before
    assert not any(isinstance(e, RollbackEvent) for e in events)

    # 3. Simulate browser has only played up to the END of chunk #1 (first sentence only)
    _, first_snap_id, _, first_end_pts = sink.enqueued_chunks[0]
    orch.update_client_played_ms(first_end_pts + 5.0)

    # 4. Trigger Barge-in! Should cancel playback and roll back to chunk #1's snapshot
    rb = await orch.force_barge_in("等等，换个简短的")
    assert rb is not None
    assert rb.target_meta.snapshot_id == first_snap_id
    assert len(rb.kept_text) > 0
    assert len(rb.discarded_text) > 0
    assert len(sink.flushed_events) > flushes_before

    rb_events = [e for e in events if isinstance(e, RollbackEvent)]
    assert len(rb_events) == 1
    assert rb_events[0].target_snapshot_id == first_snap_id

    await orch.close()


@pytest.mark.asyncio
async def test_fastapi_health_and_webrtc_offer_handshake() -> None:
    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    cfg.speech.tts_backend = "tone"
    cfg.speech.vad_backend = "rms"
    cfg.speech.asr_backend = "mock"
    app = create_app(cfg)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            h = await client.get("/api/health")
            assert h.status_code == 200
            body = h.json()
            assert body["status"] == "ok"
            assert "MockRWKVBackend" in body["backend"]

            # Real aiortc SDP Offer -> Answer -> DTLS -> SCTP DataChannel end-to-end test
            from aiortc import RTCConfiguration, RTCSessionDescription

            pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
            dc = pc.createDataChannel("duplex-control")
            dc_open = asyncio.Event()
            got_session_info = asyncio.Event()
            got_reply = asyncio.Event()

            @dc.on("open")
            def on_open() -> None:
                dc_open.set()

            @dc.on("message")
            def on_msg(raw: str) -> None:
                if '"session_info"' in raw:
                    got_session_info.set()
                if '"role":"assistant"' in raw or '"role": "assistant"' in raw:
                    got_reply.set()

            pc.addTransceiver("audio", direction="recvonly")
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)

            resp = await client.post(
                "/api/offer",
                json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
            )
            assert resp.status_code == 200
            ans = resp.json()
            assert ans["type"] == "answer"
            assert "v=0" in ans["sdp"]
            sid = ans["session_id"]

            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=ans["sdp"], type=ans["type"])
            )
            await asyncio.wait_for(dc_open.wait(), timeout=4.0)
            await asyncio.wait_for(got_session_info.wait(), timeout=3.0)

            dc.send('{"type":"text_turn","text":"你好，测试实时通路"}')
            await asyncio.wait_for(got_reply.wait(), timeout=4.0)

            del_resp = await client.delete(f"/api/sessions/{sid}")
            assert del_resp.status_code == 200
            assert del_resp.json()["closed"] is True
            await pc.close()


@pytest.mark.asyncio
async def test_bystander_chatter_does_not_trap_listening() -> None:
    import numpy as np

    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    cfg.duplex.turn_taking.nearfield_rms_threshold = 0.02
    cfg.duplex.turn_taking.browser_endpoint_silence_ms = 200
    cfg.duplex.turn_taking.browser_partial_timeout_ms = 500
    backend = MockRWKVBackend()
    sink = NullAudioOutputSink()
    orch = DuplexOrchestrator(
        config=cfg,
        backend=backend,
        vad=RMSVad(rms_threshold=0.005),  # Even if VAD fires on quiet bystander
        asr=NullOrInjectedASR(),
        tts=ToneTestTTS(target_sr=24000, ms_per_char=40.0),
        audio_sink=sink,
    )
    await orch.initialize()

    t = np.linspace(0, 0.02, 320, endpoint=False, dtype=np.float32)
    bystander_frame = (0.010 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)  # rms ~0.007 < 0.02
    user_frame = (0.080 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)       # rms ~0.056 >= 0.02

    # 1. Bystander muttering alone -> Browser ASR partial must be ignored, FSM stays IDLE
    for _ in range(5):
        await orch.process_audio_frame(bystander_frame, 16000)
    await orch.handle_browser_asr_transcript("旁边有人在嘀咕什么", is_final=False, from_mic_asr=True)
    assert orch.fsm_state == DuplexState.IDLE

    # 2. Near-field user speaks -> enters LISTENING, then stops while bystander keeps muttering
    for _ in range(5):
        await orch.process_audio_frame(user_frame, 16000)
    await orch.handle_browser_asr_transcript("介绍一下全双工", is_final=False, from_mic_asr=True)
    assert orch.fsm_state == DuplexState.LISTENING

    # Wait 360ms wall time + pump bystander frames (240ms > 200ms endpoint silence)
    await asyncio.sleep(0.38)
    for _ in range(15):
        await orch.process_audio_frame(bystander_frame, 16000)

    # Server auto-endpoints and transitions to SPEAKING instead of getting stuck in LISTENING!
    assert orch.fsm_state == DuplexState.SPEAKING
    turn_id_before_dup = orch._turn_counter

    # 3. Delayed duplicate Chrome `isFinal=True` must be deduplicated cleanly
    await orch.handle_browser_asr_transcript("介绍一下全双工", is_final=True, from_mic_asr=True)
    assert orch._turn_counter == turn_id_before_dup

    await orch.close()


@pytest.mark.asyncio
async def test_mid_clause1_rollback_and_client_buffer_ms() -> None:
    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    backend = MockRWKVBackend()
    backend.set_scripted_reply("第一句话很长需要较长时间播完，第二句话也已经生成。")
    sink = NullAudioOutputSink()
    orch = DuplexOrchestrator(
        config=cfg,
        backend=backend,
        vad=RMSVad(),
        asr=NullOrInjectedASR(),
        tts=ToneTestTTS(target_sr=24000, ms_per_char=120.0),
        audio_sink=sink,
    )
    await orch.initialize()

    # Verify live client buffer_ms overrides static jitter fallback while explicit played_ms takes precedence
    sink._pts_ms = 500.0
    assert orch.get_effective_played_ms() == 440.0  # static 60ms fallback
    orch.update_client_buffer_ms(110.0)
    assert orch.get_effective_played_ms() == 390.0
    orch.update_client_played_ms(320.0)
    assert orch.get_effective_played_ms() == 320.0
    await orch.reset_session()

    await orch.handle_browser_asr_transcript("请开始讲述", is_final=True)
    for _ in range(50):
        if len(sink.enqueued_chunks) >= 2:
            break
        await asyncio.sleep(0.02)
    assert len(sink.enqueued_chunks) >= 2

    # Barge in mid-Clause-1 (after start_pts_1, BEFORE end_pts_1): must roll back to turn_start (zero unheard tail!)
    _, first_snap_id, first_start_pts, first_end_pts = sink.enqueued_chunks[0]
    assert first_end_pts > first_start_pts + 100.0
    orch.update_client_played_ms(first_start_pts + 50.0)
    rb = await orch.force_barge_in("停一下")
    assert rb is not None
    assert rb.target_meta.is_turn_start is True
    assert rb.target_meta.snapshot_id != first_snap_id
    assert rb.kept_text == ""
    assert len(rb.discarded_text) > 0

    await orch.close()


@pytest.mark.asyncio
async def test_idle_force_barge_in_does_not_rollback_completed_turn() -> None:
    from rwkv_duplex.protocol.events import TranscriptEvent

    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    backend = MockRWKVBackend()
    backend.set_scripted_reply("你好，这是一句简短回答。")
    sink = NullAudioOutputSink()
    events: list[TelemetryEvent] = []
    orch = DuplexOrchestrator(
        config=cfg,
        backend=backend,
        vad=RMSVad(),
        asr=NullOrInjectedASR(),
        tts=ToneTestTTS(target_sr=24000, ms_per_char=20.0),
        audio_sink=sink,
        emit_event=events.append,
    )
    await orch.initialize()

    await orch.handle_browser_asr_transcript("打个招呼", is_final=True)
    for _ in range(50):
        if len(sink.enqueued_chunks) >= 1 and orch._active_turn and orch._active_turn.gen_task and orch._active_turn.gen_task.done():
            break
        await asyncio.sleep(0.02)
    # Mark playback finished so FSM transitions cleanly to IDLE
    sink._playing = False
    for _ in range(40):
        if orch.fsm_state == DuplexState.IDLE:
            break
        await asyncio.sleep(0.03)
    assert orch.fsm_state == DuplexState.IDLE

    # Calling force_barge_in in IDLE must NOT roll back the finished turn or blank its bubble!
    rb = await orch.force_barge_in()
    assert rb is None
    assert orch.fsm_state == DuplexState.IDLE
    assert not any(isinstance(e, RollbackEvent) for e in events)
    asst_finals = [
        e for e in events if isinstance(e, TranscriptEvent) and e.role == "assistant" and e.is_final
    ]
    assert len(asst_finals) == 1
    assert asst_finals[0].committed_text == "你好，这是一句简短回答。"
    await orch.close()


@pytest.mark.asyncio
async def test_jitter_idle_decay_and_ring_future_invalidation() -> None:
    from rwkv_duplex.core.state_ring_buffer import StateRingBuffer

    class _IdleDecaySink(NullAudioOutputSink):
        def __init__(self) -> None:
            super().__init__()
            self.idle_ms = 0.0

        def get_idle_since_last_audio_ms(self) -> float:
            return self.idle_ms

    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    backend = MockRWKVBackend()
    sink = _IdleDecaySink()
    orch = DuplexOrchestrator(
        config=cfg,
        backend=backend,
        vad=RMSVad(),
        asr=NullOrInjectedASR(),
        tts=ToneTestTTS(),
        audio_sink=sink,
    )
    await orch.initialize()

    sink._pts_ms = 500.0
    sink.idle_ms = 0.0
    assert orch.get_effective_played_ms() == 440.0
    sink.idle_ms = 40.0
    assert orch.get_effective_played_ms() == 480.0
    sink.idle_ms = 100.0
    assert orch.get_effective_played_ms() == 500.0
    await orch.close()

    # Verify StateRingBuffer invalidates stale future snapshots of same turn and preserves kept_text
    ring = StateRingBuffer(backend, capacity=8)
    st = backend.create_state()
    s0 = ring.capture(st, turn_id=1, token_count=0, committed_text="", is_turn_start=True)
    backend.forward_decode(st, 10)
    s1 = ring.capture(st, turn_id=1, token_count=1, committed_text="第一句。")
    ring.bind_audio_pts(s1.snapshot_id, 0.0, 500.0)
    backend.forward_decode(st, 20)
    s2 = ring.capture(st, turn_id=1, token_count=2, committed_text="第一句。第二句。")
    ring.bind_audio_pts(s2.snapshot_id, 500.0, 1000.0)

    # Rollback to s1 (550ms) -> s2 MUST be invalidated!
    rb1 = ring.rollback_to_pts(550.0, st, turn_id=1, full_generated_text="")
    assert rb1 is not None
    assert rb1.target_meta.snapshot_id == s1.snapshot_id
    assert rb1.kept_text == "第一句。"  # Empty full_generated_text must NOT wipe kept_text!
    assert rb1.discarded_text == ""
    assert ring.get_meta(s2.snapshot_id) is None

    # A subsequent rollback at 1200ms cannot jump forward to invalidated s2
    rb2 = ring.rollback_to_pts(1200.0, st, turn_id=1, full_generated_text="第一句。")
    assert rb2 is not None
    assert rb2.target_meta.snapshot_id == s1.snapshot_id
    assert s0.snapshot_id < s1.snapshot_id
    ring.close()


@pytest.mark.asyncio
async def test_spontaneous_think_block_and_role_stop_state_rollback() -> None:
    from rwkv_duplex.protocol.events import TranscriptEvent

    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    backend = MockRWKVBackend()
    # Spontaneous <think>...\n\n followed by real answer and hallucinated \nAssistant: role marker
    backend.set_scripted_reply(" <think>\n先想一下\n</think>\n\n你好！这是正式回答。\nAssistant: 幻觉内容")
    sink = NullAudioOutputSink()
    events: list[TelemetryEvent] = []
    spoken_clauses: list[str] = []

    class _RecordingTTS(ToneTestTTS):
        async def synthesize_stream(self, text: str, language: str | None = None):
            spoken_clauses.append(text)
            async for ch in super().synthesize_stream(text, language=language):
                yield ch

    orch = DuplexOrchestrator(
        config=cfg,
        backend=backend,
        vad=RMSVad(),
        asr=NullOrInjectedASR(),
        tts=_RecordingTTS(target_sr=24000, ms_per_char=20.0),
        audio_sink=sink,
        emit_event=events.append,
    )
    await orch.initialize()

    await orch.handle_browser_asr_transcript("测试思考和角色截断", is_final=True)
    for _ in range(80):
        if orch._active_turn and orch._active_turn.gen_task and orch._active_turn.gen_task.done():
            break
        await asyncio.sleep(0.02)
    sink._playing = False
    for _ in range(40):
        if orch.fsm_state == DuplexState.IDLE:
            break
        await asyncio.sleep(0.03)
    assert orch.fsm_state == DuplexState.IDLE

    # Visible transcript strips <think> and stops before \nAssistant: without silent-aborting on \n\n
    asst_finals = [
        e for e in events if isinstance(e, TranscriptEvent) and e.role == "assistant" and e.is_final
    ]
    assert len(asst_finals) == 1
    assert asst_finals[0].committed_text == "你好！这是正式回答。"
    # Neither <think> nor partial "Ass"/"Assistant" leaked into TTS!
    joined_tts = "".join(spoken_clauses)
    assert "你好！这是正式回答。" in joined_tts
    assert "先想一下" not in joined_tts
    assert "Ass" not in joined_tts
    assert "幻觉" not in joined_tts
    # And GPU/mock RNN state rolled back cleanly BEFORE "\nAssistant:"!
    decoded_history = backend.decode(orch.rwkv_state.history_tokens)
    assert "\nAssistant: 幻觉" not in decoded_history
    assert decoded_history.endswith("你好！这是正式回答。")

    # Turn 2: regression test ensuring role_stop NEVER drops clauses extracted from unemitted remainder
    # (e.g., after chunker.reset(), "好的没问题，再见" triggers a comma split at >=4 chars)
    spoken_clauses.clear()
    backend.set_scripted_reply(" 第一句。好的没问题，再见\nAssistant: 幻觉")
    await orch.handle_browser_asr_transcript("测试切分不丢字", is_final=True)
    for _ in range(80):
        if orch._active_turn and orch._active_turn.gen_task and orch._active_turn.gen_task.done():
            break
        await asyncio.sleep(0.02)
    sink._playing = False
    for _ in range(40):
        if orch.fsm_state == DuplexState.IDLE:
            break
        await asyncio.sleep(0.03)
    assert orch.fsm_state == DuplexState.IDLE
    joined_t2 = "".join(spoken_clauses)
    assert "第一句。" in joined_t2
    assert "好的没问题，" in joined_t2
    assert "再见" in joined_t2
    assert "幻觉" not in joined_t2
    await orch.close()
