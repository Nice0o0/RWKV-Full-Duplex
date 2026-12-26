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


def test_ring_buffer_smart_slot_allocation_and_no_forward_jump() -> None:
    from rwkv_duplex.core.state_ring_buffer import StateRingBuffer

    backend = MockRWKVBackend()
    ring = StateRingBuffer(backend, capacity=4)
    st = backend.create_state()

    # 1. Empty-slot reuse after invalidate_snapshot
    t1_s0 = ring.capture(st, turn_id=1, token_count=10, committed_text="", is_turn_start=True, is_pre_assistant=True)
    t1_s1 = ring.capture(st, turn_id=1, token_count=15, committed_text="T1句1。")
    ring.bind_audio_pts(t1_s1.snapshot_id, 0.0, 500.0)
    t1_tmp = ring.capture(st, turn_id=-1, token_count=16, committed_text="")
    assert ring.invalidate_snapshot(t1_tmp.snapshot_id) is True

    t2_s0 = ring.capture(st, turn_id=2, token_count=20, committed_text="", is_turn_start=True, is_pre_assistant=True)
    t2_s1 = ring.capture(st, turn_id=2, token_count=25, committed_text="T2句1。")
    ring.bind_audio_pts(t2_s1.snapshot_id, 500.0, 1000.0)
    assert ring.used_slots == 4

    # 2. Wrap-around must evict Turn 1 first, then oldest non-start Turn 2 slots, NEVER active is_turn_start!
    for k in range(2, 7):
        tmp_a = ring.capture(st, turn_id=-1, token_count=25 + k, committed_text="")
        ck = ring.capture(st, turn_id=2, token_count=25 + k, committed_text=f"T2句{k}。")
        ring.bind_audio_pts(ck.snapshot_id, 500.0 * k, 500.0 * (k + 1))
        ring.invalidate_snapshot(tmp_a.snapshot_id)

    found = ring.find_snapshot_for_pts(600.0, turn_id=2)
    assert found is not None
    assert found.is_turn_start is True
    assert found.snapshot_id == t2_s0.snapshot_id
    assert ring.get_meta(t1_s0.snapshot_id) is None

    # 3. No-forward-jump guard & turn_id=-1 exclusion when turn_id is None
    ring2 = StateRingBuffer(backend, capacity=4)
    fut = ring2.capture(st, turn_id=5, token_count=30, committed_text="未来句。")
    ring2.bind_audio_pts(fut.snapshot_id, 1000.0, 2000.0)
    ring2.capture(st, turn_id=-1, token_count=29, committed_text="")
    assert ring2.find_snapshot_for_pts(500.0, turn_id=None) is None
    ring.close()
    ring2.close()


@pytest.mark.asyncio
async def test_exact_clause_alignment_and_pre_nl_promotion() -> None:
    from typing import Sequence

    class _ScriptedPieceMockBackend(MockRWKVBackend):
        def __init__(self) -> None:
            super().__init__()
            self._id_to_piece: dict[int, str] = {11: "\n", 33: " ", 261: "\n\n"}
            self._next_piece_id = 1000
            self._scripted_ids: list[int] = [0]

        def set_scripted_pieces(self, pieces: list[str]) -> None:
            ids: list[int] = []
            for p in pieces:
                if p == "\n":
                    ids.append(11)
                elif p == " ":
                    ids.append(33)
                elif p == "\n\n":
                    ids.append(261)
                else:
                    pid = self._next_piece_id
                    self._next_piece_id += 1
                    self._id_to_piece[pid] = p
                    ids.append(pid)
            ids.append(0)
            self._scripted_ids = ids

        def decode(self, token_ids: Sequence[int]) -> str:
            out: list[str] = []
            raw_buf = bytearray()
            for t in token_ids:
                tid = int(t)
                if tid in self._id_to_piece:
                    if raw_buf:
                        out.append(raw_buf.decode("utf-8", errors="replace"))
                        raw_buf.clear()
                    out.append(self._id_to_piece[tid])
                elif 1 <= tid <= 256:
                    raw_buf.append((tid - 1) & 0xFF)
            if raw_buf:
                out.append(raw_buf.decode("utf-8", errors="replace"))
            return "".join(out)

        def sample(self, state, params) -> int:
            if state.scripted_reply_tokens is None:
                state.scripted_reply_tokens = list(self._scripted_ids)
                state.reply_cursor = 0
            if state.reply_cursor < len(state.scripted_reply_tokens):
                tok = state.scripted_reply_tokens[state.reply_cursor]
                state.reply_cursor += 1
                return tok
            return 0

    class _Fixed200msTTS(ToneTestTTS):
        def __init__(self) -> None:
            super().__init__(target_sr=24000, ms_per_char=20.0)
            self.spoken: list[str] = []

        async def synthesize_stream(self, text: str, language: str | None = None):
            import numpy as np
            from rwkv_duplex.speech.tts import TTSAudioChunk

            self.spoken.append(text)
            yield TTSAudioChunk(pcm_f32=np.zeros((4800,), dtype=np.float32), sample_rate=24000, text=text)

    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    backend = _ScriptedPieceMockBackend()
    tts = _Fixed200msTTS()
    sink = NullAudioOutputSink()
    orch = DuplexOrchestrator(
        config=cfg,
        backend=backend,
        vad=RMSVad(),
        asr=NullOrInjectedASR(),
        tts=tts,
        audio_sink=sink,
    )
    await orch.initialize()

    async def _wait_clauses(target_chunks: int) -> None:
        for _ in range(80):
            if len(sink.enqueued_chunks) >= target_chunks:
                break
            await asyncio.sleep(0.015)

    # 1. Cross-boundary single token ("第一句话。未播部分") -> rollback to Clause 1 must scrub "未播部分"
    #    from BOTH rwkv_context AND restored RWKV state!
    base1 = sink.get_sent_pts_ms()
    n1 = len(sink.enqueued_chunks)
    backend.set_scripted_pieces([" ", "第一句话。未播部分"])
    await orch.handle_browser_asr_transcript("测试切句边界", is_final=True)
    await _wait_clauses(n1 + 2)
    orch.update_client_played_ms(base1 + 250.0)
    rb1 = await orch.force_barge_in()
    assert rb1 is not None
    assert rb1.kept_text == "第一句话。"
    assert rb1.discarded_text == "未播部分"
    assert "未播部分" not in rb1.target_meta.rwkv_context
    decoded1 = backend.decode(orch.rwkv_state.history_tokens)
    assert "未播部分" not in decoded1
    assert decoded1.endswith("第一句话。")

    # 2. Multi-clause single token with rehearsed <think> block -> must NOT match inside <think>!
    base2 = sink.get_sent_pts_ms()
    n2 = len(sink.enqueued_chunks)
    backend.set_scripted_pieces([" ", "<think>第一句话。</think>\n\n", "第一句话。第二句话。"])
    await orch.handle_browser_asr_transcript("测试多句单token", is_final=True)
    await _wait_clauses(n2 + 2)
    orch.update_client_played_ms(base2 + 250.0)
    rb2 = await orch.force_barge_in()
    assert rb2 is not None
    assert rb2.kept_text == "第一句话。"
    assert rb2.discarded_text == "第二句话。"
    assert "</think>" in rb2.target_meta.rwkv_context
    assert "第二句话。" not in rb2.target_meta.rwkv_context
    decoded2 = backend.decode(orch.rwkv_state.history_tokens)
    assert "</think>" in decoded2
    assert "第二句话。" not in decoded2
    assert decoded2.endswith("第一句话。")

    # 3. Single '\n' clause-split promotes pre_nl anchor -> zero trailing '\n' in rollback state/context!
    base3 = sink.get_sent_pts_ms()
    n3 = len(sink.enqueued_chunks)
    backend.set_scripted_pieces([" ", "第一行内容", "\n", "第二行内容。"])
    await orch.handle_browser_asr_transcript("测试换行提升", is_final=True)
    await _wait_clauses(n3 + 2)
    orch.update_client_played_ms(base3 + 250.0)
    rb3 = await orch.force_barge_in()
    assert rb3 is not None
    assert rb3.kept_text == "第一行内容"
    assert rb3.discarded_text == "第二行内容。"
    assert not rb3.target_meta.rwkv_context.endswith("\n")
    decoded3 = backend.decode(orch.rwkv_state.history_tokens)
    assert not decoded3.endswith("\n")
    assert "第二行内容" not in decoded3
    assert decoded3.endswith("第一行内容")

    # 4. Promoted/pre_nl followed by "\nAssistant: 幻觉" role_stop -> clean state & full spoken text!
    tts.spoken.clear()
    n4 = len(sink.enqueued_chunks)
    backend.set_scripted_pieces([" ", "第一行内容", "\n", "Assistant", ": 幻觉"])
    await orch.handle_browser_asr_transcript("测试换行后角色截断", is_final=True)
    await _wait_clauses(n4 + 1)
    for _ in range(80):
        if orch._active_turn and orch._active_turn.gen_task and orch._active_turn.gen_task.done():
            break
        await asyncio.sleep(0.015)
    for _ in range(40):
        sink._playing = False
        if orch.fsm_state == DuplexState.IDLE:
            break
        await asyncio.sleep(0.02)
    assert orch.fsm_state == DuplexState.IDLE
    assert "".join(tts.spoken) == "第一行内容"
    decoded4 = backend.decode(orch.rwkv_state.history_tokens)
    assert not decoded4.endswith("\n")
    assert "Assistant: 幻觉" not in decoded4
    assert decoded4.endswith("第一行内容")

    await orch.close()
