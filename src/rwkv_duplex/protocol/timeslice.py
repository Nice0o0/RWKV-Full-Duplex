"""Single-source-of-truth Time-Slice & Prompt protocol shared by Phase 1 and Phase 2.

Guarantees 100% format consistency between online streaming inference and offline
Phase 2 data synthesis / training (Architecture Section 3.5 & 4.2.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum


class ControlToken(str, Enum):
    AUDIO_START = "<|a_start|>"
    AUDIO_END = "<|a_end|>"
    INCOMPLETE = "<|incomplete|>"
    IGNORE = "<|ignore|>"
    RESPONSE = "<|response|>"
    INTERRUPTED = "<|interrupted|>"
    EOT = "<|eot|>"


class ControlTokenId(IntEnum):
    """Reserved token IDs inside RWKV-7's native 65536 vocab (rwkv_vocab_v20230424 uses 1..65529).

    Using these 6 unused slots + native EOS (0) preserves `vocab_size = 65536` so
    Phase 2 trained models export directly back to BlinkDL `.pth` / W8A16 `.rwkvq`
    and run inside RWKV-Infer4CUDA with zero kernel changes.
    """

    EOT = 0
    AUDIO_START = 65530
    AUDIO_END = 65531
    INCOMPLETE = 65532
    IGNORE = 65533
    RESPONSE = 65534
    INTERRUPTED = 65535


CONTROL_TOKEN_TO_ID: dict[ControlToken, int] = {
    ControlToken.EOT: int(ControlTokenId.EOT),
    ControlToken.AUDIO_START: int(ControlTokenId.AUDIO_START),
    ControlToken.AUDIO_END: int(ControlTokenId.AUDIO_END),
    ControlToken.INCOMPLETE: int(ControlTokenId.INCOMPLETE),
    ControlToken.IGNORE: int(ControlTokenId.IGNORE),
    ControlToken.RESPONSE: int(ControlTokenId.RESPONSE),
    ControlToken.INTERRUPTED: int(ControlTokenId.INTERRUPTED),
}


@dataclass(frozen=True)
class TimeSliceSpec:
    """Locked frame-rate alignment ensuring zero fractional-frame drift."""

    encoder_name: str
    raw_frame_ms: float
    downsample_stride: int
    timeslice_ms: int
    webrtc_frame_ms: int = 20

    @property
    def token_frame_ms(self) -> float:
        return self.raw_frame_ms * self.downsample_stride

    @property
    def webrtc_frames_per_slice(self) -> int:
        if self.timeslice_ms % self.webrtc_frame_ms != 0:
            raise ValueError(
                f"timeslice_ms ({self.timeslice_ms}) must be a multiple of "
                f"webrtc_frame_ms ({self.webrtc_frame_ms})"
            )
        return self.timeslice_ms // self.webrtc_frame_ms

    @property
    def audio_tokens_per_slice(self) -> int:
        ratio = self.timeslice_ms / self.token_frame_ms
        rounded = round(ratio)
        if abs(ratio - rounded) > 1e-6:
            raise ValueError(
                f"timeslice_ms ({self.timeslice_ms}) is not an integer multiple of "
                f"token_frame_ms ({self.token_frame_ms})"
            )
        return rounded

    def samples_per_slice(self, sample_rate: int = 16000) -> int:
        return int(round(sample_rate * self.timeslice_ms / 1000.0))


SENSEVOICE_TIMESLICE = TimeSliceSpec(
    encoder_name="SenseVoiceSmall",
    raw_frame_ms=60.0,
    downsample_stride=2,
    timeslice_ms=360,
)

WHISPER_TIMESLICE = TimeSliceSpec(
    encoder_name="Whisper-small",
    raw_frame_ms=20.0,
    downsample_stride=5,
    timeslice_ms=400,
)


def _clean_rwkv_text(text: str) -> str:
    """Official BlinkDL clean_txt(): normalize CRLF -> LF, collapse >=2 newlines to '\\n', strip edges."""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    while "\n\n" in s:
        s = s.replace("\n\n", "\n")
    return s.strip()


class Phase1PromptFormatter:
    """Incremental RWKV-7 G1/World prompt formatter for zero-recompute stateful turns.

    Matches official BlinkDL `RWKV7-G1x-templates.txt` multi-turn QA format:
      `System: xxx\\n\\nUser: xxx\\n\\nAssistant: xxx\\n\\nUser: xxx\\n\\nAssistant:`
    Strictly omits any trailing space after `Assistant:` (the model generates leading token 33 `' '`
    itself) and never injects `<think>\\n</think>\\n` into multi-turn RNN state.
    """

    ASSISTANT_OPEN_PREFIX = "\n\nAssistant:"
    # Backwards-compatible alias kept for external callers referencing the old constant name
    ASSISTANT_THINK_FAST_PREFIX = ASSISTANT_OPEN_PREFIX

    def format_system_prefix(self, system_prompt: str) -> str:
        clean = _clean_rwkv_text(system_prompt)
        if not clean:
            return ""
        return f"System: {clean}"

    def format_user_only(
        self,
        user_text: str,
        has_prior_context: bool = True,
        prior_context: str = "",
    ) -> str:
        """Format only the `User: ...` segment (snapshot taken right here for pre-speech rollback)."""
        clean = _clean_rwkv_text(user_text)
        if not has_prior_context:
            return f"User: {clean}"
        # Guarantee an exact "\n\n" role separator without ever stacking 3+ newlines
        if prior_context.endswith("\n\n"):
            return f"User: {clean}"
        if prior_context.endswith("\n"):
            return f"\nUser: {clean}"
        return f"\n\nUser: {clean}"

    def format_user_continuation(self, user_text: str) -> str:
        """Append follow-up user text when previous assistant turn was interrupted before speaking."""
        return f"\n{_clean_rwkv_text(user_text)}"

    def format_assistant_open(self) -> str:
        return self.ASSISTANT_OPEN_PREFIX

    def format_user_turn(
        self,
        user_text: str,
        has_prior_context: bool = True,
        prior_context: str = "",
    ) -> str:
        return (
            self.format_user_only(user_text, has_prior_context, prior_context)
            + self.ASSISTANT_OPEN_PREFIX
        )

    def format_interrupted_user_turn(
        self, user_text: str, prior_context: str = ""
    ) -> str:
        """Suffix injected after rolling back GPU state to a partially-heard assistant snapshot.

        Avoids injecting artificial '...' markers that can induce ellipsis-imitation collapse.
        """
        return (
            self.format_user_only(user_text, has_prior_context=True, prior_context=prior_context)
            + self.ASSISTANT_OPEN_PREFIX
        )

    def format_backchannel_note(self, backchannel_text: str) -> str:
        return f" [用户附和: {_clean_rwkv_text(backchannel_text)}]"


class Phase2TimeSliceFormatter:
    """Shared formatter for Phase 2 L2 interleaved audio/text sequences."""

    def __init__(self, spec: TimeSliceSpec = SENSEVOICE_TIMESLICE) -> None:
        self.spec = spec

    def wrap_audio_slice_markers(self) -> tuple[str, str]:
        return ControlToken.AUDIO_START.value, ControlToken.AUDIO_END.value

    def format_listen_slice(self, audio_placeholder: str = "<AUDIO_TOKENS>") -> str:
        return (
            f"{ControlToken.AUDIO_START.value}"
            f"{audio_placeholder}"
            f"{ControlToken.AUDIO_END.value}"
            f"{ControlToken.INCOMPLETE.value}"
        )

    def format_ignore_slice(self, audio_placeholder: str = "<AUDIO_TOKENS>") -> str:
        return (
            f"{ControlToken.AUDIO_START.value}"
            f"{audio_placeholder}"
            f"{ControlToken.AUDIO_END.value}"
            f"{ControlToken.IGNORE.value}"
        )

    def format_response_trigger(
        self,
        reply_text: str,
        audio_placeholder: str = "<AUDIO_TOKENS>",
        interrupted: bool = False,
    ) -> str:
        tail = ControlToken.INTERRUPTED.value if interrupted else ControlToken.EOT.value
        return (
            f"{ControlToken.AUDIO_START.value}"
            f"{audio_placeholder}"
            f"{ControlToken.AUDIO_END.value}"
            f"{ControlToken.RESPONSE.value}"
            f"{reply_text}"
            f"{tail}"
        )
