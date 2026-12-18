"""Small helpers for local audio feedback and speech diagnostics."""

import asyncio
import logging
import time
from pathlib import Path

import ctranslate2
import numpy as np
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.utils.time import time_now_iso8601

from src.voice.speech_settings import urdu_call_recognition

logger = logging.getLogger(__name__)


class TimedWhisperSTTService(WhisperSTTService):
    """Measure transcription time, including segments that yield no text."""

    async def run_stt(self, audio: bytes):
        samples = np.frombuffer(audio, dtype="<i2")
        if not samples.size or np.max(np.abs(samples.astype(np.int32))) <= 8:
            logger.info("Ignored a near-silent microphone segment")
            yield TranscriptionFrame("", "", time_now_iso8601())
            return
        started = time.monotonic()
        recognized = False
        async for frame in super().run_stt(audio):
            if isinstance(frame, TranscriptionFrame) and frame.text.strip():
                recognized = True
            yield frame
        logger.info(
            "Whisper segment processing took %.2fs (%s)",
            time.monotonic() - started,
            "transcript ready" if recognized else "no transcript",
        )
        if not recognized:
            # SegmentedSTTService marks only the newest segment as finalized.
            # An empty result lets a real but unintelligible turn end promptly.
            yield TranscriptionFrame("", "", time_now_iso8601())

    async def warmup(self) -> None:
        # Probe the decoder without emitting or logging an invented transcript
        # from the silent startup audio.
        def decode():
            segments, _ = self._model.transcribe(
                np.zeros(8000, dtype=np.float32),
                language=self._settings.language,
                temperature=0,
            )
            list(segments)

        await asyncio.to_thread(decode)


async def create_call_stt(model: str, preference: str) -> tuple[TimedWhisperSTTService, float]:
    """Probe CUDA with an actual decode before opening the microphone."""
    if preference != "cpu":
        try:
            if ctranslate2.get_cuda_device_count() == 0:
                raise RuntimeError("No CUDA device is available to Whisper")
            stt = TimedWhisperSTTService(
                device="cuda",
                compute_type="int8_float16",
                ttfs_p99_latency=6.0,
                settings=urdu_call_recognition(model),
            )
            await stt.warmup()
            logger.info("Whisper warmed up on CUDA")
            return stt, 8.0
        except RuntimeError as error:
            if preference == "cuda":
                raise
            logger.warning("Whisper CUDA unavailable, using CPU: %s", error)

    model_name = Path(model).name.lower()
    latency = 20.0 if model_name in {"tiny", "base", "small"} else 45.0
    stt = TimedWhisperSTTService(
        device="cpu",
        compute_type="int8",
        ttfs_p99_latency=latency,
        settings=urdu_call_recognition(model),
    )
    logger.info("Whisper running on CPU")
    return stt, latency + 2.0


class SpeakerEchoGate(FrameProcessor):
    """Ignore local mic audio while speakers play and briefly afterward.

    This is a half-duplex fallback for laptop speakers. It prevents barge-in.
    """

    def __init__(self, tail_seconds: float = 0.35) -> None:
        super().__init__()
        self.tail_seconds = tail_seconds
        self.bot_speaking = False
        self.mute_until = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self.bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.bot_speaking = False
            self.mute_until = time.monotonic() + self.tail_seconds
        elif isinstance(frame, InputAudioRawFrame):
            if self.bot_speaking or time.monotonic() < self.mute_until:
                return
        await self.push_frame(frame, direction)


class TranscriptMonitor(FrameProcessor):
    """Confirm recognition without logging the caller's words."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            length = len(frame.text.strip())
            if length:
                logger.info("Whisper recognized %d characters", length)
        await self.push_frame(frame, direction)
