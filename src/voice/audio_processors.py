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
    """Measure transcription time and Whisper's own confidence, including segments that yield no text.

    With min_avg_logprob set, a transcript Whisper is not sure about is dropped, so the caller
    hears "please say that again" instead of the assistant acting on a guess.
    """

    def __init__(self, *args, min_avg_logprob: float | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._min_avg_logprob = min_avg_logprob
        self._avg_logprob: float | None = None

    def _watch_confidence(self) -> None:
        """Record the average log-probability of the words in each decode (closer to 0 is surer)."""
        model = self._model
        if model is None or getattr(model, "_confidence_watched", False):
            return
        transcribe = model.transcribe

        def watched(*args, **kwargs):
            segments, info = transcribe(*args, **kwargs)
            segments = list(segments)
            scores = [segment.avg_logprob for segment in segments if segment.text.strip()]
            self._avg_logprob = sum(scores) / len(scores) if scores else None
            return iter(segments), info

        model.transcribe = watched
        model._confidence_watched = True

    async def run_stt(self, audio: bytes):
        samples = np.frombuffer(audio, dtype="<i2")
        if not samples.size or np.max(np.abs(samples.astype(np.int32))) <= 8:
            logger.info("Ignored a near-silent microphone segment")
            yield TranscriptionFrame("", "", time_now_iso8601())
            return
        started = time.monotonic()
        recognized = False
        self._watch_confidence()
        self._avg_logprob = None
        frames = [frame async for frame in super().run_stt(audio)]
        spoken = any(isinstance(frame, TranscriptionFrame) and frame.text.strip() for frame in frames)
        if spoken and self._avg_logprob is not None:
            unsure = self._min_avg_logprob is not None and self._avg_logprob < self._min_avg_logprob
            logger.info("Whisper confidence %.2f%s", self._avg_logprob, " (too low, asking to repeat)" if unsure else "")
            if unsure:
                frames = []
                spoken = False
        for frame in frames:
            recognized = recognized or (isinstance(frame, TranscriptionFrame) and bool(frame.text.strip()))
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


async def create_call_stt(
    model: str, preference: str, min_avg_logprob: float | None = None,
) -> tuple[TimedWhisperSTTService, float]:
    """Probe CUDA with an actual decode before opening the microphone."""
    if preference != "cpu":
        try:
            if ctranslate2.get_cuda_device_count() == 0:
                raise RuntimeError("No CUDA device is available to Whisper")
            stt = TimedWhisperSTTService(
                device="cuda",
                compute_type="int8_float16",
                ttfs_p99_latency=6.0,
                min_avg_logprob=min_avg_logprob,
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
        min_avg_logprob=min_avg_logprob,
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
