"""Exercise VAD, Whisper, turn detection and Piper without opening the mic."""

import argparse
import asyncio
import time
from dataclasses import asdict

import numpy as np
from loguru import logger
from piper_tts import PiperVoice, SynthesisConfig
from pipecat.frames.frames import EndFrame, Frame, InputAudioRawFrame, TTSAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.piper.tts import PiperTTSService
from pipecat.transcriptions.language import Language
from pipecat.workers.runner import WorkerRunner

from scripts.benchmark_stt import edit_distance, normalize
from src.agents.conversation_graph import CallSession, ConversationGraph, ReplyService
from src.config import Settings
from src.console import roman_urdu
from src.services.ollama_service import OllamaService
from src.voice.audio_processors import SpeakerEchoGate, create_call_stt
from src.voice.graph_processor import GraphProcessor
from src.voice.speech_settings import caller_turn_params, create_call_vad


UTTERANCE = "میں نے ابھی قسط ادا نہیں کی۔"


class CheckReplyService:
    def __init__(self, backend: ReplyService | None) -> None:
        self.backend = backend
        self.transcripts = []
        self.results = []

    async def generate_reply(self, messages):
        self.transcripts.append(messages[-1]["content"])
        result = await self.backend.generate_reply(messages) if self.backend else {
            "text": "جی، سمجھ گئی۔ آپ کس دن ادائیگی کر سکتے ہیں؟",
            "end_call": False,
            "session": asdict(CallSession(identity_confirmed=True, stage="proposal")),
        }
        self.results.append(result)
        return result


class AudioCheck(FrameProcessor):
    def __init__(self) -> None:
        super().__init__()
        self.received = asyncio.Event()
        self.first_audio_at = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame) and frame.audio and not self.received.is_set():
            self.first_audio_at = time.monotonic()
            self.received.set()
        await self.push_frame(frame, direction)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-ollama", action="store_true", help="Send the synthetic transcript to Ollama")
    args = parser.parse_args()
    logger.disable("pipecat")
    settings = Settings.from_env()
    voice = PiperVoice.load(settings.piper_model_path)
    samples = np.concatenate([
        chunk.audio_int16_array for chunk in voice.synthesize(UTTERANCE, SynthesisConfig(length_scale=1.05))
    ])
    rate = voice.config.sample_rate
    samples = np.interp(
        np.arange(len(samples) * 16000 // rate) * rate / 16000, np.arange(len(samples)), samples,
    ).astype("<i2")
    piper_path = settings.piper_model_path
    tts = PiperTTSService(
        download_dir=piper_path.parent,
        settings=PiperTTSService.Settings(voice=piper_path.stem, language=Language.UR, length_scale=1.05),
    )
    stt, timeout = await create_call_stt(settings.whisper_model, settings.whisper_device)
    backend = OllamaService(settings.ollama_url, settings.ollama_model) if args.live_ollama else None
    service = CheckReplyService(backend)
    conversation = ConversationGraph(service)
    conversation.session = CallSession(identity_confirmed=True, stage="repayment")
    aggregators = LLMContextAggregatorPair(
        LLMContext(messages=[
            {"role": "assistant", "content": "السلام علیکم۔ کیا حمزہ سے بات ہو رہی ہے؟"},
            {"role": "user", "content": "جی، میں حمزہ ہوں۔"},
            {"role": "assistant", "content": "آپ قرض کی ادائیگی کب کر سکتے ہیں؟"},
        ]),
        user_params=caller_turn_params(timeout),
    )
    audio_check = AudioCheck()
    echo_gate = [SpeakerEchoGate()] if settings.audio_echo_gate else []
    worker = PipelineWorker(Pipeline([
        *echo_gate, VADProcessor(vad_analyzer=create_call_vad()),
        stt, aggregators.user(), GraphProcessor(conversation), tts, audio_check,
    ]))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    try:
        speech = bytes(16000) + samples.tobytes()
        started = time.monotonic()
        for offset in range(0, len(speech) + 32000, 640):
            chunk = speech[offset:offset + 640].ljust(640, b"\0")
            await worker.queue_frame(InputAudioRawFrame(audio=chunk, sample_rate=16000, num_channels=1))
            await asyncio.sleep(max(0, started + (offset + 640) / 32000 - time.monotonic()))
        await asyncio.wait_for(audio_check.received.wait(), timeout=timeout + 22)
        if len(service.transcripts) != 1:
            raise AssertionError(f"Expected exactly one recognized caller turn, got {len(service.transcripts)}")
        words = normalize(service.transcripts[0]).split()
        if "نہیں" not in words or edit_distance(normalize(UTTERANCE).split(), words) > 2:
            raise AssertionError(f"Wrong transcript or lost negation: {service.transcripts[0]!r}")
        if any(result["session"]["proposal"]["confirmed"] for result in service.results):
            raise AssertionError("A negative payment statement became a confirmed promise")
        delay = audio_check.first_audio_at - started - len(speech) / 32000
        print(f"PASS: {roman_urdu(service.transcripts[0].strip())} ({delay:.2f}s from synthetic speech end to reply audio)")
    finally:
        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(running, timeout=15)


if __name__ == "__main__":
    asyncio.run(main())
