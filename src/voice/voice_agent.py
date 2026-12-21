"""Run a call through the microphone and speakers.

Sound flows through the pipeline in this order:
microphone -> speech detection -> Whisper (text) -> Conversation -> Piper (voice) -> speakers
"""

import asyncio
import logging
from pathlib import Path

from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter
from pipecat.frames.frames import EndFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.services.piper.tts import PiperTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.workers.runner import WorkerRunner

from src.config import Settings
from src.conversation.conversation import Conversation
from src.conversation.phrases import SAY_AGAIN, SILENT_CALLER_GOODBYE
from src.voice.audio_processors import SpeakerEchoGate, TranscriptMonitor, create_call_stt
from src.voice.conversation_processor import ConversationProcessor
from src.voice.silence_watcher import SilenceWatcher
from src.voice.speech_settings import caller_turn_params, create_call_vad

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VoiceAgent:
    def __init__(self, settings: Settings, conversation: Conversation) -> None:
        self.settings = settings
        self.conversation = conversation

    async def run(self) -> None:
        self._check_voice_files()
        greeting = self.conversation.start().text
        # Load the LLM while Whisper loads and the greeting plays, so the first reply is quick.
        warm_up = asyncio.create_task(self.conversation.warm_up())
        try:
            speech_to_text, turn_timeout = await create_call_stt(
                self.settings.whisper_model, self.settings.whisper_device, self.settings.stt_min_logprob,
            )
            context = LLMContext(messages=[{"role": "assistant", "content": greeting}])
            turns = LLMContextAggregatorPair(context, user_params=caller_turn_params(turn_timeout))
            worker = PipelineWorker(self._build_pipeline(speech_to_text, turns), params=PipelineParams())
            self._watch_for_silence(turns, worker)

            runner = WorkerRunner()
            await runner.add_workers(worker)
            await worker.queue_frame(TTSSpeakFrame(greeting, append_to_context=False))
            print("Starting local voice conversation. Press Ctrl+C to stop.")
            await runner.run()
        finally:
            warm_up.cancel()
            # However the call ended (goodbye, hang-up, Ctrl+C), its result is saved once.
            if hasattr(self.conversation, "finish"):
                self.conversation.finish()

    def _check_voice_files(self) -> None:
        voice = self.settings.piper_model_path
        if not voice.is_file() or not Path(f"{voice}.json").is_file():
            raise SystemExit(f"Missing Piper model or matching JSON config: {voice}")

    def _build_pipeline(self, speech_to_text, turns: LLMContextAggregatorPair) -> Pipeline:
        audio = self._create_audio()
        echo_gate = [SpeakerEchoGate()] if self.settings.audio_echo_gate else []
        return Pipeline([
            audio.input(),
            *echo_gate,
            VADProcessor(vad_analyzer=create_call_vad()),
            speech_to_text,
            TranscriptMonitor(),
            turns.user(),
            ConversationProcessor(self.conversation),
            self._create_text_to_speech(),
            audio.output(),
            turns.assistant(),
        ])

    def _create_audio(self) -> LocalAudioTransport:
        microphone, speaker = self.settings.audio_input_device, self.settings.audio_output_device
        logger.info("Microphone input: %s", "Windows default" if microphone is None else microphone)
        logger.info("Speaker output: %s", "Windows default" if speaker is None else speaker)
        return LocalAudioTransport(LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            input_device_index=microphone,
            output_device_index=speaker,
            audio_in_filter=RNNoiseFilter() if self.settings.audio_noise_suppression else None,
        ))

    def _create_text_to_speech(self) -> PiperTTSService:
        voice = self.settings.piper_model_path
        return PiperTTSService(
            download_dir=voice.parent,
            settings=PiperTTSService.Settings(voice=voice.stem, language=Language.UR, length_scale=1.05),
        )

    def _watch_for_silence(self, turns: LLMContextAggregatorPair, worker: PipelineWorker) -> None:
        async def say(message: str) -> None:
            await worker.queue_frame(TTSSpeakFrame(message, append_to_context=False))

        async def say_goodbye() -> None:
            if hasattr(self.conversation, "finish"):
                self.conversation.finish("no_response")
            await say(SILENT_CALLER_GOODBYE)
            await worker.queue_frame(EndFrame())

        watcher = SilenceWatcher(say, say_goodbye)

        @turns.user().event_handler("on_user_turn_idle")
        async def on_user_turn_idle(aggregator):
            await watcher.nothing_heard(self.conversation.check_in())

        @turns.user().event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message):
            if message.content:
                watcher.caller_spoke()
            else:
                await watcher.nothing_heard(SAY_AGAIN)
