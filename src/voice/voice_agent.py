"""Assemble the local audio pipeline."""

from pathlib import Path
import asyncio
import logging

from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter
from pipecat.frames.frames import EndFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.piper.tts import PiperTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.workers.runner import WorkerRunner

from src.agents.conversation_graph import ConversationGraph
from src.config import Settings
from src.voice.audio_processors import SpeakerEchoGate, TranscriptMonitor, create_call_stt
from src.voice.graph_processor import GraphProcessor
from src.voice.speech_settings import caller_turn_params, create_call_vad

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# Check-ins played for silence or unrecognized speech before the call ends.
MAX_CHECK_INS = 2


class VoiceAgent:
    def __init__(self, settings: Settings, conversation: ConversationGraph) -> None:
        self.settings = settings
        self.conversation = conversation

    async def run(self) -> None:
        voice = self.settings.piper_model_path
        if not voice.is_file() or not Path(str(voice) + ".json").is_file():
            raise SystemExit(f"Missing Piper model or matching JSON config: {voice}")

        opening = await self.conversation.start()
        # Load the reply model during Whisper setup and the greeting, so the
        # caller's first answer doesn't wait for Ollama to load it.
        warm_up = asyncio.create_task(self.conversation.warm_up())
        stt, turn_timeout = await create_call_stt(self.settings.whisper_model, self.settings.whisper_device)
        transport = LocalAudioTransport(
            LocalAudioTransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                input_device_index=self.settings.audio_input_device,
                output_device_index=self.settings.audio_output_device,
                audio_in_filter=RNNoiseFilter() if self.settings.audio_noise_suppression else None,
            )
        )
        logger.info(
            "Microphone input: %s",
            "Windows default" if self.settings.audio_input_device is None
            else self.settings.audio_input_device,
        )
        logger.info("Speaker output: %s", self.settings.audio_output_device)
        tts = PiperTTSService(
            download_dir=voice.parent,
            settings=PiperTTSService.Settings(voice=voice.stem, language=Language.UR, length_scale=1.05),
        )
        context = LLMContext(messages=[
            {"role": "assistant", "content": opening.text},
        ])
        aggregators = LLMContextAggregatorPair(context, user_params=caller_turn_params(turn_timeout))
        echo_gate = [SpeakerEchoGate()] if self.settings.audio_echo_gate else []
        pipeline = Pipeline([
            transport.input(),
            *echo_gate,
            VADProcessor(vad_analyzer=create_call_vad()),
            stt,
            TranscriptMonitor(),
            aggregators.user(),
            GraphProcessor(self.conversation),
            tts,
            transport.output(),
            aggregators.assistant(),
        ])
        worker = PipelineWorker(pipeline, params=PipelineParams())
        unanswered = 0
        ended = False

        async def check_in(message: str) -> None:
            # Silence and unrecognized turns share one count, so a caller who
            # stays quiet hears one check-in and then a polite goodbye.
            nonlocal unanswered, ended
            if ended:
                return
            unanswered += 1
            if unanswered <= MAX_CHECK_INS:
                logger.info("No caller reply recognized. Playing check-in %d.", unanswered)
                await worker.queue_frame(TTSSpeakFrame(message, append_to_context=False))
                return
            ended = True
            logger.info("Caller still silent after %d check-ins. Ending the call.", MAX_CHECK_INS)
            await worker.queue_frames([
                TTSSpeakFrame("لگتا ہے آواز نہیں پہنچ رہی۔ ہم بعد میں رابطہ کریں گے۔ خدا حافظ۔",
                              append_to_context=False),
                EndFrame(),
            ])

        @aggregators.user().event_handler("on_user_turn_idle")
        async def on_user_turn_idle(aggregator):
            await check_in(self.conversation.check_in())

        @aggregators.user().event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message):
            nonlocal unanswered
            if message.content:
                unanswered = 0
            else:
                await check_in("معذرت، کیا آپ دوبارہ کہہ سکتے ہیں؟")

        runner = WorkerRunner()
        await runner.add_workers(worker)
        await worker.queue_frame(TTSSpeakFrame(opening.text, append_to_context=False))
        print("Starting local voice conversation. Press Ctrl+C to stop.")
        try:
            await runner.run()
        finally:
            warm_up.cancel()
