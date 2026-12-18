"""Recognition settings and turn detection for Pakistani Urdu calls."""

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

# Seconds of silence before the assistant checks on the caller.
SILENCE_SECONDS = 5.0
SILENCE_ON_HOLD_SECONDS = 30.0


def create_call_vad() -> SileroVADAnalyzer:
    # Keep short pauses within a sentence in the same Whisper segment.
    return SileroVADAnalyzer(params=VADParams(min_volume=0.45, stop_secs=0.42))


def urdu_call_recognition(model: str) -> WhisperSTTService.Settings:
    """Decode Pakistani Urdu while retaining English terms used in calls."""
    return WhisperSTTService.Settings(
        model=model,
        language=Language.UR,
        no_speech_prob=0.6,
        initial_prompt="پاکستانی اردو گفتگو میں اردو اور English دونوں استعمال ہوتی ہیں۔ اپنی contact details بتائیے۔",
        hotwords="payment, installment, call back, account, balance, due date, قسط، ادائیگی، قرض، رقم",
    )


def caller_turn_params(timeout: float) -> LLMUserAggregatorParams:
    return LLMUserAggregatorParams(
        user_turn_stop_timeout=timeout,
        user_idle_timeout=SILENCE_SECONDS,
        empty_user_turn=None,
        user_turn_strategies=UserTurnStrategies(
            # The segmented decoder itself depends on VAD. A late or empty
            # transcript must never start a new turn by itself.
            start=[VADUserTurnStartStrategy()],
            stop=[SpeechTimeoutUserTurnStopStrategy(
                user_speech_timeout=0.4, wait_for_transcript=False,
            )],
        ),
    )
