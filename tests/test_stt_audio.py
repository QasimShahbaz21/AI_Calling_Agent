import unittest
from unittest.mock import patch

import numpy as np
from pipecat.frames.frames import TranscriptionFrame
from pipecat.services.whisper.stt import WhisperSTTService

from src.voice.audio_processors import TimedWhisperSTTService


class STTAudioTests(unittest.IsolatedAsyncioTestCase):
    async def test_silence_does_not_reach_whisper_or_invent_words(self):
        # This branch runs before any decoder state is needed.
        service = object.__new__(TimedWhisperSTTService)
        with patch.object(WhisperSTTService, "run_stt") as decoder:
            frames = [frame async for frame in service.run_stt(bytes(32000))]
        decoder.assert_not_called()
        self.assertEqual([frame.text for frame in frames], [""])

    async def test_quiet_audio_still_reaches_decoder_and_preserves_negation(self):
        service = object.__new__(TimedWhisperSTTService)
        expected = TranscriptionFrame("نہیں، ابھی payment نہیں کی۔", "", "")

        async def decode(instance, audio):
            yield expected

        audio = np.full(16000, 24, dtype="<i2").tobytes()
        with patch.object(WhisperSTTService, "run_stt", decode):
            frames = [frame async for frame in service.run_stt(audio)]
        self.assertEqual(frames, [expected])
