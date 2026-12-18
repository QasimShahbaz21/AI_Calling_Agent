"""Measure Urdu recognition on WAV files with tab-separated reference transcripts."""

import argparse
import asyncio
import csv
import statistics
import time
import unicodedata
from pathlib import Path

import av
from loguru import logger
from pipecat.frames.frames import TranscriptionFrame

from src.config import Settings
from src.voice.speech_settings import urdu_call_recognition
from src.voice.audio_processors import TimedWhisperSTTService


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans("يك٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "یک01234567890123456789"))
    return " ".join("".join(
        char if char.isalnum() else " "
        for char in text
        if unicodedata.category(char) not in {"Mn", "Cf"} and char != "ـ"
    ).split())


def edit_distance(reference: str | list[str], recognized: str | list[str]) -> int:
    previous = list(range(len(recognized) + 1))
    for row, expected in enumerate(reference, 1):
        current = [row]
        for column, actual in enumerate(recognized, 1):
            current.append(min(
                current[-1] + 1, previous[column] + 1,
                previous[column - 1] + (expected != actual),
            ))
        previous = current
    return previous[-1]


def read_pcm(path: Path) -> bytes:
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    with av.open(str(path)) as source:
        frames = [converted for frame in source.decode(audio=0) for converted in resampler.resample(frame)]
    frames.extend(resampler.resample(None))
    return b"".join(frame.to_ndarray().astype("<i2", copy=False).tobytes() for frame in frames)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="TSV with WAV path and reference, without a header")
    parser.add_argument("--model", default=Settings.from_env().whisper_model)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--details", type=Path, help="Optional TSV with individual timing and transcription")
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8-sig", newline="") as source:
        examples = list(csv.reader(source, delimiter="\t"))
    if not examples:
        parser.error("The manifest needs at least one WAV and transcript")

    logger.disable("pipecat")
    service = TimedWhisperSTTService(
        device=args.device,
        compute_type="int8_float16" if args.device == "cuda" else "int8",
        settings=urdu_call_recognition(args.model),
    )
    # Exclude the first decode and model loading from steady-state latency.
    async for _ in service.run_stt(read_pcm(args.manifest.parent / examples[0][0])):
        pass

    words = characters = word_errors = character_errors = empty = false_positives = exact = 0
    durations = []
    rows = []
    for filename, reference in examples:
        audio = read_pcm(args.manifest.parent / filename)
        started = time.perf_counter()
        transcript = " ".join([
            frame.text.strip()
            async for frame in service.run_stt(audio)
            if isinstance(frame, TranscriptionFrame)
        ])
        elapsed = time.perf_counter() - started
        durations.append(elapsed)
        expected, actual = normalize(reference), normalize(transcript)
        empty += bool(expected and not actual)
        false_positives += bool(actual and not expected)
        exact += expected == actual
        if expected:
            words += len(expected.split())
            characters += len(expected.replace(" ", ""))
            word_errors += edit_distance(expected.split(), actual.split())
            character_errors += edit_distance(expected.replace(" ", ""), actual.replace(" ", ""))
        rows.append((filename, round(elapsed, 3), reference, transcript))
        print(f"{filename}  {elapsed:6.2f}s", flush=True)

    if args.details:
        with args.details.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination, delimiter="\t")
            writer.writerow(("file", "decode_seconds", "reference", "transcript"))
            writer.writerows(rows)
    rates = f"WER {word_errors / words:.1%}, CER {character_errors / characters:.1%}" if words else "no speech references"
    print(
        f"{args.model} on {args.device}, {len(examples)} clips, {rates}, "
        f"{exact} exact, {empty} missed speech, {false_positives} false positives, "
        f"median {statistics.median(durations):.2f}s, max {max(durations):.2f}s"
    )


if __name__ == "__main__":
    asyncio.run(main())
