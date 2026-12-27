"""Benchmark local whisper.cpp models against the same WAV file."""

import argparse
import asyncio
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from interview_copilot.audio.transcriber import (
    TranscriptionError,
    TranscriptSegment,
    WhisperTranscriber,
)
from interview_copilot.config import TranscriberConfig, load_transcriber_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelBenchmark:
    """One model's elapsed time and transcript output."""

    model_name: str
    elapsed_seconds: float
    transcripts: tuple[TranscriptSegment, ...]


async def benchmark_models(
    audio_path: str | Path,
    config: TranscriberConfig,
) -> tuple[ModelBenchmark, ModelBenchmark]:
    """Run the configured base and small models sequentially against the same WAV input."""

    if config.small_model_path is None:
        raise ValueError("WHISPER_SMALL_MODEL_PATH must identify a local model file")

    transcriber = WhisperTranscriber(config)
    model_paths = (config.base_model_path, config.small_model_path)
    results: list[ModelBenchmark] = []
    for model_path in model_paths:
        if model_path is None:
            raise ValueError("Both base and small model paths must be configured")
        model_name = Path(model_path).stem.removeprefix("ggml-")
        started_at = time.perf_counter()
        transcripts = await transcriber.transcribe_file(audio_path, model_path)
        results.append(
            ModelBenchmark(
                model_name=model_name,
                elapsed_seconds=time.perf_counter() - started_at,
                transcripts=transcripts,
            )
        )
    return results[0], results[1]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the opt-in local-model benchmark and print results to stdout."""

    parser = argparse.ArgumentParser(
        description="Compare configured whisper.cpp base and small models."
    )
    parser.add_argument(
        "audio",
        type=Path,
        help="16 kHz mono 16-bit PCM WAV file used for both models.",
    )
    arguments = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s level=%(levelname)s logger=%(name)s %(message)s",
    )
    try:
        config = load_transcriber_config()
        if config.small_model_path is None:
            raise ValueError("WHISPER_SMALL_MODEL_PATH must identify a local model file")
        results = asyncio.run(benchmark_models(arguments.audio, config))
    except ValueError as error:
        logger.error("Transcriber configuration failed: %s", error)
        return 2
    except TranscriptionError as error:
        logger.error("Transcription benchmark failed: %s", error)
        return 1

    for result in results:
        sys.stdout.write(
            f"{result.model_name}: {result.elapsed_seconds:.2f}s\n"
            f"{_format_transcripts(result.transcripts)}\n"
        )
    return 0


def _format_transcripts(transcripts: tuple[TranscriptSegment, ...]) -> str:
    if not transcripts:
        return "(no speech recognized)"
    return "\n".join(
        f"[{transcript.start_seconds:.2f}s - {transcript.end_seconds:.2f}s] {transcript.text}"
        for transcript in transcripts
    )
