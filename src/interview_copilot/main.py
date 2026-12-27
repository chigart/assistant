"""Application entry point."""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from interview_copilot.audio.capture import (
    SAMPLE_RATE_HZ,
    SAMPLE_WIDTH_BYTES,
    AudioCapture,
    AudioCaptureError,
)
from interview_copilot.audio.vad import VoiceActivityDetector
from interview_copilot.candidate_profile import (
    candidate_profile_max_bytes,
    load_candidate_profile,
)
from interview_copilot.config import (
    AppConfig,
    VadConfig,
    load_capture_config,
    load_config,
    load_vad_config,
)
from interview_copilot.llm.client import OllamaClient, OllamaError
from interview_copilot.llm.generator import AnswerGenerator
from interview_copilot.logging_config import configure_logging

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Verify local models, capture audio, or stream an answer to a question."""

    parser = argparse.ArgumentParser(description="Generate an answer with local Ollama.")
    parser.add_argument(
        "--capture",
        action="store_true",
        help="Continuously capture system audio from a PipeWire monitor source.",
    )
    parser.add_argument(
        "--check-vad",
        action="store_true",
        help="Load the configured Silero model and verify it processes silence.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to answer using the configured model.",
    )
    arguments = parser.parse_args(argv)
    if arguments.capture and arguments.check_vad:
        parser.error("--capture and --check-vad cannot be used together")
    if (arguments.capture or arguments.check_vad) and arguments.question is not None:
        parser.error("--capture and --check-vad cannot be used with a question")
    if arguments.question is not None and not arguments.question.strip():
        parser.error("question must not be empty")

    try:
        config = (
            load_capture_config() if arguments.capture or arguments.check_vad else load_config()
        )
        configure_logging(config)
        vad_config = load_vad_config() if arguments.check_vad else None
        candidate_profile = (
            load_candidate_profile(
                config.candidate_profile_path,
                max_bytes=candidate_profile_max_bytes(
                    config.ollama_num_ctx,
                    config.ollama_num_predict,
                ),
            )
            if arguments.question is not None
            else None
        )
    except ValueError as error:
        logger.error("Application startup failed: %s", error)
        return 2

    try:
        if vad_config is not None:
            _check_vad(vad_config)
            return 0
        if arguments.capture:
            asyncio.run(_capture(config))
            return 0
        return asyncio.run(_run(config, arguments.question, candidate_profile))
    except AudioCaptureError as error:
        logger.error("Audio capture failed: %s", error)
        return 1
    except OllamaError as error:
        logger.error("Ollama operation failed: %s", error)
        return 1
    except (FileNotFoundError, RuntimeError) as error:
        if not arguments.check_vad:
            raise
        logger.error("Silero VAD check failed: %s", error)
        return 1
    except KeyboardInterrupt:
        if arguments.capture:
            logger.info("Audio capture stopped.")
            return 0
        raise


async def _capture(config: AppConfig) -> None:
    capture = AudioCapture(source_name=config.audio_source)
    chunk_count = 0
    async for _ in capture.stream_chunks():
        chunk_count += 1
        if chunk_count % 100 == 0:
            logger.debug("Captured %d system-audio chunks.", chunk_count)


def _check_vad(config: VadConfig) -> None:
    detector = VoiceActivityDetector(config)
    segments = detector.feed(bytes(SAMPLE_RATE_HZ * SAMPLE_WIDTH_BYTES))
    segments += detector.finish()
    if segments:
        raise RuntimeError("The VAD classified the silence check as speech")
    logger.info("Silero VAD model loaded and passed a 1-second silence check.")


async def _run(
    config: AppConfig,
    question: str | None,
    candidate_profile: str | None,
) -> int:
    async with OllamaClient(config) as client:
        await client.verify_model_available()
        logger.info("Ollama model '%s' is available.", config.ollama_model)
        if question is None:
            return 0

        generator = AnswerGenerator(client, candidate_profile)
        async for chunk in generator.stream_answer(question):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        sys.stdout.write("\n")
        return 0
