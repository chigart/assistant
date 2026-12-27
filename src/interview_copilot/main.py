"""Application entry point."""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from interview_copilot.audio.capture import AudioCapture, AudioCaptureError
from interview_copilot.candidate_profile import (
    candidate_profile_max_bytes,
    load_candidate_profile,
)
from interview_copilot.config import AppConfig, load_capture_config, load_config
from interview_copilot.llm.client import OllamaClient, OllamaError
from interview_copilot.llm.generator import AnswerGenerator
from interview_copilot.logging_config import configure_logging

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Verify Ollama, capture system audio, or stream an answer to a question."""

    parser = argparse.ArgumentParser(description="Generate an answer with local Ollama.")
    parser.add_argument(
        "--capture",
        action="store_true",
        help="Continuously capture system audio from a PipeWire monitor source.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to answer using the configured model.",
    )
    arguments = parser.parse_args(argv)
    if arguments.capture and arguments.question is not None:
        parser.error("--capture cannot be used with a question")
    if arguments.question is not None and not arguments.question.strip():
        parser.error("question must not be empty")

    try:
        config = load_capture_config() if arguments.capture else load_config()
        configure_logging(config)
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
