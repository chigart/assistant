"""Application entry point."""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from interview_copilot.candidate_profile import (
    candidate_profile_max_bytes,
    load_candidate_profile,
)
from interview_copilot.config import AppConfig, load_config
from interview_copilot.llm.client import OllamaClient, OllamaError
from interview_copilot.llm.generator import AnswerGenerator
from interview_copilot.logging_config import configure_logging

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Verify Ollama availability and optionally stream an answer to a question."""

    parser = argparse.ArgumentParser(description="Generate an answer with local Ollama.")
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to answer using the configured model.",
    )
    arguments = parser.parse_args(argv)
    if arguments.question is not None and not arguments.question.strip():
        parser.error("question must not be empty")

    try:
        config = load_config()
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
        return asyncio.run(_run(config, arguments.question, candidate_profile))
    except OllamaError as error:
        logger.error("Ollama operation failed: %s", error)
        return 1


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
