"""Application entry point."""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from interview_copilot.config import AppConfig, load_config
from interview_copilot.llm.client import ChatMessage, OllamaClient, OllamaError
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
    try:
        config = load_config()
        configure_logging(config)
    except ValueError as error:
        logger.error("Application startup failed: %s", error)
        return 2

    try:
        return asyncio.run(_run(config, arguments.question))
    except OllamaError as error:
        logger.error("Ollama operation failed: %s", error)
        return 1


async def _run(config: AppConfig, question: str | None) -> int:
    async with OllamaClient(config) as client:
        await client.verify_model_available()
        logger.info("Ollama model '%s' is available.", config.ollama_model)
        if question is None:
            return 0

        async for chunk in client.stream_chat([ChatMessage(role="user", content=question)]):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        sys.stdout.write("\n")
        return 0
