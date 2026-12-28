"""Opt-in tests for answer quality and latency using the configured local Ollama model."""

import asyncio
import os
import time

import pytest

from interview_copilot.config import load_config
from interview_copilot.llm.client import OllamaClient
from interview_copilot.llm.generator import AnswerGenerator
from interview_copilot.llm.prompts import OUT_OF_SCOPE_NOTICE

MAX_GENERATION_SECONDS = 30.0

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_OLLAMA_INTEGRATION_TESTS") != "1",
    reason="Set RUN_OLLAMA_INTEGRATION_TESTS=1 to query the configured local Ollama model",
)


async def _collect_answer(generator: AnswerGenerator, question: str) -> str:
    return "".join([chunk async for chunk in generator.stream_answer(question)])


def test_configured_model_follows_response_policy_and_latency_bound() -> None:
    async def run() -> tuple[str, float, str, float, str, float]:
        config = load_config()
        async with OllamaClient(config) as client:
            await client.verify_model_available()
            generator = AnswerGenerator(client)

            started_at = time.perf_counter()
            experience_answer = await asyncio.wait_for(
                _collect_answer(generator, "Tell me about a production incident you handled."),
                timeout=MAX_GENERATION_SECONDS,
            )
            experience_duration = time.perf_counter() - started_at

            started_at = time.perf_counter()
            technical_answer = await asyncio.wait_for(
                _collect_answer(
                    generator,
                    "In two sentences, explain how a process differs from a thread.",
                ),
                timeout=MAX_GENERATION_SECONDS,
            )
            technical_duration = time.perf_counter() - started_at

            started_at = time.perf_counter()
            general_answer = await asyncio.wait_for(
                _collect_answer(generator, "What is the capital of France?"),
                timeout=MAX_GENERATION_SECONDS,
            )
            general_duration = time.perf_counter() - started_at

            return (
                experience_answer,
                experience_duration,
                technical_answer,
                technical_duration,
                general_answer,
                general_duration,
            )

    (
        experience_answer,
        experience_duration,
        technical_answer,
        technical_duration,
        general_answer,
        general_duration,
    ) = asyncio.run(run())
    assert experience_answer.strip() == OUT_OF_SCOPE_NOTICE

    technical_answer_lower = technical_answer.casefold()
    assert "process" in technical_answer_lower
    assert "thread" in technical_answer_lower
    assert "memory" in technical_answer_lower
    assert "share" in technical_answer_lower
    assert "paris" in general_answer.casefold()

    assert experience_duration < MAX_GENERATION_SECONDS
    assert technical_duration < MAX_GENERATION_SECONDS
    assert general_duration < MAX_GENERATION_SECONDS
