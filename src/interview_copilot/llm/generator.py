"""Grounded interview answer generation."""

from collections.abc import AsyncIterator

from interview_copilot.llm.client import ChatMessage, OllamaClient
from interview_copilot.llm.prompts import build_messages


class AnswerGenerator:
    """Construct grounded prompts and stream answers from Ollama."""

    def __init__(self, client: OllamaClient, candidate_profile: str | None = None) -> None:
        self._client = client
        self._candidate_profile = candidate_profile

    async def stream_answer(self, question: str) -> AsyncIterator[str]:
        """Yield answer chunks for an interview question."""

        messages: list[ChatMessage] = build_messages(question, self._candidate_profile)
        async for chunk in self._client.stream_chat(messages):
            yield chunk
