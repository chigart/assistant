"""Grounded interview answer generation."""

from collections.abc import AsyncIterator, Sequence

from interview_copilot.llm.client import ChatMessage, OllamaClient
from interview_copilot.llm.prompts import NO_ANSWER_TOKEN, build_messages


class AnswerGenerator:
    """Construct grounded prompts and stream answers from Ollama."""

    def __init__(self, client: OllamaClient, candidate_profile: str | None = None) -> None:
        self._client = client
        self._candidate_profile = candidate_profile

    async def stream_answer(
        self,
        question: str,
        conversation_history: Sequence[str] = (),
    ) -> AsyncIterator[str]:
        """Yield answer chunks and suppress the model's no-answer marker."""

        messages: list[ChatMessage] = build_messages(
            question,
            self._candidate_profile,
            tuple(conversation_history),
        )
        pending = ""
        checking_for_no_answer = True
        async for chunk in self._client.stream_chat(messages):
            if not checking_for_no_answer:
                yield chunk
                continue

            pending += chunk
            content = pending.lstrip()
            if content.startswith(NO_ANSWER_TOKEN):
                return
            if NO_ANSWER_TOKEN.startswith(content):
                continue

            yield pending
            pending = ""
            checking_for_no_answer = False

        if pending:
            yield pending
