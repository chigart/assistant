import asyncio
from collections.abc import AsyncIterator, Sequence

from interview_copilot.llm.client import ChatMessage, OllamaClient
from interview_copilot.llm.generator import AnswerGenerator


class StubOllamaClient(OllamaClient):
    def __init__(self, chunks: Sequence[str]) -> None:
        self.chunks = chunks
        self.messages: Sequence[ChatMessage] | None = None

    async def stream_chat(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        self.messages = messages
        for chunk in self.chunks:
            yield chunk


def test_stream_answer_suppresses_no_answer_marker_across_chunks() -> None:
    client = StubOllamaClient(("  [[NO_", "ANSWER]]"))
    generator = AnswerGenerator(client)

    answer = asyncio.run(_collect(generator, "Thanks for joining."))

    assert answer == ""


def test_stream_answer_preserves_streamed_answer_chunks() -> None:
    client = StubOllamaClient(("The ", "index speeds up lookup."))
    generator = AnswerGenerator(client, "Python experience")

    answer = asyncio.run(
        _collect(
            generator,
            "And why?",
            ("A database index is an auxiliary structure.",),
        )
    )

    assert answer == "The index speeds up lookup."
    assert client.messages is not None
    assert "Python experience" in client.messages[1].content
    assert "A database index is an auxiliary structure." in client.messages[1].content


async def _collect(
    generator: AnswerGenerator,
    sentence: str,
    history: Sequence[str] = (),
) -> str:
    return "".join([chunk async for chunk in generator.stream_answer(sentence, history)])
