import asyncio
from collections.abc import AsyncIterator, Sequence

import pytest

from interview_copilot.conversation import ConversationSentence
from interview_copilot.llm.pipeline import AsyncAnswerPipeline


class StubAnswerGenerator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    async def stream_answer(
        self,
        question: str,
        conversation_history: Sequence[str] = (),
    ) -> AsyncIterator[str]:
        self.calls.append((question, tuple(conversation_history)))
        yield f"Answer to {question}"


def _sentence(start: float, text: str) -> ConversationSentence:
    return ConversationSentence(start, start + 1.0, text)


def test_pipeline_deduplicates_same_event_but_keeps_repeated_speech() -> None:
    async def run() -> tuple[list[tuple[str, tuple[str, ...]]], list[str]]:
        generator = StubAnswerGenerator()
        answers: list[str] = []
        async with AsyncAnswerPipeline(
            generator,
            lambda _sentence, answer: answers.append(answer),
        ) as pipeline:
            first = _sentence(0.0, "Same sentence.")
            repeated = _sentence(2.0, "Same sentence.")
            assert pipeline.submit(first, ())
            assert not pipeline.submit(first, ())
            assert pipeline.submit(repeated, (first.text,))
        return generator.calls, answers

    calls, answers = asyncio.run(run())

    assert calls == [
        ("Same sentence.", ()),
        ("Same sentence.", ("Same sentence.",)),
    ]
    assert answers == ["Answer to Same sentence.", "Answer to Same sentence."]


def test_pipeline_drops_oldest_pending_sentence_when_queue_is_full() -> None:
    async def run() -> list[str]:
        generator = StubAnswerGenerator()
        answers: list[str] = []
        async with AsyncAnswerPipeline(
            generator,
            lambda _sentence, answer: answers.append(answer),
            queue_size=1,
        ) as pipeline:
            pipeline.submit(_sentence(0.0, "Old."), ())
            pipeline.submit(_sentence(2.0, "Current."), ())
        return answers

    assert asyncio.run(run()) == ["Answer to Current."]


def test_pipeline_surfaces_generation_failure() -> None:
    class FailingGenerator:
        async def stream_answer(
            self,
            question: str,
            conversation_history: Sequence[str] = (),
        ) -> AsyncIterator[str]:
            if question == "Question?":
                raise TimeoutError("generation timed out")
            yield ""

    async def run() -> None:
        async with AsyncAnswerPipeline(FailingGenerator(), lambda _sentence, _answer: None) as p:
            p.submit(_sentence(0.0, "Question?"), ())

    with pytest.raises(TimeoutError, match="generation timed out"):
        asyncio.run(run())


def test_pipeline_cancels_worker_when_capture_exits_with_error() -> None:
    class BlockingGenerator:
        def __init__(self) -> None:
            self.cancelled = False

        async def stream_answer(
            self,
            question: str,
            conversation_history: Sequence[str] = (),
        ) -> AsyncIterator[str]:
            try:
                await asyncio.Event().wait()
                yield "unreachable"
            finally:
                self.cancelled = True

    generator = BlockingGenerator()

    async def run() -> None:
        async with AsyncAnswerPipeline(generator, lambda _sentence, _answer: None) as pipeline:
            pipeline.submit(_sentence(0.0, "Question?"), ())
            await asyncio.sleep(0)
            raise RuntimeError("capture failed")

    with pytest.raises(RuntimeError, match="capture failed"):
        asyncio.run(run())
    assert generator.cancelled
