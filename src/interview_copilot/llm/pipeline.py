"""Bounded asynchronous generation for completed conversation sentences."""

import asyncio
import logging
from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from interview_copilot.conversation import ConversationSentence

logger = logging.getLogger(__name__)

DEFAULT_ANSWER_QUEUE_SIZE = 10
MAX_REMEMBERED_SENTENCE_EVENTS = 256


class _AnswerStreamer(Protocol):
    def stream_answer(
        self,
        question: str,
        conversation_history: Sequence[str] = (),
    ) -> AsyncIterator[str]: ...


@dataclass(frozen=True)
class _AnswerRequest:
    sentence: ConversationSentence
    conversation_history: tuple[str, ...]


class AsyncAnswerPipeline:
    """Generate answers sequentially without blocking sentence submission."""

    def __init__(
        self,
        generator: _AnswerStreamer,
        on_answer: Callable[[ConversationSentence, str], None],
        queue_size: int = DEFAULT_ANSWER_QUEUE_SIZE,
        *,
        on_answer_end: Callable[[], None] | None = None,
    ) -> None:
        if queue_size <= 0:
            raise ValueError("queue_size must be greater than zero")
        self._generator = generator
        self._on_answer = on_answer
        self._on_answer_end = on_answer_end
        self._queue: asyncio.Queue[_AnswerRequest | None] = asyncio.Queue(maxsize=queue_size)
        self._worker: asyncio.Task[None] | None = None
        self._seen_events: set[tuple[float, float, str]] = set()
        self._event_order: deque[tuple[float, float, str]] = deque()
        self._dropped_sentences = 0

    async def __aenter__(self) -> AsyncAnswerPipeline:
        if self._worker is not None:
            raise RuntimeError("Answer pipeline cannot be started more than once")
        self._worker = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *exc_info: object) -> bool:
        if self._worker is None:
            return False
        if exc_info[0] is None:
            await self._finish()
        else:
            await self._cancel()
        return False

    def submit(
        self,
        sentence: ConversationSentence,
        conversation_history: Sequence[str],
    ) -> bool:
        """Queue one sentence, returning false when its event was already submitted."""

        if self._worker is None:
            raise RuntimeError("Answer pipeline must be started before submitting sentences")
        self.raise_if_failed()

        event = (sentence.start_seconds, sentence.end_seconds, sentence.text)
        if not self._remember_event(event):
            return False

        if self._queue.full():
            self._queue.get_nowait()
            self._dropped_sentences += 1
            if self._dropped_sentences == 1 or self._dropped_sentences % 100 == 0:
                logger.warning(
                    "Answer generation fell behind; dropped %d oldest queued sentences.",
                    self._dropped_sentences,
                )
        self._queue.put_nowait(_AnswerRequest(sentence, tuple(conversation_history)))
        return True

    def raise_if_failed(self) -> None:
        """Raise a worker failure promptly while capture continues."""

        if self._worker is None or not self._worker.done():
            return
        if self._worker.cancelled():
            raise RuntimeError("Answer worker was cancelled unexpectedly")
        error = self._worker.exception()
        if error is not None:
            raise error
        raise RuntimeError("Answer worker stopped unexpectedly")

    def _remember_event(self, event: tuple[float, float, str]) -> bool:
        if event in self._seen_events:
            return False
        if len(self._event_order) == MAX_REMEMBERED_SENTENCE_EVENTS:
            self._seen_events.remove(self._event_order.popleft())
        self._event_order.append(event)
        self._seen_events.add(event)
        return True

    async def _finish(self) -> None:
        self.raise_if_failed()
        if self._worker is None:
            return

        stop_task = asyncio.create_task(self._queue.put(None))
        done, _ = await asyncio.wait(
            (stop_task, self._worker),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if self._worker in done and not stop_task.done():
            stop_task.cancel()
            try:
                await stop_task
            except asyncio.CancelledError:
                pass
            self.raise_if_failed()
        await stop_task
        await self._worker

    async def _cancel(self) -> None:
        if self._worker is None:
            return
        if not self._worker.done():
            self._worker.cancel()
        try:
            await self._worker
        except asyncio.CancelledError:
            pass

    async def _run(self) -> None:
        while (request := await self._queue.get()) is not None:
            emitted = False
            try:
                async for chunk in self._generator.stream_answer(
                    request.sentence.text,
                    request.conversation_history,
                ):
                    if chunk:
                        emitted = True
                        self._on_answer(request.sentence, chunk)
            finally:
                if emitted and self._on_answer_end is not None:
                    self._on_answer_end()
