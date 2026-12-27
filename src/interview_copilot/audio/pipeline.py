"""Asynchronous transcription for VAD speech segments."""

import asyncio
import logging
from collections.abc import Callable
from typing import Protocol

from interview_copilot.audio.transcriber import TranscriptSegment
from interview_copilot.audio.vad import SpeechSegment

logger = logging.getLogger(__name__)

DEFAULT_SEGMENT_QUEUE_SIZE = 10


class _SegmentTranscriber(Protocol):
    async def transcribe(self, segment: SpeechSegment) -> tuple[TranscriptSegment, ...]: ...


class AsyncTranscriptionPipeline:
    """Transcribe queued speech segments sequentially without blocking capture."""

    def __init__(
        self,
        transcriber: _SegmentTranscriber,
        on_transcript: Callable[[TranscriptSegment], None],
        queue_size: int = DEFAULT_SEGMENT_QUEUE_SIZE,
    ) -> None:
        if queue_size <= 0:
            raise ValueError("queue_size must be greater than zero")
        self._transcriber = transcriber
        self._on_transcript = on_transcript
        self._queue: asyncio.Queue[SpeechSegment | None] = asyncio.Queue(maxsize=queue_size)
        self._worker: asyncio.Task[None] | None = None
        self._dropped_segments = 0

    async def __aenter__(self) -> AsyncTranscriptionPipeline:
        if self._worker is not None:
            raise RuntimeError("Transcription pipeline cannot be started more than once")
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

    def submit(self, segment: SpeechSegment) -> None:
        """Queue a segment without waiting for transcription to finish."""

        if self._worker is None:
            raise RuntimeError("Transcription pipeline must be started before submitting audio")
        self.raise_if_failed()
        if self._queue.full():
            self._queue.get_nowait()
            self._dropped_segments += 1
            if self._dropped_segments == 1 or self._dropped_segments % 100 == 0:
                logger.warning(
                    "Transcription fell behind; dropped %d oldest queued speech segments.",
                    self._dropped_segments,
                )
        self._queue.put_nowait(segment)

    def raise_if_failed(self) -> None:
        """Raise a worker failure promptly while capture continues."""

        if self._worker is None or not self._worker.done():
            return
        if self._worker.cancelled():
            raise RuntimeError("Transcription worker was cancelled unexpectedly")
        error = self._worker.exception()
        if error is not None:
            raise error
        raise RuntimeError("Transcription worker stopped unexpectedly")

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
        while (segment := await self._queue.get()) is not None:
            transcripts = await self._transcriber.transcribe(segment)
            for transcript in transcripts:
                self._on_transcript(transcript)
