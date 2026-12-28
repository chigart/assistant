import asyncio

import pytest

from interview_copilot.audio.pipeline import AsyncTranscriptionPipeline
from interview_copilot.audio.transcriber import TranscriptSegment
from interview_copilot.audio.vad import SpeechSegment


class StubTranscriber:
    def __init__(self, *, block_first: bool = False) -> None:
        self.segments: list[SpeechSegment] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.block_first = block_first

    async def transcribe(
        self,
        segment: SpeechSegment,
    ) -> tuple[TranscriptSegment, ...]:
        self.segments.append(segment)
        self.started.set()
        if self.block_first and len(self.segments) == 1:
            await self.release.wait()
        return (
            TranscriptSegment(
                start_seconds=segment.start_sample / 16_000,
                end_seconds=segment.end_sample / 16_000,
                text=str(segment.start_sample),
            ),
        )


def _segment(start_sample: int) -> SpeechSegment:
    return SpeechSegment(start_sample, start_sample + 16_000, bytes(32_000))


def test_pipeline_drops_oldest_pending_segment_and_drains_in_fifo_order(caplog) -> None:
    async def process_segments() -> tuple[list[int], list[str]]:
        transcriber = StubTranscriber(block_first=True)
        transcripts: list[str] = []
        async with AsyncTranscriptionPipeline(
            transcriber,
            lambda transcript: transcripts.append(transcript.text),
            queue_size=2,
        ) as pipeline:
            pipeline.submit(_segment(0))
            await transcriber.started.wait()
            pipeline.submit(_segment(16_000))
            pipeline.submit(_segment(32_000))
            pipeline.submit(_segment(48_000))
            transcriber.release.set()
        return [segment.start_sample for segment in transcriber.segments], transcripts

    processed, output = asyncio.run(process_segments())

    assert processed == [0, 32_000, 48_000]
    assert output == ["0", "32000", "48000"]
    assert "dropped 1 oldest queued speech segments" in caplog.text


def test_pipeline_stays_bounded_under_sustained_input(caplog) -> None:
    async def process_sustained_input() -> list[int]:
        transcriber = StubTranscriber(block_first=True)
        async with AsyncTranscriptionPipeline(
            transcriber,
            lambda _transcript: None,
            queue_size=8,
        ) as pipeline:
            pipeline.submit(_segment(0))
            await transcriber.started.wait()
            for index in range(1, 1_001):
                pipeline.submit(SpeechSegment(index, index + 1, b""))
            transcriber.release.set()
        return [segment.start_sample for segment in transcriber.segments]

    processed = asyncio.run(process_sustained_input())

    assert processed == [0, *range(993, 1_001)]
    assert "dropped 900 oldest queued speech segments" in caplog.text


def test_pipeline_surfaces_transcription_failure() -> None:
    class FailingTranscriber:
        async def transcribe(
            self,
            segment: SpeechSegment,
        ) -> tuple[TranscriptSegment, ...]:
            assert segment.start_sample == 0
            raise RuntimeError("transcription failed")

    async def process_failed_segment() -> None:
        async with AsyncTranscriptionPipeline(FailingTranscriber(), lambda _: None) as pipeline:
            pipeline.submit(_segment(0))
            await asyncio.sleep(0)
            pipeline.raise_if_failed()

    with pytest.raises(RuntimeError, match="transcription failed"):
        asyncio.run(process_failed_segment())


def test_pipeline_rejects_nonpositive_queue_size() -> None:
    with pytest.raises(ValueError, match="queue_size must be greater than zero"):
        AsyncTranscriptionPipeline(StubTranscriber(), lambda _: None, queue_size=0)
