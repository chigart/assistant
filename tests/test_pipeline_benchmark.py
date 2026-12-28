from __future__ import annotations

import asyncio
import wave
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import interview_copilot.pipeline_benchmark as benchmark_module
from interview_copilot.audio.transcriber import TranscriptSegment
from interview_copilot.audio.vad import SpeechSegment
from interview_copilot.config import AppConfig, TranscriberConfig, VadConfig


def _write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(16_000)
        audio_file.writeframes(bytes(3_200))


def test_pipeline_benchmark_caps_answers_and_never_renders_transcript_text(
    monkeypatch,
    tmp_path,
) -> None:
    audio_path = tmp_path / "sample.wav"
    _write_wav(audio_path)
    answers: list[str] = []

    class StubDetector:
        def __init__(self, _config: VadConfig) -> None:
            self.returned_segment = False

        def feed(self, _audio: bytes) -> tuple[SpeechSegment, ...]:
            if self.returned_segment:
                return ()
            self.returned_segment = True
            return (SpeechSegment(0, 1_600, bytes(3_200)),)

        def finish(self) -> tuple[SpeechSegment, ...]:
            return ()

    class StubTranscriber:
        def __init__(self, _config: TranscriberConfig) -> None:
            pass

        async def transcribe(
            self,
            _segment: SpeechSegment,
        ) -> tuple[TranscriptSegment, ...]:
            return (TranscriptSegment(0.0, 0.1, "Private question? Follow-up."),)

    class StubClient:
        async def __aenter__(self) -> StubClient:
            return self

        async def __aexit__(self, *_exc_info: object) -> None:
            return None

        async def verify_model_available(self) -> None:
            return None

    class StubAnswerGenerator:
        def __init__(self, _client: object) -> None:
            pass

        async def stream_answer(
            self,
            question: str,
            conversation_history: Sequence[str] = (),
        ) -> AsyncIterator[str]:
            answers.append(question)
            yield "Private answer"

    class StubResourceSampler:
        summary = benchmark_module.ResourceSummary(None, None, None, None, None, None)

        async def __aenter__(self) -> StubResourceSampler:
            return self

        async def __aexit__(self, *_exc_info: object) -> None:
            return None

    monkeypatch.setattr(benchmark_module, "VoiceActivityDetector", StubDetector)
    monkeypatch.setattr(benchmark_module, "WhisperTranscriber", StubTranscriber)
    monkeypatch.setattr(benchmark_module, "OllamaClient", lambda _config: StubClient())
    monkeypatch.setattr(benchmark_module, "AnswerGenerator", StubAnswerGenerator)
    monkeypatch.setattr(benchmark_module, "_ResourceSampler", StubResourceSampler)

    result = asyncio.run(
        benchmark_module.run_pipeline_benchmark(
            audio_path,
            VadConfig(model_path="unused"),
            TranscriberConfig(base_model_path="base"),
            AppConfig(),
            model_selection="base",
            max_answers=1,
            reference_text="Private question follow up.",
        )
    )
    report = benchmark_module.format_report(result)

    assert result.models[0].sentence_count == 2
    assert result.models[0].accuracy == benchmark_module.TranscriptAccuracy(0.0, 0.0)
    assert len(result.models[0].answer_timings) == 1
    assert answers == ["Private question?"]
    assert "visible-answer requests 1/1" in report
    assert "Private question" not in report
    assert "Private answer" not in report
    assert "Follow-up" not in report
    assert "WER 0.0%, CER 0.0%" in report
    assert "Whisper requested execution: CPU" in report


def test_timing_summary_handles_empty_and_percentile_values() -> None:
    assert benchmark_module._summarize(()) == benchmark_module.TimingSummary(0, 0, 0, 0)
    summary = benchmark_module._summarize((0.3, 0.1, 0.2, 0.4))

    assert summary.count == 4
    assert summary.total_seconds == 1.0
    assert summary.median_seconds == 0.25
    assert summary.p95_seconds == 0.4
