"""Measure the local audio-to-answer pipeline on a recorded WAV file."""

import argparse
import asyncio
import difflib
import logging
import math
import statistics
import sys
import time
import wave
from collections import deque
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

from interview_copilot.audio.capture import (
    CHUNK_DURATION_MS,
    SAMPLE_RATE_HZ,
    SAMPLE_WIDTH_BYTES,
)
from interview_copilot.audio.transcriber import (
    TranscriptionError,
    TranscriptSegment,
    WhisperTranscriber,
)
from interview_copilot.audio.vad import SpeechSegment, VoiceActivityDetector
from interview_copilot.benchmark_accuracy import (
    TranscriptAccuracy,
    load_reference_transcript,
    score_transcript,
    validate_reference_transcript,
)
from interview_copilot.benchmark_resources import ResourceSampler as _ResourceSampler
from interview_copilot.benchmark_resources import ResourceSummary
from interview_copilot.config import (
    AppConfig,
    TranscriberConfig,
    VadConfig,
    load_config,
    load_transcriber_config,
    load_vad_config,
    validate_config,
    validate_vad_config,
)
from interview_copilot.conversation import ConversationManager, ConversationSentence
from interview_copilot.llm.client import OllamaClient, OllamaError
from interview_copilot.llm.generator import AnswerGenerator
from interview_copilot.llm.pipeline import AsyncAnswerPipeline

logger = logging.getLogger(__name__)

DEFAULT_MAX_ANSWERS = 3


class _AnswerStreamer(Protocol):
    def stream_answer(
        self,
        question: str,
        conversation_history: Sequence[str] = (),
    ) -> AsyncIterator[str]: ...


@dataclass(frozen=True)
class TimingSummary:
    count: int
    total_seconds: float
    median_seconds: float
    p95_seconds: float


@dataclass(frozen=True)
class AnswerTiming:
    queue_seconds: float
    first_token_seconds: float | None
    end_to_end_seconds: float


@dataclass(frozen=True)
class ModelBenchmark:
    model_name: str
    speech_segment_count: int
    transcript_segment_count: int
    sentence_count: int
    transcript_word_count: int
    transcription: TimingSummary
    transcription_per_segment: TimingSummary
    sentence_processing: TimingSummary
    answer_timings: tuple[AnswerTiming, ...]
    accuracy: TranscriptAccuracy | None
    transcript_text: str = field(repr=False, compare=False)


@dataclass(frozen=True)
class PipelineBenchmark:
    audio_duration_seconds: float
    chunk_duration_ms: int
    vad_threshold: float
    vad_min_speech_ms: int
    vad_min_silence_ms: int
    vad_speech_pad_ms: int
    vad_seconds: float
    vad_finalize_seconds: float
    vad_chunk_count: int
    vad_per_chunk: TimingSummary
    speech_segment_count: int
    vad_speech_seconds: float
    whisper_language: str
    whisper_use_gpu: bool
    models: tuple[ModelBenchmark, ...]
    transcript_similarity_percent: float | None
    total_seconds: float
    resources: ResourceSummary
    ollama_model: str | None
    ollama_num_ctx: int | None
    ollama_num_predict: int | None
    ollama_temperature: float | None
    ollama_top_p: float | None
    ollama_think: bool | None


class _TimedAnswerStreamer:
    def __init__(self, generator: _AnswerStreamer) -> None:
        self._generator = generator
        self._submitted_at: deque[float] = deque()
        self.timings: list[AnswerTiming] = []

    def note_submission(self) -> None:
        self._submitted_at.append(time.perf_counter())

    async def stream_answer(
        self,
        question: str,
        conversation_history: Sequence[str] = (),
    ) -> AsyncIterator[str]:
        if not self._submitted_at:
            raise RuntimeError("Answer timing received a request that was not submitted")
        submitted_at = self._submitted_at.popleft()
        started_at = time.perf_counter()
        first_token_at: float | None = None
        try:
            async for chunk in self._generator.stream_answer(question, conversation_history):
                if chunk and first_token_at is None:
                    first_token_at = time.perf_counter()
                yield chunk
        finally:
            finished_at = time.perf_counter()
            self.timings.append(
                AnswerTiming(
                    queue_seconds=started_at - submitted_at,
                    first_token_seconds=(
                        None if first_token_at is None else first_token_at - started_at
                    ),
                    end_to_end_seconds=finished_at - submitted_at,
                )
            )


def _summarize(values: Sequence[float]) -> TimingSummary:
    if not values:
        return TimingSummary(0, 0.0, 0.0, 0.0)
    ordered = sorted(values)
    p95_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
    return TimingSummary(
        count=len(ordered),
        total_seconds=sum(ordered),
        median_seconds=statistics.median(ordered),
        p95_seconds=ordered[p95_index],
    )


def _read_and_segment_audio(
    audio_path: Path,
    vad_config: VadConfig,
    chunk_duration_ms: int,
) -> tuple[float, tuple[SpeechSegment, ...], TimingSummary, float]:
    if chunk_duration_ms <= 0:
        raise ValueError("chunk_duration_ms must be greater than zero")
    chunk_bytes = SAMPLE_RATE_HZ * SAMPLE_WIDTH_BYTES * chunk_duration_ms // 1000
    if chunk_bytes <= 0:
        raise ValueError("chunk_duration_ms is too small to contain audio samples")
    try:
        with wave.open(str(audio_path), "rb") as audio_file:
            if (
                audio_file.getnchannels() != 1
                or audio_file.getsampwidth() != SAMPLE_WIDTH_BYTES
                or audio_file.getframerate() != SAMPLE_RATE_HZ
                or audio_file.getcomptype() != "NONE"
            ):
                raise ValueError("Benchmark audio must be uncompressed 16 kHz mono 16-bit PCM WAV")
            audio_duration = audio_file.getnframes() / audio_file.getframerate()
            detector = VoiceActivityDetector(vad_config)
            segments: list[SpeechSegment] = []
            chunk_timings: list[float] = []
            while chunk := audio_file.readframes(chunk_bytes // SAMPLE_WIDTH_BYTES):
                started_at = time.perf_counter()
                segments.extend(detector.feed(chunk))
                chunk_timings.append(time.perf_counter() - started_at)
            finish_started_at = time.perf_counter()
            segments.extend(detector.finish())
            finish_seconds = time.perf_counter() - finish_started_at
    except (EOFError, OSError, wave.Error) as error:
        raise ValueError(f"Could not read benchmark WAV file '{audio_path}': {error}") from error
    return audio_duration, tuple(segments), _summarize(chunk_timings), finish_seconds


async def _benchmark_model(
    model_name: str,
    model_path: str,
    transcriber_config: TranscriberConfig,
    speech_segments: tuple[SpeechSegment, ...],
    *,
    ollama_client: OllamaClient | None,
    max_answers: int,
    reference_text: str | None,
) -> ModelBenchmark:
    transcriber = WhisperTranscriber(
        replace(transcriber_config, base_model_path=model_path),
    )
    transcription_times: list[float] = []
    sentence_processing_times: list[float] = []
    transcript_segments: list[TranscriptSegment] = []
    sentences: list[ConversationSentence] = []
    answer_submitted_count = 0
    answer_streamer: _TimedAnswerStreamer | None = None
    answer_pipeline: AsyncAnswerPipeline | None = None

    def on_sentence(
        sentence: ConversationSentence,
        history: tuple[ConversationSentence, ...],
    ) -> None:
        nonlocal answer_submitted_count
        sentences.append(sentence)
        if answer_streamer is None or answer_pipeline is None:
            return
        if answer_submitted_count >= max_answers:
            return
        if answer_pipeline.submit(sentence, tuple(item.text for item in history)):
            answer_streamer.note_submission()
            answer_submitted_count += 1

    conversation = ConversationManager(on_sentence=on_sentence)

    async def transcribe_speech() -> None:
        for segment in speech_segments:
            started_at = time.perf_counter()
            transcripts = await transcriber.transcribe(segment)
            transcription_times.append(time.perf_counter() - started_at)
            transcript_segments.extend(transcripts)
            for transcript in transcripts:
                sentence_started_at = time.perf_counter()
                conversation.process(transcript)
                sentence_processing_times.append(time.perf_counter() - sentence_started_at)
        sentence_started_at = time.perf_counter()
        conversation.finish()
        sentence_processing_times.append(time.perf_counter() - sentence_started_at)

    if ollama_client is None or max_answers == 0:
        await transcribe_speech()
    else:
        answer_streamer = _TimedAnswerStreamer(AnswerGenerator(ollama_client))
        async with AsyncAnswerPipeline(answer_streamer, lambda _sentence, _chunk: None) as pipeline:
            answer_pipeline = pipeline
            await transcribe_speech()

    transcript_text = " ".join(segment.text for segment in transcript_segments)
    return ModelBenchmark(
        model_name=model_name,
        speech_segment_count=len(speech_segments),
        transcript_segment_count=len(transcript_segments),
        sentence_count=len(sentences),
        transcript_word_count=len(transcript_text.split()),
        transcription=_summarize(transcription_times),
        transcription_per_segment=_summarize(transcription_times),
        sentence_processing=_summarize(sentence_processing_times),
        answer_timings=(tuple(answer_streamer.timings) if answer_streamer is not None else ()),
        accuracy=(
            score_transcript(reference_text, transcript_text)
            if reference_text is not None
            else None
        ),
        transcript_text=transcript_text,
    )


async def run_pipeline_benchmark(
    audio_path: str | Path,
    vad_config: VadConfig,
    transcriber_config: TranscriberConfig,
    app_config: AppConfig | None,
    *,
    model_selection: str = "both",
    max_answers: int = DEFAULT_MAX_ANSWERS,
    chunk_duration_ms: int = CHUNK_DURATION_MS,
    reference_text: str | None = None,
) -> PipelineBenchmark:
    """Run the local audio pipeline and return aggregate metrics without transcript output."""

    if model_selection not in {"base", "small", "both"}:
        raise ValueError("model_selection must be 'base', 'small', or 'both'")
    if max_answers < 0:
        raise ValueError("max_answers must not be negative")
    if max_answers and app_config is None:
        raise ValueError("app_config is required when max_answers is greater than zero")
    if reference_text is not None:
        validate_reference_transcript(reference_text)
    validate_vad_config(vad_config)
    audio_path = Path(audio_path)

    model_paths = [("base", transcriber_config.base_model_path)]
    if model_selection in {"small", "both"}:
        model_paths = []
        if model_selection == "both":
            model_paths.append(("base", transcriber_config.base_model_path))
        model_paths.append(("small", transcriber_config.small_model_path))
    if any(model_path is None for _, model_path in model_paths):
        raise ValueError("Selected Whisper model path is not configured")
    if app_config is not None and max_answers:
        validate_config(app_config)

    started_at = time.perf_counter()
    async with _ResourceSampler() as resources:
        (
            audio_duration,
            speech_segments,
            vad_timings,
            vad_finalize_seconds,
        ) = await asyncio.to_thread(
            _read_and_segment_audio,
            audio_path,
            vad_config,
            chunk_duration_ms,
        )
        models: list[ModelBenchmark] = []
        if app_config is not None and max_answers:
            async with OllamaClient(app_config) as client:
                await client.verify_model_available()
                for index, (model_name, model_path) in enumerate(model_paths):
                    if model_path is None:
                        raise ValueError(f"WHISPER_{model_name.upper()}_MODEL_PATH is not set")
                    models.append(
                        await _benchmark_model(
                            model_name,
                            model_path,
                            transcriber_config,
                            speech_segments,
                            ollama_client=client if index == 0 else None,
                            max_answers=max_answers if index == 0 else 0,
                            reference_text=reference_text,
                        )
                    )
        else:
            for model_name, model_path in model_paths:
                if model_path is None:
                    raise ValueError(f"WHISPER_{model_name.upper()}_MODEL_PATH is not set")
                models.append(
                    await _benchmark_model(
                        model_name,
                        model_path,
                        transcriber_config,
                        speech_segments,
                        ollama_client=None,
                        max_answers=0,
                        reference_text=reference_text,
                    )
                )

    transcript_similarity = (
        _transcript_similarity(models[0].transcript_text, models[1].transcript_text)
        if len(models) == 2
        else None
    )
    return PipelineBenchmark(
        audio_duration_seconds=audio_duration,
        chunk_duration_ms=chunk_duration_ms,
        vad_threshold=vad_config.threshold,
        vad_min_speech_ms=vad_config.min_speech_duration_ms,
        vad_min_silence_ms=vad_config.min_silence_duration_ms,
        vad_speech_pad_ms=vad_config.speech_pad_ms,
        vad_seconds=vad_timings.total_seconds,
        vad_finalize_seconds=vad_finalize_seconds,
        vad_chunk_count=vad_timings.count,
        vad_per_chunk=vad_timings,
        speech_segment_count=len(speech_segments),
        vad_speech_seconds=sum(segment.duration_seconds for segment in speech_segments),
        whisper_language=transcriber_config.language,
        whisper_use_gpu=transcriber_config.use_gpu,
        models=tuple(models),
        transcript_similarity_percent=transcript_similarity,
        total_seconds=time.perf_counter() - started_at,
        resources=resources.summary,
        ollama_model=app_config.ollama_model if max_answers and app_config else None,
        ollama_num_ctx=app_config.ollama_num_ctx if max_answers and app_config else None,
        ollama_num_predict=(app_config.ollama_num_predict if max_answers and app_config else None),
        ollama_temperature=(app_config.ollama_temperature if max_answers and app_config else None),
        ollama_top_p=app_config.ollama_top_p if max_answers and app_config else None,
        ollama_think=app_config.ollama_think if max_answers and app_config else None,
    )


def _transcript_similarity(first: str, second: str) -> float | None:
    first_normalized = " ".join(first.casefold().split())
    second_normalized = " ".join(second.casefold().split())
    if not first_normalized and not second_normalized:
        return 100.0
    return difflib.SequenceMatcher(None, first_normalized, second_normalized).ratio() * 100


def _format_seconds(value: float) -> str:
    if value < 1:
        return f"{value * 1_000:.2f}ms"
    return f"{value:.2f}s"


def format_report(result: PipelineBenchmark) -> str:
    """Format aggregate metrics without including recognized transcript or answer text."""

    lines = [
        f"Audio: {result.audio_duration_seconds:.2f}s; chunk size: {result.chunk_duration_ms}ms",
        (
            f"VAD settings: threshold={result.vad_threshold:g}, "
            f"min_speech={result.vad_min_speech_ms}ms, "
            f"min_silence={result.vad_min_silence_ms}ms, "
            f"speech_pad={result.vad_speech_pad_ms}ms"
        ),
        (
            f"VAD: {result.vad_chunk_count} chunks, {result.speech_segment_count} speech segments, "
            f"{result.vad_speech_seconds:.2f}s detected speech, "
            f"total {_format_seconds(result.vad_seconds)}, "
            f"per-chunk p50 {_format_seconds(result.vad_per_chunk.median_seconds)}, "
            f"p95 {_format_seconds(result.vad_per_chunk.p95_seconds)}, "
            f"finish {_format_seconds(result.vad_finalize_seconds)}"
        ),
        f"Whisper language: {result.whisper_language}",
        f"Whisper requested execution: {'GPU' if result.whisper_use_gpu else 'CPU'}",
    ]
    for model in result.models:
        lines.append(
            f"Whisper {model.model_name}: {model.transcript_segment_count} transcript segments, "
            f"{model.sentence_count} sentences, {model.transcript_word_count} words, "
            f"total {_format_seconds(model.transcription.total_seconds)}, "
            f"per-segment p50 {_format_seconds(model.transcription_per_segment.median_seconds)}, "
            f"p95 {_format_seconds(model.transcription_per_segment.p95_seconds)}, "
            f"sentence-processing total "
            f"{_format_seconds(model.sentence_processing.total_seconds)}"
        )
        if model.accuracy is not None:
            lines.append(
                f"Whisper {model.model_name} accuracy vs reference: "
                f"WER {model.accuracy.word_error_rate:.1%}, "
                f"CER {model.accuracy.character_error_rate:.1%}"
            )
        if model.answer_timings:
            first_tokens = [
                timing.first_token_seconds
                for timing in model.answer_timings
                if timing.first_token_seconds is not None
            ]
            end_to_end = [timing.end_to_end_seconds for timing in model.answer_timings]
            queue_waits = [timing.queue_seconds for timing in model.answer_timings]
            generation_times = [
                timing.end_to_end_seconds - timing.queue_seconds for timing in model.answer_timings
            ]
            first_token_summary = (
                _format_seconds(statistics.median(first_tokens)) if first_tokens else "n/a"
            )
            lines.append(
                f"Ollama: {len(model.answer_timings)} sampled answers, "
                f"visible-answer requests {len(first_tokens)}/{len(model.answer_timings)}, "
                f"first-visible-token p50 {first_token_summary}, "
                f"generation p50 {_format_seconds(statistics.median(generation_times))}, "
                f"sentence-to-answer p50 {_format_seconds(statistics.median(end_to_end))}, "
                f"queue wait p50 {_format_seconds(statistics.median(queue_waits))}"
            )
    if result.transcript_similarity_percent is not None:
        lines.append(
            "Base/small transcript similarity proxy "
            f"(not ground-truth accuracy): {result.transcript_similarity_percent:.1f}%"
        )
    if result.ollama_model is not None:
        lines.append(
            f"Ollama settings: model={result.ollama_model}, "
            f"num_ctx={result.ollama_num_ctx}, num_predict={result.ollama_num_predict}, "
            f"temperature={result.ollama_temperature:g}, top_p={result.ollama_top_p:g}, "
            f"think={str(result.ollama_think).lower()}"
        )
    lines.extend(
        (
            f"Total benchmark wall time: {_format_seconds(result.total_seconds)}",
            _format_resources(result.resources),
        )
    )
    return "\n".join(lines)


def _format_resources(resources: ResourceSummary) -> str:
    def value_or_unavailable(value: float | None, suffix: str) -> str:
        return "unavailable" if value is None else f"{value:.1f}{suffix}"

    host_note = f" ({resources.host_error})" if resources.host_error else ""
    gpu_note = f" ({resources.gpu_error})" if resources.gpu_error else ""
    return (
        "Resources: host CPU peak "
        f"{value_or_unavailable(resources.host_cpu_peak_percent, '%')}, host RAM peak "
        f"{value_or_unavailable(resources.host_memory_peak_mb, 'MB')}, process-tree RSS peak "
        f"{value_or_unavailable(resources.process_tree_rss_peak_mb, 'MB')}{host_note}, "
        "GPU VRAM peak "
        f"{value_or_unavailable(resources.gpu_vram_peak_mb, 'MB')}{gpu_note}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run an opt-in WAV benchmark and print aggregate-only output."""

    parser = argparse.ArgumentParser(
        description="Measure local VAD, Whisper, and capped Ollama performance on a WAV file."
    )
    parser.add_argument("audio", type=Path, help="Uncompressed 16 kHz mono 16-bit PCM WAV.")
    parser.add_argument(
        "--reference",
        type=Path,
        help="Local plain-text or timestamped transcript used to calculate WER and CER.",
    )
    parser.add_argument("--whisper-model", choices=("base", "small", "both"), default="both")
    parser.add_argument("--max-answers", type=int, default=DEFAULT_MAX_ANSWERS)
    parser.add_argument("--chunk-ms", type=int, default=CHUNK_DURATION_MS)
    parser.add_argument("--vad-threshold", type=float)
    parser.add_argument("--vad-min-speech-ms", type=int)
    parser.add_argument("--vad-min-silence-ms", type=int)
    parser.add_argument("--vad-speech-pad-ms", type=int)
    parser.add_argument("--ollama-num-ctx", type=int)
    parser.add_argument("--ollama-num-predict", type=int)
    arguments = parser.parse_args(argv)
    if arguments.max_answers < 0:
        parser.error("--max-answers must not be negative")
    if arguments.chunk_ms <= 0:
        parser.error("--chunk-ms must be greater than zero")

    try:
        vad_config = replace(
            load_vad_config(),
            **{
                key: value
                for key, value in (
                    ("threshold", arguments.vad_threshold),
                    ("min_speech_duration_ms", arguments.vad_min_speech_ms),
                    ("min_silence_duration_ms", arguments.vad_min_silence_ms),
                    ("speech_pad_ms", arguments.vad_speech_pad_ms),
                )
                if value is not None
            },
        )
        validate_vad_config(vad_config)
        transcriber_config = load_transcriber_config()
        reference_text = (
            load_reference_transcript(arguments.reference)
            if arguments.reference is not None
            else None
        )
        app_config = (
            replace(
                load_config(),
                **{
                    key: value
                    for key, value in (
                        ("ollama_num_ctx", arguments.ollama_num_ctx),
                        ("ollama_num_predict", arguments.ollama_num_predict),
                    )
                    if value is not None
                },
            )
            if arguments.max_answers
            else None
        )
        if app_config is not None:
            validate_config(app_config)
        result = asyncio.run(
            run_pipeline_benchmark(
                arguments.audio,
                vad_config,
                transcriber_config,
                app_config,
                model_selection=arguments.whisper_model,
                max_answers=arguments.max_answers,
                chunk_duration_ms=arguments.chunk_ms,
                reference_text=reference_text,
            )
        )
    except (OllamaError, OSError, RuntimeError, TranscriptionError, ValueError) as error:
        logger.error("Pipeline benchmark failed: %s", error)
        return 1

    sys.stdout.write(f"{format_report(result)}\n")
    return 0
