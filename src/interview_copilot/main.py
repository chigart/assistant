"""Application entry point."""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from interview_copilot.audio.capture import (
    SAMPLE_RATE_HZ,
    SAMPLE_WIDTH_BYTES,
    AudioCapture,
    AudioCaptureError,
)
from interview_copilot.audio.pipeline import AsyncTranscriptionPipeline
from interview_copilot.audio.transcriber import (
    TranscriptionError,
    TranscriptSegment,
    WhisperTranscriber,
)
from interview_copilot.audio.vad import SpeechSegment, VoiceActivityDetector
from interview_copilot.candidate_profile import (
    candidate_profile_max_bytes,
    load_candidate_profile,
)
from interview_copilot.config import (
    AppConfig,
    TranscriberConfig,
    VadConfig,
    load_capture_config,
    load_config,
    load_transcriber_config,
    load_vad_config,
)
from interview_copilot.conversation import ConversationManager, ConversationSentence
from interview_copilot.llm.client import OllamaClient, OllamaError
from interview_copilot.llm.generator import AnswerGenerator
from interview_copilot.llm.pipeline import AsyncAnswerPipeline
from interview_copilot.logging_config import configure_logging

logger = logging.getLogger(__name__)

CONVERSATION_CONTEXT_RESERVE_TOKENS = 1_024


def main(argv: Sequence[str] | None = None) -> int:
    """Verify local models, capture audio, or stream an answer to a question."""

    parser = argparse.ArgumentParser(description="Generate an answer with local Ollama.")
    parser.add_argument(
        "--capture",
        action="store_true",
        help="Capture system audio and report completed speech segments.",
    )
    parser.add_argument(
        "--check-vad",
        action="store_true",
        help="Load the configured Silero model and verify it processes silence.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to answer using the configured model.",
    )
    arguments = parser.parse_args(argv)
    if arguments.capture and arguments.check_vad:
        parser.error("--capture and --check-vad cannot be used together")
    if (arguments.capture or arguments.check_vad) and arguments.question is not None:
        parser.error("--capture and --check-vad cannot be used with a question")
    if arguments.question is not None and not arguments.question.strip():
        parser.error("question must not be empty")

    try:
        config = load_capture_config() if arguments.check_vad else load_config()
        configure_logging(config)
        vad_config = load_vad_config() if arguments.capture or arguments.check_vad else None
        transcriber_config = load_transcriber_config() if arguments.capture else None
        candidate_profile = (
            load_candidate_profile(
                config.candidate_profile_path,
                max_bytes=candidate_profile_max_bytes(
                    config.ollama_num_ctx,
                    config.ollama_num_predict
                    + (CONVERSATION_CONTEXT_RESERVE_TOKENS if arguments.capture else 0),
                ),
            )
            if arguments.question is not None or arguments.capture
            else None
        )
    except ValueError as error:
        logger.error("Application startup failed: %s", error)
        return 2

    try:
        if arguments.check_vad:
            assert vad_config is not None
            _check_vad(vad_config)
            return 0
        if arguments.capture:
            assert vad_config is not None
            assert transcriber_config is not None
            asyncio.run(_capture(config, vad_config, transcriber_config, candidate_profile))
            return 0
        return asyncio.run(_run(config, arguments.question, candidate_profile))
    except AudioCaptureError as error:
        logger.error("Audio capture failed: %s", error)
        return 1
    except OllamaError as error:
        logger.error("Ollama operation failed: %s", error)
        return 1
    except TranscriptionError as error:
        logger.error("Audio transcription failed: %s", error)
        return 1
    except (OSError, RuntimeError, ValueError) as error:
        if not (arguments.check_vad or arguments.capture):
            raise
        logger.error("Silero VAD operation failed: %s", error)
        return 1
    except KeyboardInterrupt:
        if arguments.capture:
            logger.info("Audio capture stopped.")
            return 0
        raise


async def _capture(
    config: AppConfig,
    vad_config: VadConfig,
    transcriber_config: TranscriberConfig,
    candidate_profile: str | None = None,
) -> None:
    capture = AudioCapture(source_name=config.audio_source)
    detector = VoiceActivityDetector(vad_config)
    transcriber = WhisperTranscriber(transcriber_config)
    output = _CaptureOutput()

    async with OllamaClient(config) as client:
        await client.verify_model_available()
        logger.info("Ollama model '%s' is available.", config.ollama_model)
        generator = AnswerGenerator(client, candidate_profile)
        async with AsyncAnswerPipeline(
            generator, output.answer_chunk, on_answer_end=output.finish_answer
        ) as answer_pipeline:

            def submit_sentence(
                sentence: ConversationSentence,
                history: tuple[ConversationSentence, ...],
            ) -> None:
                output.sentence(sentence)
                answer_pipeline.submit(
                    sentence,
                    tuple(item.text for item in history),
                )

            conversation = ConversationManager(on_sentence=submit_sentence)

            def report_transcript(transcript: TranscriptSegment) -> None:
                output.transcript(transcript)
                conversation.process(transcript)

            chunk_count = 0
            try:
                async with AsyncTranscriptionPipeline(transcriber, report_transcript) as pipeline:
                    try:
                        async for chunk in capture.stream_chunks():
                            pipeline.raise_if_failed()
                            answer_pipeline.raise_if_failed()
                            chunk_count += 1
                            if chunk_count % 100 == 0:
                                logger.debug("Captured %d system-audio chunks.", chunk_count)
                            for segment in await _feed_vad(detector, chunk):
                                _report_speech_segment(segment)
                                pipeline.submit(segment)
                    finally:
                        for segment in await asyncio.to_thread(detector.finish):
                            _report_speech_segment(segment)
                            pipeline.submit(segment)
            finally:
                conversation.finish()


async def _feed_vad(
    detector: VoiceActivityDetector,
    chunk: bytes,
) -> tuple[SpeechSegment, ...]:
    feed_task = asyncio.create_task(asyncio.to_thread(detector.feed, chunk))
    try:
        return await asyncio.shield(feed_task)
    except asyncio.CancelledError:
        await feed_task
        raise


def _report_speech_segment(segment: SpeechSegment) -> None:
    logger.info(
        "Detected speech segment from %.2fs to %.2fs (%.2fs).",
        segment.start_sample / SAMPLE_RATE_HZ,
        segment.end_sample / SAMPLE_RATE_HZ,
        segment.duration_seconds,
    )


class _CaptureOutput:
    def __init__(self) -> None:
        self._answer_line_open = False

    def transcript(self, transcript: TranscriptSegment) -> None:
        self.finish_answer()
        print(
            f"[{transcript.start_seconds:.2f}s - {transcript.end_seconds:.2f}s] {transcript.text}",
            flush=True,
        )

    def sentence(self, sentence: ConversationSentence) -> None:
        self.finish_answer()
        print(
            f"Sentence [{sentence.start_seconds:.2f}s - {sentence.end_seconds:.2f}s]: "
            f"{sentence.text}",
            flush=True,
        )

    def answer_chunk(self, sentence: ConversationSentence, chunk: str) -> None:
        if not self._answer_line_open:
            sys.stdout.write(
                f"Answer [{sentence.start_seconds:.2f}s - {sentence.end_seconds:.2f}s]: "
            )
            self._answer_line_open = True
        sys.stdout.write(chunk)
        sys.stdout.flush()

    def finish_answer(self) -> None:
        if self._answer_line_open:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._answer_line_open = False


def _check_vad(config: VadConfig) -> None:
    detector = VoiceActivityDetector(config)
    segments = detector.feed(bytes(SAMPLE_RATE_HZ * SAMPLE_WIDTH_BYTES))
    segments += detector.finish()
    if segments:
        raise RuntimeError("The VAD classified the silence check as speech")
    logger.info("Silero VAD model loaded and passed a 1-second silence check.")


async def _run(
    config: AppConfig,
    question: str | None,
    candidate_profile: str | None,
) -> int:
    async with OllamaClient(config) as client:
        await client.verify_model_available()
        logger.info("Ollama model '%s' is available.", config.ollama_model)
        if question is None:
            return 0

        generator = AnswerGenerator(client, candidate_profile)
        async for chunk in generator.stream_answer(question):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        sys.stdout.write("\n")
        return 0
