"""Application entry point."""

import argparse
import asyncio
import logging
import sys
from collections.abc import Callable, Sequence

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
from interview_copilot.terminal import TerminalOutput, TranscriptionOutput

logger = logging.getLogger(__name__)

CONVERSATION_CONTEXT_RESERVE_TOKENS = 1_024


def main(argv: Sequence[str] | None = None) -> int:
    """Verify local models, capture audio, transcribe speech, or answer a question."""

    parser = argparse.ArgumentParser(description="Local audio Q&A and transcription.")
    audio_mode = parser.add_mutually_exclusive_group()
    audio_mode.add_argument(
        "--capture",
        action="store_true",
        help="Capture system audio and display question-answer pairs.",
    )
    audio_mode.add_argument(
        "--transcribe",
        action="store_true",
        help="Capture system audio and display all recognized speech without answers.",
    )
    audio_mode.add_argument(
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
    if (
        arguments.capture or arguments.transcribe or arguments.check_vad
    ) and arguments.question is not None:
        parser.error("audio modes cannot be used with a question")
    if arguments.question is not None and not arguments.question.strip():
        parser.error("question must not be empty")

    try:
        capture_only = arguments.transcribe or arguments.check_vad
        config = load_capture_config() if capture_only else load_config()
        configure_logging(config, quiet=arguments.capture or arguments.transcribe)
        needs_audio_models = arguments.capture or arguments.transcribe or arguments.check_vad
        vad_config = load_vad_config() if needs_audio_models else None
        needs_transcriber = arguments.capture or arguments.transcribe
        transcriber_config = load_transcriber_config() if needs_transcriber else None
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
        if arguments.transcribe:
            assert vad_config is not None
            assert transcriber_config is not None
            asyncio.run(_transcribe(config, vad_config, transcriber_config))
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
        if not (arguments.check_vad or arguments.capture or arguments.transcribe):
            raise
        if arguments.check_vad:
            logger.error("Silero VAD check failed: %s", error)
        else:
            logger.error("Audio processing failed: %s", error)
        return 1
    except KeyboardInterrupt:
        if arguments.capture or arguments.transcribe:
            return 0
        raise


async def _capture(
    config: AppConfig,
    vad_config: VadConfig,
    transcriber_config: TranscriberConfig,
    candidate_profile: str | None = None,
) -> None:
    output = TerminalOutput()

    async with OllamaClient(config) as client:
        await client.verify_model_available()
        generator = AnswerGenerator(client, candidate_profile)
        try:
            async with AsyncAnswerPipeline(
                generator, output.answer_chunk, on_answer_end=output.answer_finished
            ) as answer_pipeline:

                def submit_sentence(
                    sentence: ConversationSentence,
                    history: tuple[ConversationSentence, ...],
                ) -> None:
                    answer_pipeline.submit(
                        sentence,
                        tuple(item.text for item in history),
                    )

                conversation = ConversationManager(on_sentence=submit_sentence)

                def report_transcript(transcript: TranscriptSegment) -> None:
                    conversation.process(transcript)

                try:
                    await _capture_audio(
                        config,
                        vad_config,
                        transcriber_config,
                        report_transcript,
                        answer_pipeline.raise_if_failed,
                    )
                finally:
                    conversation.finish()
        finally:
            output.finish_answer()


async def _transcribe(
    config: AppConfig,
    vad_config: VadConfig,
    transcriber_config: TranscriberConfig,
) -> None:
    output = TranscriptionOutput()
    await _capture_audio(config, vad_config, transcriber_config, output.transcript)


async def _capture_audio(
    config: AppConfig,
    vad_config: VadConfig,
    transcriber_config: TranscriberConfig,
    on_transcript: Callable[[TranscriptSegment], None],
    raise_if_answer_failed: Callable[[], None] | None = None,
) -> None:
    capture = AudioCapture(source_name=config.audio_source)
    detector = VoiceActivityDetector(vad_config)
    transcriber = WhisperTranscriber(transcriber_config)

    async with AsyncTranscriptionPipeline(transcriber, on_transcript) as pipeline:
        try:
            async for chunk in capture.stream_chunks():
                pipeline.raise_if_failed()
                if raise_if_answer_failed is not None:
                    raise_if_answer_failed()
                for segment in await _feed_vad(detector, chunk):
                    pipeline.submit(segment)
        finally:
            for segment in await asyncio.to_thread(detector.finish):
                pipeline.submit(segment)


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
