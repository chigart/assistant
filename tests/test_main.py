from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence

import pytest

import interview_copilot.main as main_module
from interview_copilot.audio.transcriber import TranscriptSegment
from interview_copilot.audio.vad import SpeechSegment
from interview_copilot.config import AppConfig, TranscriberConfig, VadConfig
from interview_copilot.conversation import ConversationSentence
from interview_copilot.llm.client import ChatMessage, OllamaConnectionError
from interview_copilot.llm.pipeline import AsyncAnswerPipeline
from interview_copilot.llm.prompts import OUT_OF_SCOPE_NOTICE, SYSTEM_PROMPT
from interview_copilot.main import main
from interview_copilot.terminal import TerminalOutput


@pytest.fixture(autouse=True)
def isolate_dotenv(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)


class StubAudioCapture:
    def __init__(self, source_name: str | None = None) -> None:
        self.source_name = source_name

    async def stream_chunks(self):
        yield b"pcm"


class StubVoiceActivityDetector:
    def __init__(self, segments: tuple[object, ...] = ()) -> None:
        self.segments = segments
        self.audio: bytes | None = None
        self.finished = False

    def feed(self, audio: bytes) -> tuple[object, ...]:
        self.audio = audio
        return self.segments

    def finish(self) -> tuple[object, ...]:
        self.finished = True
        return ()


class StubWhisperTranscriber:
    def __init__(self) -> None:
        self.segments: list[SpeechSegment] = []

    async def transcribe(
        self,
        segment: SpeechSegment,
    ) -> tuple[TranscriptSegment, ...]:
        self.segments.append(segment)
        return (TranscriptSegment(0.0, 1.0, "Как это работает? Всё понятно."),)


class StubOllamaClient:
    def __init__(
        self,
        error: OllamaConnectionError | None = None,
        chunks: Sequence[str] = ("Generated ", "answer"),
    ) -> None:
        self.error = error
        self.chunks = chunks
        self.verified = False
        self.messages: Sequence[ChatMessage] | None = None
        self.message_history: list[Sequence[ChatMessage]] = []

    async def __aenter__(self) -> StubOllamaClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def verify_model_available(self) -> None:
        if self.error is not None:
            raise self.error
        self.verified = True

    async def stream_chat(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        self.messages = messages
        self.message_history.append(messages)
        for chunk in self.chunks:
            yield chunk


def replace_client(monkeypatch, client: StubOllamaClient) -> None:
    monkeypatch.setattr(main_module, "OllamaClient", lambda _: client)


def test_main_verifies_model_without_question(monkeypatch, caplog) -> None:
    monkeypatch.delenv("APP_LOG_LEVEL", raising=False)
    caplog.set_level(logging.INFO)
    client = StubOllamaClient()
    replace_client(monkeypatch, client)

    assert main([]) == 0
    assert client.verified
    assert "is available" in caplog.text


def test_main_capture_mode_displays_only_question_answer_pairs(
    monkeypatch,
    caplog,
    capsys,
    tmp_path,
) -> None:
    monkeypatch.setenv("AUDIO_SOURCE", "speakers.monitor")
    monkeypatch.setenv("APP_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("SILERO_VAD_MODEL_PATH", "/models/silero_vad.onnx")
    monkeypatch.setenv("WHISPER_BASE_MODEL_PATH", "/models/ggml-base.en.bin")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    profile_path = tmp_path / "profile.txt"
    profile_path.write_text("Python and PostgreSQL experience", encoding="utf-8")
    monkeypatch.setenv("CANDIDATE_PROFILE_PATH", str(profile_path))
    monkeypatch.setattr(main_module, "AudioCapture", StubAudioCapture)
    caplog.set_level(logging.INFO)
    segment = SpeechSegment(0, 16_000, b"pcm")
    detector = StubVoiceActivityDetector(segments=(segment,))
    monkeypatch.setattr(main_module, "VoiceActivityDetector", lambda _: detector)
    transcriber = StubWhisperTranscriber()
    monkeypatch.setattr(main_module, "WhisperTranscriber", lambda _: transcriber)
    client = StubOllamaClient()
    replace_client(monkeypatch, client)

    assert main(["--capture"]) == 0
    assert detector.audio == b"pcm"
    assert detector.finished
    assert transcriber.segments == [segment]
    assert client.verified
    assert caplog.text == ""
    captured = capsys.readouterr()
    output = captured.out
    assert output == (
        "Question: Как это работает?\n"
        "Answer: Generated answer\n"
        "Question: Всё понятно.\n"
        "Answer: Generated answer\n"
    )
    assert captured.err == ""
    first_context = client.message_history[0][1].content
    second_context = client.message_history[1][1].content
    assert "Python and PostgreSQL experience" in first_context
    assert "No prior conversation." in first_context
    assert "Как это работает?" in second_context
    assert "Latest sentence to consider:\nВсё понятно." in second_context
    assert "Detected question" not in output


def test_main_transcribe_mode_displays_transcription_without_ollama(
    monkeypatch,
    caplog,
    capsys,
) -> None:
    monkeypatch.setenv("AUDIO_SOURCE", "speakers.monitor")
    monkeypatch.setenv("APP_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("SILERO_VAD_MODEL_PATH", "/models/silero_vad.onnx")
    monkeypatch.setenv("WHISPER_BASE_MODEL_PATH", "/models/ggml-base.bin")
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://not-used.example")
    monkeypatch.setenv("OLLAMA_MODEL", "")
    monkeypatch.setattr(main_module, "AudioCapture", StubAudioCapture)
    segment = SpeechSegment(0, 16_000, b"pcm")
    detector = StubVoiceActivityDetector(segments=(segment,))
    monkeypatch.setattr(main_module, "VoiceActivityDetector", lambda _: detector)
    transcriber = StubWhisperTranscriber()
    monkeypatch.setattr(main_module, "WhisperTranscriber", lambda _: transcriber)
    monkeypatch.setattr(
        main_module,
        "OllamaClient",
        lambda _: pytest.fail("transcription-only mode must not initialize Ollama"),
    )
    caplog.set_level(logging.INFO)

    assert main(["--transcribe"]) == 0

    assert detector.audio == b"pcm"
    assert detector.finished
    assert transcriber.segments == [segment]
    captured = capsys.readouterr()
    assert captured.out == "Как это работает? Всё понятно.\n"
    assert captured.err == ""
    assert caplog.text == ""


def test_capture_continues_transcribing_while_answer_generation_is_blocked(
    monkeypatch,
    capsys,
) -> None:
    answer_started = asyncio.Event()
    release_answer = asyncio.Event()
    capture_exhausted = asyncio.Event()
    second_segment_transcribed = asyncio.Event()

    class ContinuousAudioCapture:
        def __init__(self, source_name: str | None = None) -> None:
            pass

        async def stream_chunks(self):
            yield b"first"
            await answer_started.wait()
            yield b"second"
            capture_exhausted.set()

    class TwoSegmentDetector:
        def __init__(self) -> None:
            self.segment_index = 0

        def feed(self, _audio: bytes) -> tuple[SpeechSegment, ...]:
            start_sample = self.segment_index * 16_000
            self.segment_index += 1
            return (SpeechSegment(start_sample, start_sample + 16_000, b"pcm"),)

        def finish(self) -> tuple[SpeechSegment, ...]:
            return ()

    class RecordingTranscriber:
        async def transcribe(
            self,
            segment: SpeechSegment,
        ) -> tuple[TranscriptSegment, ...]:
            if segment.start_sample == 16_000:
                second_segment_transcribed.set()
            return (
                TranscriptSegment(
                    segment.start_sample / 16_000,
                    segment.end_sample / 16_000,
                    f"Question {segment.start_sample}?",
                ),
            )

    class BlockingAnswerGenerator:
        def __init__(self, _client: object, _candidate_profile: str | None) -> None:
            pass

        async def stream_answer(
            self,
            _question: str,
            _conversation_history: Sequence[str] = (),
        ) -> AsyncIterator[str]:
            answer_started.set()
            await release_answer.wait()
            yield "Generated answer"

    monkeypatch.setattr(main_module, "AudioCapture", ContinuousAudioCapture)
    monkeypatch.setattr(main_module, "VoiceActivityDetector", lambda _: TwoSegmentDetector())
    monkeypatch.setattr(main_module, "WhisperTranscriber", lambda _: RecordingTranscriber())
    monkeypatch.setattr(main_module, "AnswerGenerator", BlockingAnswerGenerator)
    replace_client(monkeypatch, StubOllamaClient())

    async def run_capture() -> None:
        capture_task = asyncio.create_task(
            main_module._capture(AppConfig(), VadConfig(), TranscriberConfig())
        )
        try:
            await asyncio.wait_for(capture_exhausted.wait(), timeout=1)
            await asyncio.wait_for(second_segment_transcribed.wait(), timeout=1)
            assert not capture_task.done()
        finally:
            release_answer.set()
        await capture_task

    asyncio.run(run_capture())

    output = capsys.readouterr().out
    assert "Question 0?" in output
    assert "Question 16000?" in output
    assert output.count("Generated answer") == 2


def test_capture_does_not_display_unanswered_fragment_when_stream_raises(
    monkeypatch,
    capsys,
) -> None:
    class FailingAudioCapture:
        def __init__(self, source_name: str | None = None) -> None:
            pass

        async def stream_chunks(self):
            yield b"pcm"
            raise RuntimeError("audio stream failed")

    class ImmediatePipeline:
        def __init__(self, _transcriber, on_transcript) -> None:
            self.on_transcript = on_transcript

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc_info: object) -> bool:
            return False

        def raise_if_failed(self) -> None:
            pass

        def submit(self, _segment: SpeechSegment) -> None:
            self.on_transcript(TranscriptSegment(0.0, 1.0, "Незавершённое предложение"))

    monkeypatch.setattr(main_module, "AudioCapture", FailingAudioCapture)
    monkeypatch.setattr(
        main_module,
        "VoiceActivityDetector",
        lambda _config: StubVoiceActivityDetector(segments=(SpeechSegment(0, 16_000, b"pcm"),)),
    )
    monkeypatch.setattr(main_module, "WhisperTranscriber", lambda _config: object())
    monkeypatch.setattr(main_module, "AsyncTranscriptionPipeline", ImmediatePipeline)
    replace_client(monkeypatch, StubOllamaClient())

    with pytest.raises(RuntimeError, match="audio stream failed"):
        asyncio.run(main_module._capture(AppConfig(), VadConfig(), TranscriberConfig()))

    assert capsys.readouterr().out == ""


def test_capture_submits_evicted_sentences_with_only_prior_context(monkeypatch, capsys) -> None:
    class LongTranscriber:
        async def transcribe(self, segment: SpeechSegment) -> tuple[TranscriptSegment, ...]:
            return (
                TranscriptSegment(0.0, 1.0, "Prior."),
                TranscriptSegment(1.0, 2.0, " ".join(f"Sentence {i}." for i in range(300))),
            )

    submitted: list[tuple[str, tuple[str, ...]]] = []

    class RecordingAnswerPipeline(AsyncAnswerPipeline):
        def submit(
            self, sentence: ConversationSentence, conversation_history: Sequence[str]
        ) -> bool:
            submitted.append((sentence.text, tuple(conversation_history)))
            return super().submit(sentence, conversation_history)

    monkeypatch.setattr(main_module, "AudioCapture", StubAudioCapture)
    monkeypatch.setattr(
        main_module,
        "VoiceActivityDetector",
        lambda _config: StubVoiceActivityDetector(segments=(SpeechSegment(0, 16_000, b"pcm"),)),
    )
    monkeypatch.setattr(main_module, "WhisperTranscriber", lambda _config: LongTranscriber())
    monkeypatch.setattr(main_module, "AsyncAnswerPipeline", RecordingAnswerPipeline)
    replace_client(monkeypatch, StubOllamaClient())

    asyncio.run(main_module._capture(AppConfig(), VadConfig(), TranscriberConfig()))

    assert len(submitted) == 301
    assert submitted[1] == ("Sentence 0.", ("Prior.",))
    assert submitted[2] == ("Sentence 1.", ("Prior.", "Sentence 0."))
    assert submitted[-1][0] == "Sentence 299."
    assert submitted[-1][1][-1] == "Sentence 298."
    assert "Sentence 299." not in submitted[-1][1]
    assert len(submitted[-1][1]) <= 100
    capsys.readouterr()


def test_terminal_output_streams_question_answer_pairs(capsys) -> None:
    output = TerminalOutput()
    sentence = ConversationSentence(0.0, 1.0, "Question?")
    output.answer_chunk(sentence, "First ")
    output.answer_chunk(sentence, "second")
    output.answer_finished()
    next_sentence = ConversationSentence(1.0, 2.0, "Another question?")
    output.answer_chunk(next_sentence, "Another answer.")
    output.answer_finished()
    captured = capsys.readouterr()
    assert captured.out == (
        "Question: Question?\n"
        "Answer: First second\n"
        "Question: Another question?\n"
        "Answer: Another answer.\n"
    )
    assert captured.err == ""


def test_main_capture_requires_whisper_model_configuration(monkeypatch, caplog) -> None:
    monkeypatch.setenv("SILERO_VAD_MODEL_PATH", "/models/silero_vad.onnx")
    monkeypatch.delenv("WHISPER_BASE_MODEL_PATH", raising=False)
    caplog.set_level(logging.ERROR)

    assert main(["--capture"]) == 2
    assert "WHISPER_BASE_MODEL_PATH" in caplog.text


def test_main_check_vad_reports_model_directory(monkeypatch, tmp_path, caplog) -> None:
    model_directory = tmp_path / "model-directory"
    model_directory.mkdir()
    monkeypatch.setenv("SILERO_VAD_MODEL_PATH", str(model_directory))
    caplog.set_level(logging.ERROR)

    assert main(["--check-vad"]) == 1
    assert "model path is not a file" in caplog.text


def test_main_checks_vad_without_ollama_or_pipewire(monkeypatch, caplog) -> None:
    monkeypatch.setenv("SILERO_VAD_MODEL_PATH", "/models/silero_vad.onnx")
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://example.com")
    monkeypatch.setenv("OLLAMA_MODEL", "")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "invalid")
    caplog.set_level(logging.INFO)
    detector = StubVoiceActivityDetector()
    monkeypatch.setattr(main_module, "VoiceActivityDetector", lambda _: detector)
    client = StubOllamaClient()
    replace_client(monkeypatch, client)

    assert main(["--check-vad"]) == 0

    assert detector.audio == bytes(16_000 * 2)
    assert detector.finished
    assert not client.verified
    assert "passed a 1-second silence check" in caplog.text


def test_main_reports_unexpected_speech_during_vad_check(monkeypatch, caplog) -> None:
    monkeypatch.setenv("SILERO_VAD_MODEL_PATH", "/models/silero_vad.onnx")
    caplog.set_level(logging.ERROR)
    detector = StubVoiceActivityDetector(segments=(object(),))
    monkeypatch.setattr(main_module, "VoiceActivityDetector", lambda _: detector)

    assert main(["--check-vad"]) == 1
    assert "classified the silence check as speech" in caplog.text


def test_main_streams_answer_for_question(monkeypatch, capsys) -> None:
    client = StubOllamaClient()
    replace_client(monkeypatch, client)

    assert main(["How would you debug a production issue?"]) == 0

    assert client.verified
    assert client.messages is not None
    assert client.messages[0] == ChatMessage(role="system", content=SYSTEM_PROMPT)
    assert client.messages[1].role == "user"
    assert "No candidate profile provided." in client.messages[1].content
    assert "How would you debug a production issue?" in client.messages[1].content
    assert capsys.readouterr().out == "Generated answer\n"


def test_main_streams_exact_out_of_scope_notice(monkeypatch, capsys) -> None:
    replace_client(monkeypatch, StubOllamaClient(chunks=(OUT_OF_SCOPE_NOTICE,)))

    assert main(["Describe a project you delivered"]) == 0

    assert capsys.readouterr().out == f"{OUT_OF_SCOPE_NOTICE}\n"


def test_main_includes_configured_candidate_profile(monkeypatch, tmp_path, capsys) -> None:
    profile_path = tmp_path / "profile.txt"
    profile_path.write_text("Python and PostgreSQL experience", encoding="utf-8")
    monkeypatch.setenv("CANDIDATE_PROFILE_PATH", str(profile_path))
    client = StubOllamaClient()
    replace_client(monkeypatch, client)

    assert main(["Explain database indexing"]) == 0

    assert client.messages is not None
    assert "Python and PostgreSQL experience" in client.messages[1].content
    assert capsys.readouterr().out == "Generated answer\n"


def test_main_reports_unreadable_candidate_profile(monkeypatch, tmp_path, caplog) -> None:
    caplog.set_level(logging.ERROR)
    monkeypatch.setenv("CANDIDATE_PROFILE_PATH", str(tmp_path / "missing-profile.txt"))
    client = StubOllamaClient()
    replace_client(monkeypatch, client)

    assert main(["Explain database indexing"]) == 2

    assert not client.verified
    assert "Could not read candidate profile file" in caplog.text


def test_main_reports_ollama_errors(monkeypatch, caplog) -> None:
    caplog.set_level(logging.ERROR)
    replace_client(monkeypatch, StubOllamaClient(OllamaConnectionError("server unavailable")))

    assert main([]) == 1
    assert "server unavailable" in caplog.text


def test_main_reports_invalid_configuration(monkeypatch, caplog) -> None:
    monkeypatch.setenv("APP_LOG_LEVEL", "TRACE")
    caplog.set_level(logging.ERROR)

    assert main([]) == 2
    assert "APP_LOG_LEVEL" in caplog.text


def test_experience_question_policy_is_in_system_prompt() -> None:
    assert OUT_OF_SCOPE_NOTICE in SYSTEM_PROMPT
    assert "exactly" in SYSTEM_PROMPT
