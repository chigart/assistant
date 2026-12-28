import asyncio
import json
from pathlib import Path

import pytest

import interview_copilot.audio.transcriber as transcriber_module
from interview_copilot.audio.transcriber import (
    TranscriptionError,
    TranscriptSegment,
    WhisperTranscriber,
    deduplicate_transcripts,
)
from interview_copilot.audio.transcriber_benchmark import (
    ModelBenchmark,
    benchmark_models,
)
from interview_copilot.audio.transcriber_benchmark import main as benchmark_main
from interview_copilot.audio.vad import SpeechSegment
from interview_copilot.config import TranscriberConfig


class StubProcess:
    def __init__(
        self,
        returncode: int | None = 0,
        stderr: bytes = b"",
        hang_until_killed: bool = False,
    ) -> None:
        self.returncode: int | None = returncode
        self.stderr = stderr
        self.hang_until_killed = hang_until_killed
        self.communicate_calls = 0

    async def communicate(self) -> tuple[bytes, bytes]:
        self.communicate_calls += 1
        if self.hang_until_killed and self.returncode is None:
            await asyncio.Event().wait()
        return b"", self.stderr

    def kill(self) -> None:
        self.returncode = -9


def _config(tmp_path: Path, **overrides: object) -> TranscriberConfig:
    model_path = tmp_path / "ggml-base.en.bin"
    model_path.touch()
    values: dict[str, object] = {
        "executable": "whisper-cli",
        "base_model_path": str(model_path),
    }
    values.update(overrides)
    return TranscriberConfig(**values)  # type: ignore[arg-type]


def _set_cli(
    monkeypatch,
    output: object,
    process: StubProcess | None = None,
) -> list[tuple[str, ...]]:
    commands: list[tuple[str, ...]] = []

    async def create_process(*args: str, **_kwargs: object) -> StubProcess:
        command = tuple(args)
        commands.append(command)
        if output is not None:
            output_prefix = Path(command[command.index("--output-file") + 1])
            output_prefix.with_suffix(".json").write_text(
                json.dumps(output),
                encoding="utf-8",
            )
        return process or StubProcess()

    monkeypatch.setattr(transcriber_module.asyncio, "create_subprocess_exec", create_process)
    return commands


def _entry(start_ms: int, end_ms: int, text: str) -> dict[str, object]:
    return {"offsets": {"from": start_ms, "to": end_ms}, "text": text}


def test_transcriber_offsets_timestamps_and_preserves_cli_order(
    monkeypatch,
    tmp_path,
) -> None:
    commands = _set_cli(
        monkeypatch,
        {
            "transcription": [
                _entry(1_000, 1_400, " First."),
                _entry(100, 300, " Second."),
                _entry(300, 500, "   "),
            ]
        },
    )
    transcriber = WhisperTranscriber(_config(tmp_path))
    segment = SpeechSegment(32_000, 48_000, bytes(32_000))

    transcripts = asyncio.run(transcriber.transcribe(segment))

    assert transcripts == (
        TranscriptSegment(3.0, 3.4, "First."),
        TranscriptSegment(2.1, 2.3, "Second."),
    )
    assert commands[0][0] == "whisper-cli"
    assert commands[0][commands[0].index("--model") + 1].endswith("ggml-base.en.bin")
    assert "--output-json" in commands[0]
    assert "--no-gpu" in commands[0]
    assert commands[0][commands[0].index("--language") + 1] == "en"


def test_transcriber_passes_configured_russian_language(monkeypatch, tmp_path) -> None:
    model_path = tmp_path / "ggml-base.bin"
    model_path.touch()
    commands = _set_cli(monkeypatch, {"transcription": []})
    transcriber = WhisperTranscriber(
        _config(tmp_path, base_model_path=str(model_path), language="ru")
    )

    asyncio.run(transcriber.transcribe(SpeechSegment(0, 1, b"\x00\x00")))

    assert commands[0][commands[0].index("--language") + 1] == "ru"


@pytest.mark.parametrize(("use_gpu", "expects_no_gpu"), ((False, True), (True, False)))
def test_transcriber_selects_cpu_or_gpu_execution(
    monkeypatch,
    tmp_path,
    use_gpu: bool,
    expects_no_gpu: bool,
) -> None:
    commands = _set_cli(monkeypatch, {"transcription": []})
    transcriber = WhisperTranscriber(_config(tmp_path, use_gpu=use_gpu))

    asyncio.run(transcriber.transcribe(SpeechSegment(0, 1, b"\x00\x00")))

    assert ("--no-gpu" in commands[0]) is expects_no_gpu
    if use_gpu:
        assert commands[0][commands[0].index("--device") + 1] == "0"


@pytest.mark.parametrize(
    "model_name",
    ("ggml-base.en.bin", "ggml-base.en-q5_0.bin"),
)
def test_transcriber_rejects_english_only_model_for_russian(tmp_path, model_name: str) -> None:
    model_path = tmp_path / model_name
    model_path.touch()

    with pytest.raises(TranscriptionError, match="English-only.*multilingual"):
        WhisperTranscriber(_config(tmp_path, base_model_path=str(model_path), language="ru"))


def test_transcriber_returns_empty_result_for_no_speech(monkeypatch, tmp_path) -> None:
    _set_cli(monkeypatch, {"transcription": []})
    transcriber = WhisperTranscriber(_config(tmp_path))

    assert asyncio.run(transcriber.transcribe(SpeechSegment(0, 1, b"\x00\x00"))) == ()


def test_transcriber_rejects_missing_model_during_initialization(tmp_path) -> None:
    config = TranscriberConfig(base_model_path=str(tmp_path / "missing-model.bin"))

    with pytest.raises(TranscriptionError, match="model path is not a file"):
        WhisperTranscriber(config)


def test_transcriber_reports_failed_process(monkeypatch, tmp_path) -> None:
    _set_cli(
        monkeypatch,
        None,
        StubProcess(returncode=1, stderr=b"model load failed"),
    )
    transcriber = WhisperTranscriber(_config(tmp_path))

    with pytest.raises(TranscriptionError, match="exit code 1: model load failed"):
        asyncio.run(transcriber.transcribe(SpeechSegment(0, 1, b"\x00\x00")))


def test_transcriber_kills_timed_out_process(monkeypatch, tmp_path) -> None:
    process = StubProcess(returncode=None, hang_until_killed=True)
    _set_cli(monkeypatch, None, process)
    transcriber = WhisperTranscriber(_config(tmp_path, timeout_seconds=0.01))

    with pytest.raises(TranscriptionError, match="timed out"):
        asyncio.run(transcriber.transcribe(SpeechSegment(0, 1, b"\x00\x00")))

    assert process.returncode == -9
    assert process.communicate_calls == 2


def test_cancelled_transcription_kills_process(monkeypatch, tmp_path) -> None:
    process = StubProcess(returncode=None, hang_until_killed=True)
    _set_cli(monkeypatch, None, process)
    transcriber = WhisperTranscriber(_config(tmp_path))

    async def transcribe_and_cancel() -> None:
        task = asyncio.create_task(transcriber.transcribe(SpeechSegment(0, 1, b"\x00\x00")))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(transcribe_and_cancel())

    assert process.returncode == -9
    assert process.communicate_calls == 2


def test_transcriber_reports_invalid_json_output(monkeypatch, tmp_path) -> None:
    _set_cli(monkeypatch, {"transcription": [{"text": "missing offsets"}]})
    transcriber = WhisperTranscriber(_config(tmp_path))

    with pytest.raises(TranscriptionError, match="invalid offsets or text"):
        asyncio.run(transcriber.transcribe(SpeechSegment(0, 1, b"\x00\x00")))


def test_transcriber_reports_missing_executable(monkeypatch, tmp_path) -> None:
    async def create_process(*_args: str, **_kwargs: object) -> StubProcess:
        raise FileNotFoundError("whisper-cli")

    monkeypatch.setattr(transcriber_module.asyncio, "create_subprocess_exec", create_process)
    transcriber = WhisperTranscriber(_config(tmp_path))

    with pytest.raises(TranscriptionError, match="Could not start whisper.cpp"):
        asyncio.run(transcriber.transcribe(SpeechSegment(0, 1, b"\x00\x00")))


def test_transcriber_rejects_mismatched_segment_audio(tmp_path) -> None:
    transcriber = WhisperTranscriber(_config(tmp_path))

    with pytest.raises(ValueError, match="does not match its sample offsets"):
        asyncio.run(transcriber.transcribe(SpeechSegment(0, 2, b"\x00\x00")))


def test_deduplicate_transcripts_only_removes_overlapping_normalized_duplicates() -> None:
    transcripts = (
        TranscriptSegment(0.0, 1.0, " Hello   WORLD "),
        TranscriptSegment(0.5, 1.5, "hello world"),
        TranscriptSegment(1.0, 2.0, "hello world"),
        TranscriptSegment(1.5, 2.5, "Different text"),
    )

    assert deduplicate_transcripts(transcripts) == (
        transcripts[0],
        transcripts[2],
        transcripts[3],
    )


def test_benchmark_runs_both_models_on_the_same_audio(
    monkeypatch,
    tmp_path,
) -> None:
    base_model = tmp_path / "base.en.bin"
    small_model = tmp_path / "small.en.bin"
    base_model.touch()
    small_model.touch()
    config = _config(
        tmp_path,
        base_model_path=str(base_model),
        small_model_path=str(small_model),
    )
    audio_path = tmp_path / "sample.wav"
    calls: list[tuple[str | Path, str | Path | None]] = []

    class StubTranscriber:
        def __init__(self, _config: TranscriberConfig) -> None:
            pass

        async def transcribe_file(
            self,
            audio: str | Path,
            model: str | Path | None = None,
        ) -> tuple[TranscriptSegment, ...]:
            calls.append((audio, model))
            return ()

    monkeypatch.setattr(
        "interview_copilot.audio.transcriber_benchmark.WhisperTranscriber",
        StubTranscriber,
    )

    results = asyncio.run(benchmark_models(audio_path, config))

    assert len(results) == 2
    assert calls == [(audio_path, str(base_model)), (audio_path, str(small_model))]


def test_benchmark_command_prints_both_results(monkeypatch, tmp_path, capsys) -> None:
    base_model = tmp_path / "base.en.bin"
    small_model = tmp_path / "small.en.bin"
    base_model.touch()
    small_model.touch()
    monkeypatch.setenv("WHISPER_BASE_MODEL_PATH", str(base_model))
    monkeypatch.setenv("WHISPER_SMALL_MODEL_PATH", str(small_model))
    monkeypatch.setattr(
        "interview_copilot.audio.transcriber_benchmark.benchmark_models",
        lambda *_args: asyncio.sleep(
            0,
            result=(
                ModelBenchmark("base.en", 1.2, (TranscriptSegment(0, 1, "hello"),)),
                ModelBenchmark("small.en", 2.3, (TranscriptSegment(0, 1, "hello"),)),
            ),
        ),
    )

    assert benchmark_main([str(tmp_path / "sample.wav")]) == 0

    output = capsys.readouterr().out
    assert "base.en: 1.20s" in output
    assert "small.en: 2.30s" in output
    assert "[0.00s - 1.00s] hello" in output
