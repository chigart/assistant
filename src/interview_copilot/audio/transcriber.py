"""Transcribe VAD speech segments with a local whisper.cpp executable."""

import asyncio
import json
import re
import tempfile
import unicodedata
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from interview_copilot.audio.capture import SAMPLE_RATE_HZ, SAMPLE_WIDTH_BYTES
from interview_copilot.audio.vad import SpeechSegment
from interview_copilot.config import TranscriberConfig, validate_transcriber_config

_STDERR_LIMIT_BYTES = 4096


@dataclass(frozen=True)
class TranscriptSegment:
    """A transcript interval with timestamps in seconds from the audio origin."""

    start_seconds: float
    end_seconds: float
    text: str


class TranscriptionError(RuntimeError):
    """Raised when whisper.cpp cannot produce a valid transcription."""


class WhisperTranscriber:
    """Run whisper.cpp on local 16 kHz mono PCM segments."""

    def __init__(self, config: TranscriberConfig) -> None:
        validate_transcriber_config(config)
        self._config = config
        self._language = config.language.strip().lower()
        if config.base_model_path is None:
            raise ValueError("WHISPER_BASE_MODEL_PATH must identify a local model file")
        base_model_path = Path(config.base_model_path)
        _validate_model_file(base_model_path)
        _validate_language_model(base_model_path, self._language)

    async def transcribe(self, segment: SpeechSegment) -> tuple[TranscriptSegment, ...]:
        """Transcribe one VAD segment and offset timestamps to the capture timeline."""

        if segment.start_sample < 0 or segment.end_sample < segment.start_sample:
            raise ValueError("Speech segment sample offsets must be non-negative and ordered")
        expected_samples = segment.end_sample - segment.start_sample
        if len(segment.audio) != expected_samples * SAMPLE_WIDTH_BYTES:
            raise ValueError("Speech segment audio length does not match its sample offsets")
        if not segment.audio:
            return ()

        start_seconds = segment.start_sample / SAMPLE_RATE_HZ
        with tempfile.TemporaryDirectory(prefix="interview-copilot-whisper-") as directory:
            audio_path = Path(directory) / "segment.wav"
            _write_wav(audio_path, segment.audio)
            return await self._transcribe_wav(
                audio_path,
                self._required_base_model(),
                start_seconds,
            )

    async def transcribe_file(
        self,
        audio_path: str | Path,
        model_path: str | Path | None = None,
    ) -> tuple[TranscriptSegment, ...]:
        """Transcribe a local 16 kHz mono 16-bit WAV, returning file-relative timestamps."""

        path = Path(audio_path)
        _validate_wav(path)
        selected_model = (
            Path(model_path) if model_path is not None else Path(self._required_base_model())
        )
        _validate_model_file(selected_model)
        _validate_language_model(selected_model, self._language)
        return await self._transcribe_wav(path, str(selected_model), 0.0)

    async def transcribe_segments(
        self,
        segments: Sequence[SpeechSegment],
    ) -> tuple[TranscriptSegment, ...]:
        """Transcribe segments in input order and remove overlapping duplicates."""

        transcripts: list[TranscriptSegment] = []
        for segment in segments:
            transcripts.extend(await self.transcribe(segment))
        return deduplicate_transcripts(transcripts)

    def _required_base_model(self) -> str:
        model_path = self._config.base_model_path
        if model_path is None:
            raise ValueError("WHISPER_BASE_MODEL_PATH must identify a local model file")
        _validate_model_file(Path(model_path))
        return model_path

    async def _transcribe_wav(
        self,
        audio_path: Path,
        model_path: str,
        start_offset_seconds: float,
    ) -> tuple[TranscriptSegment, ...]:
        _validate_model_file(Path(model_path))
        with tempfile.TemporaryDirectory(prefix="interview-copilot-whisper-output-") as directory:
            output_prefix = Path(directory) / "transcription"
            output_path = output_prefix.with_suffix(".json")
            command = [
                self._config.executable,
                "--model",
                model_path,
                "--file",
                str(audio_path),
                "--output-json",
                "--output-file",
                str(output_prefix),
                "--no-prints",
                "--language",
                self._language,
            ]
            if self._config.use_gpu:
                command.extend(("--device", "0"))
            else:
                command.append("--no-gpu")
            try:
                process = await asyncio.create_subprocess_exec(
                    *command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as error:
                raise TranscriptionError(
                    f"Could not start whisper.cpp executable '{self._config.executable}': {error}"
                ) from error

            try:
                _, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self._config.timeout_seconds,
                )
            except TimeoutError as error:
                await _kill_and_reap(process)
                raise TranscriptionError(
                    f"whisper.cpp timed out after {self._config.timeout_seconds:g} seconds"
                ) from error
            except asyncio.CancelledError:
                await _kill_and_reap(process)
                raise

            if process.returncode is None:
                raise TranscriptionError("whisper.cpp finished without an exit status")
            if process.returncode != 0:
                detail = _tail(stderr)
                suffix = f": {detail}" if detail else ""
                raise TranscriptionError(
                    f"whisper.cpp failed with exit code {process.returncode}{suffix}"
                )

            try:
                output = json.loads(output_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as error:
                raise TranscriptionError(
                    "whisper.cpp did not produce a readable JSON transcription"
                ) from error
            return _parse_transcription(output, start_offset_seconds)


def deduplicate_transcripts(
    transcripts: Sequence[TranscriptSegment],
) -> tuple[TranscriptSegment, ...]:
    """Remove repeated normalized text only when its transcript intervals overlap."""

    kept: list[TranscriptSegment] = []
    normalized_texts: list[str] = []
    for transcript in transcripts:
        normalized_text = _normalize_text(transcript.text)
        if not normalized_text:
            continue
        is_duplicate = any(
            normalized_text == previous_text
            and transcript.start_seconds < previous.end_seconds
            and previous.start_seconds < transcript.end_seconds
            for previous, previous_text in zip(kept, normalized_texts, strict=True)
        )
        if not is_duplicate:
            kept.append(transcript)
            normalized_texts.append(normalized_text)
    return tuple(kept)


def _parse_transcription(
    output: object,
    start_offset_seconds: float,
) -> tuple[TranscriptSegment, ...]:
    if not isinstance(output, dict):
        raise TranscriptionError("whisper.cpp JSON output must be an object")
    entries = output.get("transcription")
    if not isinstance(entries, list):
        raise TranscriptionError("whisper.cpp JSON output is missing its transcription list")

    transcripts: list[TranscriptSegment] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TranscriptionError(f"whisper.cpp transcription entry {index} must be an object")
        offsets = entry.get("offsets")
        text = entry.get("text")
        if not isinstance(offsets, dict) or not isinstance(text, str):
            raise TranscriptionError(
                f"whisper.cpp transcription entry {index} has invalid offsets or text"
            )
        start_ms = offsets.get("from")
        end_ms = offsets.get("to")
        if (
            type(start_ms) is not int
            or type(end_ms) is not int
            or start_ms < 0
            or end_ms < start_ms
        ):
            raise TranscriptionError(
                f"whisper.cpp transcription entry {index} has invalid millisecond offsets"
            )
        if text.strip():
            transcripts.append(
                TranscriptSegment(
                    start_seconds=start_offset_seconds + start_ms / 1000,
                    end_seconds=start_offset_seconds + end_ms / 1000,
                    text=text.strip(),
                )
            )
    return tuple(transcripts)


def _normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _validate_model_file(model_path: Path) -> None:
    if not model_path.is_file():
        raise TranscriptionError(f"whisper.cpp model path is not a file: {model_path}")


def _validate_language_model(model_path: Path, language: str) -> None:
    if language != "en" and re.search(r"\.en(?:-|$)", model_path.stem.casefold()):
        raise TranscriptionError(
            f"whisper.cpp model '{model_path.name}' is English-only; use a multilingual model "
            f"for WHISPER_LANGUAGE='{language}'"
        )


def _validate_wav(audio_path: Path) -> None:
    try:
        with wave.open(str(audio_path), "rb") as audio_file:
            if (
                audio_file.getnchannels() != 1
                or audio_file.getsampwidth() != SAMPLE_WIDTH_BYTES
                or audio_file.getframerate() != SAMPLE_RATE_HZ
                or audio_file.getcomptype() != "NONE"
            ):
                raise TranscriptionError(
                    "Benchmark audio must be uncompressed 16 kHz mono 16-bit PCM WAV"
                )
    except (EOFError, OSError, wave.Error) as error:
        raise TranscriptionError(
            f"Could not read WAV audio file '{audio_path}': {error}"
        ) from error


def _write_wav(audio_path: Path, pcm: bytes) -> None:
    if len(pcm) % SAMPLE_WIDTH_BYTES:
        raise ValueError("Speech segment audio must contain complete 16-bit samples")
    with wave.open(str(audio_path), "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(SAMPLE_WIDTH_BYTES)
        audio_file.setframerate(SAMPLE_RATE_HZ)
        audio_file.writeframes(pcm)


def _tail(data: bytes) -> str:
    return data[-_STDERR_LIMIT_BYTES:].decode(errors="replace").strip()


async def _kill_and_reap(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        process.kill()
    await process.communicate()
