"""Detect and extract speech from 16 kHz mono PCM audio."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]

from interview_copilot.audio.capture import SAMPLE_RATE_HZ, SAMPLE_WIDTH_BYTES
from interview_copilot.config import VadConfig, validate_vad_config

_FRAME_SAMPLES = 512
_CONTEXT_SAMPLES = 64
_FRAME_BYTES = _FRAME_SAMPLES * SAMPLE_WIDTH_BYTES


@dataclass(frozen=True)
class SpeechSegment:
    """A speech interval with its original PCM samples and sample offsets."""

    start_sample: int
    end_sample: int
    audio: bytes

    @property
    def duration_seconds(self) -> float:
        return (self.end_sample - self.start_sample) / SAMPLE_RATE_HZ


class VoiceActivityDetector:
    """Stateful Silero ONNX inference over arbitrary PCM chunk boundaries."""

    def __init__(self, config: VadConfig) -> None:
        validate_vad_config(config)
        if config.model_path is None:
            raise ValueError("SILERO_VAD_MODEL_PATH must identify a local ONNX model file")
        model_path = Path(config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Silero VAD ONNX model does not exist: {model_path}")
        if not model_path.is_file():
            raise ValueError(f"Silero VAD ONNX model path is not a file: {model_path}")

        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self._threshold = config.threshold
        self._min_speech_samples = config.min_speech_duration_ms * SAMPLE_RATE_HZ // 1000
        self._min_silence_samples = config.min_silence_duration_ms * SAMPLE_RATE_HZ // 1000
        self._speech_pad_samples = config.speech_pad_ms * SAMPLE_RATE_HZ // 1000
        self._max_segment_samples = config.max_segment_duration_ms * SAMPLE_RATE_HZ // 1000
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT_SAMPLES), dtype=np.float32)
        self._frame_buffer = bytearray()
        self._sample_cursor = 0
        self._finished = False
        self._active = False
        self._segment_start = 0
        self._segment_audio = bytearray()
        self._segment_speech_samples = 0
        self._silence_samples = 0
        self._pre_roll = bytearray()

    def feed(self, pcm: bytes) -> tuple[SpeechSegment, ...]:
        """Process complete model frames from a chunk, retaining any frame tail."""

        if self._finished:
            raise RuntimeError("Cannot feed audio after the VAD has been finished")
        if len(pcm) % SAMPLE_WIDTH_BYTES:
            raise ValueError("PCM input must contain complete 16-bit samples")

        segments: list[SpeechSegment] = []
        view = memoryview(pcm)
        offset = 0
        if self._frame_buffer:
            samples_needed = _FRAME_BYTES - len(self._frame_buffer)
            bytes_to_copy = min(samples_needed, len(view))
            self._frame_buffer.extend(view[:bytes_to_copy])
            offset += bytes_to_copy
            if len(self._frame_buffer) == _FRAME_BYTES:
                segments.extend(self._process_frame(bytes(self._frame_buffer), _FRAME_SAMPLES))
                self._frame_buffer.clear()

        while offset + _FRAME_BYTES <= len(view):
            frame = bytes(view[offset : offset + _FRAME_BYTES])
            segments.extend(self._process_frame(frame, _FRAME_SAMPLES))
            offset += _FRAME_BYTES
        if offset < len(view):
            self._frame_buffer.extend(view[offset:])
        return tuple(segments)

    def finish(self) -> tuple[SpeechSegment, ...]:
        """Process the final partial frame and emit any remaining speech."""

        if self._finished:
            return ()

        segments: list[SpeechSegment] = []
        if self._frame_buffer:
            valid_samples = len(self._frame_buffer) // SAMPLE_WIDTH_BYTES
            frame = bytes(self._frame_buffer).ljust(_FRAME_BYTES, b"\x00")
            self._frame_buffer.clear()
            segments.extend(self._process_frame(frame, valid_samples))
        if self._active:
            segment = self._complete_segment(trim_silence=True)
            if segment is not None:
                segments.append(segment)
        self._finished = True
        return tuple(segments)

    def _process_frame(self, frame: bytes, valid_samples: int) -> list[SpeechSegment]:
        model_frame = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
        model_input = np.concatenate(
            (self._context, model_frame.reshape(1, _FRAME_SAMPLES)),
            axis=1,
        )
        outputs = self._session.run(
            None,
            {
                "input": model_input,
                "state": self._state,
                "sr": np.array([SAMPLE_RATE_HZ], dtype=np.int64),
            },
        )
        probability = float(np.asarray(outputs[0]).reshape(-1)[0])
        self._state = np.asarray(outputs[1], dtype=np.float32)
        self._context = model_input[:, -_CONTEXT_SAMPLES:].copy()

        frame_start = self._sample_cursor
        pcm = frame[: valid_samples * SAMPLE_WIDTH_BYTES]
        is_speech = probability >= self._threshold
        segments: list[SpeechSegment] = []

        if not self._active and is_speech:
            padding_bytes = self._speech_pad_samples * SAMPLE_WIDTH_BYTES
            prefix = bytes(self._pre_roll[-padding_bytes:]) if padding_bytes else b""
            self._segment_start = frame_start - len(prefix) // SAMPLE_WIDTH_BYTES
            self._segment_audio = bytearray(prefix)
            self._segment_audio.extend(pcm)
            self._segment_speech_samples = valid_samples
            self._silence_samples = 0
            self._pre_roll.clear()
            self._active = True
        elif not self._active:
            self._remember_pre_roll(pcm)
        else:
            previous_size_samples = len(self._segment_audio) // SAMPLE_WIDTH_BYTES
            self._segment_audio.extend(pcm)
            if is_speech:
                self._segment_speech_samples += valid_samples
                self._silence_samples = 0
            else:
                self._silence_samples += valid_samples

            segment = self._split_if_needed(previous_size_samples, valid_samples, is_speech)
            if segment is not None:
                segments.append(segment)

            if not is_speech and self._silence_samples >= self._min_silence_samples:
                segment = self._complete_segment(trim_silence=True)
                if segment is not None:
                    segments.append(segment)

        self._sample_cursor += valid_samples
        return segments

    def _split_if_needed(
        self,
        previous_size_samples: int,
        valid_samples: int,
        is_speech: bool,
    ) -> SpeechSegment | None:
        max_bytes = self._max_segment_samples * SAMPLE_WIDTH_BYTES
        if len(self._segment_audio) <= max_bytes:
            return None

        segment_audio = bytes(self._segment_audio[:max_bytes])
        end_sample = self._segment_start + self._max_segment_samples
        segment = None
        if self._segment_speech_samples >= self._min_speech_samples:
            segment = SpeechSegment(self._segment_start, end_sample, segment_audio)

        consumed_samples = self._max_segment_samples - previous_size_samples
        remainder = self._segment_audio[max_bytes:]
        self._segment_start = end_sample
        self._segment_audio = bytearray(remainder)
        self._segment_speech_samples = max(0, valid_samples - consumed_samples) if is_speech else 0
        self._silence_samples = (
            max(0, self._silence_samples - consumed_samples) if not is_speech else 0
        )
        return segment

    def _complete_segment(self, trim_silence: bool) -> SpeechSegment | None:
        silence_to_keep = min(self._silence_samples, self._speech_pad_samples)
        silence_to_trim = self._silence_samples - silence_to_keep if trim_silence else 0
        trim_bytes = silence_to_trim * SAMPLE_WIDTH_BYTES
        segment_audio = bytes(
            self._segment_audio[:-trim_bytes] if trim_bytes else self._segment_audio
        )
        segment_samples = len(segment_audio) // SAMPLE_WIDTH_BYTES
        segment = None
        if self._segment_speech_samples >= self._min_speech_samples and segment_audio:
            segment = SpeechSegment(
                self._segment_start,
                self._segment_start + segment_samples,
                segment_audio,
            )

        if silence_to_keep:
            self._pre_roll = bytearray(self._segment_audio[-silence_to_keep * SAMPLE_WIDTH_BYTES :])
        else:
            self._pre_roll.clear()
        self._active = False
        self._segment_audio.clear()
        self._segment_speech_samples = 0
        self._silence_samples = 0
        return segment

    def _remember_pre_roll(self, pcm: bytes) -> None:
        if self._speech_pad_samples == 0:
            return
        self._pre_roll.extend(pcm)
        max_bytes = self._speech_pad_samples * SAMPLE_WIDTH_BYTES
        if len(self._pre_roll) > max_bytes:
            del self._pre_roll[:-max_bytes]
