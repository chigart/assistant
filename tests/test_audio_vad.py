import numpy as np
import pytest

import interview_copilot.audio.vad as vad_module
from interview_copilot.audio.vad import (
    SpeechSegment,
    VoiceActivityDetector,
)
from interview_copilot.config import VadConfig

_FRAME_SAMPLES = 512
_SAMPLE_BYTES = 2
_FRAME_BYTES = _FRAME_SAMPLES * _SAMPLE_BYTES


class StubOnnxSession:
    def __init__(self, probabilities: tuple[float, ...] = (), default: float = 0.0) -> None:
        self.probabilities = iter(probabilities)
        self.default = default
        self.inputs: list[dict[str, np.ndarray]] = []

    def run(self, output_names: None, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert output_names is None
        self.inputs.append({name: value.copy() for name, value in input_feed.items()})
        probability = next(self.probabilities, self.default)
        return [
            np.array([[probability]], dtype=np.float32),
            input_feed["state"] + 1,
        ]


def create_detector(
    monkeypatch, tmp_path, config: VadConfig
) -> tuple[VoiceActivityDetector, StubOnnxSession]:
    model_path = tmp_path / "silero_vad.onnx"
    model_path.touch()
    session = StubOnnxSession()
    monkeypatch.setattr(vad_module.ort, "InferenceSession", lambda *_args, **_kwargs: session)
    detector = VoiceActivityDetector(
        VadConfig(
            model_path=str(model_path),
            threshold=config.threshold,
            min_speech_duration_ms=config.min_speech_duration_ms,
            min_silence_duration_ms=config.min_silence_duration_ms,
            speech_pad_ms=config.speech_pad_ms,
            max_segment_duration_ms=config.max_segment_duration_ms,
        )
    )
    return detector, session


def _pcm(sample_count: int, value: int = 16_384) -> bytes:
    return np.full(sample_count, value, dtype="<i2").tobytes()


def test_vad_preserves_audio_across_chunk_boundaries_and_model_context(
    monkeypatch,
    tmp_path,
) -> None:
    detector, session = create_detector(
        monkeypatch,
        tmp_path,
        VadConfig(
            threshold=0.5,
            min_speech_duration_ms=50,
            min_silence_duration_ms=100,
            speech_pad_ms=0,
            max_segment_duration_ms=30_000,
        ),
    )
    session.default = 0.9
    pcm = _pcm(3_200)

    assert detector.feed(pcm[:2_000]) == ()
    assert detector.feed(pcm[2_000:4_000]) == ()
    assert detector.feed(pcm[4_000:]) == ()
    segments = detector.finish()

    assert segments == (SpeechSegment(0, 3_200, pcm),)
    assert len(session.inputs) == 7
    assert session.inputs[0]["input"].shape == (1, 576)
    assert session.inputs[0]["sr"].shape == ()
    assert session.inputs[0]["sr"].item() == 16_000
    assert np.count_nonzero(session.inputs[0]["input"][:, :64]) == 0
    assert np.allclose(session.inputs[1]["input"][:, :64], 0.5)
    assert np.all(session.inputs[1]["state"] == 1)


def test_vad_joins_speech_across_a_short_pause_and_trims_silence(
    monkeypatch,
    tmp_path,
) -> None:
    detector, session = create_detector(
        monkeypatch,
        tmp_path,
        VadConfig(
            threshold=0.5,
            min_speech_duration_ms=50,
            min_silence_duration_ms=64,
            speech_pad_ms=0,
            max_segment_duration_ms=30_000,
        ),
    )
    session.probabilities = iter((0.9, 0.1, 0.9, 0.1, 0.1))
    pcm = _pcm(_FRAME_SAMPLES * 5)

    segments = detector.feed(pcm)

    assert segments == (SpeechSegment(0, _FRAME_SAMPLES * 3, pcm[: _FRAME_BYTES * 3]),)


def test_vad_discards_speech_shorter_than_minimum_duration(monkeypatch, tmp_path) -> None:
    detector, session = create_detector(
        monkeypatch,
        tmp_path,
        VadConfig(
            threshold=0.5,
            min_speech_duration_ms=64,
            min_silence_duration_ms=32,
            speech_pad_ms=0,
            max_segment_duration_ms=30_000,
        ),
    )
    session.probabilities = iter((0.9, 0.1))

    assert detector.feed(_pcm(_FRAME_SAMPLES * 2)) == ()
    assert detector.finish() == ()


def test_vad_splits_continuous_speech_without_losing_samples(monkeypatch, tmp_path) -> None:
    detector, session = create_detector(
        monkeypatch,
        tmp_path,
        VadConfig(
            threshold=0.5,
            min_speech_duration_ms=50,
            min_silence_duration_ms=50,
            speech_pad_ms=0,
            max_segment_duration_ms=100,
        ),
    )
    session.default = 0.9
    pcm = _pcm(3_200)

    earlier_segments = detector.feed(pcm)
    final_segments = detector.finish()
    segments = (*earlier_segments, *final_segments)

    assert [segment.start_sample for segment in segments] == [0, 1_600]
    assert [segment.end_sample for segment in segments] == [1_600, 3_200]
    assert b"".join(segment.audio for segment in segments) == pcm
    assert all(segment.duration_seconds == 0.1 for segment in segments)


def test_vad_validates_pcm_alignment_and_finished_state(monkeypatch, tmp_path) -> None:
    detector, _ = create_detector(
        monkeypatch,
        tmp_path,
        VadConfig(model_path="unused", speech_pad_ms=0),
    )

    with pytest.raises(ValueError, match="complete 16-bit samples"):
        detector.feed(b"\x00")

    detector.finish()
    with pytest.raises(RuntimeError, match="after the VAD has been finished"):
        detector.feed(b"")


def test_vad_reports_missing_local_model() -> None:
    with pytest.raises(FileNotFoundError, match="Silero VAD ONNX model does not exist"):
        VoiceActivityDetector(VadConfig(model_path="/missing/silero_vad.onnx"))
