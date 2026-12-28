import pytest

from interview_copilot.config import (
    AppConfig,
    TranscriberConfig,
    VadConfig,
    load_capture_config,
    load_config,
    load_transcriber_config,
    load_vad_config,
    validate_config,
    validate_transcriber_config,
    validate_vad_config,
)


def test_load_config_defaults_to_info() -> None:
    assert load_config({}).log_level == "INFO"


def test_load_config_normalizes_log_level() -> None:
    assert load_config({"APP_LOG_LEVEL": "  debug "}).log_level == "DEBUG"


def test_load_config_reads_ollama_settings() -> None:
    config = load_config(
        {
            "CANDIDATE_PROFILE_PATH": "  /tmp/candidate-profile.txt  ",
            "OLLAMA_BASE_URL": "http://localhost:11434/",
            "OLLAMA_MODEL": "qwen3:8b",
            "OLLAMA_TIMEOUT_SECONDS": "30",
            "OLLAMA_NUM_CTX": "8192",
            "OLLAMA_NUM_PREDICT": "256",
            "OLLAMA_TEMPERATURE": "0.5",
            "OLLAMA_TOP_P": "0.8",
            "OLLAMA_THINK": "true",
        }
    )

    assert config.candidate_profile_path == "/tmp/candidate-profile.txt"
    assert config.ollama_base_url == "http://localhost:11434"
    assert config.ollama_model == "qwen3:8b"
    assert config.ollama_timeout_seconds == 30
    assert config.ollama_num_ctx == 8192
    assert config.ollama_num_predict == 256
    assert config.ollama_temperature == 0.5
    assert config.ollama_top_p == 0.8
    assert config.ollama_think is True


def test_load_config_reads_audio_source() -> None:
    assert load_config({"AUDIO_SOURCE": " speakers.monitor "}).audio_source == "speakers.monitor"
    assert load_config({}).audio_source is None


def test_load_capture_config_ignores_ollama_settings() -> None:
    config = load_capture_config(
        {
            "AUDIO_SOURCE": " speakers ",
            "OLLAMA_BASE_URL": "https://example.com",
            "OLLAMA_MODEL": "",
            "OLLAMA_NUM_CTX": "invalid",
        }
    )

    assert config.audio_source == "speakers"


def test_load_vad_config_reads_local_model_and_defaults() -> None:
    config = load_vad_config({"SILERO_VAD_MODEL_PATH": "  /models/silero.onnx  "})

    assert config.model_path == "/models/silero.onnx"
    assert config.threshold == 0.5
    assert config.min_speech_duration_ms == 250
    assert config.min_silence_duration_ms == 300
    assert config.speech_pad_ms == 100
    assert config.max_segment_duration_ms == 30_000


def test_load_vad_config_reads_dotenv_and_prefers_exported_values(
    monkeypatch,
    tmp_path,
) -> None:
    (tmp_path / ".env").write_text(
        "SILERO_VAD_MODEL_PATH=/models/from-file.onnx\nSILERO_VAD_THRESHOLD=0.6\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SILERO_VAD_MODEL_PATH", raising=False)
    monkeypatch.setenv("SILERO_VAD_THRESHOLD", "0.7")

    config = load_vad_config()

    assert config.model_path == "/models/from-file.onnx"
    assert config.threshold == 0.7


def test_load_vad_config_requires_local_model_path() -> None:
    with pytest.raises(ValueError, match="SILERO_VAD_MODEL_PATH"):
        load_vad_config({})


def test_load_transcriber_config_reads_model_paths_and_defaults() -> None:
    config = load_transcriber_config(
        {
            "WHISPER_BASE_MODEL_PATH": " /models/ggml-base.en.bin ",
            "WHISPER_SMALL_MODEL_PATH": "/models/ggml-small.en.bin",
        }
    )

    assert config.executable == "whisper-cli"
    assert config.base_model_path == "/models/ggml-base.en.bin"
    assert config.small_model_path == "/models/ggml-small.en.bin"
    assert config.timeout_seconds == 120
    assert config.language == "en"
    assert config.use_gpu is False


def test_load_transcriber_config_reads_gpu_execution_setting() -> None:
    assert (
        load_transcriber_config(
            {"WHISPER_BASE_MODEL_PATH": "base.bin", "WHISPER_USE_GPU": "true"}
        ).use_gpu
        is True
    )


def test_load_transcriber_config_rejects_invalid_gpu_setting() -> None:
    with pytest.raises(ValueError, match="WHISPER_USE_GPU"):
        load_transcriber_config({"WHISPER_BASE_MODEL_PATH": "base.bin", "WHISPER_USE_GPU": "maybe"})


def test_load_transcriber_config_reads_language() -> None:
    assert (
        load_transcriber_config(
            {"WHISPER_BASE_MODEL_PATH": "base.bin", "WHISPER_LANGUAGE": "RU"}
        ).language
        == "ru"
    )


def test_load_transcriber_config_requires_base_model_path() -> None:
    with pytest.raises(ValueError, match="WHISPER_BASE_MODEL_PATH"):
        load_transcriber_config({})


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (TranscriberConfig(executable="", base_model_path="model.bin"), "WHISPER_CPP_EXECUTABLE"),
        (TranscriberConfig(base_model_path=""), "WHISPER_BASE_MODEL_PATH"),
        (
            TranscriberConfig(base_model_path="model.bin", small_model_path=" "),
            "WHISPER_SMALL_MODEL_PATH",
        ),
        (
            TranscriberConfig(base_model_path="model.bin", timeout_seconds=0),
            "WHISPER_TIMEOUT_SECONDS",
        ),
        (
            TranscriberConfig(base_model_path="model.bin", language=" "),
            "WHISPER_LANGUAGE",
        ),
        (
            TranscriberConfig(base_model_path="model.bin", language="rus"),
            "supported whisper.cpp language ID",
        ),
    ],
)
def test_validate_transcriber_config_rejects_unsupported_settings(
    config: TranscriberConfig,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_transcriber_config(config)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (VadConfig(model_path="model.onnx", threshold=0), "SILERO_VAD_THRESHOLD"),
        (VadConfig(model_path="model.onnx", min_speech_duration_ms=0), "MIN_SPEECH"),
        (VadConfig(model_path="model.onnx", min_silence_duration_ms=0), "MIN_SILENCE"),
        (VadConfig(model_path="model.onnx", speech_pad_ms=5_001), "SPEECH_PAD"),
        (
            VadConfig(model_path="model.onnx", min_speech_duration_ms=30_000),
            "MAX_SEGMENT",
        ),
        (
            VadConfig(model_path="model.onnx", max_segment_duration_ms=300_001),
            "MAX_SEGMENT",
        ),
        (
            VadConfig(
                model_path="model.onnx",
                min_speech_duration_ms=1,
                speech_pad_ms=0,
                max_segment_duration_ms=31,
            ),
            "MAX_SEGMENT",
        ),
    ],
)
def test_validate_vad_config_rejects_unsupported_settings(
    config: VadConfig,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_vad_config(config)


def test_load_config_leaves_candidate_profile_unset_by_default() -> None:
    assert load_config({}).candidate_profile_path is None


def test_validate_config_rejects_unknown_log_level() -> None:
    with pytest.raises(ValueError, match="APP_LOG_LEVEL"):
        validate_config(AppConfig(log_level="TRACE"))


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:11434",
        "http://example.com:11434",
        "http://127.0.0.1:11434/proxy",
        "http://user@localhost:11434",
    ],
)
def test_validate_config_rejects_nonlocal_ollama_urls(url: str) -> None:
    with pytest.raises(ValueError, match="OLLAMA_BASE_URL"):
        validate_config(AppConfig(ollama_base_url=url))


def test_load_config_rejects_invalid_ollama_numeric_setting() -> None:
    with pytest.raises(ValueError, match="OLLAMA_NUM_CTX"):
        load_config({"OLLAMA_NUM_CTX": "many"})


def test_load_config_rejects_invalid_ollama_think_setting() -> None:
    with pytest.raises(ValueError, match="OLLAMA_THINK"):
        load_config({"OLLAMA_THINK": "sometimes"})
