import pytest

from interview_copilot.config import (
    AppConfig,
    load_capture_config,
    load_config,
    validate_config,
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
