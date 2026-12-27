import pytest

from interview_copilot.config import AppConfig, load_config, validate_config


def test_load_config_defaults_to_info() -> None:
    assert load_config({}).log_level == "INFO"


def test_load_config_normalizes_log_level() -> None:
    assert load_config({"APP_LOG_LEVEL": "  debug "}).log_level == "DEBUG"


def test_validate_config_rejects_unknown_log_level() -> None:
    with pytest.raises(ValueError, match="APP_LOG_LEVEL"):
        validate_config(AppConfig(log_level="TRACE"))
