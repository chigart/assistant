"""Application configuration and validation."""

import os
from collections.abc import Mapping
from dataclasses import dataclass

SUPPORTED_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration."""

    log_level: str = "INFO"


def load_config(environ: Mapping[str, str] | None = None) -> AppConfig:
    """Load configuration from environment variables."""

    environment = os.environ if environ is None else environ
    return AppConfig(log_level=environment.get("APP_LOG_LEVEL", "INFO").strip().upper())


def validate_config(config: AppConfig) -> None:
    """Raise a descriptive error when configuration contains unsupported values."""

    if config.log_level not in SUPPORTED_LOG_LEVELS:
        supported_levels = ", ".join(sorted(SUPPORTED_LOG_LEVELS))
        raise ValueError(f"APP_LOG_LEVEL must be one of: {supported_levels}")
