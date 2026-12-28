"""Logging setup for the application."""

import logging

from interview_copilot.config import AppConfig, validate_config


def configure_logging(config: AppConfig, *, quiet: bool = False) -> None:
    """Configure standard-library logging from validated application settings."""

    validate_config(config)
    level = logging.ERROR if quiet else config.log_level
    logging.basicConfig(
        level=level,
        format="%(asctime)s level=%(levelname)s logger=%(name)s %(message)s",
    )
    logging.getLogger().setLevel(level)
