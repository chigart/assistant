"""Logging setup for the application."""

import logging

from interview_copilot.config import AppConfig, validate_config


def configure_logging(config: AppConfig) -> None:
    """Configure standard-library logging from validated application settings."""

    validate_config(config)
    logging.basicConfig(
        level=config.log_level,
        format="%(asctime)s level=%(levelname)s logger=%(name)s %(message)s",
    )
