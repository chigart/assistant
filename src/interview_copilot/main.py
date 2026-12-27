"""Application entry point."""

import logging

from interview_copilot.config import load_config
from interview_copilot.logging_config import configure_logging

logger = logging.getLogger(__name__)


def main() -> int:
    """Validate startup configuration and initialize the application skeleton."""

    try:
        config = load_config()
        configure_logging(config)
    except ValueError as error:
        logger.error("Application startup failed: %s", error)
        return 2

    logger.info("Interview Copilot initialized.")
    return 0
