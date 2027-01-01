import logging
from collections.abc import Iterator

import pytest

from app.core.logging import ROOT_LOGGER_NAME, configure_logging, get_logger


@pytest.fixture(autouse=True)
def restore_root_logger() -> Iterator[None]:
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    logger.handlers = []
    yield
    logger.handlers, logger.propagate = handlers, propagate
    logger.setLevel(level)


def test_configure_logging_when_called_twice_adds_one_handler() -> None:
    configure_logging("INFO")
    configure_logging("DEBUG")

    logger = logging.getLogger(ROOT_LOGGER_NAME)
    assert len(logger.handlers) == 1
    assert logger.level == logging.DEBUG


def test_get_logger_when_configured_writes_at_shared_level(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("WARNING")
    logger = get_logger("detectors")

    logger.info("hidden")
    logger.warning("shown")

    output = capsys.readouterr().err
    assert "hidden" not in output
    assert "WARNING bowling_coach.detectors: shown" in output
