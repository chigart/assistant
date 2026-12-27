import logging

from interview_copilot.main import main


def test_main_logs_successful_initialization(monkeypatch, caplog) -> None:
    monkeypatch.delenv("APP_LOG_LEVEL", raising=False)
    caplog.set_level(logging.INFO)

    assert main() == 0
    assert "Interview Copilot initialized." in caplog.text


def test_main_reports_invalid_configuration(monkeypatch, caplog) -> None:
    monkeypatch.setenv("APP_LOG_LEVEL", "TRACE")
    caplog.set_level(logging.ERROR)

    assert main() == 2
    assert "APP_LOG_LEVEL" in caplog.text
