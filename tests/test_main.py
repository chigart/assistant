from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence

import interview_copilot.main as main_module
from interview_copilot.llm.client import ChatMessage, OllamaConnectionError
from interview_copilot.main import main


class StubOllamaClient:
    def __init__(self, error: OllamaConnectionError | None = None) -> None:
        self.error = error
        self.verified = False
        self.messages: Sequence[ChatMessage] | None = None

    async def __aenter__(self) -> StubOllamaClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def verify_model_available(self) -> None:
        if self.error is not None:
            raise self.error
        self.verified = True

    async def stream_chat(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        self.messages = messages
        yield "Generated "
        yield "answer"


def replace_client(monkeypatch, client: StubOllamaClient) -> None:
    monkeypatch.setattr(main_module, "OllamaClient", lambda _: client)


def test_main_verifies_model_without_question(monkeypatch, caplog) -> None:
    monkeypatch.delenv("APP_LOG_LEVEL", raising=False)
    caplog.set_level(logging.INFO)
    client = StubOllamaClient()
    replace_client(monkeypatch, client)

    assert main([]) == 0
    assert client.verified
    assert "is available" in caplog.text


def test_main_streams_answer_for_question(monkeypatch, capsys) -> None:
    client = StubOllamaClient()
    replace_client(monkeypatch, client)

    assert main(["How would you debug a production issue?"]) == 0

    assert client.verified
    assert client.messages == [
        ChatMessage(role="user", content="How would you debug a production issue?")
    ]
    assert capsys.readouterr().out == "Generated answer\n"


def test_main_reports_ollama_errors(monkeypatch, caplog) -> None:
    caplog.set_level(logging.ERROR)
    replace_client(monkeypatch, StubOllamaClient(OllamaConnectionError("server unavailable")))

    assert main([]) == 1
    assert "server unavailable" in caplog.text


def test_main_reports_invalid_configuration(monkeypatch, caplog) -> None:
    monkeypatch.setenv("APP_LOG_LEVEL", "TRACE")
    caplog.set_level(logging.ERROR)

    assert main([]) == 2
    assert "APP_LOG_LEVEL" in caplog.text
