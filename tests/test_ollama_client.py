import asyncio
import json

import httpx
import pytest

from interview_copilot.config import AppConfig
from interview_copilot.llm.client import (
    ChatMessage,
    OllamaClient,
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaModelNotFoundError,
    OllamaProtocolError,
    OllamaServerError,
    OllamaTimeoutError,
)


def ndjson(*events: dict[str, object]) -> bytes:
    return b"\n".join(json.dumps(event).encode() for event in events) + b"\n"


def test_stream_chat_sends_configured_options_and_yields_chunks() -> None:
    seen_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_payload
        seen_payload = json.loads(request.content)
        return httpx.Response(
            200,
            content=ndjson(
                {"message": {"role": "assistant", "content": "Hello"}, "done": False},
                {"message": {"role": "assistant", "content": " there"}, "done": True},
            ),
        )

    config = AppConfig(ollama_num_ctx=8192, ollama_temperature=0.5, ollama_top_p=0.8)

    async def run() -> list[str]:
        async with OllamaClient(config, transport=httpx.MockTransport(handler)) as client:
            return [
                chunk
                async for chunk in client.stream_chat(
                    [ChatMessage(role="user", content="Say hello")]
                )
            ]

    chunks = asyncio.run(run())
    assert chunks == ["Hello", " there"]
    assert seen_payload == {
        "model": "qwen3:8b",
        "messages": [{"role": "user", "content": "Say hello"}],
        "stream": True,
        "think": False,
        "options": {
            "num_ctx": 8192,
            "num_predict": 512,
            "temperature": 0.5,
            "top_p": 0.8,
        },
    }


def test_verify_model_available_checks_configured_model() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})

    async def run() -> None:
        async with OllamaClient(AppConfig(), transport=httpx.MockTransport(handler)) as client:
            await client.verify_model_available()

    asyncio.run(run())


def test_verify_model_available_reports_missing_model() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "another-model"}]})

    async def run() -> None:
        async with OllamaClient(AppConfig(), transport=httpx.MockTransport(handler)) as client:
            await client.verify_model_available()

    with pytest.raises(OllamaModelNotFoundError, match="qwen3:8b"):
        asyncio.run(run())


def test_stream_chat_reports_http_status() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    async def run() -> None:
        async with OllamaClient(AppConfig(), transport=httpx.MockTransport(handler)) as client:
            _ = [
                chunk
                async for chunk in client.stream_chat([ChatMessage(role="user", content="Hi")])
            ]

    with pytest.raises(OllamaHTTPError, match="503"):
        asyncio.run(run())


def test_stream_chat_surfaces_ollama_error_event() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=ndjson({"error": "model runner failed"}))

    async def run() -> None:
        async with OllamaClient(AppConfig(), transport=httpx.MockTransport(handler)) as client:
            _ = [
                chunk
                async for chunk in client.stream_chat([ChatMessage(role="user", content="Hi")])
            ]

    with pytest.raises(OllamaServerError, match="model runner failed"):
        asyncio.run(run())


@pytest.mark.parametrize(
    ("error", "expected_error"),
    [
        (httpx.ConnectError("refused"), OllamaConnectionError),
        (httpx.ReadTimeout("timed out"), OllamaTimeoutError),
    ],
)
def test_stream_chat_translates_transport_errors(
    error: httpx.RequestError,
    expected_error: type[OllamaConnectionError] | type[OllamaTimeoutError],
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise error

    async def run() -> None:
        async with OllamaClient(AppConfig(), transport=httpx.MockTransport(handler)) as client:
            _ = [
                chunk
                async for chunk in client.stream_chat([ChatMessage(role="user", content="Hi")])
            ]

    with pytest.raises(expected_error):
        asyncio.run(run())


@pytest.mark.parametrize(
    "body",
    [
        b"not-json\n",
        ndjson({"message": {"role": "assistant", "content": "partial"}, "done": False}),
    ],
)
def test_stream_chat_rejects_invalid_or_incomplete_stream(body: bytes) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    async def run() -> None:
        async with OllamaClient(AppConfig(), transport=httpx.MockTransport(handler)) as client:
            _ = [
                chunk
                async for chunk in client.stream_chat([ChatMessage(role="user", content="Hi")])
            ]

    with pytest.raises(OllamaProtocolError):
        asyncio.run(run())


def test_stream_chat_rejects_empty_messages() -> None:
    async def run() -> None:
        async with OllamaClient(
            AppConfig(),
            transport=httpx.MockTransport(lambda _: httpx.Response(200)),
        ) as client:
            _ = [chunk async for chunk in client.stream_chat([])]

    with pytest.raises(ValueError, match="At least one"):
        asyncio.run(run())
