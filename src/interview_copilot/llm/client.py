"""Asynchronous client for the local Ollama chat API."""

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal

import httpx

from interview_copilot.config import AppConfig, validate_config


class OllamaError(RuntimeError):
    """Base error for Ollama client failures."""


class OllamaConnectionError(OllamaError):
    """Ollama could not be reached."""


class OllamaTimeoutError(OllamaError):
    """An Ollama request exceeded its configured timeout."""


class OllamaHTTPError(OllamaError):
    """Ollama returned a non-success HTTP status."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"Ollama returned HTTP {status_code}")
        self.status_code = status_code


class OllamaServerError(OllamaError):
    """Ollama reported an error in its response stream."""


class OllamaProtocolError(OllamaError):
    """Ollama returned malformed or incomplete response data."""


class OllamaModelNotFoundError(OllamaError):
    """The configured model is not installed in Ollama."""


@dataclass(frozen=True)
class ChatMessage:
    """A message in an Ollama chat request."""

    role: Literal["system", "user", "assistant"]
    content: str


class OllamaClient:
    """Stream generated chat content from a local Ollama server."""

    def __init__(
        self,
        config: AppConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        validate_config(config)
        self._config = config
        self._client = httpx.AsyncClient(
            base_url=config.ollama_base_url,
            timeout=config.ollama_timeout_seconds,
            transport=transport,
            trust_env=False,
        )

    async def __aenter__(self) -> OllamaClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""

        await self._client.aclose()

    async def verify_model_available(self) -> None:
        """Raise an explicit error unless the configured model is installed."""

        try:
            response = await self._client.get("/api/tags")
        except httpx.TimeoutException as error:
            raise OllamaTimeoutError("Timed out while checking Ollama models") from error
        except httpx.RequestError as error:
            raise OllamaConnectionError("Could not connect to the local Ollama server") from error

        if not response.is_success:
            raise OllamaHTTPError(response.status_code)
        try:
            payload = response.json()
        except json.JSONDecodeError as error:
            raise OllamaProtocolError(
                "Ollama returned invalid JSON while listing models"
            ) from error

        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list) or any(
            not isinstance(model, dict) or not isinstance(model.get("name"), str)
            for model in models
        ):
            raise OllamaProtocolError("Ollama returned an invalid model list")
        if not any(model["name"] == self._config.ollama_model for model in models):
            raise OllamaModelNotFoundError(
                f"Configured Ollama model is not installed: {self._config.ollama_model}"
            )

    async def stream_chat(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        """Yield generated content chunks from a streamed `/api/chat` response."""

        if not messages:
            raise ValueError("At least one chat message is required")

        request = {
            "model": self._config.ollama_model,
            "messages": [
                {"role": message.role, "content": message.content} for message in messages
            ],
            "stream": True,
            "think": self._config.ollama_think,
            "options": {
                "num_ctx": self._config.ollama_num_ctx,
                "num_predict": self._config.ollama_num_predict,
                "temperature": self._config.ollama_temperature,
                "top_p": self._config.ollama_top_p,
            },
        }
        saw_done = False
        try:
            async with self._client.stream("POST", "/api/chat", json=request) as response:
                if not response.is_success:
                    raise OllamaHTTPError(response.status_code)
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise OllamaProtocolError(
                            "Ollama returned invalid streamed JSON"
                        ) from error
                    if not isinstance(payload, dict):
                        raise OllamaProtocolError("Ollama returned an invalid streamed response")
                    if isinstance(payload.get("error"), str):
                        raise OllamaServerError(f"Ollama error: {payload['error']}")

                    message = payload.get("message")
                    if not isinstance(message, dict):
                        raise OllamaProtocolError("Ollama response is missing its message")
                    content = message.get("content", "")
                    thinking = message.get("thinking", "")
                    if not isinstance(content, str) or not isinstance(thinking, str):
                        raise OllamaProtocolError("Ollama response has invalid message text")
                    if content:
                        yield content
                    if payload.get("done") is True:
                        saw_done = True
                    elif "done" in payload and not isinstance(payload["done"], bool):
                        raise OllamaProtocolError("Ollama response has an invalid done flag")
        except httpx.TimeoutException as error:
            raise OllamaTimeoutError("Ollama chat request timed out") from error
        except httpx.RequestError as error:
            raise OllamaConnectionError("Could not connect to the local Ollama server") from error

        if not saw_done:
            raise OllamaProtocolError("Ollama stream ended before the completion event")
