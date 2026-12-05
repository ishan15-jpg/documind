"""LLM Client for Ollama.

Provides streaming chat completion via Ollama's /api/chat endpoint with SSE parsing.
Configurable model (default llama3.1:8b) and base URL via environment variables.
Includes health check to verify Ollama is running and model is available.
"""

from __future__ import annotations

import json
import os
from typing import AsyncIterator, List, Protocol, runtime_checkable

import httpx


DEFAULT_MODEL = "llama3.1:8b"
DEFAULT_BASE_URL = "http://localhost:11434"
REQUEST_TIMEOUT = 30.0
STREAM_TIMEOUT = 60.0


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for LLM chat completion services."""

    async def stream_chat(self, messages: List[dict], model: str) -> AsyncIterator[str]:
        """Stream chat completion tokens."""
        ...

    async def health_check(self) -> bool:
        """Verify the LLM service is available."""
        ...


class OllamaClient:
    """Ollama HTTP client with SSE streaming support."""

    def __init__(
        self,
        base_url: str | None = None,
        default_model: str | None = None,
        timeout: float = REQUEST_TIMEOUT,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        self.default_model = default_model or os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
        self.timeout = timeout
        self._client = client

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout, connect=5.0),
            )
        return self._client

    async def stream_chat(
        self, messages: List[dict], model: str | None = None
    ) -> AsyncIterator[str]:
        """Stream chat completion from Ollama /api/chat endpoint.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            model: Model name to use (defaults to configured default_model).

        Yields:
            Response content chunks as strings.

        Raises:
            httpx.ConnectError: If Ollama is not reachable.
            httpx.HTTPStatusError: If the request fails (e.g., model not found).
            httpx.TimeoutException: If the request times out.
        """
        model = model or self.default_model
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
        }

        client = self._get_client()
        async with client.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if "message" in data and "content" in data["message"]:
                    content = data["message"]["content"]
                    if content:
                        yield content

                if data.get("done", False):
                    break

    async def health_check(self) -> bool:
        """Verify Ollama is running and the default model is available.

        Returns:
            True if Ollama is reachable and model exists, False otherwise.
        """
        try:
            # Check if Ollama is running
            response = await self._get_client().get("/api/tags", timeout=5.0)
            response.raise_for_status()
            data = response.json()

            # Check if default model is available
            models = data.get("models", [])
            model_names = [m.get("name", "") for m in models]
            return any(self.default_model in name for name in model_names)
        except Exception:
            return False

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None


_client: OllamaClient | None = None


def get_llm_client() -> OllamaClient:
    """Return a cached Ollama client instance."""
    global _client
    if _client is None:
        _client = OllamaClient()
    return _client


async def close_llm_client() -> None:
    """Close the cached LLM client (for cleanup)."""
    global _client
    if _client is not None:
        await _client.close()
        _client = None