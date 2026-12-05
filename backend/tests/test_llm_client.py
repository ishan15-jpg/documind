"""Tests for the LLM client module (issue #7: LLM Client - Ollama)."""

import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import llm_client as llm_client_mod
from llm_client import DEFAULT_MODEL, OllamaClient, get_llm_client, close_llm_client


def reset_llm_client_cache():
    llm_client_mod._client = None


def make_async_context_manager(mock_obj):
    """Create an async context manager mock from a mock object."""
    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_obj)
    mock_cm.__aexit__ = AsyncMock(return_value=None)
    return mock_cm


class LLMClientTests(unittest.TestCase):
    def setUp(self):
        reset_llm_client_cache()

    def tearDown(self):
        reset_llm_client_cache()

    def test_llm_client_protocol_methods_exist(self):
        client = get_llm_client_safe()
        self.assertTrue(hasattr(client, "stream_chat"))
        self.assertTrue(hasattr(client, "health_check"))

    def test_default_model_from_env(self):
        with patch.dict("os.environ", {"OLLAMA_MODEL": "custom-model:7b"}):
            client = OllamaClient()
            self.assertEqual(client.default_model, "custom-model:7b")

    def test_default_base_url_from_env(self):
        with patch.dict("os.environ", {"OLLAMA_BASE_URL": "http://custom:11434"}):
            client = OllamaClient()
            self.assertEqual(client.base_url, "http://custom:11434")

    def test_model_parameter_passed_to_request(self):
        mock_response = AsyncMock()
        mock_response.aiter_lines = MagicMock(return_value=AsyncMock())
        mock_response.aiter_lines.return_value.__aiter__.return_value = [
            json.dumps({"message": {"content": "hello"}, "done": False}),
            json.dumps({"message": {"content": " world"}, "done": True}),
        ]
        mock_response.raise_for_status = MagicMock()

        mock_stream_cm = make_async_context_manager(mock_response)

        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_stream_cm)

        client = OllamaClient(client=mock_client)

        async def run_test():
            chunks = []
            async for chunk in client.stream_chat(
                [{"role": "user", "content": "test"}],
                model="test-model:1b"
            ):
                chunks.append(chunk)
            return chunks

        import asyncio
        chunks = asyncio.run(run_test())

        # Verify model was passed in the request
        mock_client.stream.assert_called_once()
        call_args = mock_client.stream.call_args
        self.assertEqual(call_args.kwargs["json"]["model"], "test-model:1b")
        self.assertEqual(chunks, ["hello", " world"])

    def test_streaming_parses_sse_chunks(self):
        mock_response = AsyncMock()
        mock_response.aiter_lines = MagicMock(return_value=AsyncMock())
        mock_response.aiter_lines.return_value.__aiter__.return_value = [
            json.dumps({"message": {"content": "chunk1"}, "done": False}),
            json.dumps({"message": {"content": "chunk2"}, "done": False}),
            json.dumps({"message": {"content": "chunk3"}, "done": True}),
        ]
        mock_response.raise_for_status = MagicMock()

        mock_stream_cm = make_async_context_manager(mock_response)

        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_stream_cm)

        client = OllamaClient(client=mock_client)

        async def run_test():
            chunks = []
            async for chunk in client.stream_chat(
                [{"role": "user", "content": "test"}]
            ):
                chunks.append(chunk)
            return chunks

        import asyncio
        chunks = asyncio.run(run_test())

        self.assertEqual(chunks, ["chunk1", "chunk2", "chunk3"])

    def test_streaming_handles_empty_lines(self):
        mock_response = AsyncMock()
        mock_response.aiter_lines = MagicMock(return_value=AsyncMock())
        mock_response.aiter_lines.return_value.__aiter__.return_value = [
            "",
            json.dumps({"message": {"content": "hello"}, "done": False}),
            "",
            json.dumps({"message": {"content": "world"}, "done": True}),
        ]
        mock_response.raise_for_status = MagicMock()

        mock_stream_cm = make_async_context_manager(mock_response)

        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_stream_cm)

        client = OllamaClient(client=mock_client)

        async def run_test():
            chunks = []
            async for chunk in client.stream_chat(
                [{"role": "user", "content": "test"}]
            ):
                chunks.append(chunk)
            return chunks

        import asyncio
        chunks = asyncio.run(run_test())

        self.assertEqual(chunks, ["hello", "world"])

    def test_streaming_handles_malformed_json(self):
        mock_response = AsyncMock()
        mock_response.aiter_lines = MagicMock(return_value=AsyncMock())
        mock_response.aiter_lines.return_value.__aiter__.return_value = [
            "not valid json",
            json.dumps({"message": {"content": "hello"}, "done": True}),
        ]
        mock_response.raise_for_status = MagicMock()

        mock_stream_cm = make_async_context_manager(mock_response)

        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_stream_cm)

        client = OllamaClient(client=mock_client)

        async def run_test():
            chunks = []
            async for chunk in client.stream_chat(
                [{"role": "user", "content": "test"}]
            ):
                chunks.append(chunk)
            return chunks

        import asyncio
        chunks = asyncio.run(run_test())

        self.assertEqual(chunks, ["hello"])

    def test_connection_error_raises(self):
        mock_stream_cm = MagicMock()
        mock_stream_cm.__aenter__ = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))
        mock_stream_cm.__aexit__ = AsyncMock(return_value=None)

        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_stream_cm)

        client = OllamaClient(client=mock_client)

        async def run_test():
            try:
                async for _ in client.stream_chat([{"role": "user", "content": "test"}]):
                    pass
                return False
            except httpx.ConnectError:
                return True

        import asyncio
        result = asyncio.run(run_test())

        self.assertTrue(result)

    def test_http_error_raises(self):
        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "404 Not Found", request=MagicMock(), response=MagicMock(status_code=404)
            )
        )

        mock_stream_cm = make_async_context_manager(mock_response)

        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_stream_cm)

        client = OllamaClient(client=mock_client)

        async def run_test():
            try:
                async for _ in client.stream_chat([{"role": "user", "content": "test"}]):
                    pass
                return False
            except httpx.HTTPStatusError:
                return True

        import asyncio
        result = asyncio.run(run_test())

        self.assertTrue(result)

    def test_timeout_raises(self):
        mock_stream_cm = MagicMock()
        mock_stream_cm.__aenter__ = AsyncMock(side_effect=httpx.TimeoutException("Request timeout"))
        mock_stream_cm.__aexit__ = AsyncMock(return_value=None)

        mock_client = MagicMock()
        mock_client.stream = MagicMock(return_value=mock_stream_cm)

        client = OllamaClient(client=mock_client)

        async def run_test():
            try:
                async for _ in client.stream_chat([{"role": "user", "content": "test"}]):
                    pass
                return False
            except httpx.TimeoutException:
                return True

        import asyncio
        result = asyncio.run(run_test())

        self.assertTrue(result)

    def test_health_check_returns_true_when_model_available(self):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "models": [{"name": "llama3.1:8b"}, {"name": "other:model"}]
        }
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)

        client = OllamaClient(default_model="llama3.1:8b", client=mock_client)

        async def run_test():
            return await client.health_check()

        import asyncio
        result = asyncio.run(run_test())

        self.assertTrue(result)

    def test_health_check_returns_false_when_model_missing(self):
        mock_response = MagicMock()
        mock_response.json.return_value = {"models": [{"name": "other:model"}]}
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)

        client = OllamaClient(default_model="llama3.1:8b", client=mock_client)

        async def run_test():
            return await client.health_check()

        import asyncio
        result = asyncio.run(run_test())

        self.assertFalse(result)

    def test_health_check_returns_false_on_connection_error(self):
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))

        client = OllamaClient(client=mock_client)

        async def run_test():
            return await client.health_check()

        import asyncio
        result = asyncio.run(run_test())

        self.assertFalse(result)

    def test_cached_client_returned(self):
        client1 = get_llm_client()
        client2 = get_llm_client()
        self.assertIs(client1, client2)

    def test_close_llm_client(self):
        client = get_llm_client()
        import asyncio
        asyncio.run(close_llm_client())

        # After close, getting client should create a new one
        client2 = get_llm_client()
        self.assertIsNot(client, client2)


def get_llm_client_safe():
    return get_llm_client()


if __name__ == "__main__":
    unittest.main()