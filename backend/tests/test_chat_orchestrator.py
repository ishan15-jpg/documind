"""Tests for the Chat Orchestrator (issue #8: Chat Orchestrator)."""

import asyncio
import unittest
from unittest.mock import MagicMock, patch

from chat_orchestrator import (
    ChatEvent,
    ChatOrchestrator,
    SimpleChatOrchestrator,
    get_chat_orchestrator,
    DEFAULT_SYSTEM_PROMPT,
)
from context_builder import PromptContext, Citation, SimpleContextBuilder
from retriever import RetrievedChunk
from pdf_processor import ChunkMetadata


def _chunk(text, filename="test.pdf", page=1, chunk_index=0, score=0.5):
    return RetrievedChunk(
        text=text,
        metadata=ChunkMetadata(filename=filename, page=page, chunk_index=chunk_index),
        score=score,
    )


class FakeRetriever:
    def __init__(self, chunks=None, raise_on_retrieve=False):
        self.chunks = chunks or []
        self.raise_on_retrieve = raise_on_retrieve

    def retrieve(self, query, k=6):
        if self.raise_on_retrieve:
            raise RuntimeError("vector store unavailable")
        return list(self.chunks)


class FakeContextBuilder:
    def __init__(self, context="built context", citations=None):
        self.context = context
        self.citations = citations or []

    def build(self, chunks, token_budget=3000):
        return PromptContext(
            context=self.context,
            citations=self.citations,
            total_tokens=10,
        )


class FakeLLMClient:
    def __init__(self, tokens=None, raise_on_stream=False):
        self.tokens = tokens or ["Hello", " world"]
        self.raise_on_stream = raise_on_stream

    async def stream_chat(self, messages, model="llama3.1:8b"):
        if self.raise_on_stream:
            raise RuntimeError("Ollama connection failed")
        for token in self.tokens:
            yield token


class AsyncIteratorHelper:
    """Collects async iterator results into a list."""

    @staticmethod
    async def collect(aiter):
        results = []
        async for item in aiter:
            results.append(item)
        return results


class ChatOrchestratorTests(unittest.TestCase):
    def setUp(self):
        import chat_orchestrator as orch_mod
        orch_mod._orchestrator = None

    def test_chat_orchestrator_protocol_method_exists(self):
        orchestrator = SimpleChatOrchestrator(
            retriever=FakeRetriever(),
            context_builder=FakeContextBuilder(),
            llm_client=FakeLLMClient(),
        )
        self.assertTrue(hasattr(orchestrator, "chat"))

    def test_empty_session_id_yields_error(self):
        orchestrator = SimpleChatOrchestrator(
            retriever=FakeRetriever(),
            context_builder=FakeContextBuilder(),
            llm_client=FakeLLMClient(),
        )
        events = asyncio.run(AsyncIteratorHelper.collect(orchestrator.chat("", "hi")))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].type, "error")
        self.assertIn("session_id", events[0].message)

    def test_empty_user_message_yields_error(self):
        orchestrator = SimpleChatOrchestrator(
            retriever=FakeRetriever(),
            context_builder=FakeContextBuilder(),
            llm_client=FakeLLMClient(),
        )
        events = asyncio.run(AsyncIteratorHelper.collect(orchestrator.chat("sess", "   ")))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].type, "error")
        self.assertIn("user_message", events[0].message)

    def test_retrieval_failure_yields_error(self):
        orchestrator = SimpleChatOrchestrator(
            retriever=FakeRetriever(raise_on_retrieve=True),
            context_builder=FakeContextBuilder(),
            llm_client=FakeLLMClient(),
        )
        events = asyncio.run(AsyncIteratorHelper.collect(orchestrator.chat("sess", "hi")))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].type, "error")
        self.assertIn("retrieval failed", events[0].message)

    def test_empty_chunks_yields_citations_chunk_done(self):
        orchestrator = SimpleChatOrchestrator(
            retriever=FakeRetriever(chunks=[]),
            context_builder=FakeContextBuilder(),
            llm_client=FakeLLMClient(tokens=[]),
        )
        events = asyncio.run(AsyncIteratorHelper.collect(orchestrator.chat("sess", "hi")))

        self.assertEqual(events[0].type, "citations")
        self.assertEqual(events[0].sources, [])
        self.assertEqual(events[1].type, "chunk")
        self.assertEqual(events[2].type, "done")

    def test_successful_flow_emits_citations_chunks_done(self):
        chunks = [_chunk("relevant content", score=0.9)]
        orchestrator = SimpleChatOrchestrator(
            retriever=FakeRetriever(chunks=chunks),
            context_builder=FakeContextBuilder(
                context="[source: test.pdf p.1]\nrelevant content\n\n",
                citations=[Citation(filename="test.pdf", page=1, snippet="relevant content")],
            ),
            llm_client=FakeLLMClient(tokens=["Hello", " world"]),
        )
        events = asyncio.run(AsyncIteratorHelper.collect(orchestrator.chat("sess", "hi")))

        self.assertEqual(events[0].type, "citations")
        self.assertEqual(len(events[0].sources), 1)
        self.assertEqual(events[0].sources[0]["filename"], "test.pdf")
        self.assertEqual(events[0].sources[0]["page"], 1)

        chunk_events = [e for e in events if e.type == "chunk"]
        self.assertEqual(len(chunk_events), 2)
        self.assertEqual(chunk_events[0].content, "Hello")
        self.assertEqual(chunk_events[1].content, " world")

        self.assertEqual(events[-1].type, "done")

    def test_llm_streaming_failure_yields_error(self):
        chunks = [_chunk("relevant content", score=0.9)]
        orchestrator = SimpleChatOrchestrator(
            retriever=FakeRetriever(chunks=chunks),
            context_builder=FakeContextBuilder(),
            llm_client=FakeLLMClient(raise_on_stream=True),
        )
        events = asyncio.run(AsyncIteratorHelper.collect(orchestrator.chat("sess", "hi")))
        self.assertEqual(events[0].type, "citations")
        self.assertEqual(events[-1].type, "error")
        self.assertIn("LLM streaming failed", events[-1].message)

    def test_event_to_sse_serialization(self):
        event = ChatEvent(type="chunk", content="Hello")
        sse = event.to_sse()
        self.assertIn('"type": "chunk"', sse)
        self.assertIn('"content": "Hello"', sse)

        citations_event = ChatEvent(
            type="citations",
            sources=[{"filename": "test.pdf", "page": 1}],
        )
        sse = citations_event.to_sse()
        self.assertIn('"type": "citations"', sse)
        self.assertIn('"sources"', sse)

    def test_default_system_prompt_mentions_citations(self):
        self.assertIn("cite", DEFAULT_SYSTEM_PROMPT.lower())
        self.assertIn("[source", DEFAULT_SYSTEM_PROMPT)

    def test_get_chat_orchestrator_caches(self):
        b1 = get_chat_orchestrator()
        b2 = get_chat_orchestrator()
        self.assertIs(b1, b2)


class ChatOrchestratorIntegrationTests(unittest.TestCase):
    def setUp(self):
        import chat_orchestrator as orch_mod
        orch_mod._orchestrator = None

    def test_full_flow_with_real_context_builder(self):
        """Integration: retriever → context builder → LLM, end to end."""
        chunks = [
            _chunk("The quick brown fox jumps", filename="doc.pdf", page=2, score=0.9),
            _chunk("unrelated topic", filename="doc.pdf", page=5, score=0.1),
        ]
        orchestrator = SimpleChatOrchestrator(
            retriever=FakeRetriever(chunks=chunks),
            context_builder=SimpleContextBuilder(token_budget=3000),
            llm_client=FakeLLMClient(tokens=["Answer", " here"]),
        )

        events = asyncio.run(AsyncIteratorHelper.collect(orchestrator.chat("sess", "what?")))

        self.assertEqual(events[0].type, "citations")
        self.assertGreaterEqual(len(events[0].sources), 1)
        self.assertEqual(events[-1].type, "done")


if __name__ == "__main__":
    unittest.main()
