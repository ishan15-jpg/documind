"""Tests for the Context Builder (issue #6: Context Builder / issue #8: Chat Orchestrator)."""

import unittest
from unittest.mock import patch

from context_builder import (
    ContextBuilder,
    PromptContext,
    Citation,
    SimpleContextBuilder,
    get_context_builder,
    count_tokens,
    DEFAULT_TOKEN_BUDGET,
)
from retriever import RetrievedChunk
from pdf_processor import Chunk, ChunkMetadata


def _chunk(text, filename="test.pdf", page=1, chunk_index=0, score=0.5):
    return RetrievedChunk(
        text=text,
        metadata=ChunkMetadata(filename=filename, page=page, chunk_index=chunk_index),
        score=score,
    )


class ContextBuilderTests(unittest.TestCase):
    def setUp(self):
        import context_builder as cb_mod
        cb_mod._builder = None

    def test_context_builder_protocol_method_exists(self):
        builder = SimpleContextBuilder()
        self.assertTrue(hasattr(builder, "build"))

    def test_build_returns_prompt_context(self):
        builder = SimpleContextBuilder(token_budget=1000)
        chunks = [_chunk("Hello world", score=0.9), _chunk("Foo bar", score=0.7)]
        result = builder.build(chunks)

        self.assertIsInstance(result, PromptContext)
        self.assertIsInstance(result.context, str)
        self.assertIsInstance(result.citations, list)
        self.assertIsInstance(result.total_tokens, int)

    def test_citation_format(self):
        builder = SimpleContextBuilder(token_budget=1000)
        chunks = [_chunk("Some document content here", filename="report.pdf", page=3, score=0.9)]
        result = builder.build(chunks)

        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0].filename, "report.pdf")
        self.assertEqual(result.citations[0].page, 3)
        self.assertIn("[source: report.pdf p.3]", result.context)

    def test_prioritizes_higher_score_chunks(self):
        builder = SimpleContextBuilder(token_budget=30)
        chunks = [
            _chunk("low score text " * 6, score=0.2),
            _chunk("high score text " * 6, score=0.9),
        ]
        result = builder.build(chunks)

        # Only the high-score chunk should fit; it should appear first.
        self.assertIn("high score text", result.context)
        self.assertEqual(len(result.citations), 1)

    def test_truncates_lowest_score_first(self):
        builder = SimpleContextBuilder(token_budget=40)
        chunks = [
            _chunk("A" * 60, score=0.9),  # ~40+ tokens with marker
            _chunk("B" * 60, score=0.5),  # ~40+ tokens with marker
        ]
        result = builder.build(chunks)

        # High-score chunk included, low-score truncated due to budget.
        self.assertIn("AAAAAAAAAAAAAAAAAAAA", result.context)
        self.assertNotIn("BBBBBBBBBBBBBBBBBBBBBBBBBB", result.context)

    def test_empty_chunks_returns_empty_context(self):
        builder = SimpleContextBuilder(token_budget=1000)
        result = builder.build([])
        self.assertEqual(result.context, "")
        self.assertEqual(result.citations, [])
        self.assertEqual(result.total_tokens, 0)

    def test_total_tokens_matches_context(self):
        builder = SimpleContextBuilder(token_budget=1000)
        chunks = [_chunk("token count test", score=0.9)]
        result = builder.build(chunks)
        self.assertEqual(result.total_tokens, count_tokens(result.context))

    def test_get_context_builder_caches(self):
        b1 = get_context_builder()
        b2 = get_context_builder()
        self.assertIs(b1, b2)

    def test_default_token_budget(self):
        self.assertEqual(DEFAULT_TOKEN_BUDGET, 3000)


class ContextBuilderIntegrationTests(unittest.TestCase):
    def test_context_truncation_logs_warning(self):
        import context_builder as cb_mod
        import logging

        chunks = [_chunk("A" * 5000, score=0.9)]
        builder = SimpleContextBuilder(token_budget=10)

        with self.assertLogs(cb_mod.logger, level="WARNING"):
            builder.build(chunks)


if __name__ == "__main__":
    unittest.main()
