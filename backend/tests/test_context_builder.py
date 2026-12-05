"""Tests for Context Builder (issue #6: Context Builder)."""

import unittest
from context_builder import ContextBuilder
from retriever import RetrievedChunk
from pdf_processor import ChunkMetadata

class ContextBuilderTests(unittest.TestCase):
    def setUp(self):
        self.builder = ContextBuilder()

    def test_build_context_fits_budget(self):
        chunks = [
            RetrievedChunk(text="Hello", metadata=ChunkMetadata("a.pdf", 1, 0), score=0.9),
            RetrievedChunk(text="World", metadata=ChunkMetadata("b.pdf", 2, 0), score=0.8),
        ]
        context = self.builder.build(chunks, token_budget=100)
        self.assertIn("Hello", context.text)
        self.assertIn("World", context.text)
        self.assertLessEqual(context.total_tokens, 100)

    def test_truncation(self):
        chunks = [
            RetrievedChunk(text="Long chunk 1" * 10, metadata=ChunkMetadata("a.pdf", 1, 0), score=0.9),
            RetrievedChunk(text="Long chunk 2" * 10, metadata=ChunkMetadata("b.pdf", 2, 0), score=0.1),
        ]
        # Should truncate because budget < 49 tokens
        # Should be empty because budget (30) < first chunk tokens (49)
        context = self.builder.build(chunks, token_budget=30)
        self.assertEqual(context.text, "")
        self.assertNotIn("Long chunk 1", context.text)
        self.assertNotIn("Long chunk 2", context.text)

    def test_citation_format(self):
        chunks = [
            RetrievedChunk(text="Text", metadata=ChunkMetadata("test.pdf", 5, 0), score=0.9),
        ]
        context = self.builder.build(chunks, token_budget=100)
        self.assertIn("[source: test.pdf p.5]", context.text)

if __name__ == "__main__":
    unittest.main()
