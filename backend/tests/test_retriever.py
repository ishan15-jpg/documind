"""Tests for Retriever Service (issue #5: Retriever Service)."""

import unittest
from unittest.mock import MagicMock, patch

from retriever import (
    Retriever,
    RetrieverService,
    RetrievedChunk,
    get_retriever,
    DEFAULT_TOP_K,
    DEFAULT_MMR_ENABLED,
)
from embedder import Embedder
from vector_store import VectorStore, SearchResult, get_vector_store
from pdf_processor import Chunk, ChunkMetadata


class FakeEmbedder(Embedder):
    """Deterministic fake embedder for tests."""

    def __init__(self, vectors=None):
        self.vectors = vectors or {"query": [1.0, 0.0, 0.0], "a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0]}

    def embed(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, query):
        return self._vec(query)

    def _vec(self, text):
        return self.vectors.get(text, [0.0] * 3)


class FakeVectorStore(VectorStore):
    """Deterministic fake vector store for tests."""

    def __init__(self, results=None):
        self.results = results or []
        self.added = []

    def add(self, chunks, embeddings):
        self.added.append((chunks, embeddings))

    def search(self, query_embedding, k=5, mmr=True, mmr_lambda=0.5):
        return list(self.results[:k])

    def delete_collection(self, name=None):
        pass

    def health_check(self):
        return True


def _chunk(text, filename="test.pdf", page=1, chunk_index=0):
    return Chunk(
        text=text,
        metadata=ChunkMetadata(filename=filename, page=page, chunk_index=chunk_index),
    )


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        import retriever as retriever_mod
        retriever_mod._retriever = None

    def test_retriever_protocol_method_exists(self):
        retriever = RetrieverService(
            embedder=FakeEmbedder(), vector_store=FakeVectorStore()
        )
        self.assertTrue(hasattr(retriever, "retrieve"))

    def test_retrieve_returns_scored_chunks_session_scoped(self):
        store = FakeVectorStore(
            results=[
                SearchResult(chunk=_chunk("alpha"), score=0.9),
                SearchResult(chunk=_chunk("beta"), score=0.7),
            ]
        )
        retriever = RetrieverService(embedder=FakeEmbedder(), vector_store=store)
        chunks = retriever.retrieve("query", k=2)

        self.assertEqual(len(chunks), 2)
        self.assertIsInstance(chunks[0], RetrievedChunk)
        self.assertEqual(chunks[0].text, "alpha")
        self.assertEqual(chunks[0].score, 0.9)
        self.assertEqual(chunks[0].metadata.filename, "test.pdf")

    def test_retrieve_empty_query(self):
        retriever = RetrieverService(
            embedder=FakeEmbedder(), vector_store=FakeVectorStore()
        )
        self.assertEqual(retriever.retrieve(""), [])
        self.assertEqual(retriever.retrieve("   "), [])

    def test_score_thresholding(self):
        store = FakeVectorStore(
            results=[
                SearchResult(chunk=_chunk("high"), score=0.9),
                SearchResult(chunk=_chunk("low"), score=0.3),
                SearchResult(chunk=_chunk("mid"), score=0.6),
            ]
        )
        retriever = RetrieverService(
            embedder=FakeEmbedder(),
            vector_store=store,
            score_threshold=0.5,
        )
        chunks = retriever.retrieve("query", k=5)
        texts = [c.text for c in chunks]
        self.assertIn("high", texts)
        self.assertIn("mid", texts)
        self.assertNotIn("low", texts)

    def test_metadata_filtering(self):
        store = FakeVectorStore(
            results=[
                SearchResult(
                    chunk=_chunk("a", filename="a.pdf", page=1), score=0.9
                ),
                SearchResult(
                    chunk=_chunk("b", filename="b.pdf", page=2), score=0.8
                ),
            ]
        )
        retriever = RetrieverService(
            embedder=FakeEmbedder(),
            vector_store=store,
            metadata_filter={"filename": "a.pdf"},
        )
        chunks = retriever.retrieve("query", k=5)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "a")

    def test_default_top_k(self):
        self.assertEqual(DEFAULT_TOP_K, 6)

    def test_default_mmr_enabled(self):
        self.assertTrue(DEFAULT_MMR_ENABLED)

    def test_k_zero_returns_empty(self):
        store = FakeVectorStore(
            results=[SearchResult(chunk=_chunk("x"), score=0.9)]
        )
        retriever = RetrieverService(embedder=FakeEmbedder(), vector_store=store)
        self.assertEqual(retriever.retrieve("query", k=0), [])

    def test_get_retriever_uses_cached_services(self):
        with patch("retriever.get_embedder") as mock_get_embedder, patch(
            "retriever.get_vector_store"
        ) as mock_get_vector_store:
            mock_get_embedder.return_value = FakeEmbedder()
            mock_get_vector_store.return_value = FakeVectorStore()
            r1 = get_retriever()
            r2 = get_retriever()
            self.assertIs(r1, r2)
            mock_get_embedder.assert_called_once()
            mock_get_vector_store.assert_called_once()


class RetrieverIntegrationTests(unittest.TestCase):
    """End-to-end retrieve with real embeddings (fallback-safe)."""

    def setUp(self):
        import retriever as retriever_mod
        retriever_mod._retriever = None

    def test_retrieve_with_real_embedder_and_fallback_store(self):
        from embedder import get_embedder
        from vector_store import FallbackVectorStore

        store = FallbackVectorStore()
        metadata = ChunkMetadata(filename="doc.pdf", page=1, chunk_index=0)
        chunks = [
            Chunk(text="The quick brown fox", metadata=metadata),
            Chunk(text="jumps over the lazy dog", metadata=ChunkMetadata(filename="doc.pdf", page=1, chunk_index=1)),
            Chunk(text="unrelated topic about rockets", metadata=ChunkMetadata(filename="doc.pdf", page=1, chunk_index=2)),
        ]
        embeddings = [get_embedder().embed_query(c.text) for c in chunks]
        store.add(chunks, embeddings)

        retriever = RetrieverService(embedder=get_embedder(), vector_store=store)
        results = retriever.retrieve("quick brown fox", k=3)

        self.assertGreaterEqual(len(results), 1)
        best = results[0]
        self.assertIn("fox", best.text)


if __name__ == "__main__":
    unittest.main()
