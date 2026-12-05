"""Tests for Vector Store (issue #4: Vector Store - ChromaDB)."""

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from vector_store import (
    VectorStore,
    ChromaVectorStore,
    FallbackVectorStore,
    SearchResult,
    get_vector_store,
    create_session_vector_store,
)
from pdf_processor import Chunk, ChunkMetadata


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        # Reset global cache
        import vector_store as vs_mod
        vs_mod._vector_store = None

    def test_vector_store_protocol_methods_exist_session_scoped(self):
        store = FallbackVectorStore()
        self.assertTrue(hasattr(store, "add"))
        self.assertTrue(hasattr(store, "search"))
        self.assertTrue(hasattr(store, "delete_collection"))
        self.assertTrue(hasattr(store, "health_check"))

    def test_fallback_add_and_search(self):
        store = FallbackVectorStore()
        metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)
        chunks = [
            Chunk(text="Hello world", metadata=metadata),
            Chunk(text="Foo bar baz", metadata=ChunkMetadata(filename="test.pdf", page=1, chunk_index=1)),
        ]
        embeddings = [
            [0.1] * 384,
            [0.9] * 384,
        ]
        store.add(chunks, embeddings)

        # Search with query similar to first chunk
        query_emb = [0.1] * 384
        results = store.search(query_emb, k=2)
        self.assertEqual(len(results), 2)
        self.assertIsInstance(results[0], SearchResult)
        self.assertGreater(results[0].score, results[1].score)

    def test_fallback_search_empty(self):
        store = FallbackVectorStore()
        results = store.search([0.1] * 384, k=5)
        self.assertEqual(len(results), 0)

    def test_vector_store_health_check(self):
        store = FallbackVectorStore()
        metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)
        chunks = [Chunk(text="Test", metadata=metadata)]
        embeddings = [[0.5] * 384]
        store.add(chunks, embeddings)
        store.delete_collection()
        results = store.search([0.5] * 384, k=5)
        self.assertEqual(len(results), 0)

    def test_fallback_health_check(self):
        store = FallbackVectorStore()
        self.assertTrue(store.health_check())

    def test_search_result_structure(self):
        store = FallbackVectorStore()
        metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)
        chunks = [Chunk(text="Test content", metadata=metadata)]
        embeddings = [[0.5] * 384]
        store.add(chunks, embeddings)
        results = store.search([0.5] * 384, k=1)
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIsInstance(result, SearchResult)
        self.assertIsInstance(result.chunk, Chunk)
        self.assertIsInstance(result.score, float)
        self.assertEqual(result.chunk.text, "Test content")
        self.assertEqual(result.chunk.metadata.filename, "test.pdf")

    def test_add_mismatched_lengths(self):
        store = FallbackVectorStore()
        metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)
        chunks = [Chunk(text="Test", metadata=metadata)]
        embeddings = [[0.5] * 384, [0.6] * 384]  # 2 embeddings for 1 chunk
        with self.assertRaises(ValueError):
            store.add(chunks, embeddings)

    def test_create_session_vector_store(self):
        store = create_session_vector_store("test-session")
        self.assertIsInstance(store, (ChromaVectorStore, FallbackVectorStore))
        self.assertIn("test-session", store.collection_name)

    def test_create_session_vector_store_auto_id(self):
        store = create_session_vector_store()
        self.assertIsInstance(store, (ChromaVectorStore, FallbackVectorStore))
        self.assertTrue(store.collection_name.startswith("session_"))

    def test_chroma_vector_store_initialization(self):
        with patch("vector_store.chromadb.EphemeralClient") as mock_client_class:
            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            # Mock the tenant and database parameters
            store = ChromaVectorStore(collection_name="test_collection")
            self.assertEqual(store.collection_name, "test_collection")
            mock_client.get_or_create_collection.assert_called_once()

    def test_chroma_add_chunks(self):
        with patch("vector_store.chromadb.EphemeralClient") as mock_client_class:
            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            store = ChromaVectorStore()
            metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)
            chunks = [Chunk(text="Test content", metadata=metadata)]
            embeddings = [[0.5] * 384]
            store.add(chunks, embeddings)

            mock_collection.add.assert_called_once()
            call_args = mock_collection.add.call_args
            self.assertEqual(len(call_args.kwargs["ids"]), 1)
            self.assertEqual(call_args.kwargs["documents"], ["Test content"])
            self.assertEqual(len(call_args.kwargs["embeddings"]), 1)

    def test_chroma_search_no_mmr(self):
        with patch("vector_store.chromadb.EphemeralClient") as mock_client_class:
            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            # Mock query results
            mock_collection.query.return_value = {
                "ids": [["id1", "id2"]],
                "documents": [["Doc 1", "Doc 2"]],
                "metadatas": [[{"filename": "test.pdf", "page": 1, "chunk_index": 0},
                               {"filename": "test.pdf", "page": 1, "chunk_index": 1}]],
                "distances": [[0.1, 0.3]],
            }

            store = ChromaVectorStore()
            results = store.search([0.5] * 384, k=2, mmr=False)
            self.assertEqual(len(results), 2)
            self.assertAlmostEqual(results[0].score, 0.9, places=1)  # 1 - 0.1
            self.assertAlmostEqual(results[1].score, 0.7, places=1)  # 1 - 0.3

    def test_chroma_delete_collection(self):
        with patch("vector_store.chromadb.EphemeralClient") as mock_client_class:
            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            store = ChromaVectorStore(collection_name="test_collection")
            store.delete_collection()
            mock_client.delete_collection.assert_called_once_with("test_collection")

    def test_chroma_delete_collection_by_name(self):
        with patch("vector_store.chromadb.EphemeralClient") as mock_client_class:
            mock_client = MagicMock()
            mock_collection = MagicMock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            store = ChromaVectorStore(collection_name="test_collection")
            store.delete_collection("other_collection")
            mock_client.delete_collection.assert_called_once_with("other_collection")

    def test_chroma_health_check_success(self):
        with patch("vector_store.chromadb.EphemeralClient") as mock_client_class:
            mock_client = MagicMock()
            mock_client.heartbeat.return_value = True
            mock_collection = MagicMock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            store = ChromaVectorStore()
            self.assertTrue(store.health_check())
            mock_client.heartbeat.assert_called_once()

    def test_chroma_health_check_failure(self):
        with patch("vector_store.chromadb.EphemeralClient") as mock_client_class:
            mock_client = MagicMock()
            mock_client.heartbeat.side_effect = Exception("Connection failed")
            mock_collection = MagicMock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            store = ChromaVectorStore()
            self.assertFalse(store.health_check())

    def test_get_vector_store_caches(self):
        with patch("vector_store.ChromaVectorStore") as mock_chroma_class:
            mock_store = MagicMock()
            mock_store.health_check.return_value = True
            mock_chroma_class.return_value = mock_store

            store1 = get_vector_store()
            store2 = get_vector_store()
            self.assertIs(store1, store2)
            mock_chroma_class.assert_called_once()

    def test_get_vector_store_fallback_on_failure(self):
        with patch("vector_store.ChromaVectorStore") as mock_chroma_class:
            mock_chroma_class.side_effect = Exception("ChromaDB not available")

            store = get_vector_store()
            self.assertIsInstance(store, FallbackVectorStore)

    def test_get_vector_store_fallback_on_health_check_fail(self):
        with patch("vector_store.ChromaVectorStore") as mock_chroma_class:
            mock_store = MagicMock()
            mock_store.health_check.return_value = False
            mock_chroma_class.return_value = mock_store

            store = get_vector_store()
            self.assertIsInstance(store, FallbackVectorStore)

    def test_collection_isolation(self):
        """Test that different sessions have isolated collections."""
        store1 = create_session_vector_store("session1")
        store2 = create_session_vector_store("session2")

        self.assertNotEqual(store1.collection_name, store2.collection_name)

        metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)
        chunks1 = [Chunk(text="Session 1 content", metadata=metadata)]
        embeddings1 = [[0.1] * 384]
        store1.add(chunks1, embeddings1)

        chunks2 = [Chunk(text="Session 2 content", metadata=metadata)]
        embeddings2 = [[0.9] * 384]
        store2.add(chunks2, embeddings2)

        # Search in store1 should not find store2's content
        results1 = store1.search([0.1] * 384, k=5)
        self.assertEqual(len(results1), 1)
        self.assertEqual(results1[0].chunk.text, "Session 1 content")

        # Search in store2 should not find store1's content
        results2 = store2.search([0.9] * 384, k=5)
        self.assertEqual(len(results2), 1)
        self.assertEqual(results2[0].chunk.text, "Session 2 content")


if __name__ == "__main__":
    unittest.main()