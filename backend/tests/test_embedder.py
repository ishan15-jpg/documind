"""Tests for the embedder module (issue #3: Embedding Service)."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import embedder as embedder_mod
from embedder import EMBEDDING_DIM, FallbackEmbedder, SentenceTransformerEmbedder


def reset_embedder_cache():
    embedder_mod._embedder = None


class EmbedderTests(unittest.TestCase):
    def setUp(self):
        reset_embedder_cache()

    def test_embedder_protocol_methods_exist(self):
        embedder = get_embedder_safe()
        self.assertTrue(hasattr(embedder, "embed"))
        self.assertTrue(hasattr(embedder, "embed_query"))

    def test_output_dimension(self):
        embedder = get_embedder_safe()
        result = embedder.embed(["test"])
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]), EMBEDDING_DIM)

    def test_batch_consistency(self):
        embedder = get_embedder_safe()
        texts = ["hello world", "foo bar"]
        result1 = embedder.embed(texts)
        result2 = embedder.embed(texts)
        for a, b in zip(result1, result2):
            np.testing.assert_array_almost_equal(a, b)

    def test_model_loading_success(self):
        fake_model = MagicMock()
        fake_model.encode.return_value = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
        with patch("embedder.SentenceTransformer", return_value=fake_model) as mock_st:
            embedder = SentenceTransformerEmbedder()
            _ = embedder.model  # force load
            mock_st.assert_called_once_with("BAAI/bge-small-en-v1.5")

    def test_model_name_from_env(self):
        with patch.dict("os.environ", {"EMBEDDING_MODEL": "BAAI/bge-m3"}):
            embedder = SentenceTransformerEmbedder()
            self.assertEqual(embedder.model_name, "BAAI/bge-m3")

    def test_fallback_on_model_failure(self):
        with patch("embedder.SentenceTransformer", side_effect=OSError("download failed")):
            embedder = get_embedder_safe()
            self.assertIsInstance(embedder, FallbackEmbedder)
            result = embedder.embed(["test"])
            self.assertEqual(len(result), 1)
            self.assertEqual(len(result[0]), EMBEDDING_DIM)

    def test_fallback_is_deterministic(self):
        fallback = FallbackEmbedder()
        self.assertEqual(fallback._vector("text"), fallback._vector("text"))

    def test_fallback_differs_by_text(self):
        fallback = FallbackEmbedder()
        self.assertNotEqual(fallback._vector("text1"), fallback._vector("text2"))


def get_embedder_safe():
    embedder = get_embedder()
    return embedder


def get_embedder():
    embedder = embedder_mod.get_embedder()
    return embedder


if __name__ == "__main__":
    unittest.main()