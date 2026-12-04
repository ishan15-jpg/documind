"""Embedding service.

Generates vector embeddings for text chunks and queries using a local
sentence-transformers model (BGE-small-en-v1.5, 384 dimensions). The model
name is configurable via the ``EMBEDDING_MODEL`` environment variable and is
cached under ``~/.cache/huggingface`` by the sentence-transformers library.

If the model cannot be downloaded or loaded, a deterministic hash-based
fallback embedder is returned so the rest of the pipeline keeps working.
"""

from __future__ import annotations

import hashlib
import os
from typing import List, Protocol, runtime_checkable

from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


@runtime_checkable
class Embedder(Protocol):
    """Protocol for text embedding services."""

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts."""
        ...

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query text."""
        ...


class SentenceTransformerEmbedder:
    """sentence-transformers backed embedder with a lazily loaded model."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, query: str) -> List[float]:
        return self.embed([query])[0]


class FallbackEmbedder:
    """Deterministic hash-based fallback when the model cannot be downloaded."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def _vector(self, text: str) -> List[float]:
        vec = []
        for i in range(self.dim):
            digest = hashlib.sha256(f"{text}\x00{i}".encode("utf-8")).digest()
            vec.append((digest[0] / 255.0) * 2 - 1)
        return vec

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, query: str) -> List[float]:
        return self._vector(query)


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    """Return a cached embedder, falling back to a stub on load failure."""
    global _embedder
    if _embedder is None:
        try:
            candidate = SentenceTransformerEmbedder()
            _ = candidate.model  # force load so failures surface here
            _embedder = candidate
        except Exception:
            _embedder = FallbackEmbedder()
    return _embedder
