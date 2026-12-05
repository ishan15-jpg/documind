"""Retriever Service for Documind.

Composes the embedding service and vector store to retrieve relevant
chunks for a user query. Applies MMR diversification and returns chunks
with scores and metadata.

If the embedder or vector store cannot be initialized, deterministic
fallback implementations are used so the rest of the pipeline keeps working.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Protocol, runtime_checkable, Optional

from embedder import Embedder, get_embedder
from vector_store import VectorStore, SearchResult, get_vector_store
from pdf_processor import Chunk, ChunkMetadata

DEFAULT_TOP_K = 6
DEFAULT_MMR_ENABLED = True


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass
class RetrievedChunk:
    """A retrieved chunk with its text, metadata and similarity score."""

    text: str
    metadata: ChunkMetadata
    score: float


@runtime_checkable
class Retriever(Protocol):
    """Protocol for retrieval services."""

    def retrieve(self, query: str, k: int = 6) -> List[RetrievedChunk]:
        """Retrieve relevant chunks for a query."""
        ...


class RetrieverService:
    """Composes an embedder and vector store to retrieve scored chunks.

    Flow: embed the query, search the vector store (with optional MMR
    diversification), apply score thresholding and metadata filtering,
    then return the scored chunks.
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[VectorStore] = None,
        top_k: Optional[int] = None,
        mmr_enabled: Optional[bool] = None,
        score_threshold: Optional[float] = None,
        metadata_filter: Optional[dict] = None,
    ) -> None:
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or get_vector_store()
        self.top_k = top_k if top_k is not None else _env_int("TOP_K", DEFAULT_TOP_K)
        self.mmr_enabled = (
            mmr_enabled if mmr_enabled is not None else _env_bool("MMR_ENABLED", DEFAULT_MMR_ENABLED)
        )
        self.score_threshold = score_threshold
        self.metadata_filter = metadata_filter or {}

    def retrieve(self, query: str, k: Optional[int] = 6) -> List[RetrievedChunk]:
        """Retrieve relevant chunks for a query.

        Args:
            query: User query text.
            k: Number of chunks to return (defaults to TOP_K).

        Returns:
            List of RetrievedChunk sorted by similarity score.
        """
        if not query or not query.strip():
            return []

        k = self.top_k if k is None else k
        if k <= 0:
            return []

        query_embedding = self.embedder.embed_query(query)
        results = self.vector_store.search(
            query_embedding, k=k, mmr=self.mmr_enabled
        )

        results = self._apply_threshold(results)
        results = self._apply_metadata_filter(results)

        return [
            RetrievedChunk(
                text=result.chunk.text,
                metadata=result.chunk.metadata,
                score=result.score,
            )
            for result in results
        ]

    def _apply_threshold(self, results: List[SearchResult]) -> List[SearchResult]:
        if self.score_threshold is None:
            return results
        return [r for r in results if r.score >= self.score_threshold]

    def _matches_metadata(self, metadata: ChunkMetadata) -> bool:
        if not self.metadata_filter:
            return True
        for key, value in self.metadata_filter.items():
            if getattr(metadata, key, None) != value:
                return False
        return True

    def _apply_metadata_filter(self, results: List[SearchResult]) -> List[SearchResult]:
        if not self.metadata_filter:
            return results
        return [r for r in results if self._matches_metadata(r.chunk.metadata)]


_retriever: RetrieverService | None = None


def get_retriever() -> RetrieverService:
    """Return a cached retriever, composing the cached embedder and vector store."""
    global _retriever
    if _retriever is None:
        _retriever = RetrieverService()
    return _retriever
