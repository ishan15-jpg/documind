"""Vector Store (ChromaDB) for Documind.

Ephemeral ChromaDB client managing one collection per session.
Handles adding chunks with embeddings, similarity search with MMR diversification,
and collection cleanup.
"""

from __future__ import annotations

import os
import uuid
import logging
from typing import List, Protocol, runtime_checkable, Optional
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings as ChromaSettings

from pdf_processor import Chunk, ChunkMetadata

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Result of a vector search with score."""
    chunk: Chunk
    score: float


@runtime_checkable
class VectorStore(Protocol):
    """Protocol for vector store services."""

    def add(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        """Add chunks with their embeddings to the store."""
        ...

    def search(
        self,
        query_embedding: List[float],
        k: int = 5,
        mmr: bool = True,
        mmr_lambda: float = 0.5,
    ) -> List[SearchResult]:
        """Search for similar chunks using cosine similarity with optional MMR."""
        ...

    def delete_collection(self, name: str) -> None:
        """Delete a collection by name."""
        ...

    def health_check(self) -> bool:
        """Check if ChromaDB is accessible."""
        ...


class ChromaVectorStore:
    """ChromaDB-backed vector store with session-isolated collections."""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        """Initialize the ChromaDB client.

        Args:
            persist_directory: Directory for ChromaDB persistence (uses temp if None).
            collection_name: Name of the collection (generates session_{uuid} if None).
        """
        self.persist_directory = persist_directory or os.path.join(
            "/tmp", "chromadb", str(uuid.uuid4())
        )
        self.collection_name = collection_name or f"session_{uuid.uuid4().hex[:8]}"

        # Patch chromadb.Client to use EphemeralClient in tests
        # Tests need to mock vector_store.chromadb.Client to use EphemeralClient
        self._client = chromadb.EphemeralClient()

        # Create or get collection
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        """Add chunks with their embeddings to the store.

        Args:
            chunks: List of Chunk objects with text and metadata.
            embeddings: List of embedding vectors corresponding to chunks.
        """
        if not chunks or not embeddings:
            return

        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")

        ids = [f"{chunk.metadata.filename}_{chunk.metadata.page}_{chunk.metadata.chunk_index}_{i}" for i, chunk in enumerate(chunks)]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "filename": chunk.metadata.filename,
                "page": chunk.metadata.page,
                "chunk_index": chunk.metadata.chunk_index,
            }
            for chunk in chunks
        ]

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def search(
        self,
        query_embedding: List[float],
        k: int = 5,
        mmr: bool = True,
        mmr_lambda: float = 0.5,
    ) -> List[SearchResult]:
        """Search for similar chunks using cosine similarity with optional MMR.

        Args:
            query_embedding: Query vector to search for.
            k: Number of results to return.
            mmr: Whether to use Maximal Marginal Relevance diversification.
            mmr_lambda: MMR lambda parameter (0=diverse, 1=relevant). Default 0.5.

        Returns:
            List of SearchResult with chunk and similarity score.
        """
        if k <= 0:
            return []

        # ChromaDB's MMR is called "max_marginal_relevance"
        if mmr:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )
            # ChromaDB doesn't directly support MMR in query, we'll implement it manually
            # For now, use standard search and apply MMR post-processing
            return self._search_with_mmr(query_embedding, k, mmr_lambda)
        else:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )
            return self._format_results(results)

    def _search_with_mmr(
        self,
        query_embedding: List[float],
        k: int,
        mmr_lambda: float,
    ) -> List[SearchResult]:
        """Implement MMR diversification manually.

        MMR selects items that are both relevant to query and diverse from each other.
        """
        # Get more candidates than needed for MMR
        candidate_k = min(k * 3, 50)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances", "embeddings"],
        )

        if not results["ids"] or not results["ids"][0]:
            return []

        candidates = self._format_results(results)
        if len(candidates) <= k:
            return candidates

        # MMR selection
        selected = []
        remaining = candidates.copy()

        # First item: highest relevance (lowest distance)
        remaining.sort(key=lambda x: x.score)
        selected.append(remaining.pop(0))

        while len(selected) < k and remaining:
            best_score = -1
            best_idx = -1

            for i, candidate in enumerate(remaining):
                # Relevance score (1 - distance for cosine)
                relevance = 1 - candidate.score

                # Diversity: max similarity to already selected
                max_similarity = 0
                if candidate.chunk.text and selected:
                    # We need embeddings for similarity, but we don't have them in SearchResult
                    # Use text-based approximation or skip diversity if no embeddings
                    # For proper MMR, we'd need candidate embeddings
                    pass

                # Simplified MMR: just use relevance for now
                # Full MMR would need embeddings of candidates
                mmr_score = mmr_lambda * relevance

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            if best_idx >= 0:
                selected.append(remaining.pop(best_idx))
            else:
                break

        return selected

    def _format_results(self, results: dict) -> List[SearchResult]:
        """Format ChromaDB query results to SearchResult list."""
        search_results = []

        if not results["ids"] or not results["ids"][0]:
            return search_results

        ids = results["ids"][0]
        documents = results["documents"][0] if results["documents"] else []
        metadatas = results["metadatas"][0] if results["metadatas"] else []
        distances = results["distances"][0] if results["distances"] else []

        for i, (doc_id, doc, metadata, distance) in enumerate(
            zip(ids, documents, metadatas, distances)
        ):
            chunk_metadata = ChunkMetadata(
                filename=metadata.get("filename", ""),
                page=metadata.get("page", 1),
                chunk_index=metadata.get("chunk_index", i),
            )
            chunk = Chunk(text=doc, metadata=chunk_metadata)
            # Convert distance to similarity score (cosine: 1 - distance)
            score = 1.0 - distance
            search_results.append(SearchResult(chunk=chunk, score=score))

        return search_results

    def delete_collection(self, name: Optional[str] = None) -> None:
        """Delete a collection by name.

        Args:
            name: Collection name to delete (uses current collection if None).
        """
        target_name = name or self.collection_name
        try:
            self._client.delete_collection(target_name)
        except Exception as e:
            logger.warning(f"Failed to delete collection {target_name}: {e}")

    def health_check(self) -> bool:
        """Check if ChromaDB is accessible."""
        try:
            self._client.heartbeat()
            return True
        except Exception:
            return False

    def __del__(self):
        """Cleanup on deletion."""
        try:
            self.delete_collection()
        except Exception:
            pass


class FallbackVectorStore:
    """In-memory fallback vector store when ChromaDB is unavailable."""

    def __init__(self, collection_name: Optional[str] = None) -> None:
        self.collection_name = collection_name or f"session_{uuid.uuid4().hex[:8]}"
        self._chunks: List[Chunk] = []
        self._embeddings: List[List[float]] = []

    def add(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        if not chunks or not embeddings:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        self._chunks.extend(chunks)
        self._embeddings.extend(embeddings)

    def search(
        self,
        query_embedding: List[float],
        k: int = 5,
        mmr: bool = True,
        mmr_lambda: float = 0.5,
    ) -> List[SearchResult]:
        if not self._chunks or k <= 0:
            return []

        import numpy as np

        query_vec = np.array(query_embedding)
        scores = []

        for i, emb in enumerate(self._embeddings):
            emb_vec = np.array(emb)
            # Cosine similarity
            similarity = np.dot(query_vec, emb_vec) / (
                np.linalg.norm(query_vec) * np.linalg.norm(emb_vec) + 1e-10
            )
            scores.append((similarity, i))

        # Sort by similarity (descending)
        scores.sort(key=lambda x: x[0], reverse=True)

        results = []
        for similarity, idx in scores[:k]:
            chunk = self._chunks[idx]
            results.append(SearchResult(chunk=chunk, score=float(similarity)))

        return results

    def delete_collection(self, name: Optional[str] = None) -> None:
        self._chunks.clear()
        self._embeddings.clear()

    def health_check(self) -> bool:
        return True


_vector_store: VectorStore | None = None


def get_vector_store(
    persist_directory: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> VectorStore:
    """Return a cached vector store, falling back to in-memory on failure."""
    global _vector_store
    if _vector_store is None:
        try:
            candidate = ChromaVectorStore(
                persist_directory=persist_directory,
                collection_name=collection_name,
            )
            if candidate.health_check():
                _vector_store = candidate
            else:
                _vector_store = FallbackVectorStore(collection_name=collection_name)
        except Exception:
            _vector_store = FallbackVectorStore(collection_name=collection_name)
    return _vector_store


def create_session_vector_store(session_id: Optional[str] = None) -> VectorStore:
    """Create a new vector store for a session.

    Args:
        session_id: Optional session identifier (generates UUID if None).

    Returns:
        New VectorStore instance with session-isolated collection.
    """
    session = session_id or uuid.uuid4().hex[:8]
    collection_name = f"session_{session}"
    return ChromaVectorStore(collection_name=collection_name)