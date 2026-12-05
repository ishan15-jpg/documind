"""Context Builder for Documind.

Assembles retrieved chunks into a token-budgeted prompt context with citation
markers ``[source: filename p.X]``. Prioritizes higher-score chunks and truncates
lowest-score chunks first when the token budget is exceeded.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import List, Protocol, runtime_checkable

from retriever import RetrievedChunk

logger = logging.getLogger(__name__)

try:  # tiktoken is optional; fall back to a character-based estimate
    import tiktoken

    _ENCODER = tiktoken.get_encoding("cl100k_base")


    def count_tokens(text: str) -> int:
        return len(_ENCODER.encode(text))

except Exception:  # pragma: no cover - fallback path
    def count_tokens(text: str) -> int:
        # Conservative estimate: ~4 characters per token
        return max(1, math.ceil(len(text) / 4))


DEFAULT_TOKEN_BUDGET = 3000


@dataclass
class Citation:
    """A reference to a source chunk used in the context."""

    filename: str
    page: int
    snippet: str


@dataclass
class PromptContext:
    """The assembled prompt context for the LLM.

    Attributes:
        context: Formatted context string with citation markers.
        citations: List of citations referenced in the context.
        total_tokens: Estimated token count of the context string.
    """

    context: str
    citations: List[Citation]
    total_tokens: int


@runtime_checkable
class ContextBuilder(Protocol):
    """Protocol for context assembly services."""

    def build(self, chunks: List[RetrievedChunk], token_budget: int = DEFAULT_TOKEN_BUDGET) -> PromptContext:
        """Build a token-budgeted context from retrieved chunks."""
        ...


class SimpleContextBuilder:
    """Default implementation of :class:`ContextBuilder`.

    Orders chunks by relevance score (highest first), prepends each with a
    citation marker, and truncates lowest-score chunks first until the total
    token count fits within ``token_budget``.
    """

    def __init__(self, token_budget: int = DEFAULT_TOKEN_BUDGET) -> None:
        self.token_budget = token_budget

    def build(
        self, chunks: List[RetrievedChunk], token_budget: int | None = None
    ) -> PromptContext:
        """Build a token-budgeted context from retrieved chunks.

        Args:
            chunks: Retrieved chunks ordered by relevance.
            token_budget: Maximum tokens for the context (uses configured
                default if None).

        Returns:
            A :class:`PromptContext` containing the formatted context string,
            citation list, and estimated token count.
        """
        budget = token_budget if token_budget is not None else self.token_budget
        if budget < 1:
            budget = 1

        ordered = sorted(chunks, key=lambda c: c.score, reverse=True)

        included: List[RetrievedChunk] = []
        citations: List[Citation] = []
        parts: List[str] = []
        total_tokens = 0

        for chunk in ordered:
            snippet = chunk.text[:80]
            citation = Citation(
                filename=chunk.metadata.filename,
                page=chunk.metadata.page,
                snippet=snippet,
            )
            block = f"[source: {chunk.metadata.filename} p.{chunk.metadata.page}]\n{chunk.text}\n\n"
            block_tokens = count_tokens(block)

            if total_tokens + block_tokens > budget:
                # Truncate lowest-score chunks first; stop when budget exhausted.
                break

            included.append(chunk)
            citations.append(citation)
            parts.append(block)
            total_tokens += block_tokens

        context = "".join(parts).strip()
        if context:
            total_tokens = count_tokens(context)

        if not included and chunks:
            logger.warning(
                "Context truncated: even the top-scoring chunk exceeds the token "
                "budget of %d tokens.", budget
            )

        return PromptContext(context=context, citations=citations, total_tokens=total_tokens)


_builder: ContextBuilder | None = None


def get_context_builder() -> ContextBuilder:
    """Return a cached context builder instance."""
    global _builder
    if _builder is None:
        _builder = SimpleContextBuilder()
    return _builder
