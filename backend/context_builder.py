"""Context Builder for Documind.

Assembles retrieved chunks into a token-budgeted prompt context.
"""
from __future__ import annotations

import logging
import tiktoken
from dataclasses import dataclass
from typing import List

from retriever import RetrievedChunk
from pdf_processor import ChunkMetadata

logger = logging.getLogger(__name__)

@dataclass
class PromptContext:
    """The assembled context for the LLM prompt."""
    text: str
    citations: List[str]
    total_tokens: int

class ContextBuilder:
    def __init__(self, model_name: str = "cl100k_base"):
        self.encoder = tiktoken.get_encoding(model_name)

    def build(self, chunks: List[RetrievedChunk], token_budget: int) -> PromptContext:
        """Assembles chunks into context, truncating to fit token_budget."""
        # Sort chunks by score descending
        sorted_chunks = sorted(chunks, key=lambda c: c.score, reverse=True)

        assembled_text = ""
        citations = []
        token_count = 0
        truncated = False

        for chunk in sorted_chunks:
            # Format: [source: filename p.X] chunk_text
            citation = f"[source: {chunk.metadata.filename} p.{chunk.metadata.page}]"
            formatted_chunk = f"{citation}\n{chunk.text}\n\n"

            chunk_tokens = self.encoder.encode(formatted_chunk)

            if token_count + len(chunk_tokens) > token_budget:
                truncated = True
                break

            assembled_text += formatted_chunk
            citations.append(citation)
            token_count += len(chunk_tokens)

        if truncated:
            logger.warning(f"Context truncated: exceeded budget of {token_budget} tokens")

        return PromptContext(
            text=assembled_text.strip(),
            citations=citations,
            total_tokens=token_count
        )
