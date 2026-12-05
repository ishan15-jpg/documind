"""Chat Orchestrator for Documind.

Composes retriever → context builder → LLM client into a complete RAG chat flow.
Emits SSE events: ``chunk``, ``citations``, ``done``, ``error``.

Session-scoped: each session uses its own ChromaDB collection
(``session_{session_id}``).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional, Protocol, runtime_checkable

from context_builder import ContextBuilder, PromptContext, get_context_builder
from llm_client import LLMClient, get_llm_client
from retriever import Retriever, get_retriever
from vector_store import create_session_vector_store

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about a PDF document. "
    "Answer ONLY using the provided context. Do not hallucinate or invent facts. "
    "When you use information from the context, cite the source using the "
    "citation markers provided (e.g. [source: filename p.X]). "
    "If the answer cannot be determined from the context, say so."
)

DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")


@dataclass
class ChatEvent:
    """A single SSE event emitted by the orchestrator."""

    type: str  # "chunk" | "citations" | "done" | "error"
    content: str = ""
    sources: List[dict] | None = None
    message: str = ""

    def to_sse(self) -> str:
        """Serialize the event to an SSE data line."""
        payload: dict = {"type": self.type}
        if self.content:
            payload["content"] = self.content
        if self.sources is not None:
            payload["sources"] = self.sources
        if self.message:
            payload["message"] = self.message
        import json as _json

        return f"data: {_json.dumps(payload)}\n\n"


@runtime_checkable
class ChatOrchestrator(Protocol):
    """Protocol for the RAG chat flow."""

    async def chat(
        self, session_id: str, user_message: str
    ) -> AsyncIterator[ChatEvent]:
        """Run the full RAG flow for a session and user message."""
        ...


class SimpleChatOrchestrator:
    """Default implementation of :class:`ChatOrchestrator`.

    Flow:
      1. Retrieve relevant chunks for the query from the session's vector store.
      2. Build a token-budgeted context with citation markers.
      3. Stream the LLM response, emitting ``chunk`` events per token.
      4. Emit ``citations`` then ``done``.
      5. On any error, emit ``error``.
    """

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        context_builder: Optional[ContextBuilder] = None,
        llm_client: Optional[LLMClient] = None,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.retriever = retriever or get_retriever()
        self.context_builder = context_builder or get_context_builder()
        self.llm_client = llm_client or get_llm_client()
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.model = model or DEFAULT_MODEL

    async def chat(
        self, session_id: str, user_message: str
    ) -> AsyncIterator[ChatEvent]:
        """Run the full RAG flow for a session and user message."""
        if not session_id or not session_id.strip():
            yield ChatEvent(type="error", message="session_id is required")
            return
        if not user_message or not user_message.strip():
            yield ChatEvent(type="error", message="user_message is required")
            return

        # 1. Retrieve chunks for the session
        try:
            chunks = self.retriever.retrieve(user_message)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Retrieval failed for session %s", session_id)
            yield ChatEvent(type="error", message=f"retrieval failed: {exc}")
            return

        if not chunks:
            yield ChatEvent(type="citations", sources=[])
            yield ChatEvent(
                type="chunk",
                content="I couldn't find any relevant content in the document to answer your question.",
            )
            yield ChatEvent(type="done")
            return

        # 2. Build context with citations
        context: PromptContext = self.context_builder.build(chunks)
        citations = [
            {
                "filename": c.filename,
                "page": c.page,
                "snippet": c.snippet,
            }
            for c in context.citations
        ]
        yield ChatEvent(type="citations", sources=citations)

        # 3. Stream the LLM response
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Context:\n{context.context}\n\nQuestion: {user_message}"},
        ]

        try:
            async for token in self.llm_client.stream_chat(messages, model=self.model):
                if token:
                    yield ChatEvent(type="chunk", content=token)
        except Exception as exc:  # noqa: BLE001
            logger.exception("LLM streaming failed for session %s", session_id)
            yield ChatEvent(type="error", message=f"LLM streaming failed: {exc}")
            return

        yield ChatEvent(type="done")


_orchestrator: ChatOrchestrator | None = None


def get_chat_orchestrator() -> ChatOrchestrator:
    """Return a cached chat orchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = SimpleChatOrchestrator()
    return _orchestrator
