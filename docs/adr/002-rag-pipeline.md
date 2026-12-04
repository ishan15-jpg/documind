# ADR 002: RAG Pipeline Architecture

## Status
Accepted

## Context
We need to define the retrieval-augmented generation pipeline: how PDFs are processed, how queries are answered, and the interfaces between components.

## Decision

### Pipeline Stages

```
Upload → Extract → Chunk → Embed → Store
                    ↓
Query → Embed → Retrieve → Build Context → LLM → Stream
```

### Component Interfaces (Protocols)

```python
# PDF Processing
class PDFProcessor(Protocol):
    def process(self, file_bytes: bytes) -> list[Chunk]: ...

# Chunking Strategy (pluggable)
class Chunker(Protocol):
    def chunk(self, text: str, metadata: ChunkMetadata) -> list[Chunk]: ...

# Embeddings
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, query: str) -> list[float]: ...

# Vector Store
class VectorStore(Protocol):
    def add(self, chunks: list[Chunk]) -> None: ...
    def search(self, query_embedding: list[float], k: int, mmr: bool) -> list[RetrievedChunk]: ...
    def delete_collection(self, collection_name: str) -> None: ...

# Retriever (composes embedder + vector store)
class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 6) -> list[RetrievedChunk]: ...

# Context Builder
class ContextBuilder(Protocol):
    def build(self, chunks: list[RetrievedChunk], token_budget: int) -> PromptContext: ...

# LLM Client
class LLMClient(Protocol):
    async def stream_chat(self, messages: list[Message], model: str) -> AsyncIterator[str]: ...
```

### Configuration (MVP Defaults)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Chunk size | 1000 chars | Fixed-size with overlap |
| Chunk overlap | 200 chars | Preserves context across chunks |
| Top-K retrieval | 6 | Balance recall/precision |
| MMR enabled | true | Diversifies results |
| Similarity threshold | none | Return top-K always |
| Context token budget | ~3000 tokens | Leaves room for query + response |
| Embedding model | BGE-small-en-v1.5 | 384 dimensions |
| LLM model | llama3.1:8b | Via Ollama |

### Session Model

- **Stateless**: One PDF per session
- **Ephemeral**: ChromaDB collection per session, auto-deleted on session end
- **No persistence**: No chat history, no document registry
- **TTL**: 1 hour default, cleanup on explicit delete or expiry

## Consequences

**Positive:**
- Clean separation of concerns — each component swappable
- Protocols enable testing with fakes/mocks
- Stateless = simple, no migration, no multi-tenancy complexity
- MMR improves diversity without extra infrastructure

**Negative:**
- No cross-session learning or history
- Re-processing PDF if user reloads page
- Fixed chunking may not suit all document types (pluggable for Phase 2)

## Alternatives Considered
- **LangChain/LlamaIndex** — Adds abstraction layer, hides internals, heavier
- **Semantic chunking** — Better quality but needs embeddings during ingestion (circular for MVP)
- **Hybrid search (BM25 + vector)** — Better for exact terms, adds complexity
- **Reranking** — Quality boost but adds latency (Phase 2)