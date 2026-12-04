# ADR 001: Technology Stack Selection

## Status
Accepted

## Context
We need to choose the technology stack for a RAG-based PDF chat application that runs locally during development with no external API dependencies.

## Decision

| Layer | Choice | Rationale |
|-------|--------|-----------|
| Frontend | React + TypeScript (Vite) | Rich ecosystem, component libraries, type safety |
| Backend | FastAPI + Python 3.11+ | Best ML/RAG library support, native async, OpenAPI docs |
| LLM | Ollama (Llama 3.1 8B) | Local, private, free, good quality/size balance |
| Embeddings | BGE-small-en-v1.5 (sentence-transformers) | Local, 384 dims, better quality than MiniLM, fast on CPU |
| Vector DB | ChromaDB (ephemeral) | Zero-setup, Python-native, in-memory/temp dir for stateless sessions |
| PDF Text | PyMuPDF (fitz) | Fast, reliable text extraction |
| PDF Tables | pdfplumber | Extracts tables as Markdown, preserves structure |
| Streaming | Server-Sent Events (SSE) | Simple, bidirectional not needed, works with FastAPI/Ollama |

## Consequences

**Positive:**
- Fully local development — no API keys, no network calls to external providers
- Strong Python ML ecosystem (LangChain, LlamaIndex, sentence-transformers)
- Type safety across frontend/backend with TypeScript + Pydantic
- Easy to swap components (embedding model, LLM, chunking strategy)

**Negative:**
- Requires Ollama installed and model pulled (~4.7 GB)
- Python backend + React frontend = two runtimes
- ChromaDB ephemeral means no persistence across restarts (intentional for MVP)

## Alternatives Considered
- **Next.js API Routes** — Would unify runtime but weaker ML ecosystem
- **OpenAI API** — Simpler but requires API key, costs money, not private
- **Pinecone/Weaviate** — Managed services, overkill for local dev
- **WebSocket** — Overkill for unidirectional streaming