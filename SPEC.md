# DocuMind RAG Application - Specification

## Problem Statement

Users want to upload a PDF document and ask questions about its content, receiving accurate answers grounded in the document. The solution must run locally during development with no external API dependencies (using Ollama for LLM and local embeddings), be stateless (single PDF per session, auto-cleanup), and provide streaming responses for good UX.

## Solution

A web-based RAG (Retrieval-Augmented Generation) application with:
- **Frontend**: React + TypeScript (Vite), single chat page with file upload
- **Backend**: FastAPI + Python, async PDF processing with BackgroundTasks
- **LLM**: Ollama running Llama 3.1 8B locally
- **Embeddings**: BGE-small-en-v1.5 (local, 384 dimensions)
- **Vector Store**: ChromaDB (ephemeral, in-memory/temp directory)
- **PDF Processing**: PyMuPDF for text + pdfplumber for tables (converted to Markdown)
- **Chunking**: Fixed-size 1000 characters with 200 character overlap
- **Retrieval**: Vector similarity + MMR (Max Marginal Relevance), top-6 chunks
- **Context Assembly**: Token-budgeted (~3000 tokens) with citation markers
- **Streaming**: Server-Sent Events (SSE) from Ollama → FastAPI → React
- **Session**: Stateless, single PDF, auto-cleanup on session end

## User Stories

1. As a user, I want to upload a PDF file, so that I can ask questions about its content
2. As a user, I want to see the upload progress, so that I know the document is being processed
3. As a user, I want to ask a question in natural language, so that I get an answer without learning query syntax
4. As a user, I want to see the answer stream in real-time, so that I don't wait for the full response
5. As a user, I want citations in the answer linking to source pages, so that I can verify the information
6. As a user, I want tables in the PDF to be searchable, so that I can ask about tabular data
7. As a user, I want the application to work offline (after model download), so that my data stays private
8. As a user, I want to start a new session with a different PDF, so that I can analyze multiple documents sequentially
9. As a user, I want the session to clean up automatically, so that no data persists between sessions
10. As a developer, I want a golden QA set to evaluate retrieval quality, so that I can measure improvements
11. As a developer, I want to swap chunking strategies easily, so that I can experiment with different approaches
12. As a developer, I want to swap embedding models easily, so that I can compare quality/speed tradeoffs

## Implementation Decisions

### Architecture Seams

1. **PDF Processing Service** - Interface: `process_pdf(file_bytes) -> List[Chunk]` where Chunk = {text, metadata, page_num}
   - Implementation: PyMuPDF for text extraction, pdfplumber for table extraction (Markdown)
   - Chunking strategy pluggable via protocol (fixed-size default)

2. **Embedding Service** - Interface: `embed(texts: List[str]) -> List[List[float]]`
   - Implementation: sentence-transformers with BGE-small-en-v1.5
   - Model swappable via config

3. **Vector Store** - Interface: `add(chunks), search(query_embedding, k=6, mmr=True) -> List[Chunk]`
   - Implementation: ChromaDB with ephemeral client
   - Collection per session (auto-cleanup)

4. **Retriever Service** - Interface: `retrieve(query: str, k: int) -> List[RetrievedChunk]`
   - Composes: Embedding Service → Vector Store → MMR diversification
   - Returns chunks with scores and metadata

5. **Context Builder** - Interface: `build_context(chunks, token_budget=3000) -> PromptContext`
   - Token-budgeted assembly with citation markers `[source: filename p.X]`
   - Prioritizes higher-score chunks

6. **LLM Client** - Interface: `stream_chat(messages, model="llama3.1:8b") -> AsyncIterator[str]`
   - Implementation: Ollama HTTP client with SSE streaming
   - Model configurable

7. **Chat Orchestrator** - Interface: `chat(session_id, user_message) -> AsyncIterator[ChatEvent]`
   - Composes: Retriever → Context Builder → LLM Client
   - Emits events: `chunk`, `citations`, `done`, `error`

### API Contract

```
POST /api/upload
  Request: multipart/form-data with "file" (PDF)
  Response: { session_id: string, filename: string, chunk_count: int, status: "ready" }
  Side effect: BackgroundTask processes PDF → embeddings → ChromaDB

POST /api/chat
  Request: { session_id: string, message: string }
  Response: SSE stream of events:
    - { type: "chunk", content: string }
    - { type: "citations", sources: [{filename, page, snippet}] }
    - { type: "done" }
    - { type: "error", message: string }

DELETE /api/session/{session_id}
  Response: { success: true }
  Side effect: Deletes ChromaDB collection
```

### Frontend Components

1. **FileUpload** - Drag-and-drop PDF upload, shows processing state, emits session_id on success
2. **ChatInterface** - Message list, input box, connects to SSE endpoint
3. **MessageBubble** - Renders user/assistant messages with citation links
4. **useChat Hook** - Manages SSE connection, message state, session lifecycle

### Configuration (Environment Variables)

```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=6
MMR_ENABLED=true
CONTEXT_TOKEN_BUDGET=3000
SESSION_TTL_SECONDS=3600
CHROMA_PERSIST_DIR=/tmp/chromadb
```

### Data Models

```typescript
// Frontend types
interface Chunk {
  text: string;
  metadata: {
    filename: string;
    page: number;
    chunk_index: number;
  };
}

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
}

interface Citation {
  filename: string;
  page: number;
  snippet: string;
}

interface UploadResponse {
  session_id: string;
  filename: string;
  chunk_count: number;
  status: "ready";
}
```

## Testing Decisions

### Unit Tests (Backend)
- **PDF Processor**: Test text extraction, table→Markdown conversion, chunking with various sizes
- **Embedding Service**: Test output dimensions, batch processing, model loading
- **Vector Store**: Test add/search/delete, MMR diversification, collection isolation
- **Retriever**: Test score thresholding, MMR behavior, metadata filtering
- **Context Builder**: Test token budgeting, citation formatting, chunk prioritization
- **LLM Client**: Test streaming parsing, error handling, model parameter passing

### Integration Tests (Backend)
- **Full RAG Pipeline**: Upload → Chat → Verify citations present
- **Session Lifecycle**: Upload → Chat → Delete → Verify cleanup
- **Concurrent Sessions**: Multiple uploads, isolated vector stores

### Evaluation (Golden QA Set)
- **Location**: `backend/eval/golden_qa.jsonl`
- **Format**: `{question, answer, source_pages[]}`
- **Metrics**: Recall@k, MRR, citation accuracy
- **Run**: `pytest backend/tests/test_retrieval.py --eval`

### Frontend Tests
- **Component Tests**: FileUpload (drag/drop, validation), ChatInterface (SSE handling), MessageBubble (citation rendering)
- **E2E Test**: Upload PDF → Ask question → Verify streaming response with citations

## Out of Scope

- User authentication / multi-tenancy
- Persistent chat history across sessions
- Multiple PDFs per session
- Image/OCR processing (Phase 2)
- Query rewriting / HyDE / reranking (Phase 2)
- Multi-modal embeddings (ColPali, etc.)
- Production deployment (Docker Compose for local only)
- Admin dashboard / analytics
- Document management UI (list, rename, tag)
- Export chat / citations

## Further Notes

### Phase 2 Enhancements (Not in MVP)
- Query rewriting with chat history
- Cross-encoder reranking (bge-reranker-base)
- Semantic chunking option
- OCR for scanned PDFs (surya/Tesseract)
- Multi-document sessions
- Persistent chat history with SQLite

### Development Setup
```bash
# Start Ollama
ollama serve
ollama pull llama3.1:8b

# Backend
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload

# Frontend
cd frontend
npm install
npm run dev
```

### Key Dependencies
- **Backend**: fastapi, uvicorn, chromadb, sentence-transformers, pymupdf, pdfplumber, ollama (python client), tiktoken
- **Frontend**: react, typescript, vite, @tanstack/react-query (optional), tailwindcss (optional)

### Risks & Mitigations
| Risk | Mitigation |
|------|------------|
| Ollama not installed | Document prerequisite, health check endpoint |
| Large PDFs timeout | BackgroundTasks, chunked processing, progress polling |
| Embedding model download fails | Cache in `~/.cache/huggingface`, fallback to smaller model |
| ChromaDB persistence issues | Use ephemeral client, explicit cleanup |
| Token budget exceeded | Truncate lowest-score chunks first, warn in logs |