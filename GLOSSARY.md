# DocuMind Glossary

## Core Domain Terms

| Term | Definition |
|------|------------|
| **Session** | A single interaction context: one uploaded PDF, its vector index, and a chat conversation. Stateless and ephemeral. |
| **Chunk** | A segment of text extracted from a PDF, with metadata (page number, chunk index, source filename). The atomic unit of retrieval. |
| **Embedding** | A dense vector representation of text (384 dimensions for BGE-small-en-v1.5) used for semantic similarity search. |
| **Retrieval** | The process of finding the most relevant chunks for a user query using vector similarity (+ MMR diversification). |
| **Context** | The assembled prompt sent to the LLM, composed of retrieved chunks formatted with citations, respecting a token budget. |
| **Citation** | A reference to source material in the format `[source: filename p.X]` enabling users to verify answers. |
| **Streaming** | Server-Sent Events (SSE) delivering LLM tokens incrementally to the frontend for real-time rendering. |

## PDF Processing Terms

| Term | Definition |
|------|------------|
| **Text Extraction** | Pulling raw text content from PDF pages using PyMuPDF. |
| **Table Extraction** | Detecting and converting PDF tables to Markdown format using pdfplumber. |
| **Chunking** | Splitting extracted text into overlapping segments of fixed size (1000 chars / 200 overlap). |
| **Metadata** | Structured data attached to each chunk: `filename`, `page`, `chunk_index`. |

## RAG Pipeline Terms

| Term | Definition |
|------|------------|
| **Vector Store** | ChromaDB collection holding chunk embeddings and metadata, scoped to one session. |
| **MMR (Max Marginal Relevance)** | A diversification algorithm that balances relevance to query vs. dissimilarity to already-selected chunks. |
| **Token Budget** | Maximum tokens allocated for retrieved context (~3000), leaving room for query + response. |
| **Golden QA Set** | Curated evaluation dataset: question + expected answer + source pages, used to measure retrieval quality. |

## Technical Terms

| Term | Definition |
|------|------------|
| **Ephemeral** | Data that exists only in memory/temp storage and is lost on restart or explicit cleanup. |
| **BackgroundTask** | FastAPI mechanism for running long-running work (PDF processing) after returning HTTP response. |
| **Protocol** | Python structural typing (typing.Protocol) defining component interfaces for swappability. |
| **Collection** | ChromaDB namespace isolating one session's vectors from others. Named `session_{uuid}`. |

## Out-of-Scope Terms (Phase 2+)

| Term | Definition |
|------|------------|
| **Reranking** | Re-scoring retrieved chunks with a cross-encoder for higher precision. |
| **Query Rewriting** | Transforming user query using chat history before retrieval. |
| **HyDE** | Hypothetical Document Embeddings — LLM generates answer, embed that for search. |
| **Semantic Chunking** | Chunking by embedding similarity rather than fixed size. |
| **Multi-modal** | Processing images/tables as visual embeddings (ColPali, CLIP). |