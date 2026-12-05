"""Documind FastAPI application."""

from __future__ import annotations

from typing import Dict, Any, List

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfig

from chat_orchestrator import get_chat_orchestrator
from retriever import RetrievedChunk
from vector_store import create_session_vector_store


class Settings(BaseSettings):
    model_config = SettingsConfig(env_file=".env", env_prefix="")
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "all-MiniLM-L6-v2"


settings = Settings()

app = FastAPI(title="Documind API")

# In-memory registry of session vector stores (one per session).
_session_stores: Dict[str, Any] = {}


def _get_session_store(session_id: str) -> Any:
    store = _session_stores.get(session_id)
    if store is None:
        store = create_session_vector_store(session_id)
        _session_stores[session_id] = store
    return store


@app.get("/")
async def root():
    return {"message": "Documind API running", "settings": settings.model_dump()}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/health/vector-store")
async def vector_store_health():
    from vector_store import get_vector_store

    store = get_vector_store()
    healthy = store.health_check()
    return {"status": "ok" if healthy else "degraded", "vector_store": "connected" if healthy else "fallback"}


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.post("/api/upload")
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    session_id: str = Form(default=""),
):
    """Upload and process a PDF for a session.

    Returns a session_id and processes the PDF (extract → chunk → embed → store)
    as a background task.
    """
    import uuid
    import io
    from pdf_processor import process_pdf, ChunkMetadata
    from embedder import get_embedder

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    sid = session_id.strip() or uuid.uuid4().hex[:8]
    store = _get_session_store(sid)

    file_bytes = await file.read()

    def _process() -> None:
        metadata = ChunkMetadata(filename=file.filename, page=1, chunk_index=0)
        chunks = process_pdf(file_bytes, metadata)
        if not chunks:
            return
        embedder = get_embedder()
        embeddings = embedder.embed([c.text for c in chunks])
        store.add(chunks, embeddings)

    background_tasks.add_task(_process)

    return {
        "session_id": sid,
        "filename": file.filename,
        "status": "processing",
    }


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Stream a RAG chat response as Server-Sent Events.

    Emits events of type ``chunk``, ``citations``, ``done``, ``error``.
    """
    orchestrator = get_chat_orchestrator()

    async def event_stream():
        async for event in orchestrator.chat(request.session_id, request.message):
            yield event.to_sse()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.delete("/api/session/{session_id}")
async def delete_session(session_id: str):
    """Delete a session's vector store collection and release it from memory."""
    store = _session_stores.pop(session_id, None)
    if store is not None:
        try:
            store.delete_collection()
        except Exception:  # noqa: BLE001
            pass
    return {"success": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
