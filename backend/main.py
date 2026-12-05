"""Documind FastAPI application."""

from __future__ import annotations

import uuid
from typing import Dict, Any

from fastapi import BackgroundTasks, FastAPI, UploadFile, File, HTTPException
from pydantic_settings import BaseSettings

import pdf_processor
import vector_store
from embedder import get_embedder


class Settings(BaseSettings):
    model_config = {"env_file": ".env", "env_prefix": ""}
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "all-MiniLM-L6-v2"


settings = Settings()

app = FastAPI(title="Documind API")

# In-memory processing status tracker. Keyed by session_id.
session_status: Dict[str, Dict[str, Any]] = {}

MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
ALLOWED_CONTENT_TYPES = ("application/pdf", "application/x-pdf")


def _process_pdf_background(session_id: str, file_bytes: bytes, filename: str) -> None:
    """Background task: extract chunks, embed them, and store in ChromaDB."""
    session_status[session_id] = {"status": "processing", "chunk_count": 0}
    try:
        metadata = pdf_processor.ChunkMetadata(filename=filename, page=1, chunk_index=0)
        chunks = pdf_processor.process_pdf(file_bytes, metadata)

        embedder = get_embedder()
        vectors = embedder.embed([chunk.text for chunk in chunks]) if chunks else []
        store = vector_store.create_session_vector_store(session_id)
        store.add(chunks, vectors)

        session_status[session_id] = {
            "status": "ready",
            "chunk_count": len(chunks),
        }
    except Exception as exc:  # noqa: BLE001
        session_status[session_id] = {"status": "failed", "error": str(exc)}


@app.get("/")
async def root():
    return {"message": "Documind API running", "settings": settings.model_dump()}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/health/vector-store")
async def vector_store_health():
    store = vector_store.get_vector_store()
    healthy = store.health_check()
    return {"status": "ok" if healthy else "degraded", "vector_store": "connected" if healthy else "fallback"}


@app.post("/api/upload")
async def upload_pdf(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Accept a PDF upload, create a session, and process it in the background."""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File exceeds 50 MB size limit")

    session_id = uuid.uuid4().hex
    vector_store.create_session_vector_store(session_id)

    session_status[session_id] = {"status": "queued", "chunk_count": 0}
    background_tasks.add_task(_process_pdf_background, session_id, contents, file.filename or "upload.pdf")

    return {
        "session_id": session_id,
        "filename": file.filename or "upload.pdf",
        "chunk_count": 0,
        "status": "ready",
    }


@app.get("/api/session/{session_id}/status")
async def session_status_endpoint(session_id: str):
    """Return the processing status for a session."""
    status = session_status.get(session_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return status


@app.delete("/api/session/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and its vector store collection."""
    store = vector_store.create_session_vector_store(session_id)
    store.delete_collection()
    session_status.pop(session_id, None)
    return {"success": True}
