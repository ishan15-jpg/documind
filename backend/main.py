# Documind FastAPI application
from fastapi import FastAPI
from pydantic_settings import BaseSettings, SettingsConfig
from typing import Dict, Any

class Settings(BaseSettings):
    model_config = SettingsConfig(env_file=".env", env_prefix="")
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "all-MiniLM-L6-v2"

settings = Settings()

app = FastAPI(title="Documind API")

@app.get("/")
async def root():
    return {"message": "Documind API running", "settings": settings.model_dump()}

@app.get("/health")
async def health():
    return {"status": "ok"}
