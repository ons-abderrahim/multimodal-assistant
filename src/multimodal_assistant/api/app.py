"""FastAPI application factory for MultiModal Assistant."""
from __future__ import annotations
from contextlib import asynccontextmanager
from typing import AsyncGenerator
import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from multimodal_assistant.api.routes import router
from multimodal_assistant.core.assistant import MultiModalAssistant
from multimodal_assistant.utils.config import get_config
logger = structlog.get_logger(__name__)
_assistant: MultiModalAssistant | None = None

def get_assistant() -> MultiModalAssistant:
    if _assistant is None:
        raise RuntimeError("Assistant not initialised.")
    return _assistant

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _assistant
    config = get_config()
    logger.info("Starting API", backend=config.default_backend)
    _assistant = MultiModalAssistant(config=config)
    yield
    _assistant = None

def create_app() -> FastAPI:
    config = get_config()
    app = FastAPI(title="MultiModal Assistant API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=config.cors_origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.include_router(router, prefix="/v1")
    return app

app = create_app()
