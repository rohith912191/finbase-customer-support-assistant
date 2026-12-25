"""FastAPI application entrypoint.

Run locally (from backend/):  uvicorn app.main:app --reload
API docs:                     http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.routes.chat import router as chat_router
from app.services.embeddings import get_model
from app.services.llm_service import LLMService
from app.services.memory import ConversationMemory
from app.services.rag_pipeline import RAGPipeline
from app.services.retriever import Retriever
from app.services.vector_store import VectorStore, sync_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("finbase")


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = VectorStore(settings.vector_db_path)
    # Idempotent: skips unchanged PDFs; rebuilds the index if the disk was wiped (e.g. ephemeral hosting).
    report = sync_index(store)
    logger.info(
        "Index ready: %d chunks (indexed=%s, skipped=%s) in %ss",
        report.total_chunks, report.indexed, report.skipped, report.seconds,
    )
    get_model(store.embedding_model)  # warm the embedding model before the first request
    app.state.store = store
    app.state.pipeline = RAGPipeline(
        retriever=Retriever(store),
        llm=LLMService(),
        memory=ConversationMemory(max_turns=settings.memory_turns),
    )
    if not settings.llm_configured:
        logger.warning("LLM_API_KEY is not set - /api/chat will return 503 until it is configured")
    yield


app = FastAPI(
    title="FinBase Customer Support Assistant",
    description="Retrieval-Augmented Generation over the six FinBase knowledge-base PDFs, with source citations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    messages = []
    for err in exc.errors():
        msg = str(err.get("msg", "Invalid request"))
        messages.append(msg.removeprefix("Value error, "))
    return JSONResponse(status_code=422, content={"detail": "; ".join(messages) or "Invalid request"})


app.include_router(chat_router)

# Source PDFs, so citations in the UI can open the exact page (e.g. /documents/sample_5.pdf#page=3).
app.mount("/documents", StaticFiles(directory=settings.data_dir), name="documents")

if (settings.frontend_dist / "index.html").exists():
    # Production: serve the built React app from the same origin.
    app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")
else:

    @app.get("/", include_in_schema=False)
    def home() -> dict:
        return {"message": "FinBase API is running", "docs": "/docs"}
