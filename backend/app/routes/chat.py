"""HTTP API routes."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from app.config import settings
from app.schemas.chat_schema import ChatRequest, ChatResponse, ErrorResponse
from app.services.llm_service import LLMError, LLMNotConfiguredError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


def _pipeline(request: Request):
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="The knowledge base is still loading. Please retry shortly.")
    return pipeline


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Ask a question to the FinBase support assistant",
)
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    pipeline = _pipeline(request)
    try:
        return pipeline.chat(body.question, body.conversation_id)
    except LLMNotConfiguredError:
        raise HTTPException(status_code=503, detail="The answer service is not configured (LLM_API_KEY is missing).")
    except LLMError as exc:
        logger.error("LLM failure: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="The AI service is temporarily unavailable. Please try again in a moment.",
        )
    except Exception:
        logger.exception("Unexpected error while answering")
        raise HTTPException(status_code=500, detail="Something went wrong while searching the knowledge base.")


@router.delete("/chat/{conversation_id}", summary="Reset a conversation's memory")
def reset_conversation(conversation_id: str, request: Request) -> dict:
    cleared = _pipeline(request).reset(conversation_id)
    return {"conversation_id": conversation_id, "cleared": cleared}


@router.get("/health", summary="Service and index status")
def health(request: Request) -> dict:
    store = getattr(request.app.state, "store", None)
    return {
        "status": "ok" if getattr(request.app.state, "pipeline", None) else "starting",
        "indexed_chunks": store.count() if store else 0,
        "documents": len(store.sources()) if store else 0,
        "embedding_model": settings.embedding_model,
        "llm_model": settings.llm_model,
        "llm_configured": settings.llm_configured,
        "top_k": settings.top_k,
        "min_relevance": settings.min_relevance,
    }


@router.get("/documents", summary="Indexed knowledge-base documents")
def documents(request: Request) -> list[dict]:
    store = getattr(request.app.state, "store", None)
    if store is None:
        return []
    return [
        {
            "document": d["source"],
            "title": d.get("title"),
            "category": d.get("category_label"),
            "doc_code": d.get("doc_code"),
            "effective_date": d.get("effective_date"),
            "pages": d.get("pages"),
            "chunks": d.get("chunks"),
            "url": f"/documents/{d['source']}",
        }
        for d in store.sources()
    ]
