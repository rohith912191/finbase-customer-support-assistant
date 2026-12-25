"""End-to-end RAG pipeline:

question -> (follow-up rewrite) -> retrieval -> relevance check -> grounded LLM answer
-> citation mapping from real metadata -> numerical verification -> response.
"""
from __future__ import annotations

import logging
import time
import uuid

from app.schemas.chat_schema import ChatResponse, RetrievalInfo, SourceReference
from app.services.guardrails import unverified_figures
from app.services.llm_service import LLMError, LLMService
from app.services.memory import ConversationMemory, Turn
from app.services.retriever import RetrievedChunk, Retriever

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = (
    "I couldn't find information about this in the FinBase knowledge base. "
    "Please contact FinBase customer support for clarification."
)


def _excerpt(chunk_text: str, limit: int = 400) -> str:
    body = chunk_text.split("\n", 1)[1] if chunk_text.startswith("[") and "\n" in chunk_text else chunk_text
    return body if len(body) <= limit else body[: limit - 1].rstrip() + "…"


def build_sources(chunks: list[RetrievedChunk]) -> list[SourceReference]:
    """Citations come only from retrieved chunk metadata; one entry per distinct location."""
    seen: set[tuple] = set()
    sources: list[SourceReference] = []
    for c in chunks:
        m = c.metadata
        key = (m["source"], m.get("section"), m.get("subsection"), m.get("faq_id"))
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            SourceReference(
                document=m["source"],
                title=m.get("doc_title", ""),
                category=m.get("category_label", ""),
                section=m.get("section", ""),
                subsection=m.get("subsection", ""),
                faq_id=m.get("faq_id", ""),
                clause_ref=m.get("clause_ref", ""),
                page=int(m.get("page", 1)),
                relevance=round(c.score, 3),
                excerpt=_excerpt(c.text),
                url=f"/documents/{m['source']}#page={m.get('page', 1)}",
            )
        )
    return sources


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLMService, memory: ConversationMemory | None = None):
        self.retriever = retriever
        self.llm = llm
        self.memory = memory or ConversationMemory()

    def chat(self, question: str, conversation_id: str | None = None) -> ChatResponse:
        started = time.perf_counter()
        conversation_id = conversation_id or uuid.uuid4().hex
        history = self.memory.get(conversation_id)

        # 1. Resolve follow-ups into a standalone question (history is not a fact source).
        standalone = question
        if history:
            try:
                standalone = self.llm.rewrite_question(question, history)
            except LLMError as exc:
                logger.warning("Query rewrite failed, using original question: %s", exc)

        # 2. Retrieve and apply the relevance threshold.
        retrieval = self.retriever.retrieve(standalone)

        if not retrieval.sufficient:
            # Safeguard 1: nothing relevant enough -> abstain without calling the LLM.
            answer, grounded, cited, unverified = NOT_FOUND_MESSAGE, False, [], []
        else:
            # 3. Grounded generation over the retrieved passages.
            payload = self.llm.answer(standalone, retrieval.chunks)
            answer = payload.answer.strip()
            grounded = payload.grounded
            ids = []
            for i in payload.used_source_ids:
                if 1 <= i <= len(retrieval.chunks) and i not in ids:
                    ids.append(i)  # ignore any passage number the model invents
            if grounded:
                cited = [retrieval.chunks[i - 1] for i in ids] or retrieval.chunks[:1]
                # Safeguard 4: every figure in the answer must exist in the retrieved context.
                unverified = unverified_figures(answer, [c.text for c in retrieval.chunks])
            else:
                cited, unverified = [], []

        self.memory.add(conversation_id, Turn(question=question, standalone_question=standalone, answer=answer))
        latency_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "chat q=%r standalone=%r top=%.3f filter=%s grounded=%s sources=%d %dms",
            question, standalone, retrieval.top_score, retrieval.category_filter, grounded, len(cited), latency_ms,
        )
        return ChatResponse(
            answer=answer,
            sources=build_sources(cited),
            grounded=grounded,
            conversation_id=conversation_id,
            retrieval=RetrievalInfo(
                standalone_question=standalone,
                category_filter=retrieval.category_filter,
                top_score=round(retrieval.top_score, 3),
                chunks_used=len(retrieval.chunks),
            ),
            unverified_figures=unverified,
            latency_ms=latency_ms,
        )

    def reset(self, conversation_id: str) -> bool:
        return self.memory.clear(conversation_id)
