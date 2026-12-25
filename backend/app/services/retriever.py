"""Step 6 - Retrieval: query embedding -> vector search -> relevance filtering.

* Top-K cosine-similarity search in ChromaDB (default K=4).
* Optional metadata filter by product category. It is applied only when the
  question clearly points to exactly one category (keyword match); ambiguous or
  multi-product questions search the whole knowledge base. If the filtered search
  finds nothing relevant, we fall back to an unfiltered search.
* Relevance threshold: chunks below ``min_relevance`` cosine similarity are
  dropped. If nothing passes, the pipeline abstains without calling the LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.config import settings
from app.services.embeddings import embed_query
from app.services.vector_store import VectorStore

# Keyword -> category routing. Patterns are matched on the lower-cased question.
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "fixed_deposits_wealth": [
        r"\bfd\b", r"\bfds\b", r"fixed deposit", r"\btds\b", r"15g", r"15h", r"mutual fund", r"\bsip\b",
        r"digital gold", r"\bgold\b", r"\bsilver\b", r"\bwealth\b", r"premature", r"crypto", r"bitcoin",
        r"intraday", r"dicgc",
    ],
    "payments_upi": [
        r"\bupi\b", r"upi pin", r"auto-?reversal", r"failed (upi |payment|transaction)", r"chargeback",
        r"provisional credit", r"\bu69\b", r"\bnpci\b", r"refund", r"merchant",
    ],
    "credit_cards": [
        r"credit card", r"\bneo\b", r"\bluxe\b", r"\bmetal\b", r"cashback", r"lounge", r"markup",
        r"minimum amount due", r"\bmad\b", r"reward", r"cash advance",
    ],
    "savings_banking": [
        r"savings account", r"\bsavings\b", r"zero[- ]balance", r"minimum balance", r"\batm\b",
        r"debit card", r"\bneft\b", r"\brtgs\b", r"\bimps\b",
    ],
    "personal_loans": [
        r"personal loan", r"\bloan\b", r"\bemi\b", r"foreclos", r"prepay", r"\bcibil\b", r"credit score",
        r"processing fee", r"\bnoc\b", r"bounce",
    ],
    "kyc_security": [
        r"\bkyc\b", r"video kyc", r"\bpan\b", r"aadhaar", r"passport", r"voter id", r"driving licen",
        r"dormant", r"inactive", r"fraud", r"liability", r"\b2fa\b", r"two-factor", r"helpline",
        r"unauthori[sz]ed", r"officially valid",
    ],
}
_COMPILED = {cat: [re.compile(p) for p in pats] for cat, pats in CATEGORY_KEYWORDS.items()}


def detect_categories(question: str) -> list[str]:
    q = question.lower()
    return [cat for cat, pats in _COMPILED.items() if any(p.search(q) for p in pats)]


@dataclass
class RetrievedChunk:
    id: str
    text: str
    metadata: dict
    score: float


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk] = field(default_factory=list)  # above threshold, best first
    candidates: list[RetrievedChunk] = field(default_factory=list)  # raw top-k before threshold
    category_filter: str | None = None

    @property
    def top_score(self) -> float:
        return self.candidates[0].score if self.candidates else 0.0

    @property
    def sufficient(self) -> bool:
        return bool(self.chunks)


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        top_k: int | None = None,
        min_relevance: float | None = None,
        use_category_filter: bool | None = None,
    ):
        self.store = store
        self.top_k = top_k or settings.top_k
        self.min_relevance = settings.min_relevance if min_relevance is None else min_relevance
        self.use_category_filter = settings.use_category_filter if use_category_filter is None else use_category_filter

    def _search(self, embedding: list[float], top_k: int, category: str | None) -> list[RetrievedChunk]:
        where = {"category": category} if category else None
        hits = self.store.query(embedding, n_results=top_k, where=where)
        return [RetrievedChunk(**h) for h in hits]

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResult:
        top_k = top_k or self.top_k
        embedding = embed_query(query, self.store.embedding_model)

        category = None
        if self.use_category_filter:
            cats = detect_categories(query)
            if len(cats) == 1:
                category = cats[0]

        candidates = self._search(embedding, top_k, category)
        if category and (not candidates or candidates[0].score < self.min_relevance):
            category = None
            candidates = self._search(embedding, top_k, None)

        relevant = [c for c in candidates if c.score >= self.min_relevance]
        return RetrievalResult(query=query, chunks=relevant, candidates=candidates, category_filter=category)
