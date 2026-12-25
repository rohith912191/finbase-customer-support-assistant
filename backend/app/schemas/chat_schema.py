"""Request / response models for the chat API."""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    question: str = Field(..., max_length=1000, examples=["What is the foreclosure charge if I close my personal loan in 18 months?"])
    conversation_id: str | None = Field(default=None, max_length=100, examples=["session_001"])

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Question must not be empty")
        return v


class SourceReference(BaseModel):
    document: str = Field(description="PDF file name, e.g. sample_5.pdf")
    title: str = Field(description="Document title")
    category: str
    section: str
    subsection: str = ""
    faq_id: str = ""
    clause_ref: str = ""
    page: int
    relevance: float = Field(description="Cosine similarity between the question and the cited chunk (0-1)")
    excerpt: str = Field(description="The retrieved text the answer is based on")
    url: str = Field(description="Link to the source PDF page")


class RetrievalInfo(BaseModel):
    standalone_question: str
    category_filter: str | None = None
    top_score: float
    chunks_used: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceReference]
    grounded: bool
    conversation_id: str
    retrieval: RetrievalInfo
    unverified_figures: list[str] = Field(
        default_factory=list, description="Figures in the answer that could not be found in the retrieved context"
    )
    latency_ms: int


class ErrorResponse(BaseModel):
    detail: str
