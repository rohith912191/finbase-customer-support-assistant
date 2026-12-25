"""API tests with the real retriever and a fake LLM (no API key / network needed)."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.llm_service import AnswerPayload, LLMError
from app.services.memory import ConversationMemory
from app.services.rag_pipeline import NOT_FOUND_MESSAGE, RAGPipeline


class FakeLLM:
    configured = True

    def __init__(self):
        self.next_payload = None
        self.fail = False
        self.rewrites = []
        self.seen_chunks = []

    def answer(self, question, chunks):
        if self.fail:
            raise LLMError("provider down")
        self.seen_chunks = chunks
        return self.next_payload

    def rewrite_question(self, question, history):
        self.rewrites.append((question, [t.question for t in history]))
        return "What is the senior citizen interest rate for a 1-year fixed deposit?"


@pytest.fixture()
def client_and_llm(retriever, kb_store):
    llm = FakeLLM()
    app.state.store = kb_store
    app.state.pipeline = RAGPipeline(retriever=retriever, llm=llm, memory=ConversationMemory())
    return TestClient(app), llm  # not used as a context manager -> the real index lifespan is skipped


def test_answer_with_citations_from_metadata(client_and_llm):
    client, llm = client_and_llm
    llm.next_payload = AnswerPayload(answer="The foreclosure charge is 3% of the outstanding principal plus 18% GST.",
                                     grounded=True, used_source_ids=[1, 99])  # 99 does not exist
    r = client.post("/api/chat", json={"question": "What is the foreclosure charge within 18 months?"})
    assert r.status_code == 200
    data = r.json()
    assert data["grounded"] is True
    assert len(data["sources"]) == 1  # invented passage number ignored
    src = data["sources"][0]
    assert src["document"] == "sample_5.pdf"
    assert src["url"].startswith("/documents/sample_5.pdf#page=")
    assert src["section"] and src["page"] >= 1
    assert data["unverified_figures"] == []


def test_llm_abstention_returns_no_sources(client_and_llm):
    client, llm = client_and_llm
    llm.next_payload = AnswerPayload(answer="I couldn't find information about home loans in the FinBase knowledge base.",
                                     grounded=False, used_source_ids=[])
    data = client.post("/api/chat", json={"question": "Does FinBase offer a 30-year home loan?"}).json()
    assert data["grounded"] is False and data["sources"] == []


def test_irrelevant_question_abstains_without_llm(client_and_llm):
    client, llm = client_and_llm
    llm.fail = True  # would raise if called
    data = client.post("/api/chat", json={"question": "What is the weather in Mumbai today?"}).json()
    assert data["answer"] == NOT_FOUND_MESSAGE and data["grounded"] is False


def test_follow_up_uses_rewritten_question(client_and_llm):
    client, llm = client_and_llm
    llm.next_payload = AnswerPayload(answer="7.50% p.a.", grounded=True, used_source_ids=[1])
    first = client.post("/api/chat", json={"question": "What is the 1-year FD rate?", "conversation_id": "c1"}).json()
    llm.next_payload = AnswerPayload(answer="8.00% p.a. for senior citizens.", grounded=True, used_source_ids=[1])
    second = client.post("/api/chat", json={"question": "What about senior citizens?", "conversation_id": "c1"}).json()
    assert first["conversation_id"] == second["conversation_id"] == "c1"
    assert llm.rewrites == [("What about senior citizens?", ["What is the 1-year FD rate?"])]
    assert second["retrieval"]["standalone_question"].startswith("What is the senior citizen interest rate")
    assert second["sources"][0]["document"] == "sample_1.pdf"


def test_empty_question_rejected(client_and_llm):
    client, _ = client_and_llm
    r = client.post("/api/chat", json={"question": "   "})
    assert r.status_code == 422
    assert "empty" in r.json()["detail"].lower()


def test_llm_failure_returns_503(client_and_llm):
    client, llm = client_and_llm
    llm.fail = True
    r = client.post("/api/chat", json={"question": "What is the minimum FD deposit?"})
    assert r.status_code == 503
    assert "temporarily unavailable" in r.json()["detail"]


def test_reset_and_health(client_and_llm):
    client, _ = client_and_llm
    assert client.delete("/api/chat/unknown").json()["cleared"] is False
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and health["indexed_chunks"] > 0
