import pytest

from app.services.retriever import detect_categories
from app.services.vector_store import sync_index

GUIDE_QUESTIONS = [
    ("What is the minimum FD deposit?", "sample_1.pdf"),
    ("How long does UPI auto-reversal take?", "sample_2.pdf"),
    ("What is the Neo credit card cashback?", "sample_3.pdf"),
    ("Is the FinBase savings account zero balance?", "sample_4.pdf"),
    ("What is the loan foreclosure charge?", "sample_5.pdf"),
    ("Which documents are accepted for KYC?", "sample_6.pdf"),
]


@pytest.mark.parametrize("question,expected_source", GUIDE_QUESTIONS)
def test_guide_questions_retrieve_the_right_document(retriever, question, expected_source):
    result = retriever.retrieve(question)
    assert result.sufficient
    assert result.chunks[0].metadata["source"] == expected_source


def test_foreclosure_policy_section_is_retrieved(retriever):
    result = retriever.retrieve("What is the foreclosure charge if I close my personal loan within 18 months?")
    sections = [c.metadata["subsection"] for c in result.chunks]
    assert any(s.startswith("6.2") for s in sections)


def test_off_topic_question_is_below_threshold(retriever):
    result = retriever.retrieve("What is the weather in Mumbai today?")
    assert not result.sufficient
    assert result.top_score < 0.35


def test_category_detection():
    assert detect_categories("What is the foreclosure charge on my personal loan?") == ["personal_loans"]
    assert detect_categories("UPI limit after PIN reset") == ["payments_upi"]
    assert set(detect_categories("Can I pay my credit card bill with my personal loan?")) == {"credit_cards", "personal_loans"}


def test_reindexing_is_idempotent(kb_store, data_dir):
    before = kb_store.count()
    report = sync_index(kb_store, data_dir=data_dir, chunk_size=700, chunk_overlap=100, deduplicate=True)
    assert report.indexed == [] and len(report.skipped) == 6
    assert kb_store.count() == before
