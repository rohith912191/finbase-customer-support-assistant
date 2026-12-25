"""Shared fixtures. The knowledge base is indexed once per test session into an in-memory store."""
from __future__ import annotations

import pytest

from app.config import settings
from app.services.document_loader import load_pdf
from app.services.retriever import Retriever
from app.services.vector_store import VectorStore, sync_index


@pytest.fixture(scope="session")
def data_dir():
    return settings.data_dir


@pytest.fixture(scope="session")
def loan_doc(data_dir):
    return load_pdf(data_dir / "sample_5.pdf")


@pytest.fixture(scope="session")
def payments_doc(data_dir):
    return load_pdf(data_dir / "sample_2.pdf")


@pytest.fixture(scope="session")
def kb_store(data_dir):
    store = VectorStore(path=None)
    sync_index(store, data_dir=data_dir, chunk_size=700, chunk_overlap=100, deduplicate=True)
    return store


@pytest.fixture(scope="session")
def retriever(kb_store):
    return Retriever(kb_store, top_k=4, min_relevance=0.35, use_category_filter=True)
