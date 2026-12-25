"""Step 4 - Embeddings with Sentence Transformers (all-MiniLM-L6-v2).

The model is loaded once per process and shared by indexing and querying, so
documents and queries are always embedded by the same model. Vectors are
L2-normalised, so cosine similarity == dot product.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def get_model(model_name: str | None = None) -> SentenceTransformer:
    name = model_name or settings.embedding_model
    logger.info("Loading embedding model %s", name)
    return SentenceTransformer(name, device="cpu")


def embed_texts(texts: list[str], model_name: str | None = None, batch_size: int = 32) -> list[list[float]]:
    if not texts:
        return []
    model = get_model(model_name)
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(text: str, model_name: str | None = None) -> list[float]:
    return embed_texts([text], model_name)[0]


def embedding_dimension(model_name: str | None = None) -> int:
    model = get_model(model_name)
    getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    return int(getter())
