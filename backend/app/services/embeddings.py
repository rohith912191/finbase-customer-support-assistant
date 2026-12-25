"""Step 4 - Embeddings with all-MiniLM-L6-v2 on ONNX Runtime.

The ONNX build of the model ships with ChromaDB, so PyTorch is not needed and
the app fits in a 512 MB host. The model is loaded once per process and shared
by indexing and querying, so documents and queries are always embedded by the
same model. Vectors are L2-normalised, so cosine similarity == dot product.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

from app.config import settings

logger = logging.getLogger(__name__)

SUPPORTED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def get_model(model_name: str | None = None) -> ONNXMiniLM_L6_V2:
    name = model_name or settings.embedding_model
    if name != SUPPORTED_MODEL:
        raise ValueError(f"Unsupported EMBEDDING_MODEL {name!r}; only {SUPPORTED_MODEL!r} is available")
    logger.info("Loading embedding model %s (ONNX)", name)
    model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
    model(["warm-up"])  # downloads the model on first use and creates the session
    return model


def embed_texts(texts: list[str], model_name: str | None = None) -> list[list[float]]:
    if not texts:
        return []
    return [vector.tolist() for vector in get_model(model_name)(texts)]


def embed_query(text: str, model_name: str | None = None) -> list[float]:
    return embed_texts([text], model_name)[0]


def embedding_dimension(model_name: str | None = None) -> int:
    return len(embed_query("dimension", model_name))
