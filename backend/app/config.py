"""Central configuration. Values come from environment variables (backend/.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent

load_dotenv(BACKEND_DIR / ".env")


def _resolve(path_value: str, default: Path) -> Path:
    if not path_value:
        return default
    p = Path(path_value)
    return p if p.is_absolute() else (BACKEND_DIR / p).resolve()


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"))
    llm_timeout_s: int = field(default_factory=lambda: _int("LLM_TIMEOUT_SECONDS", 30))

    # Paths
    data_dir: Path = field(default_factory=lambda: _resolve(os.getenv("DATA_DIR", ""), BACKEND_DIR / "data"))
    vector_db_path: Path = field(default_factory=lambda: _resolve(os.getenv("VECTOR_DB_PATH", ""), BACKEND_DIR / "vector_store"))
    frontend_dist: Path = field(default_factory=lambda: _resolve(os.getenv("FRONTEND_DIST", ""), PROJECT_DIR / "frontend" / "dist"))

    # Embeddings / vector store
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    collection_name: str = field(default_factory=lambda: os.getenv("COLLECTION_NAME", "finbase_kb"))

    # Chunking (tuned with app/evaluation/evaluate.py - see README "Evaluation Results")
    chunk_size: int = field(default_factory=lambda: _int("CHUNK_SIZE", 700))
    chunk_overlap: int = field(default_factory=lambda: _int("CHUNK_OVERLAP", 100))
    deduplicate: bool = field(default_factory=lambda: _bool("DEDUPLICATE", True))

    # Retrieval
    top_k: int = field(default_factory=lambda: _int("TOP_K", 4))
    min_relevance: float = field(default_factory=lambda: _float("MIN_RELEVANCE", 0.35))
    use_category_filter: bool = field(default_factory=lambda: _bool("USE_CATEGORY_FILTER", True))

    # Conversation memory
    memory_turns: int = field(default_factory=lambda: _int("MEMORY_TURNS", 6))

    # CORS
    frontend_url: str = field(default_factory=lambda: os.getenv("FRONTEND_URL", "http://localhost:5173"))

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.frontend_url.split(",") if o.strip()]

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key)


settings = Settings()
