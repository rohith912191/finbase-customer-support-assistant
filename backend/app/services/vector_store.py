"""Step 5 - Persistent vector store (ChromaDB) with an idempotent indexing strategy.

* Cosine distance space; chunk text, embedding and provenance metadata are stored together.
* A manifest (index_manifest.json next to the Chroma files) records the SHA-256
  of every indexed PDF plus the pipeline fingerprint (embedding model, chunk size,
  overlap, de-duplication, parser version).
* On startup / ingestion: unchanged PDFs are skipped, a changed PDF has its old
  chunks deleted and re-indexed, removed PDFs are purged, and any fingerprint
  change triggers a full rebuild. Re-running ingestion never duplicates chunks.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings
from app.services.chunking import Chunk, chunk_units
from app.services.document_loader import file_sha256, load_pdf
from app.services.embeddings import embed_texts
from app.services.preprocessing import preprocess_document

logger = logging.getLogger(__name__)

PIPELINE_VERSION = "1.0"
MANIFEST_NAME = "index_manifest.json"


@dataclass
class IndexReport:
    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunks_added: int = 0
    total_chunks: int = 0
    rebuilt: bool = False
    seconds: float = 0.0


class VectorStore:
    def __init__(
        self,
        path: Path | None = None,
        collection_name: str | None = None,
        embedding_model: str | None = None,
    ):
        """``path=None`` creates an in-memory store (used by tests and evaluation experiments)."""
        chroma_settings = ChromaSettings(anonymized_telemetry=False, allow_reset=True)
        self.path = Path(path) if path else None
        if self.path:
            self.path.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.path), settings=chroma_settings)
        else:
            self.client = chromadb.EphemeralClient(settings=chroma_settings)
        # In-memory clients share one process-wide backend, so give each in-memory store its own collection.
        default_name = settings.collection_name if self.path else f"{settings.collection_name}_{uuid.uuid4().hex[:8]}"
        self.collection_name = collection_name or default_name
        self.embedding_model = embedding_model or settings.embedding_model
        self.collection = self._get_collection()
        self._memory_manifest: dict = {}

    def _get_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    # ------------------------------------------------------------------ basics
    def count(self) -> int:
        return self.collection.count()

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=embeddings,
        )

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def reset(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self._get_collection()

    def query(self, embedding: list[float], n_results: int, where: dict | None = None) -> list[dict]:
        n = min(n_results, max(self.count(), 1))
        res = self.collection.query(
            query_embeddings=[embedding],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for i, chunk_id in enumerate(res["ids"][0]):
            out.append(
                {
                    "id": chunk_id,
                    "text": res["documents"][0][i],
                    "metadata": res["metadatas"][0][i],
                    "score": 1.0 - float(res["distances"][0][i]),  # cosine similarity
                }
            )
        return out

    def all_chunks(self) -> list[dict]:
        res = self.collection.get(include=["documents", "metadatas"])
        return [
            {"id": i, "text": d, "metadata": m}
            for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])
        ]

    def sources(self) -> list[dict]:
        manifest = self.load_manifest()
        return [{"source": name, **info} for name, info in sorted(manifest.get("files", {}).items())]

    # --------------------------------------------------------------- manifest
    def _manifest_path(self) -> Path | None:
        return self.path / MANIFEST_NAME if self.path else None

    def load_manifest(self) -> dict:
        p = self._manifest_path()
        if p is None:
            return self._memory_manifest
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {}

    def save_manifest(self, manifest: dict) -> None:
        p = self._manifest_path()
        if p is None:
            self._memory_manifest = manifest
        else:
            p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def pipeline_fingerprint(chunk_size: int, chunk_overlap: int, deduplicate: bool, embedding_model: str) -> dict:
    return {
        "pipeline_version": PIPELINE_VERSION,
        "embedding_model": embedding_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "deduplicate": deduplicate,
    }


def build_chunks_for_pdf(path: Path, chunk_size: int, chunk_overlap: int, deduplicate: bool) -> tuple[list[Chunk], dict]:
    doc = load_pdf(path)
    units = preprocess_document(doc, deduplicate=deduplicate)
    chunks = chunk_units(units, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    info = {
        "sha256": doc.sha256,
        "title": doc.title,
        "doc_code": doc.doc_code,
        "effective_date": doc.effective_date,
        "category": doc.category,
        "category_label": doc.category_label,
        "pages": doc.num_pages,
        "units": len(units),
        "chunks": len(chunks),
    }
    return chunks, info


def sync_index(
    store: VectorStore,
    data_dir: Path | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    deduplicate: bool | None = None,
    force: bool = False,
) -> IndexReport:
    """Bring the vector store in line with the PDFs in ``data_dir`` (idempotent)."""
    started = time.perf_counter()
    data_dir = Path(data_dir or settings.data_dir)
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    deduplicate = settings.deduplicate if deduplicate is None else deduplicate

    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No knowledge-base PDFs found in {data_dir}")

    report = IndexReport()
    fingerprint = pipeline_fingerprint(chunk_size, chunk_overlap, deduplicate, store.embedding_model)
    manifest = store.load_manifest()
    if force or manifest.get("fingerprint") != fingerprint or (store.count() == 0 and manifest.get("files")):
        if store.count() or manifest:
            logger.info("Pipeline settings changed (or forced) - rebuilding the whole index")
        store.reset()
        manifest = {}
        report.rebuilt = True
    files: dict = manifest.get("files", {})

    present = {p.name for p in pdfs}
    for name in list(files):
        if name not in present:
            store.delete_source(name)
            files.pop(name)
            report.removed.append(name)

    for pdf in pdfs:
        sha = file_sha256(pdf)
        if files.get(pdf.name, {}).get("sha256") == sha:
            report.skipped.append(pdf.name)
            continue
        logger.info("Indexing %s", pdf.name)
        chunks, info = build_chunks_for_pdf(pdf, chunk_size, chunk_overlap, deduplicate)
        store.delete_source(pdf.name)
        store.add_chunks(chunks, embed_texts([c.text for c in chunks], store.embedding_model))
        files[pdf.name] = info
        report.indexed.append(pdf.name)
        report.chunks_added += len(chunks)

    store.save_manifest({"fingerprint": fingerprint, "files": files, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    report.total_chunks = store.count()
    report.seconds = round(time.perf_counter() - started, 1)
    return report
