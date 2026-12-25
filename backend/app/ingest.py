"""Build / update the knowledge-base index.

Usage (from backend/):
    python -m app.ingest              # incremental: only new/changed PDFs are re-indexed
    python -m app.ingest --rebuild    # wipe and rebuild everything
    python -m app.ingest --dump processed/chunks.jsonl   # also write chunks for manual inspection
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from app.config import settings
from app.services.vector_store import VectorStore, sync_index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index the FinBase knowledge-base PDFs")
    parser.add_argument("--rebuild", action="store_true", help="force a full rebuild")
    parser.add_argument("--dump", type=Path, help="write all indexed chunks to this JSONL file")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    store = VectorStore(settings.vector_db_path)
    report = sync_index(store, force=args.rebuild)
    print(
        f"Indexed: {report.indexed or '-'} | skipped (unchanged): {report.skipped or '-'} | "
        f"removed: {report.removed or '-'}\n"
        f"Chunks added: {report.chunks_added} | total chunks in store: {report.total_chunks} | "
        f"rebuilt: {report.rebuilt} | {report.seconds}s"
    )
    if args.dump:
        args.dump.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(store.all_chunks(), key=lambda c: c["id"])
        with open(args.dump, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows)} chunks to {args.dump}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
