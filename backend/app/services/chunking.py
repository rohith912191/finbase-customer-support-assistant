"""Step 3 - Document-aware chunking.

Units from preprocessing are already semantically complete (one section, one
subsection or one FAQ Q&A), so they are the primary chunk boundary. A unit that
is longer than ``chunk_size`` is split with LangChain's
RecursiveCharacterTextSplitter (paragraph -> line -> sentence -> word), with
``chunk_overlap`` characters carried over so a condition and its value are not
separated. Table rows are single lines, so the splitter never cuts a row.

Every chunk starts with a short context header (document, category, section
path). The header makes each chunk self-describing for both the embedding model
and the LLM - e.g. a bare row "Foreclosure Charge (< 24 Months): 3.0%" becomes
clearly a *Personal Loans* fee.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.preprocessing import Unit


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


def _header(unit: Unit) -> str:
    return f"[{unit.doc_title} | {unit.category_label} | {unit.location_label}]"


def _page_for_piece(unit: Unit, piece: str) -> int:
    probe = piece[:60]
    for para in unit.paragraphs:
        if probe and probe in para.text:
            return para.page
    for para in unit.paragraphs:
        if piece[:25] and piece[:25] in para.text:
            return para.page
    return unit.pages[0] if unit.pages else 1


def _metadata(unit: Unit, page: int, chunk_index: int, chunk_count: int) -> dict:
    pages = unit.pages
    return {
        "source": unit.source,
        "category": unit.category,
        "category_label": unit.category_label,
        "doc_title": unit.doc_title,
        "doc_code": unit.doc_code,
        "effective_date": unit.effective_date,
        "page": page,
        "pages": f"{pages[0]}-{pages[-1]}" if len(pages) > 1 else str(pages[0]),
        "unit_type": unit.unit_type,
        "section": unit.section_label,
        "section_number": unit.section_number,
        "subsection": f"{unit.subsection_id} {unit.subsection_title}".strip(),
        "faq_id": unit.faq_id,
        "faq_question": unit.faq_question,
        "clause_ref": unit.clause_ref,
        "has_table": unit.has_table,
        "duplicates": ", ".join(unit.duplicates),
        "chunk_index": chunk_index,
        "chunk_count": chunk_count,
    }


def chunk_units(units: list[Unit], chunk_size: int = 700, chunk_overlap: int = 100) -> list[Chunk]:
    chunks: list[Chunk] = []
    per_source_counter: dict[str, int] = {}
    for unit in units:
        header = _header(unit)
        body = unit.text
        budget = max(200, chunk_size - len(header) - 1)
        if len(body) <= budget:
            pieces = [body]
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=budget,
                chunk_overlap=min(chunk_overlap, budget // 2),
                separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
                keep_separator="end",
            )
            pieces = [p.strip() for p in splitter.split_text(body) if p.strip()]

        for i, piece in enumerate(pieces):
            n = per_source_counter.get(unit.source, 0)
            per_source_counter[unit.source] = n + 1
            text = f"{header}\n{piece}"
            stem = unit.source.rsplit(".", 1)[0]
            digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
            chunks.append(
                Chunk(
                    id=f"{stem}-{n:04d}-{digest}",
                    text=text,
                    metadata=_metadata(unit, _page_for_piece(unit, piece), i, len(pieces)),
                )
            )
    return chunks
