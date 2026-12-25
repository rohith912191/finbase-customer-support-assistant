"""Step 1 - Load the FinBase PDFs with PyMuPDF.

Each PDF becomes a ``LoadedDocument``: document-level metadata plus an ordered
list of elements (text lines and tables) in reading order.

Two extraction problems found while inspecting the supplied PDFs are fixed here,
at the source, rather than with text heuristics later:

* The rupee sign is drawn with a ``ZapfDingbats`` glyph whose unicode mapping
  is the letter "I" (``I1,000`` instead of ``₹1,000``). We replace it per span,
  using the font name, so real letters are never touched.
* Plain text extraction flattens tables into one cell per line, which breaks the
  row/column relationship (e.g. FD tenure -> rate). Tables are detected with
  ``page.find_tables()`` and kept as header + rows; text lines that fall inside
  a table are excluded so nothing is duplicated. Tables that continue from the
  previous page (first row is data, not a header) inherit the previous header.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

RUPEE_GLYPH_FONT = "ZapfDingbats"
RUPEE = "₹"

# Category metadata for the six supplied knowledge-base documents.
CATEGORIES: dict[str, tuple[str, str]] = {
    "sample_1.pdf": ("fixed_deposits_wealth", "Fixed Deposits & Wealth Products"),
    "sample_2.pdf": ("payments_upi", "Payments, UPI & Refund Settlement"),
    "sample_3.pdf": ("credit_cards", "Credit Cards"),
    "sample_4.pdf": ("savings_banking", "Savings Accounts & Banking Operations"),
    "sample_5.pdf": ("personal_loans", "Personal Loans"),
    "sample_6.pdf": ("kyc_security", "KYC, Compliance & Security"),
}


@dataclass
class Line:
    text: str
    page: int  # 1-based
    x0: float
    y0: float
    y1: float
    size: float
    bold: bool


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]
    page: int
    y0: float
    continuation: bool = False


@dataclass
class LoadedDocument:
    source: str
    path: str
    sha256: str
    category: str
    category_label: str
    num_pages: int
    title: str = ""
    doc_code: str = ""
    effective_date: str = ""
    issuing_authority: str = ""
    classification: str = ""
    elements: list[Line | Table] = field(default_factory=list)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _span_text(span: dict) -> str:
    text = span["text"]
    if span["font"].startswith(RUPEE_GLYPH_FONT):
        text = text.replace("I", RUPEE)
    return text


def _is_bold_span(span: dict) -> bool:
    return "Bold" in span["font"] or bool(span["flags"] & 16)


def _center_in(bbox, rect, pad: float = 1.0) -> bool:
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return rect[0] - pad <= cx <= rect[2] + pad and rect[1] - pad <= cy <= rect[3] + pad


def _clean_cell(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_page(page: pymupdf.Page, page_no: int) -> tuple[list[Line], list[tuple[float, list[list[str]]]]]:
    """Return (lines outside tables, [(table_y0, raw_rows)]) for one page."""
    text_dict = page.get_text("dict", sort=True)

    # Flatten spans keeping their line id so cell text can be rebuilt with the rupee fix applied.
    spans: list[tuple[int, str, tuple]] = []
    raw_lines: list[tuple[int, list[dict], tuple]] = []
    line_id = 0
    for block in text_dict["blocks"]:
        if block.get("type", 0) != 0:
            continue
        for line in block["lines"]:
            line_spans = [s for s in line["spans"] if s["text"]]
            if not line_spans:
                continue
            for s in line_spans:
                spans.append((line_id, _span_text(s), tuple(s["bbox"])))
            raw_lines.append((line_id, line_spans, tuple(line["bbox"])))
            line_id += 1

    tables = page.find_tables().tables
    table_boxes = [tuple(t.bbox) for t in tables]

    table_rows: list[tuple[float, list[list[str]]]] = []
    for t in tables:
        rows: list[list[str]] = []
        for row in t.rows:
            cells: list[str] = []
            for cell in row.cells:
                if cell is None:
                    cells.append("")
                    continue
                parts: dict[int, list[str]] = {}
                for lid, txt, bbox in spans:
                    if _center_in(bbox, cell, pad=0.5):
                        parts.setdefault(lid, []).append(txt)
                cells.append(_clean_cell(" ".join("".join(p) for p in parts.values())))
            if any(cells):
                rows.append(cells)
        if rows:
            table_rows.append((t.bbox[1], rows))

    lines: list[Line] = []
    for lid, line_spans, bbox in raw_lines:
        if any(_center_in(bbox, tb, pad=2.0) for tb in table_boxes):
            continue
        text = "".join(_span_text(s) for s in line_spans).strip()
        if not text:
            continue
        # The rupee glyph font is not bold; ignore it when deciding if a line is a bold heading.
        styled = [s for s in line_spans if s["text"].strip() and not s["font"].startswith(RUPEE_GLYPH_FONT)]
        bold = bool(styled) and all(_is_bold_span(s) for s in styled)
        size = max(s["size"] for s in line_spans)
        lines.append(Line(text=text, page=page_no, x0=bbox[0], y0=bbox[1], y1=bbox[3], size=size, bold=bold))
    return lines, table_rows


_META_PATTERNS = {
    "doc_code": re.compile(r"^Document Code:\s*(.+)$"),
    "effective_date": re.compile(r"^Effective Date:\s*(.+)$"),
    "issuing_authority": re.compile(r"^Issuing Authority:\s*(.+)$"),
    "classification": re.compile(r"^Classification:\s*(.+)$"),
}


def load_pdf(path: str | Path) -> LoadedDocument:
    path = Path(path)
    category, label = CATEGORIES.get(path.name, ("general", "General"))
    doc = pymupdf.open(path)
    loaded = LoadedDocument(
        source=path.name,
        path=str(path),
        sha256=file_sha256(path),
        category=category,
        category_label=label,
        num_pages=len(doc),
    )

    elements: list[Line | Table] = []
    prev_table: Table | None = None
    for page_index, page in enumerate(doc):
        page_no = page_index + 1
        lines, raw_tables = _extract_page(page, page_no)
        page_tables: list[Table] = []

        # A single leftover table row at the top of a page is not detected by find_tables().
        # If the previous page ended with a table of the same width, attach the row to it.
        if lines and prev_table is not None and elements and elements[-1] is prev_table:
            first_y = min(l.y0 for l in lines)
            top_row = sorted((l for l in lines if abs(l.y0 - first_y) < 2), key=lambda l: l.x0)
            if len(top_row) >= 3 and len(top_row) == len(prev_table.header) and first_y < 80:
                orphan = Table(
                    header=prev_table.header,
                    rows=[[_clean_cell(l.text) for l in top_row]],
                    page=page_no,
                    y0=first_y,
                    continuation=True,
                )
                lines = [l for l in lines if l not in top_row]
                page_tables.append(orphan)
                prev_table = orphan
        for y0, rows in raw_tables:
            is_page_top = y0 < 80
            if (
                prev_table is not None
                and is_page_top
                and prev_table.page == page_no - 1
                and len(rows[0]) == len(prev_table.header)
                and rows[0] != prev_table.header
            ):
                table = Table(header=prev_table.header, rows=rows, page=page_no, y0=y0, continuation=True)
            else:
                table = Table(header=rows[0], rows=rows[1:], page=page_no, y0=y0)
            page_tables.append(table)
            prev_table = table

        # A header-only fragment at the bottom of a page (the rows continue on the next page)
        # is not a table to find_tables(); drop it when it repeats the running table header.
        if lines and prev_table is not None:
            last_y = max(l.y0 for l in lines)
            bottom_row = sorted((l for l in lines if abs(l.y0 - last_y) < 2), key=lambda l: l.x0)
            if len(bottom_row) >= 3 and [_clean_cell(l.text) for l in bottom_row] == prev_table.header:
                lines = [l for l in lines if l not in bottom_row]

        merged: list[Line | Table] = sorted(lines + page_tables, key=lambda e: e.y0)
        elements.extend(merged)
    doc.close()

    # Document-level metadata from the first page header block.
    title_parts: list[str] = []
    for el in elements:
        if not isinstance(el, Line) or el.page != 1:
            continue
        matched = False
        for key, pattern in _META_PATTERNS.items():
            m = pattern.match(el.text)
            if m:
                setattr(loaded, key, m.group(1).strip())
                matched = True
        if matched:
            continue
        if not loaded.doc_code and el.bold:
            title_parts.append(el.text)
        if el.text.startswith("Table of Contents"):
            break
    loaded.title = " ".join(title_parts).strip()
    loaded.elements = elements
    return loaded


def load_all(data_dir: str | Path) -> list[LoadedDocument]:
    paths = sorted(Path(data_dir).glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")
    return [load_pdf(p) for p in paths]
