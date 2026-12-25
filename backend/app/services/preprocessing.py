"""Step 2 - Clean the extracted content and organise it into logical units.

A *unit* is the smallest self-contained piece of policy text: a section intro,
a subsection (e.g. "6.2 Foreclosure Charges & Rules"), one FAQ question with its
answer, or the document information header. Each unit keeps full provenance
(file, category, page(s), section, subsection, FAQ id, clause reference).

Cleaning rules (see README "Document Preprocessing"):
* remove markdown residue (``**``), normalise whitespace and unicode spaces;
* keep currency symbols, percentages and figures exactly as written;
* drop the Table of Contents - its entries use generic names ("Policy Clause 21")
  that do not match the real headings and several listed sections do not exist;
* join lines broken by PDF wrapping, keep bullets / numbered items separate;
* render tables row by row as "Header: value | Header: value" so values stay
  attached to their column names;
* strip the FAQ item counters such as "(Payment incident case 37)".

De-duplication: every document repeats an operational template (Sections 4-20)
and its FAQ directory repeats 10 unique Q&As ten times. Units are only merged
when their text is identical after masking identifiers (codes like PAY-ERR-401,
item numbers like "Protocol 4.1") - any difference in amounts, percentages,
time periods or wording keeps them separate. The canonical unit records which
sections / FAQ items it stands for, so no reference is lost.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from app.services.document_loader import Line, LoadedDocument, Table

SECTION_RE = re.compile(r"^Section\s+(\d+(?:\.\d+)?|[A-Z]+-EXT-\d+):\s*(.+)$")
SUBSECTION_RE = re.compile(r"^(\d+\.\d+)\s+(\S.+)$")
FAQ_RE = re.compile(r"^Q(\d{3}):\s*(.+)$")
FAQ_COUNTER_RE = re.compile(r"\s*\((?:[A-Za-z]+ )+(?:case|query|inquiry)\s*\d+\)\s*$", re.I)
CLAUSE_REF_RE = re.compile(r"Clause\s+([A-Z]+(?:-[A-Z]+)*-\d+)")
CODE_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d+\b")
ITEM_NUMBER_RE = re.compile(r"\b(Protocol|Rule|Guideline|Clause|Standard)\s+\d+\.\d+")
NODE_RE = re.compile(r"\b(node|Level)\s+\d+\b")
BULLET_RE = re.compile(r"^(•|\d+\.\s)")
SENTENCE_END_RE = re.compile(r"[.:;!?)\]]$")


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = text.replace("**", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([,.;:])(?=\s|$)", r"\1", text)
    return text.strip()


def table_to_lines(table: Table) -> list[str]:
    """Render a table row-by-row so each value keeps its column name."""
    header = [clean_text(h) for h in table.header]
    out = []
    for row in table.rows:
        cells = [clean_text(c) for c in row]
        pairs = [f"{h}: {c}" for h, c in zip(header, cells) if c]
        if pairs:
            out.append(" | ".join(pairs))
    return out


@dataclass
class Paragraph:
    text: str
    page: int


@dataclass
class Unit:
    source: str
    category: str
    category_label: str
    doc_title: str
    doc_code: str
    effective_date: str
    unit_type: str  # document_info | section | subsection | faq
    section_number: str = ""
    section_title: str = ""
    subsection_id: str = ""
    subsection_title: str = ""
    faq_id: str = ""
    faq_question: str = ""
    clause_ref: str = ""
    paragraphs: list[Paragraph] = field(default_factory=list)
    has_table: bool = False
    duplicates: list[str] = field(default_factory=list)
    duplicate_codes: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.paragraphs)

    @property
    def pages(self) -> list[int]:
        return sorted({p.page for p in self.paragraphs})

    @property
    def section_label(self) -> str:
        if self.unit_type == "document_info":
            return "Document Information"
        return f"Section {self.section_number}: {self.section_title}"

    @property
    def location_label(self) -> str:
        label = self.section_label
        if self.subsection_id:
            label += f" > {self.subsection_id} {self.subsection_title}"
        if self.faq_id:
            label += f" > {self.faq_id}"
        return label


class _UnitBuilder:
    def __init__(self, doc: LoadedDocument):
        self.doc = doc
        self.units: list[Unit] = []
        self.current: Unit | None = None
        self.section_number = ""
        self.section_title = ""
        self.last_line: Line | None = None
        self.last_was_heading_continuable = False

    def _new_unit(self, unit_type: str, **kw) -> Unit:
        unit = Unit(
            source=self.doc.source,
            category=self.doc.category,
            category_label=self.doc.category_label,
            doc_title=self.doc.title,
            doc_code=self.doc.doc_code,
            effective_date=self.doc.effective_date,
            unit_type=unit_type,
            section_number=self.section_number,
            section_title=self.section_title,
            **kw,
        )
        self.units.append(unit)
        self.current = unit
        return unit

    def add_paragraph_line(self, line: Line, force_new: bool = False) -> None:
        text = clean_text(line.text)
        if not text or self.current is None:
            return
        paras = self.current.paragraphs
        prev = self.last_line
        new_para = force_new or not paras or BULLET_RE.match(text) is not None
        if not new_para and prev is not None:
            if prev.page != line.page:
                # Page break: continue the sentence only if the previous paragraph is unfinished.
                new_para = bool(SENTENCE_END_RE.search(paras[-1].text))
            else:
                gap = line.y0 - prev.y1
                new_para = gap > 0.6 * line.size
        if new_para:
            paras.append(Paragraph(text=text, page=line.page))
        else:
            paras[-1].text = f"{paras[-1].text} {text}"
        self.last_line = line

    def build(self) -> list[Unit]:
        doc = self.doc
        info = [
            f"Document: {doc.title}",
            f"Document Code: {doc.doc_code}",
            f"Effective Date: {doc.effective_date}",
            f"Issuing Authority: {doc.issuing_authority}",
            f"Classification: {doc.classification}",
            f"Product category: {doc.category_label}",
        ]
        info_unit = self._new_unit("document_info")
        info_unit.paragraphs = [Paragraph(text=t, page=1) for t in info if not t.endswith(": ")]

        in_body = False
        for el in doc.elements:
            if isinstance(el, Table):
                if not in_body or self.current is None:
                    continue
                for row_text in table_to_lines(el):
                    self.current.paragraphs.append(Paragraph(text=row_text, page=el.page))
                self.current.has_table = True
                self.last_line = None
                self.last_was_heading_continuable = False
                continue

            text = clean_text(el.text)
            sec = SECTION_RE.match(text) if el.bold else None
            if sec and not in_body:
                in_body = True  # first real section heading ends the title page + table of contents
            if not in_body:
                continue

            if sec:
                number, title = sec.group(1), sec.group(2).strip()
                if "." in number:  # "Section 6.1: Part-Prepayment Terms" is a subsection of 6
                    self._new_unit("subsection", subsection_id=number, subsection_title=title)
                else:
                    self.section_number, self.section_title = number, title
                    self._new_unit("section")
                self.last_line = None
                self.last_was_heading_continuable = False
                continue

            faq = FAQ_RE.match(text) if el.bold else None
            if faq:
                self._new_unit("faq", faq_id=f"Q{faq.group(1)}", faq_question=faq.group(2).strip())
                self.last_line = el
                self.last_was_heading_continuable = True
                continue

            sub = SUBSECTION_RE.match(text) if el.bold else None
            if sub and sub.group(1).split(".")[0] == self.section_number:
                self._new_unit("subsection", subsection_id=sub.group(1), subsection_title=sub.group(2).strip())
                self.last_line = None
                self.last_was_heading_continuable = False
                continue

            if self.last_was_heading_continuable and el.bold and self.current and self.current.unit_type == "faq":
                # Wrapped FAQ question, e.g. "... (Payment incident case" / "1)"
                self.current.faq_question = f"{self.current.faq_question} {text}".strip()
                self.last_line = el
                continue

            self.last_was_heading_continuable = False
            self.add_paragraph_line(el)

        return self._finalise()

    def _finalise(self) -> list[Unit]:
        result = []
        for unit in self.units:
            if unit.unit_type == "faq":
                question = FAQ_COUNTER_RE.sub("", unit.faq_question).strip()
                unit.faq_question = question
                page = unit.paragraphs[0].page if unit.paragraphs else 1
                unit.paragraphs.insert(0, Paragraph(text=f"{unit.faq_id}: {question}", page=page))
            m = CLAUSE_REF_RE.search(unit.text)
            if m:
                unit.clause_ref = m.group(1)
            if unit.paragraphs:
                result.append(unit)
        return result


def build_units(doc: LoadedDocument) -> list[Unit]:
    return _UnitBuilder(doc).build()


def _signature(unit: Unit) -> str:
    """Identity of a unit once identifiers/numbering are masked (values are kept)."""
    if unit.unit_type == "faq":
        body = unit.paragraphs[1].text if len(unit.paragraphs) > 1 else ""
        parts = [unit.faq_question, body]
    else:
        title = re.sub(r"\s+\d+$", "", unit.section_title)
        parts = [unit.unit_type, title, unit.subsection_title, unit.text]
    text = "\n".join(parts)
    text = CODE_RE.sub("<CODE>", text)
    text = ITEM_NUMBER_RE.sub(r"\1 <N>", text)
    if unit.unit_type == "faq":
        text = NODE_RE.sub(r"\1 <N>", text)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _compress_ranges(values: list[str]) -> str:
    nums = sorted({int(v) for v in values if v.isdigit()})
    if not nums or len(nums) != len(values):
        return ", ".join(values)
    ranges, start, prev = [], nums[0], nums[0]
    for n in nums[1:] + [None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        if n is not None:
            start = prev = n
    return ", ".join(ranges)


def deduplicate_units(units: list[Unit]) -> list[Unit]:
    """Merge units that are identical apart from identifiers; keep provenance on the canonical copy."""
    canonical: dict[str, Unit] = {}
    result: list[Unit] = []
    for unit in units:
        sig = _signature(unit)
        if sig not in canonical:
            canonical[sig] = unit
            result.append(unit)
            continue
        keep = canonical[sig]
        keep.duplicates.append(unit.faq_id if unit.unit_type == "faq" else unit.section_number)
        for code in CODE_RE.findall(unit.text):
            if code not in keep.duplicate_codes:
                keep.duplicate_codes.append(code)

    for unit in result:
        if not unit.duplicates:
            continue
        if unit.unit_type == "faq":
            ids = ", ".join(unit.duplicates)
            note = f"(The same question and answer is repeated as FAQ items {ids}.)"
        else:
            nums = _compress_ranges(unit.duplicates)
            note = (
                f"(This clause is repeated with identical content in Section(s) {nums} of this document; "
                f"only the reference codes/numbering differ.)"
            )
        unit.paragraphs.append(type(unit.paragraphs[0])(text=note, page=unit.paragraphs[-1].page))
    return result


def preprocess_document(doc: LoadedDocument, deduplicate: bool = True) -> list[Unit]:
    units = build_units(doc)
    return deduplicate_units(units) if deduplicate else units
