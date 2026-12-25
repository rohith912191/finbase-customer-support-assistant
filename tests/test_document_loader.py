import re

from app.services.document_loader import Line, Table


def _all_text(doc):
    parts = []
    for el in doc.elements:
        if isinstance(el, Line):
            parts.append(el.text)
        else:
            parts.extend(" ".join(r) for r in [el.header, *el.rows])
    return "\n".join(parts)


def test_document_metadata_parsed(loan_doc):
    assert loan_doc.source == "sample_5.pdf"
    assert loan_doc.category == "personal_loans"
    assert loan_doc.title == "FinBase Personal Loans Master Policy & Operational Manual"
    assert loan_doc.doc_code == "FB-POL-PL-2026-V4"
    assert loan_doc.effective_date == "October 1, 2026"
    assert loan_doc.num_pages == 26


def test_rupee_glyph_is_restored(loan_doc):
    text = _all_text(loan_doc)
    assert "₹25,000" in text  # minimum salary
    assert "₹15,00,000" in text  # maximum loan
    assert not re.search(r"\bI\d", text), "rupee glyph must not be extracted as the letter I"


def test_tables_keep_header_and_values(loan_doc):
    tables = [e for e in loan_doc.elements if isinstance(e, Table)]
    slab = next(t for t in tables if t.header[0] == "Loan Slab Code")
    assert slab.rows[0][:3] == ["PL-MICRO", "₹50,000", "₹1,50,000"]
    fees = next(t for t in tables if t.header[0] == "Fee Category")
    row = next(r for r in fees.rows if r[0].startswith("Foreclosure Charge (< 24"))
    assert row[1] == "3.0% of outstanding principal"


def test_table_continuing_on_next_page_inherits_header(payments_doc):
    tables = [e for e in payments_doc.elements if isinstance(e, Table)]
    cont = next(t for t in tables if t.rows and t.rows[0][0] == "PAY-ERR-504")
    assert cont.continuation
    assert cont.header == ["Protocol ID", "Response Code", "System Meaning", "Customer Message", "Action"]
