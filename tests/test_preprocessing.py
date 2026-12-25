from app.services.document_loader import Table
from app.services.preprocessing import (
    Paragraph,
    Unit,
    clean_text,
    deduplicate_units,
    preprocess_document,
    table_to_lines,
)


def test_clean_text_keeps_figures_and_removes_markup():
    raw = "Penalty of **1.00%**  is   deducted ,  T+2 business days and ₹1,00,000\u00a0limit"
    assert clean_text(raw) == "Penalty of 1.00% is deducted, T+2 business days and ₹1,00,000 limit"


def test_table_rows_rendered_with_column_names():
    t = Table(header=["Tenure", "Rate"], rows=[["1 year", "7.50% p.a."]], page=1, y0=0)
    assert table_to_lines(t) == ["Tenure: 1 year | Rate: 7.50% p.a."]


def _unit(section, text, **kw):
    return Unit(
        source="x.pdf", category="c", category_label="C", doc_title="T", doc_code="D", effective_date="E",
        unit_type="section", section_number=section, section_title=f"Standards {section}",
        paragraphs=[Paragraph(text=text, page=1)], **kw,
    )


def test_dedup_merges_only_when_codes_differ():
    a = _unit("4", "Rule 4.1: Limit ₹5,000. Code PAY-ERR-401")
    b = _unit("5", "Rule 5.1: Limit ₹5,000. Code PAY-ERR-501")
    c = _unit("6", "Rule 6.1: Limit ₹9,000. Code PAY-ERR-601")  # different value -> must stay
    result = deduplicate_units([a, b, c])
    assert [u.section_number for u in result] == ["4", "6"]
    assert result[0].duplicates == ["5"]
    assert "PAY-ERR-501" in result[0].duplicate_codes


def test_loan_policy_sections_and_faqs(loan_doc):
    units = preprocess_document(loan_doc)
    foreclosure = next(u for u in units if u.subsection_id == "6.2")
    assert foreclosure.subsection_title == "Foreclosure Charges & Rules"
    assert "3% of the outstanding principal" in foreclosure.text
    assert "1.5% of the outstanding principal" in foreclosure.text
    assert foreclosure.pages == [3]

    faqs = [u for u in units if u.unit_type == "faq"]
    assert len(faqs) == 10  # 100 FAQ items = 10 unique Q&As repeated 10 times
    q1 = next(u for u in faqs if u.faq_id == "Q001")
    assert q1.faq_question == "What is the foreclosure charge if I close my personal loan in 18 months?"
    assert q1.clause_ref == "PL-REG-001"
    assert q1.duplicates == [f"Q{n:03d}" for n in range(11, 100, 10)]


def test_table_of_contents_is_dropped(loan_doc):
    units = preprocess_document(loan_doc, deduplicate=False)
    assert not any("](#section-" in u.text for u in units)
