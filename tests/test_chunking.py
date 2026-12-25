from app.services.chunking import chunk_units
from app.services.preprocessing import preprocess_document

REQUIRED = {"source", "category", "page", "section", "doc_title", "effective_date", "unit_type"}


def test_chunks_have_traceable_metadata(loan_doc):
    chunks = chunk_units(preprocess_document(loan_doc), chunk_size=700, chunk_overlap=100)
    assert chunks
    for c in chunks:
        assert REQUIRED <= set(c.metadata)
        assert c.metadata["source"] == "sample_5.pdf"
        assert c.metadata["category"] == "personal_loans"
        assert isinstance(c.metadata["page"], int) and c.metadata["page"] >= 1
        assert all(v is not None for v in c.metadata.values())
        assert c.text.startswith("[FinBase Personal Loans Master Policy")
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunk_size_respected_and_sections_kept_whole(loan_doc):
    chunks = chunk_units(preprocess_document(loan_doc), chunk_size=700, chunk_overlap=100)
    assert max(len(c.text) for c in chunks) <= 760  # header + 700 budget, small separator slack
    foreclosure = [c for c in chunks if c.metadata["subsection"].startswith("6.2")]
    assert len(foreclosure) == 1  # the whole foreclosure rule set stays in one chunk
    assert "3% of the outstanding principal" in foreclosure[0].text


def test_smaller_chunk_size_splits_long_units(loan_doc):
    units = preprocess_document(loan_doc)
    small = chunk_units(units, chunk_size=400, chunk_overlap=50)
    large = chunk_units(units, chunk_size=1000, chunk_overlap=100)
    assert len(small) > len(large)
