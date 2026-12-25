from app.services.guardrails import extract_figures, unverified_figures

CONTEXT = [
    "Foreclosure Charge (< 24 Months): 3.0% of outstanding principal | Tax: 18% GST Extra",
    "Standard Daily UPI Limit: Up to ₹1,00,000 per calendar day; T+2 business days",
]


def test_figures_are_normalised():
    assert extract_figures("₹1,00,000 and 3.0% and 100000") == {"100000", "3%"}


def test_correct_answer_passes():
    answer = "The charge is 3% of the outstanding principal plus 18% GST, before completing 24 months."
    assert unverified_figures(answer, CONTEXT) == []


def test_changed_or_invented_figures_are_flagged():
    answer = "The charge is 3.49% plus 10% GST and the daily UPI limit is ₹2,00,000."
    assert unverified_figures(answer, CONTEXT) == ["10%", "200000", "3.49%"]
