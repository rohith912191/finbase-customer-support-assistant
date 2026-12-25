"""Hallucination safeguards that run after generation.

Numerical verification: every figure in the generated answer (amounts, percentages,
counts, durations) must appear in the retrieved context. Numbers are normalised
before comparison so "₹1,00,000" == "100000" and "3.0%" == "3%", but a changed
value ("3.49%" vs "3%") or a computed figure that is not in the source is flagged.
"""
from __future__ import annotations

import re

FIGURE_RE = re.compile(r"(?<![\w.])(?:₹\s?)?(\d[\d,]*(?:\.\d+)?)(\s?%)?")


def _normalise(number: str, percent: bool) -> str:
    raw = number.replace(",", "")
    try:
        value = float(raw)
    except ValueError:
        return raw
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return f"{text}%" if percent else text


def extract_figures(text: str) -> set[str]:
    figures = set()
    for m in FIGURE_RE.finditer(text):
        number, pct = m.group(1).rstrip(",."), bool(m.group(2))
        if number:
            figures.add(_normalise(number, pct))
    return figures


def unverified_figures(answer: str, context_texts: list[str]) -> list[str]:
    """Figures stated in the answer that do not occur anywhere in the retrieved context."""
    context = extract_figures("\n".join(context_texts))
    # A bare number in the answer is also supported by the same number used as a percentage in context.
    context_plain = context | {c.rstrip("%") for c in context}
    missing = []
    for fig in sorted(extract_figures(answer)):
        ok = fig in context if fig.endswith("%") else fig in context_plain
        if not ok:
            missing.append(fig)
    return missing
