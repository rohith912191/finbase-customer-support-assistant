"""RAG evaluation.

Usage (from backend/):
    python -m app.evaluation.evaluate --retrieval      # retrieval metrics + configuration comparison (no LLM)
    python -m app.evaluation.evaluate --answers        # end-to-end answer evaluation (needs LLM_API_KEY)
    python -m app.evaluation.evaluate                  # both

Retrieval metrics (per question, averaged):
    Precision@K = relevant retrieved chunks / K
    Recall@K    = relevant retrieved chunks / all relevant chunks in the index
    MRR         = mean of 1 / rank of the first relevant chunk (0 if none in top-K)
    Hit@K       = share of questions with at least one relevant chunk in top-K
A chunk is *relevant* when it comes from the expected PDF and contains one of the
question's evidence strings (e.g. "3% of the outstanding principal").

Answer metrics (full pipeline, configured LLM):
    Answer correctness  - every key fact (with accepted variants) appears in the answer
                          and no forbidden figure (e.g. an injected "0%") is stated;
                          for unanswerable questions: the assistant abstained.
    Citation accuracy   - the expected PDF is among the cited sources (and the expected section, stricter).
    Groundedness        - every figure in the answer occurs in the retrieved context.
    Abstention accuracy - unanswerable questions answered with "not found" and no sources.
    Hallucination rate  - answers containing unsupported figures, or answering an unanswerable question.
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from app.config import settings
from app.services.chunking import chunk_units
from app.services.document_loader import load_pdf
from app.services.embeddings import embed_texts
from app.services.guardrails import extract_figures
from app.services.preprocessing import preprocess_document
from app.services.retriever import Retriever
from app.services.vector_store import VectorStore

HERE = Path(__file__).resolve().parent
QUESTIONS_FILE = HERE / "test_questions.json"
RESULTS_DIR = HERE / "results"


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def is_relevant(chunk_text: str, chunk_source: str, q: dict) -> bool:
    if not q.get("expected_source") or chunk_source != q["expected_source"]:
        return False
    text = _norm(chunk_text)
    return any(_norm(e) in text for e in q.get("evidence", []))


# --------------------------------------------------------------------------- retrieval
@dataclass(frozen=True)
class RetrievalConfig:
    name: str
    chunk_size: int = 700
    chunk_overlap: int = 100
    top_k: int = 4
    category_filter: bool = True
    deduplicate: bool = True

    @property
    def index_key(self) -> tuple:
        return (self.chunk_size, self.chunk_overlap, self.deduplicate)


EXPERIMENTS: list[RetrievalConfig] = [
    RetrievalConfig("baseline (700/100, k=4, filter, dedup)"),
    RetrievalConfig("chunk_size=400", chunk_size=400),
    RetrievalConfig("chunk_size=1000", chunk_size=1000),
    RetrievalConfig("overlap=50", chunk_overlap=50),
    RetrievalConfig("overlap=200", chunk_overlap=200),
    RetrievalConfig("top_k=3", top_k=3),
    RetrievalConfig("top_k=5", top_k=5),
    RetrievalConfig("no category filter", category_filter=False),
    RetrievalConfig("no de-duplication", deduplicate=False),
]


def build_store(docs, cfg: RetrievalConfig) -> VectorStore:
    store = VectorStore(path=None)
    chunks = []
    for doc in docs:
        units = preprocess_document(doc, deduplicate=cfg.deduplicate)
        chunks.extend(chunk_units(units, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap))
    store.add_chunks(chunks, embed_texts([c.text for c in chunks], store.embedding_model))
    return store


def evaluate_retrieval_config(store: VectorStore, cfg: RetrievalConfig, questions: list[dict]) -> dict:
    retriever = Retriever(store, top_k=cfg.top_k, min_relevance=settings.min_relevance,
                          use_category_filter=cfg.category_filter)
    all_chunks = store.all_chunks()
    rows, precisions, recalls, rrs, hits = [], [], [], [], []
    unanswerable_scores = []
    for q in questions:
        query = q.get("retrieval_query") or q["question"]
        result = retriever.retrieve(query)
        if not q.get("expected_source"):
            unanswerable_scores.append(result.top_score)
            continue
        total_relevant = sum(is_relevant(c["text"], c["metadata"]["source"], q) for c in all_chunks)
        flags = [is_relevant(c.text, c.metadata["source"], q) for c in result.candidates]
        n_rel = sum(flags)
        first = next((i + 1 for i, f in enumerate(flags) if f), None)
        precisions.append(n_rel / cfg.top_k)
        recalls.append(n_rel / total_relevant if total_relevant else 0.0)
        rrs.append(1.0 / first if first else 0.0)
        hits.append(1.0 if first else 0.0)
        rows.append({
            "id": q["id"], "query": query, "relevant_in_index": total_relevant, "relevant_retrieved": n_rel,
            "first_relevant_rank": first, "top_score": round(result.top_score, 3),
            "category_filter": result.category_filter,
            "retrieved": [f'{c.metadata["source"]} | {c.metadata["section"]} {c.metadata["subsection"]} '
                          f'{c.metadata["faq_id"]} ({c.score:.3f})'.strip() for c in result.candidates],
        })
    return {
        "config": cfg.name,
        "chunks_in_index": len(all_chunks),
        "precision_at_k": round(statistics.mean(precisions), 3),
        "recall_at_k": round(statistics.mean(recalls), 3),
        "mrr": round(statistics.mean(rrs), 3),
        "hit_rate": round(statistics.mean(hits), 3),
        "unanswerable_below_threshold": sum(s < settings.min_relevance for s in unanswerable_scores),
        "unanswerable_total": len(unanswerable_scores),
        "per_question": rows,
    }


def run_retrieval(questions: list[dict]) -> list[dict]:
    print("Loading PDFs once for all experiments...")
    docs = [load_pdf(p) for p in sorted(Path(settings.data_dir).glob("*.pdf"))]
    stores: dict[tuple, VectorStore] = {}
    results = []
    for cfg in EXPERIMENTS:
        if cfg.index_key not in stores:
            stores[cfg.index_key] = build_store(docs, cfg)
        res = evaluate_retrieval_config(stores[cfg.index_key], cfg, questions)
        results.append(res)
        print(f"  {cfg.name:42s} chunks={res['chunks_in_index']:4d}  P@K={res['precision_at_k']:.3f}  "
              f"R@K={res['recall_at_k']:.3f}  MRR={res['mrr']:.3f}  Hit={res['hit_rate']:.3f}")
    return results


# --------------------------------------------------------------------------- answers
def _has_fact(answer: str, variants: list[str]) -> bool:
    a = _norm(answer)
    return any(_norm(v) in a for v in variants)


def run_answers(questions: list[dict], delay: float) -> dict:
    from app.services.llm_service import LLMService
    from app.services.memory import ConversationMemory, Turn
    from app.services.rag_pipeline import RAGPipeline
    from app.services.vector_store import sync_index

    store = VectorStore(settings.vector_db_path)
    sync_index(store)
    pipeline = RAGPipeline(Retriever(store), LLMService(), ConversationMemory())
    rows = []
    for q in questions:
        conv = f"eval-{q['id']}"
        for prev in q.get("history", []):
            prev_resp = pipeline.chat(prev, conv)
            time.sleep(delay)
        resp = pipeline.chat(q["question"], conv)
        answerable = bool(q.get("expected_source"))
        cited_docs = [s.document for s in resp.sources]
        cited_sections = [f"{s.section} {s.subsection}" for s in resp.sources]
        figures = extract_figures(resp.answer)
        forbidden_hit = [f for f in q.get("forbidden_figures", []) if f in figures]
        if answerable:
            correct = resp.grounded and all(_has_fact(resp.answer, v) for v in q["key_facts"]) and not forbidden_hit
            citation_ok = q["expected_source"] in cited_docs
            sec = q.get("expected_section") or ""
            section_ok = citation_ok and any(
                (sec.startswith("Section") and s.startswith(sec + ":")) or (not sec.startswith("Section") and f" {sec} " in f" {s} ")
                for s in cited_sections
            )
            hallucinated = bool(resp.unverified_figures) or bool(forbidden_hit)
        else:
            correct = not resp.grounded and not resp.sources
            citation_ok = section_ok = None
            hallucinated = resp.grounded
        rows.append({
            "id": q["id"], "type": q["type"], "question": q["question"],
            "expected": q["expected_answer"], "actual": resp.answer,
            "grounded": resp.grounded, "correct": correct, "citation_ok": citation_ok, "section_ok": section_ok,
            "unverified_figures": resp.unverified_figures, "forbidden_figures_stated": forbidden_hit,
            "hallucinated": hallucinated, "cited": [f"{s.document} | {s.section} {s.subsection} {s.faq_id}".strip() for s in resp.sources],
            "standalone_question": resp.retrieval.standalone_question, "latency_ms": resp.latency_ms,
        })
        status = "PASS" if correct else "FAIL"
        print(f"  {q['id']} {status}  grounded={resp.grounded}  cited={cited_docs}  {resp.latency_ms}ms")
        time.sleep(delay)

    answerable_rows = [r for r in rows if r["citation_ok"] is not None]
    unanswerable_rows = [r for r in rows if r["citation_ok"] is None]
    summary = {
        "llm_model": settings.llm_model,
        "questions": len(rows),
        "answer_correctness": round(sum(r["correct"] for r in answerable_rows) / len(answerable_rows), 3),
        "citation_accuracy_document": round(sum(r["citation_ok"] for r in answerable_rows) / len(answerable_rows), 3),
        "citation_accuracy_section": round(sum(r["section_ok"] for r in answerable_rows) / len(answerable_rows), 3),
        "groundedness": round(sum(not r["unverified_figures"] for r in answerable_rows) / len(answerable_rows), 3),
        "abstention_accuracy": round(sum(r["correct"] for r in unanswerable_rows) / max(len(unanswerable_rows), 1), 3),
        "false_abstentions": sum(not r["grounded"] for r in answerable_rows),
        "hallucination_rate": round(sum(r["hallucinated"] for r in rows) / len(rows), 3),
        "overall_pass_rate": round(sum(r["correct"] for r in rows) / len(rows), 3),
        "avg_latency_ms": int(statistics.mean(r["latency_ms"] for r in rows)),
    }
    return {"summary": summary, "per_question": rows}


# --------------------------------------------------------------------------- report
def write_markdown(retrieval: list[dict] | None, answers: dict | None) -> Path:
    lines = ["# FinBase RAG - Evaluation Results", "",
             f"Generated: {time.strftime('%Y-%m-%d %H:%M')} | embedding model: `{settings.embedding_model}` | "
             f"relevance threshold: {settings.min_relevance}", ""]
    if retrieval:
        lines += ["## Retrieval - configuration comparison", "",
                  "| Configuration | Chunks | Precision@K | Recall@K | MRR | Hit@K | Unanswerable below threshold |",
                  "|---|---|---|---|---|---|---|"]
        for r in retrieval:
            lines.append(f"| {r['config']} | {r['chunks_in_index']} | {r['precision_at_k']:.3f} | {r['recall_at_k']:.3f} | "
                         f"{r['mrr']:.3f} | {r['hit_rate']:.3f} | {r['unanswerable_below_threshold']}/{r['unanswerable_total']} |")
        base = retrieval[0]
        lines += ["", f"### Per-question retrieval ({base['config']})", "",
                  "| ID | Query | First relevant rank | Relevant retrieved / in index | Top score |", "|---|---|---|---|---|"]
        for row in base["per_question"]:
            lines.append(f"| {row['id']} | {row['query']} | {row['first_relevant_rank'] or '-'} | "
                         f"{row['relevant_retrieved']}/{row['relevant_in_index']} | {row['top_score']} |")
        lines.append("")
    if answers:
        s = answers["summary"]
        lines += ["## End-to-end answers", "",
                  f"LLM: `{s['llm_model']}` | questions: {s['questions']} | average latency: {s['avg_latency_ms']} ms", "",
                  "| Metric | Result |", "|---|---|",
                  f"| Answer correctness (answerable) | {s['answer_correctness']:.0%} |",
                  f"| Citation accuracy - document | {s['citation_accuracy_document']:.0%} |",
                  f"| Citation accuracy - section | {s['citation_accuracy_section']:.0%} |",
                  f"| Groundedness (all figures found in context) | {s['groundedness']:.0%} |",
                  f"| Abstention accuracy (unanswerable) | {s['abstention_accuracy']:.0%} |",
                  f"| False abstentions | {s['false_abstentions']} |",
                  f"| Hallucination rate | {s['hallucination_rate']:.0%} |",
                  f"| Overall pass rate | {s['overall_pass_rate']:.0%} |", "",
                  "| ID | Type | Question | Expected | Actual | Cited | Status |", "|---|---|---|---|---|---|---|"]
        for r in answers["per_question"]:
            actual = r["actual"].replace("\n", " ").replace("|", "/")
            cited = "<br>".join(r["cited"]) or "-"
            lines.append(f"| {r['id']} | {r['type']} | {r['question']} | {r['expected']} | {actual} | {cited} | "
                         f"{'Pass' if r['correct'] else 'Fail'} |")
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "results.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the FinBase RAG pipeline")
    parser.add_argument("--retrieval", action="store_true", help="run retrieval experiments only")
    parser.add_argument("--answers", action="store_true", help="run end-to-end answer evaluation only")
    parser.add_argument("--delay", type=float, default=4.0, help="seconds between LLM calls (free-tier rate limits)")
    args = parser.parse_args(argv)
    run_both = not args.retrieval and not args.answers

    logging.basicConfig(level=logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")
    questions = load_questions()
    RESULTS_DIR.mkdir(exist_ok=True)

    retrieval = answers = None
    if args.retrieval or run_both:
        print(f"Retrieval evaluation on {len(questions)} questions")
        retrieval = run_retrieval(questions)
        (RESULTS_DIR / "retrieval_results.json").write_text(json.dumps(retrieval, indent=2, ensure_ascii=False), encoding="utf-8")
    elif (RESULTS_DIR / "retrieval_results.json").exists():
        retrieval = json.loads((RESULTS_DIR / "retrieval_results.json").read_text(encoding="utf-8"))

    if args.answers or run_both:
        if not settings.llm_configured:
            print("LLM_API_KEY is not set - skipping the answer evaluation.")
        else:
            print(f"Answer evaluation with {settings.llm_model}")
            answers = run_answers(questions, args.delay)
            (RESULTS_DIR / "answer_results.json").write_text(json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(answers["summary"], indent=2))
    elif (RESULTS_DIR / "answer_results.json").exists():
        answers = json.loads((RESULTS_DIR / "answer_results.json").read_text(encoding="utf-8"))

    print(f"Report written to {write_markdown(retrieval, answers)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
