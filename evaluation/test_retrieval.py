"""Retrieval evaluation against a hand-written question/expected-page dataset.

Usage:
    python -m evaluation.test_retrieval
    python -m evaluation.test_retrieval --dataset evaluation/eval_questions.json --top-k 5
    python -m evaluation.test_retrieval --no-rerank --min-hit-rate 0.8

Exit code is 1 when the measured hit rate falls below ``--min-hit-rate`` so the script can be
used in CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from config import get_settings
from pipeline import MedAssistEngine

DEFAULT_DATASET = Path(__file__).resolve().parent / "eval_questions.json"


@dataclass
class EvalCase:
    id: str
    question: str
    expected_document: str = ""
    expected_pages: list[int] = field(default_factory=list)
    expected_terms: list[str] = field(default_factory=list)
    expect_no_match: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCase":
        return cls(
            id=str(data.get("id") or data["question"][:24]),
            question=str(data["question"]),
            expected_document=str(data.get("expected_document") or ""),
            expected_pages=[int(page) for page in data.get("expected_pages", [])],
            expected_terms=[str(term).lower() for term in data.get("expected_terms", [])],
            expect_no_match=bool(data.get("expect_no_match", False)),
        )


@dataclass
class EvalRow:
    id: str
    question: str
    expected: str
    hit: bool
    hit_rank: int | None
    best_score: float
    retrieval_ms: float
    top_citation: str


def load_dataset(path: Path = DEFAULT_DATASET) -> list[EvalCase]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("cases", payload) if isinstance(payload, dict) else payload
    return [EvalCase.from_dict(item) for item in items]


def _case_matches(case: EvalCase, passage) -> bool:
    document = (passage.document_name or "").lower()
    if case.expected_document and case.expected_document.lower() not in document:
        return False
    if case.expected_pages and passage.page_number not in case.expected_pages:
        return False
    if case.expected_terms:
        # PDF extraction keeps line breaks inside table cells, so compare on collapsed
        # whitespace instead of failing a label because "no alarm\nsound" wraps.
        text = " ".join((passage.text or "").split()).lower()
        if not any(term in text for term in case.expected_terms):
            return False
    return bool(case.expected_pages or case.expected_terms or case.expected_document)


def run_evaluation(
    engine: MedAssistEngine,
    cases: Sequence[EvalCase],
    top_k: int = 5,
    use_reranker: bool | None = None,
    use_evidence: bool = True,
) -> dict[str, Any]:
    """Run every case through the real hybrid retriever and score the ranked list.

    ``use_evidence=False`` reproduces the pre-audit behaviour, where the grounding gate only
    saw the passages and the question (no query-level evidence signals).
    """
    rows: list[EvalRow] = []
    for case in cases:
        result = engine.hybrid_retriever.retrieve(
            case.question, top_k=top_k, use_reranker=use_reranker
        )
        passages = result.passages

        if case.expect_no_match:
            # Score the real grounding gate, not just the raw similarity, so that this case
            # reflects what the application would actually do with the question.
            report = engine.grounding.validate(
                passages,
                task="qa",
                query=case.question,
                evidence=result.evidence if use_evidence else None,
            )
            best = report.max_similarity
            hit = not report.is_sufficient
            rank = 1 if hit else None
        else:
            rank = next(
                (index for index, passage in enumerate(passages, start=1) if _case_matches(case, passage)),
                None,
            )
            hit = rank is not None
            best = max((passage.similarity for passage in passages), default=0.0)

        expected_label = "no relevant passage" if case.expect_no_match else (
            f"{case.expected_document or 'any document'}, pages {case.expected_pages or 'any'}"
        )
        rows.append(
            EvalRow(
                id=case.id,
                question=case.question,
                expected=expected_label,
                hit=hit,
                hit_rank=rank,
                best_score=round(best, 4),
                retrieval_ms=round(result.retrieval_ms, 2),
                top_citation=passages[0].citation if passages else "—",
            )
        )

    evaluated = len(rows)
    hits = sum(1 for row in rows if row.hit)
    reciprocal_ranks = [1.0 / row.hit_rank for row in rows if row.hit and row.hit_rank]
    return {
        "cases": [row.__dict__ for row in rows],
        "evaluated": evaluated,
        "hits": hits,
        "hit_rate": hits / evaluated if evaluated else 0.0,
        "mrr": sum(reciprocal_ranks) / evaluated if evaluated else 0.0,
        "avg_retrieval_ms": (
            sum(row.retrieval_ms for row in rows) / evaluated if evaluated else 0.0
        ),
        "top_k": top_k,
        "reranking": use_reranker if use_reranker is not None else engine.settings.enable_reranker,
    }


def _print_report(report: dict[str, Any], min_hit_rate: float) -> None:
    print("=" * 100)
    print(f"MedAssist retrieval evaluation · top_k={report['top_k']} · reranking={report['reranking']}")
    print("=" * 100)
    for row in report["cases"]:
        status = "PASS" if row["hit"] else "FAIL"
        rank = f"rank {row['hit_rank']}" if row["hit_rank"] else "not found"
        print(f"[{status}] {row['id']:<6} {rank:<10} score={row['best_score']:.3f}  {row['question'][:70]}")
        if not row["hit"]:
            print(f"         expected: {row['expected']} | top hit: {row['top_citation']}")
    print("-" * 100)
    print(f"hit rate @ {report['top_k']}: {report['hit_rate']:.0%} ({report['hits']}/{report['evaluated']})")
    print(f"MRR: {report['mrr']:.3f} · avg retrieval: {report['avg_retrieval_ms']:.0f} ms")
    print("-" * 100)
    passed = report["hit_rate"] >= min_hit_rate
    print(
        f"Result: {'PASS' if passed else 'FAIL'} "
        f"(required hit rate {min_hit_rate:.0%})"
    )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate MedAssist hybrid retrieval.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--min-hit-rate", type=float, default=0.7)
    parser.add_argument("--json", action="store_true", help="Print the raw report as JSON.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cases = load_dataset(args.dataset)
    engine = MedAssistEngine(get_settings())
    if not engine.list_documents():
        print("No documents indexed. Upload a manual (or run scripts/index_sample_manual.py) first.")
        return 2

    report = run_evaluation(
        engine, cases, top_k=args.top_k, use_reranker=False if args.no_rerank else None
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report, args.min_hit_rate)
    return 0 if report["hit_rate"] >= args.min_hit_rate else 1


if __name__ == "__main__":
    sys.exit(main())
