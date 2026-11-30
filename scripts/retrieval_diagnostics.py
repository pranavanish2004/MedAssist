"""Print retrieval diagnostics for one or more questions.

Usage:
    python -m scripts.retrieval_diagnostics "What does SPEAKER MALFUNCTION mean?"
    python -m scripts.retrieval_diagnostics --top-k 8 --json "speaker is not working"
    python -m scripts.retrieval_diagnostics --answer "why is my monitor not producing sound?"

The output shows each ranked list (vector, BM25, intent-expanded BM25, coverage, phrases), the
fused ranking, the query plan (identifiers/intents/keyphrases) and the evidence signals the
grounding gate uses. That makes it possible to tell an ingestion problem (text never
extracted) apart from a ranking problem (correct text, wrong order) and from a gate problem.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Iterable

from config import Settings
from pipeline import MedAssistEngine


def _print_rows(title: str, rows: list[dict]) -> None:
    print(f"  {title}:")
    if not rows:
        print("    (none)")
        return
    for row in rows:
        print(
            f"    {row['rank']:>2}. p{row['page']:<4} {row['score']:.4f}  "
            f"{row['document'][:34]:<34} {row['excerpt'][:80]}"
        )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explain one retrieval result.")
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--answer", action="store_true", help="Also run the full answer pipeline.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    engine = MedAssistEngine(Settings())
    if not engine.list_documents():
        print("No documents indexed. Upload a manual first.")
        return 2
    # Load the embedding model first so the reported latency is retrieval, not model loading.
    engine.warm_up()

    payload = []
    for question in args.questions:
        result = engine.hybrid_retriever.retrieve(question, top_k=args.top_k)
        summary = result.diagnostics.summary() if result.diagnostics else {}
        summary["kept"] = [
            {
                "rank": index,
                "page": passage.page_number,
                "document": passage.document_name,
                "chunk_id": passage.chunk_id,
                "score": round(passage.rrf_score, 4),
                "excerpt": " ".join(passage.text.split())[:160],
            }
            for index, passage in enumerate(result.passages, start=1)
        ]
        summary["retrieval_ms"] = round(result.retrieval_ms, 1)

        if args.answer:
            bundle = engine.ask(question)
            summary["answer_mode"] = bundle.mode
            summary["answer"] = bundle.answer
            summary["citations"] = bundle.citations
            summary["grounding"] = bundle.grounding.summary

        payload.append(summary)

        if not args.json:
            print(f"\n=== {question}")
            print(f"  plan: intents={list(result.diagnostics.plan.intents) if result.diagnostics else []} "
                  f"keyphrases={list(result.diagnostics.plan.keyphrases) if result.diagnostics else []} "
                  f"identifiers={list(result.diagnostics.plan.identifiers) if result.diagnostics else []}")
            print(f"  evidence: {result.evidence.summary}")
            _print_rows("vector", summary.get("vector", [])[:args.top_k])
            _print_rows("bm25", summary.get("keyword", [])[:args.top_k])
            if summary.get("expanded"):
                _print_rows("expanded", summary["expanded"][:args.top_k])
            _print_rows("coverage", summary.get("coverage", [])[:args.top_k])
            if summary.get("phrase"):
                _print_rows("phrase", summary["phrase"][:args.top_k])
            _print_rows("fused", summary.get("fused", [])[:args.top_k])
            _print_rows("kept", summary["kept"])
            print(f"  retrieval: {summary['retrieval_ms']:.0f} ms")
            if args.answer:
                print(f"  mode: {summary['answer_mode']}")
                print(f"  grounding: {summary['grounding']}")
                print("  answer:\n" + "\n".join(f"    {line}" for line in summary["answer"].splitlines()))

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
