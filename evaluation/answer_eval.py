"""End-to-end answer evaluation: citation accuracy, refusal accuracy and faithfulness.

The retrieval benchmark (``evaluation.test_retrieval``) only checks that the right page is
*retrieved*. This benchmark runs every case through the full ``engine.ask`` pipeline
(retrieval, grounding gate, generation, citation validation) and scores what the user sees:

=========================  ================================================================
metric                     definition
=========================  ================================================================
answer rate                answerable cases that produced an answer (not refused)
refusal accuracy           unanswerable cases that were refused / reported insufficient
citation rate              answered cases with at least one resolvable [S#] citation
citation precision         cited passages on an expected page, over all cited passages
citation hit rate          answered cases where at least one citation is on an expected page
faithfulness (optional)    cited claims judged supported by their cited passage (LLM judge)
end-to-end latency         retrieval + generation time per question
=========================  ================================================================

Usage:
    python -m evaluation.answer_eval
    python -m evaluation.answer_eval --dataset evaluation/eval_mp5_questions.json
    python -m evaluation.answer_eval --judge --delay 4      # Gemini faithfulness judge
    python -m evaluation.answer_eval --json report.json

Without ``GEMINI_API_KEY`` the pipeline runs in extractive mode, so citation numbers describe
the retrieval + grounding layers only. Exit code is 1 when citation precision falls below
``--min-citation-precision`` so the script can gate CI.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from evaluation.test_retrieval import DEFAULT_DATASET, EvalCase, load_dataset
from generation.grounding import collect_citations

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = """You are a strict fact-checking judge for a retrieval-augmented \
assistant that answers questions from medical device service manuals.

You receive an ANSWER whose sentences carry citations such as [S1] and the cited SOURCES.
For every sentence or bullet in the ANSWER that makes a factual or procedural claim, decide
whether the cited source text explicitly supports it. Paraphrase is fine; added values, causes,
steps or codes that are not in the cited source are NOT supported. Sentences without a claim
(greetings, safety boilerplate such as "perform only if qualified") are ignored.

Return only JSON: {"claims": <number of claims checked>, "supported": <number supported>,
"unsupported": ["<short quote of each unsupported claim>"]}"""


@dataclass
class AnswerCaseResult:
    id: str
    question: str
    expect_no_match: bool
    mode: str
    answered: bool
    correct_refusal: bool | None
    cited_labels: list[int] = field(default_factory=list)
    cited_sources: list[str] = field(default_factory=list)
    correct_citations: int = 0
    citation_hit: bool | None = None
    claims: int | None = None
    supported_claims: int | None = None
    unsupported: list[str] = field(default_factory=list)
    total_ms: float = 0.0
    error: str | None = None


def _passage_matches(case: EvalCase, passage) -> bool:
    """Is this cited passage on one of the pages the case expects?"""
    document = (passage.document_name or "").lower()
    if case.expected_document and case.expected_document.lower() not in document:
        return False
    if case.expected_pages:
        return passage.page_number in case.expected_pages
    if case.expected_terms:
        text = " ".join((passage.text or "").split()).lower()
        return any(term in text for term in case.expected_terms)
    return bool(case.expected_document)


def _is_refusal(bundle) -> bool:
    if bundle.mode == "refused":
        return True
    warnings = " ".join(bundle.validation.warnings or [])
    return "insufficient" in warnings.lower() and not bundle.validation.is_grounded


def _parse_judge(text: str) -> tuple[int, int, list[str]] | None:
    match = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
        claims = int(payload.get("claims", 0))
        supported = int(payload.get("supported", 0))
        unsupported = [str(item)[:200] for item in payload.get("unsupported", []) or []]
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
    claims = max(0, claims)
    return claims, max(0, min(supported, claims)), unsupported


def judge_faithfulness(engine, bundle, labels: Sequence[int]) -> tuple[int, int, list[str]] | None:
    """Ask Gemini whether each cited claim is supported by the passage it cites."""
    if not engine.generator.available or not labels:
        return None
    sources = []
    for label in labels:
        if 1 <= label <= len(bundle.passages):
            passage = bundle.passages[label - 1]
            text = " ".join((passage.text or "").split())[:1800]
            sources.append(f"[S{label}] ({passage.citation})\n{text}")
    prompt = f"ANSWER\n{bundle.answer}\n\nSOURCES\n" + "\n\n".join(sources)
    try:
        result = engine.generator.generate(
            prompt,
            system_prompt=JUDGE_SYSTEM_PROMPT,
            temperature=0.0,
            max_output_tokens=600,
            response_mime_type="application/json",
        )
    except Exception as exc:  # the judge is optional; a failed call skips the case
        logger.warning("Faithfulness judge failed: %s", exc)
        return None
    return _parse_judge(result.text)


def evaluate_case(engine, case: EvalCase, judge: bool = False, top_k: int | None = None) -> AnswerCaseResult:
    started = time.perf_counter()
    try:
        bundle = engine.ask(case.question, top_k=top_k)
    except Exception as exc:  # one broken case must not stop the benchmark
        return AnswerCaseResult(
            id=case.id,
            question=case.question,
            expect_no_match=case.expect_no_match,
            mode="error",
            answered=False,
            correct_refusal=False if case.expect_no_match else None,
            error=str(exc),
        )
    elapsed = (time.perf_counter() - started) * 1000

    refused = _is_refusal(bundle)
    labels = [label for label in collect_citations(bundle.answer) if 1 <= label <= len(bundle.passages)]
    cited = [bundle.passages[label - 1] for label in labels]
    correct = sum(1 for passage in cited if _passage_matches(case, passage))

    result = AnswerCaseResult(
        id=case.id,
        question=case.question,
        expect_no_match=case.expect_no_match,
        mode=bundle.mode,
        answered=not refused,
        correct_refusal=refused if case.expect_no_match else None,
        cited_labels=labels,
        cited_sources=[passage.citation for passage in cited],
        correct_citations=correct,
        citation_hit=(correct > 0) if (not case.expect_no_match and not refused) else None,
        total_ms=round(elapsed, 1),
        error=bundle.error,
    )
    if judge and not refused and bundle.mode == "gemini":
        verdict = judge_faithfulness(engine, bundle, labels)
        if verdict is not None:
            result.claims, result.supported_claims, result.unsupported = verdict
    return result


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def summarise(results: Sequence[AnswerCaseResult]) -> dict[str, Any]:
    answerable = [row for row in results if not row.expect_no_match]
    unanswerable = [row for row in results if row.expect_no_match]
    answered = [row for row in answerable if row.answered]
    with_citations = [row for row in answered if row.cited_labels]
    cited_total = sum(len(row.cited_labels) for row in answered)
    cited_correct = sum(row.correct_citations for row in answered)
    judged = [row for row in answered if row.claims is not None]
    claims = sum(row.claims or 0 for row in judged)
    supported = sum(row.supported_claims or 0 for row in judged)
    latencies = sorted(row.total_ms for row in results if row.mode != "error")
    p95 = latencies[min(len(latencies) - 1, round(0.95 * (len(latencies) - 1)))] if latencies else 0.0

    return {
        "cases": len(results),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "answer_rate": _ratio(len(answered), len(answerable)),
        "refusal_accuracy": _ratio(sum(1 for row in unanswerable if row.correct_refusal), len(unanswerable)),
        "citation_rate": _ratio(len(with_citations), len(answered)),
        "citation_precision": _ratio(cited_correct, cited_total),
        "citation_hit_rate": _ratio(sum(1 for row in answered if row.citation_hit), len(answered)),
        "faithfulness": _ratio(supported, claims),
        "judged_answers": len(judged),
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        "p95_latency_ms": p95,
        "modes": sorted({row.mode for row in results}),
        "errors": sum(1 for row in results if row.mode == "error"),
    }


def run_answer_evaluation(
    engine,
    cases: Sequence[EvalCase],
    judge: bool = False,
    delay_seconds: float = 0.0,
    top_k: int | None = None,
    progress=None,
) -> dict[str, Any]:
    """Run every case through ``engine.ask`` and score the answers.

    Runtime metrics recording is paused for the run so the dashboard keeps showing real usage.
    ``progress`` is an optional ``callable(done, total)`` used by the Streamlit page.
    """
    previous = getattr(engine, "record_metrics", True)
    engine.record_metrics = False
    results: list[AnswerCaseResult] = []
    try:
        for index, case in enumerate(cases, start=1):
            results.append(evaluate_case(engine, case, judge=judge, top_k=top_k))
            if progress is not None:
                progress(index, len(cases))
            if delay_seconds > 0 and index < len(cases) and engine.generator.available:
                time.sleep(delay_seconds)  # stay under free-tier Gemini rate limits
    finally:
        engine.record_metrics = previous

    summary = summarise(results)
    summary["judge"] = judge
    summary["results"] = [asdict(row) for row in results]
    return summary


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def print_report(report: dict[str, Any]) -> None:
    print("=" * 100)
    print(f"MedAssist answer evaluation · modes={','.join(report['modes'])} · judge={report['judge']}")
    print("=" * 100)
    for row in report["results"]:
        if row["expect_no_match"]:
            status = "PASS" if row["correct_refusal"] else "FAIL"
            detail = "refused" if row["correct_refusal"] else f"answered ({row['mode']})"
        elif not row["answered"]:
            status, detail = "MISS", "refused"
        else:
            status = "PASS" if row["citation_hit"] else "FAIL"
            detail = f"{row['correct_citations']}/{len(row['cited_labels'])} citations on expected page"
            if row["claims"] is not None:
                detail += f" · faithful {row['supported_claims']}/{row['claims']}"
        print(f"[{status}] {row['id']:<22} {detail:<48} {row['question'][:50]}")
    print("-" * 100)
    print(f"answer rate          {_fmt(report['answer_rate'])}  ({report['answerable']} answerable cases)")
    print(f"refusal accuracy     {_fmt(report['refusal_accuracy'])}  ({report['unanswerable']} unanswerable cases)")
    print(f"citation rate        {_fmt(report['citation_rate'])}")
    print(f"citation precision   {_fmt(report['citation_precision'])}")
    print(f"citation hit rate    {_fmt(report['citation_hit_rate'])}")
    print(f"faithfulness         {_fmt(report['faithfulness'])}  ({report['judged_answers']} judged answers)")
    print(f"latency              avg {report['avg_latency_ms']:.0f} ms · p95 {report['p95_latency_ms']:.0f} ms")
    print("=" * 100)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate MedAssist answers end to end.")
    parser.add_argument("--dataset", type=Path, action="append", help="Repeatable; default: demo set")
    parser.add_argument("--judge", action="store_true", help="Score faithfulness with Gemini")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds between Gemini questions")
    parser.add_argument("--limit", type=int, default=0, help="Only run the first N cases")
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-citation-precision", type=float, default=0.0)
    parser.add_argument("--json", type=Path, help="Write the full report to this file")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.WARNING)
    from config import get_settings
    from pipeline import MedAssistEngine

    engine = MedAssistEngine(get_settings())
    documents = {record.document_name for record in engine.list_documents()}
    if not documents:
        print("No documents indexed. Run scripts/index_sample_manual.py first.")
        return 2

    cases: list[EvalCase] = []
    for dataset in args.dataset or [DEFAULT_DATASET]:
        loaded = load_dataset(dataset)
        usable = [case for case in loaded if case.expect_no_match or not case.expected_document
                  or case.expected_document in documents]
        skipped = len(loaded) - len(usable)
        if skipped:
            print(f"Skipping {skipped} case(s) from {dataset.name}: their manual is not indexed.")
        cases.extend(usable)
    if args.limit:
        cases = cases[: args.limit]
    if args.judge and not engine.generator.available:
        print("--judge needs GEMINI_API_KEY; running without the faithfulness judge.")

    report = run_answer_evaluation(
        engine, cases, judge=args.judge, delay_seconds=args.delay, top_k=args.top_k or None
    )
    print_report(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report written to {args.json}")
    precision = report["citation_precision"] or 0.0
    return 0 if precision >= args.min_citation_precision else 1


if __name__ == "__main__":
    sys.exit(main())
