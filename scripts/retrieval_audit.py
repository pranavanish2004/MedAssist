"""Retrieval audit: fair before/after comparison and fusion-strategy ablation.

Usage:
    python -m scripts.retrieval_audit                 # every profile
    python -m scripts.retrieval_audit --profile improved
    python -m scripts.retrieval_audit --failures
    python -m scripts.retrieval_audit --json

Every profile assigns the same ``Settings`` object to the engine, the hybrid retriever and the
grounding validator, so the "baseline" row really is the pre-audit retrieval *and* gating
behaviour instead of the new pipeline with old numbers printed next to it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence

from config import Settings
from evaluation.test_retrieval import EvalCase, _case_matches, load_dataset
from pipeline import MedAssistEngine

DATASETS = {
    "mp5": Path("evaluation/eval_mp5_questions.json"),
    "mx500": Path("evaluation/eval_questions.json"),
}

# Retrieval + gating profiles. "baseline" is the behaviour before the audit.
PROFILES: dict[str, dict[str, Any]] = {
    "baseline": dict(
        vector_top_k=8,
        keyword_top_k=8,
        coverage_weight=0.0,
        expansion_weight=0.0,
        phrase_weight=0.0,
        identifier_boost=0.0,
        max_chunks_per_page=0,
        enable_query_expansion=False,
        enable_phrase_search=False,
        require_known_identifiers=False,
        require_distinctive_term=False,
        fusion_strategy="rrf",
        _use_evidence=False,
    ),
    "rrf": dict(fusion_strategy="rrf"),
    "rrf_cov1.2": dict(fusion_strategy="rrf", coverage_weight=1.2),
    "rrf_cov1.5": dict(fusion_strategy="rrf", coverage_weight=1.5),
    "rrf_cov2.0": dict(fusion_strategy="rrf", coverage_weight=2.0),
    "score": dict(fusion_strategy="score"),
    "score_cov1.2": dict(fusion_strategy="score", coverage_weight=1.2),
    "score_cov1.5": dict(fusion_strategy="score", coverage_weight=1.5),
    "multi_scale0.3": dict(fusion_strategy="multi_scale_rrf", best_rank_weight=0.3),
    "multi_scale0.5": dict(fusion_strategy="multi_scale_rrf", best_rank_weight=0.5),
    "ms0.3_cov1.2": dict(
        fusion_strategy="multi_scale_rrf", best_rank_weight=0.3, coverage_weight=1.2
    ),
    "ms0.3_cov1.5": dict(
        fusion_strategy="multi_scale_rrf", best_rank_weight=0.3, coverage_weight=1.5
    ),
    "ms0.5_cov1.2": dict(
        fusion_strategy="multi_scale_rrf", best_rank_weight=0.5, coverage_weight=1.2
    ),
    # Current defaults without / with automatic device scoping, so the effect of scoping on
    # the wrong-manual rate is measured on its own.
    "improved_no_scope": dict(auto_scope_documents=False),
    "improved": dict(),
}

# The fusion ablation above predates device scoping; keep those rows comparable with the
# published numbers by running them unscoped. Only "improved" uses every current default.
for _name, _profile in PROFILES.items():
    if _name != "improved":
        _profile.setdefault("auto_scope_documents", False)


@dataclass
class CaseResult:
    id: str
    positive: bool
    hit: bool
    rank: int | None
    refused: bool
    wrong_manual: bool
    retrieval_ms: float


@dataclass
class Metrics:
    label: str
    cases: int = 0
    positives: int = 0
    negatives: int = 0
    hit1: float = 0.0
    hit3: float = 0.0
    hit5: float = 0.0
    mrr5: float = 0.0
    rejection: float = 0.0
    wrong_manual: float = 0.0
    avg_ms: float = 0.0
    p95_ms: float = 0.0
    rows: list[CaseResult] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "cases": self.cases,
            "positives": self.positives,
            "negatives": self.negatives,
            "hit@1": round(self.hit1, 4),
            "hit@3": round(self.hit3, 4),
            "hit@5": round(self.hit5, 4),
            "mrr@5": round(self.mrr5, 4),
            "rejection": round(self.rejection, 4),
            "wrong_manual": round(self.wrong_manual, 4),
            "avg_ms": round(self.avg_ms, 1),
            "p95_ms": round(self.p95_ms, 1),
        }


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def apply_profile(engine: MedAssistEngine, profile: dict[str, Any]) -> bool:
    """Assign one Settings object to every component; return whether evidence gating is on."""
    use_evidence = bool(profile.get("_use_evidence", True))
    overrides = {key: value for key, value in profile.items() if not key.startswith("_")}
    settings = Settings(data_dir=engine.settings.data_dir, **overrides)
    engine.settings = settings
    engine.hybrid_retriever.settings = settings
    engine.grounding.settings = settings
    return use_evidence


def _metrics_from_rows(label: str, rows: list[CaseResult]) -> Metrics:
    positives = [row for row in rows if row.positive]
    negatives = [row for row in rows if not row.positive]
    latencies = [row.retrieval_ms for row in rows]
    return Metrics(
        label=label,
        cases=len(rows),
        positives=len(positives),
        negatives=len(negatives),
        hit1=sum(1 for row in positives if row.rank == 1) / len(positives) if positives else 0.0,
        hit3=(
            sum(1 for row in positives if row.rank and row.rank <= 3) / len(positives)
            if positives
            else 0.0
        ),
        hit5=(
            sum(1 for row in positives if row.rank and row.rank <= 5) / len(positives)
            if positives
            else 0.0
        ),
        mrr5=(
            mean(1.0 / row.rank if row.rank and row.rank <= 5 else 0.0 for row in positives)
            if positives
            else 0.0
        ),
        rejection=(
            sum(1 for row in negatives if row.refused) / len(negatives) if negatives else 0.0
        ),
        wrong_manual=(
            sum(1 for row in positives if row.wrong_manual) / len(positives) if positives else 0.0
        ),
        avg_ms=mean(latencies) if latencies else 0.0,
        p95_ms=_percentile(latencies, 0.95),
        rows=rows,
    )


def evaluate(
    engine: MedAssistEngine, cases: Sequence[EvalCase], use_evidence: bool, top_k: int = 5
) -> Metrics:
    rows: list[CaseResult] = []
    for case in cases:
        result = engine.hybrid_retriever.retrieve(case.question, top_k=top_k, use_reranker=False)
        passages = result.passages
        top_document = passages[0].document_name.lower() if passages else ""

        if case.expect_no_match:
            report = engine.grounding.validate(
                passages,
                task="qa",
                query=case.question,
                evidence=result.evidence if use_evidence else None,
            )
            rows.append(
                CaseResult(
                    id=case.id,
                    positive=False,
                    hit=not report.is_sufficient,
                    rank=None,
                    refused=not report.is_sufficient,
                    wrong_manual=False,
                    retrieval_ms=result.retrieval_ms,
                )
            )
            continue

        rank = next(
            (
                index
                for index, passage in enumerate(passages, start=1)
                if _case_matches(case, passage)
            ),
            None,
        )
        wrong = bool(
            case.expected_document
            and top_document
            and case.expected_document.lower() not in top_document
        )
        rows.append(
            CaseResult(
                id=case.id,
                positive=True,
                hit=rank is not None and rank <= top_k,
                rank=rank,
                refused=False,
                wrong_manual=wrong,
                retrieval_ms=result.retrieval_ms,
            )
        )
    return _metrics_from_rows("", rows)


def _print(label: str, per_dataset: dict[str, Metrics], combined: Metrics) -> None:
    def fmt(metric: Metrics) -> str:
        return (
            f"hit@1 {metric.hit1:5.0%} hit@3 {metric.hit3:5.0%} hit@5 {metric.hit5:5.0%} "
            f"MRR@5 {metric.mrr5:.3f} reject {metric.rejection:5.0%} "
            f"wrong-manual {metric.wrong_manual:5.0%} "
            f"avg {metric.avg_ms:6.0f}ms p95 {metric.p95_ms:6.0f}ms"
        )

    print(f"\n=== {label} ===")
    for name, metric in per_dataset.items():
        print(f"  {name:<6} ({metric.positives}+{metric.negatives}) {fmt(metric)}")
    print(f"  {'all':<6} ({combined.positives}+{combined.negatives}) {fmt(combined)}")


def _latency_report(engine: MedAssistEngine, datasets: dict[str, list[EvalCase]]) -> int:
    """Warm retrieval latency per query (model already loaded, index already built)."""
    questions = [case.question for cases in datasets.values() for case in cases]
    for question in questions[:5]:  # discard warm-up queries
        engine.hybrid_retriever.retrieve(question, top_k=5, use_reranker=False)

    latencies: list[float] = []
    for _repeat in range(2):
        for question in questions:
            result = engine.hybrid_retriever.retrieve(question, top_k=5, use_reranker=False)
            latencies.append(result.retrieval_ms)

    print(
        f"Retrieval latency over {len(latencies)} warm queries: "
        f"avg {mean(latencies):.0f} ms · p50 {_percentile(latencies, 0.5):.0f} ms · "
        f"p95 {_percentile(latencies, 0.95):.0f} ms · max {max(latencies):.0f} ms"
    )
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit MedAssist retrieval quality.")
    parser.add_argument("--profile", default="all")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--failures", action="store_true", help="List failing cases per profile.")
    parser.add_argument(
        "--latency", action="store_true", help="Measure warm retrieval latency only (repeats)"
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    datasets = {name: load_dataset(path) for name, path in DATASETS.items()}
    engine = MedAssistEngine(Settings())
    if not engine.list_documents():
        print("No documents indexed. Upload a manual first.")
        return 2
    # Load the embedding model and build BM25 first, otherwise the first profile pays a
    # one-off model load and its latency numbers are not comparable.
    engine.warm_up()

    if args.latency:
        return _latency_report(engine, datasets)

    labels = list(PROFILES) if args.profile == "all" else [args.profile]
    payload: dict[str, Any] = {}
    for label in labels:
        if label not in PROFILES:
            print(f"Unknown profile: {label}")
            return 2
        use_evidence = apply_profile(engine, PROFILES[label])
        per_dataset = {
            name: evaluate(engine, cases, use_evidence) for name, cases in datasets.items()
        }
        combined = _metrics_from_rows("all", [row for m in per_dataset.values() for row in m.rows])
        payload[label] = {
            "datasets": {name: metric.as_dict() for name, metric in per_dataset.items()},
            "combined": combined.as_dict(),
        }
        if args.json:
            continue
        _print(label, per_dataset, combined)
        if args.failures:
            for name, metric in per_dataset.items():
                failing = [row.id for row in metric.rows if not row.hit]
                if failing:
                    print(f"    {name} fails: {', '.join(failing)}")

    if args.json:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
