"""Metrics tests: records are real, persisted, and aggregated from actual queries."""

from __future__ import annotations

import json

from evaluation.rag_metrics import MetricsRecorder, QueryMetric
from pipeline import MedAssistEngine


def _metric(task: str = "qa", grounded: bool = True, retrieval_ms: float = 12.0) -> QueryMetric:
    return QueryMetric(
        timestamp="2026-01-01T00:00:00+00:00",
        task=task,
        question="test question",
        retrieval_ms=retrieval_ms,
        generation_ms=0.0,
        passages=3,
        supporting_passages=2,
        best_similarity=0.5,
        grounded=grounded,
        mode="extractive",
        model="extractive",
        sources=["manual.pdf, p. 3"],
    )


def test_metrics_accumulate_and_persist(tmp_path) -> None:
    path = tmp_path / "metrics.json"
    recorder = MetricsRecorder(path)
    recorder.record(_metric())
    recorder.record(_metric(grounded=False, retrieval_ms=28.0))

    snapshot = recorder.snapshot()
    assert snapshot["total_queries"] == 2
    assert snapshot["grounded_queries"] == 1
    assert snapshot["insufficient_answers"] == 1
    assert snapshot["avg_retrieval_ms"] == 20.0
    assert snapshot["tasks"] == {"qa": 2}
    assert len(snapshot["recent"]) == 2

    # A new recorder instance sees the persisted data.
    assert MetricsRecorder(path).snapshot()["total_queries"] == 2
    assert json.loads(path.read_text())["queries"][0]["task"] == "qa"


def test_metrics_clear(tmp_path) -> None:
    recorder = MetricsRecorder(tmp_path / "metrics.json")
    recorder.record(_metric())
    recorder.clear()
    snapshot = recorder.snapshot()
    assert snapshot["total_queries"] == 0
    assert snapshot["recent"] == []


def test_engine_stats_are_measured(indexed_engine: MedAssistEngine) -> None:
    before = indexed_engine.stats()["metrics"]["total_queries"]
    indexed_engine.ask("What is the operating temperature range?")
    stats = indexed_engine.stats()
    assert stats["total_documents"] == 1
    assert stats["total_chunks"] >= 10
    assert stats["metrics"]["total_queries"] == before + 1
    assert stats["metrics"]["avg_retrieval_ms"] > 0
    assert stats["documents"][0].chunk_count >= 10
    assert stats["index_error"] is None
