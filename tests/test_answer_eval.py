"""End-to-end answer benchmark (extractive mode, no network)."""

from __future__ import annotations

from evaluation.answer_eval import _parse_judge, run_answer_evaluation, summarise
from evaluation.test_retrieval import EvalCase
from pipeline import MedAssistEngine

CASES = [
    EvalCase(
        id="temp",
        question="What is the operating temperature range of the MX-500?",
        expected_document="MX-500_Infusion_Pump_Service_Manual.pdf",
        expected_pages=[3],
    ),
    EvalCase(
        id="e101",
        question="What does error code E-101 mean?",
        expected_document="MX-500_Infusion_Pump_Service_Manual.pdf",
        expected_pages=[5],
    ),
    EvalCase(
        id="none",
        question="What is the firmware checksum algorithm used by the MX-900 ventilator?",
        expect_no_match=True,
    ),
]


def test_answer_benchmark_scores_citations_and_refusals(indexed_engine: MedAssistEngine) -> None:
    before = indexed_engine.metrics.snapshot()["total_queries"]
    report = run_answer_evaluation(indexed_engine, CASES)

    assert report["cases"] == 3
    assert report["answer_rate"] == 1.0
    assert report["refusal_accuracy"] == 1.0
    assert report["citation_rate"] == 1.0
    assert report["citation_hit_rate"] == 1.0
    assert 0.0 < report["citation_precision"] <= 1.0
    assert report["faithfulness"] is None  # no Gemini key -> no judge
    # Benchmark runs must not pollute the runtime dashboard.
    assert indexed_engine.metrics.snapshot()["total_queries"] == before
    assert indexed_engine.record_metrics is True


def test_summary_handles_empty_input() -> None:
    summary = summarise([])
    assert summary["cases"] == 0
    assert summary["citation_precision"] is None


def test_judge_output_parsing() -> None:
    assert _parse_judge('{"claims": 4, "supported": 3, "unsupported": ["x"]}') == (4, 3, ["x"])
    assert _parse_judge('noise {"claims": 2, "supported": 5}') == (2, 2, [])
    assert _parse_judge("not json") is None
