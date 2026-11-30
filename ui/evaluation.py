"""RAG Evaluation page: live runtime metrics plus a retrieval benchmark runner."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from evaluation.answer_eval import run_answer_evaluation
from evaluation.rag_metrics import aggregate_sources
from evaluation.test_retrieval import load_dataset, run_evaluation
from pipeline import MedAssistEngine
from ui.theme import format_ms, hero, metric_cards, section_title


def render(engine: MedAssistEngine) -> None:
    stats = engine.stats()
    metrics = stats["metrics"]

    hero(
        "RAG evaluation",
        "Runtime telemetry from this session's pipeline: measured retrieval and generation "
        "latencies, real passage scores, and citation coverage. No metric on this page is simulated.",
    )

    metric_cards(
        [
            ("Documents", str(stats["total_documents"]), f"{stats['pages_with_text']} pages with text"),
            ("Chunks", str(stats["total_chunks"]), f"collection '{stats['collection']}'"),
            ("Queries", str(metrics["total_queries"]), f"{metrics['insufficient_answers']} refused for weak evidence"),
            ("Avg retrieval", format_ms(metrics["avg_retrieval_ms"]), f"p95 {format_ms(metrics['p95_retrieval_ms'])}"),
            ("Avg generation", format_ms(metrics["avg_generation_ms"]), f"p95 {format_ms(metrics['p95_generation_ms'])}"),
            ("Grounding rate", f"{metrics['grounding_rate']:.0%}", "answers with citations"),
        ]
    )

    left, right = st.columns([1.25, 1], gap="large")

    with left:
        section_title("Latency per query")
        recent = metrics.get("recent") or []
        if not recent:
            st.caption("Run a few questions first — charts are built from real query records.")
        else:
            st.bar_chart(
                {
                    "Retrieval (ms)": [row["retrieval_ms"] for row in reversed(recent)],
                    "Generation (ms)": [row["generation_ms"] for row in reversed(recent)],
                },
                height=260,
            )
            st.dataframe(
                [
                    {
                        "Task": row["task"],
                        "Question": row["question"][:70],
                        "Passages": row["passages"],
                        "Best score": row["best_similarity"],
                        "Retrieval (ms)": row["retrieval_ms"],
                        "Generation (ms)": row["generation_ms"],
                        "Grounded": "✅" if row["grounded"] else "⚠️",
                        "Mode": row["mode"],
                    }
                    for row in recent
                ],
                width="stretch",
                hide_index=True,
            )

    with right:
        section_title("Most cited sources")
        sources = aggregate_sources(metrics.get("recent") or [], limit=8)
        if not sources:
            st.caption("No citations recorded yet.")
        else:
            st.dataframe(
                [{"Source": item["source"], "Citations": item["count"]} for item in sources],
                width="stretch",
                hide_index=True,
            )

        section_title("Pipeline settings")
        st.dataframe(
            [
                {"Setting": "Embedding model", "Value": stats["embedding_model"]},
                {"Setting": "Chunk size", "Value": str(stats["chunk_size"])},
                {"Setting": "Chunk overlap", "Value": str(stats["chunk_overlap"])},
                {"Setting": "Min. retrieval score", "Value": f"{stats['min_retrieval_score']:.2f}"},
                {"Setting": "Reranker", "Value": stats["reranker_model"] if stats["reranker_enabled"] else "off"},
                {"Setting": "LLM", "Value": stats["gemini_model"] if stats["gemini_configured"] else "not configured"},
            ],
            width="stretch",
            hide_index=True,
        )

        with st.expander("Reset runtime metrics"):
            st.caption("Clears the persisted query history. Index and documents are untouched.")
            if st.checkbox("Confirm reset", key="reset_metrics_confirm"):
                if st.button("Reset metrics", key="reset_metrics_button"):
                    engine.metrics.clear()
                    st.success("Metrics cleared.")
                    st.rerun()

    st.divider()
    _render_retrieval_benchmark(engine)
    st.divider()
    _render_answer_benchmark(engine)


def _dataset_files(engine: MedAssistEngine) -> list[Path]:
    folder = engine.settings.eval_dataset_file.parent
    return sorted(folder.glob("eval_*.json")) if folder.exists() else []


def _load_cases(engine: MedAssistEngine, paths: list[Path]):
    """Load the chosen datasets, keeping only cases whose manual is indexed."""
    indexed = {record.document_name for record in engine.list_documents()}
    cases, skipped = [], 0
    for path in paths:
        for case in load_dataset(path):
            if case.expect_no_match or not case.expected_document or case.expected_document in indexed:
                cases.append(case)
            else:
                skipped += 1
    return cases, skipped


def _dataset_picker(engine: MedAssistEngine, key: str) -> list[Path]:
    files = _dataset_files(engine)
    if not files:
        return []
    return st.multiselect(
        "Datasets",
        files,
        default=[files[0]] if engine.settings.eval_dataset_file not in files else [engine.settings.eval_dataset_file],
        format_func=lambda path: path.name,
        key=key,
    )


def _render_retrieval_benchmark(engine: MedAssistEngine) -> None:
    section_title("Retrieval benchmark")
    st.caption(
        "Runs hand-labelled cases through the same hybrid retriever used by the app and measures "
        "hit-rate (recall@k) and MRR against the expected PDF pages. Cases whose manual is not "
        "indexed are skipped."
    )

    datasets = _dataset_picker(engine, key="eval_datasets")
    col_a, col_b, col_c = st.columns([1, 1, 2])
    top_k = col_a.number_input("Top-k", min_value=1, max_value=10, value=5, key="eval_top_k")
    rerank = col_b.toggle("Rerank", value=False, key="eval_rerank")
    scoping = col_b.toggle(
        "Auto device scoping",
        value=engine.settings.auto_scope_documents,
        key="eval_scoping",
        help="Compare retrieval with and without automatic single-manual scoping.",
    )
    if col_c.button("Run retrieval benchmark", type="primary", key="run_eval"):
        if not engine.list_documents():
            st.error("Index a manual before running the benchmark.")
            return
        try:
            cases, skipped = _load_cases(engine, datasets)
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Could not load the evaluation dataset: {exc}")
            return
        if skipped:
            st.info(f"Skipped {skipped} case(s) whose manual is not indexed.")
        if not cases:
            st.error("No runnable cases in the selected datasets.")
            return
        from dataclasses import replace

        original = engine.hybrid_retriever.settings
        engine.hybrid_retriever.settings = replace(original, auto_scope_documents=bool(scoping))
        try:
            with st.spinner("Evaluating retrieval…"):
                st.session_state["eval_report"] = run_evaluation(
                    engine, cases, top_k=int(top_k), use_reranker=bool(rerank)
                )
        finally:
            engine.hybrid_retriever.settings = original

    report = st.session_state.get("eval_report")
    if not report:
        return

    metric_cards(
        [
            ("Hit rate", f"{report['hit_rate']:.0%}", f"{report['hits']}/{report['evaluated']} cases"),
            ("MRR", f"{report['mrr']:.2f}", "mean reciprocal rank"),
            ("Avg retrieval", format_ms(report["avg_retrieval_ms"]), f"top_k {report['top_k']}"),
        ]
    )
    st.dataframe(
        [
            {
                "Case": row["id"],
                "Question": row["question"],
                "Expected": row["expected"],
                "Hit": "✅" if row["hit"] else "❌",
                "Rank": row["hit_rank"],
                "Best score": row["best_score"],
                "Top citation": row["top_citation"],
            }
            for row in report["cases"]
        ],
        width="stretch",
        hide_index=True,
    )


def _percent(value) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _render_answer_benchmark(engine: MedAssistEngine) -> None:
    section_title("Answer quality benchmark")
    st.caption(
        "Runs every case through the full pipeline (retrieval, grounding gate, generation, "
        "citation check) and scores what the user would see: citation precision (cited pages "
        "that are the expected pages), refusal accuracy on unanswerable questions and, with "
        "Gemini, an LLM-judged faithfulness score. Benchmark queries are not added to the "
        "runtime metrics above."
    )
    if not engine.generator.available:
        st.info(
            "No GEMINI_API_KEY: answers run in extractive mode, so citation numbers measure the "
            "retrieval and grounding layers only and faithfulness is not judged.",
            icon="🔑",
        )

    datasets = _dataset_picker(engine, key="answer_eval_datasets")
    col_a, col_b, col_c = st.columns([1, 1, 2])
    judge = col_a.toggle(
        "Faithfulness judge",
        value=False,
        disabled=not engine.generator.available,
        key="answer_eval_judge",
        help="Second Gemini call per answer that checks each cited claim against its source.",
    )
    delay = col_b.number_input(
        "Delay between questions (s)",
        min_value=0.0,
        max_value=30.0,
        value=4.0 if engine.generator.available else 0.0,
        step=1.0,
        key="answer_eval_delay",
        help="Keeps the run under free-tier Gemini rate limits.",
    )
    if col_c.button("Run answer benchmark", type="primary", key="run_answer_eval"):
        if not engine.list_documents():
            st.error("Index a manual before running the benchmark.")
            return
        cases, skipped = _load_cases(engine, datasets)
        if skipped:
            st.info(f"Skipped {skipped} case(s) whose manual is not indexed.")
        if not cases:
            st.error("No runnable cases in the selected datasets.")
            return
        bar = st.progress(0.0, text="Answering benchmark questions…")
        report = run_answer_evaluation(
            engine,
            cases,
            judge=bool(judge),
            delay_seconds=float(delay),
            progress=lambda done, total: bar.progress(done / total, text=f"{done}/{total} questions"),
        )
        bar.empty()
        st.session_state["answer_eval_report"] = report

    report = st.session_state.get("answer_eval_report")
    if not report:
        return

    metric_cards(
        [
            ("Citation precision", _percent(report["citation_precision"]), "cited pages that are expected pages"),
            ("Citation hit rate", _percent(report["citation_hit_rate"]), "answers citing an expected page"),
            ("Refusal accuracy", _percent(report["refusal_accuracy"]), f"{report['unanswerable']} unanswerable cases"),
            ("Answer rate", _percent(report["answer_rate"]), f"{report['answerable']} answerable cases"),
            ("Faithfulness", _percent(report["faithfulness"]), f"{report['judged_answers']} judged answers"),
            ("Avg end-to-end", format_ms(report["avg_latency_ms"]), f"p95 {format_ms(report['p95_latency_ms'])}"),
        ]
    )
    st.dataframe(
        [
            {
                "Case": row["id"],
                "Question": row["question"],
                "Mode": row["mode"],
                "Outcome": (
                    ("✅ refused" if row["correct_refusal"] else "❌ answered")
                    if row["expect_no_match"]
                    else ("⚠️ refused" if not row["answered"] else ("✅" if row["citation_hit"] else "❌"))
                ),
                "Correct citations": f"{row['correct_citations']}/{len(row['cited_labels'])}",
                "Faithful claims": (
                    "" if row["claims"] is None else f"{row['supported_claims']}/{row['claims']}"
                ),
                "Cited": "; ".join(row["cited_sources"]),
                "Latency (ms)": row["total_ms"],
            }
            for row in report["results"]
        ],
        width="stretch",
        hide_index=True,
    )
