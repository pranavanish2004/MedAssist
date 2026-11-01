"""RAG Evaluation page: live runtime metrics plus a retrieval benchmark runner."""

from __future__ import annotations

import streamlit as st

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
                {"Setting": "Chunk size", "Value": stats["chunk_size"]},
                {"Setting": "Chunk overlap", "Value": stats["chunk_overlap"]},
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


def _render_retrieval_benchmark(engine: MedAssistEngine) -> None:
    section_title("Retrieval benchmark")
    st.caption(
        "Runs the hand-labelled cases in `evaluation/eval_questions.json` through the same hybrid "
        "retriever used by the app and measures hit-rate and MRR against expected pages."
    )

    col_a, col_b, col_c = st.columns([1, 1, 2])
    top_k = col_a.number_input("Top-k", min_value=1, max_value=10, value=5, key="eval_top_k")
    rerank = col_b.toggle("Rerank", value=False, key="eval_rerank")
    if col_c.button("Run retrieval benchmark", type="primary", key="run_eval"):
        if not engine.list_documents():
            st.error("Index a manual before running the benchmark.")
            return
        try:
            cases = load_dataset(engine.settings.eval_dataset_file)
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Could not load the evaluation dataset: {exc}")
            return
        with st.spinner("Evaluating retrieval…"):
            st.session_state["eval_report"] = run_evaluation(
                engine, cases, top_k=int(top_k), use_reranker=bool(rerank)
            )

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
