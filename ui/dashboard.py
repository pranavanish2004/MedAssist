"""Dashboard page: live index statistics and recent RAG activity."""

from __future__ import annotations

import streamlit as st

from pipeline import MedAssistEngine
from ui.theme import format_ms, format_timestamp, hero, metric_cards, section_title


def render(engine: MedAssistEngine) -> None:
    stats = engine.stats()
    metrics = stats["metrics"]

    hero(
        "Documentation overview",
        "Live status of the indexed medical device manuals and the retrieval pipeline. "
        "Every number below is measured at runtime from this workspace.",
    )

    metric_cards(
        [
            ("Documents indexed", str(stats["total_documents"]), f"{stats['total_pages']} pages in total"),
            ("Chunks indexed", str(stats["total_chunks"]), f"{stats['chunk_size']} chars · {stats['chunk_overlap']} overlap"),
            ("Queries processed", str(metrics["total_queries"]), f"{metrics['grounded_queries']} grounded answers"),
            ("Avg retrieval", format_ms(metrics["avg_retrieval_ms"]), f"p95 {format_ms(metrics['p95_retrieval_ms'])}"),
            ("Avg generation", format_ms(metrics["avg_generation_ms"]), f"p95 {format_ms(metrics['p95_generation_ms'])}"),
        ]
    )

    left, right = st.columns([1.35, 1], gap="large")

    with left:
        section_title("Indexed documents")
        documents = stats["documents"]
        if not documents:
            st.info(
                "No manuals indexed yet. Open **Upload Documents** to add a device manual PDF.",
                icon="📄",
            )
        else:
            st.dataframe(
                [
                    {
                        "Document": record.document_name,
                        "Pages": record.page_count,
                        "Chunks": record.chunk_count,
                        "Indexed (UTC)": format_timestamp(record.ingested_at),
                        "Size (MB)": round(record.file_size_bytes / (1024 * 1024), 2),
                    }
                    for record in documents
                ],
                width="stretch",
                hide_index=True,
            )

            with st.expander("Remove a document"):
                labels = {f"{record.document_name} ({record.doc_id})": record.doc_id for record in documents}
                selection = st.selectbox("Document", list(labels), key="dashboard_delete_select")
                confirm = st.checkbox(
                    "I understand this deletes the document's chunks from the vector index.",
                    key="dashboard_delete_confirm",
                )
                if st.button("Delete document", disabled=not confirm, key="dashboard_delete_button"):
                    try:
                        engine.delete_document(labels[selection])
                    except Exception as exc:  # noqa: BLE001 - surfaced to the user
                        st.error(f"Could not delete the document: {exc}")
                    else:
                        st.success("Document removed from the index.")
                        st.rerun()

    with right:
        section_title("Pipeline configuration")
        rows = [
            ("Embedding model", stats["embedding_model"]),
            ("Vector store", f"ChromaDB · {stats['collection']}"),
            ("Reranker", stats["reranker_model"] if stats["reranker_enabled"] else "disabled"),
            ("LLM", f"Gemini · {stats['gemini_model']}" if stats["gemini_configured"] else "not configured"),
            ("Min. retrieval score", f"{stats['min_retrieval_score']:.2f}"),
        ]
        st.dataframe(
            [{"Setting": key, "Value": str(value)} for key, value in rows],
            width="stretch",
            hide_index=True,
        )

        if not stats["gemini_configured"]:
            st.warning(
                "`GEMINI_API_KEY` is not set. MedAssist still retrieves passages and shows verbatim "
                "manual excerpts, but no synthesised answer is generated. Add the key to `.env`.",
                icon="🔑",
            )
        if stats["index_error"]:
            st.error(f"Vector store problem: {stats['index_error']}")

        grounded_pct = metrics["grounding_rate"] * 100
        st.markdown(
            f"**Grounding rate:** {grounded_pct:.0f}% of {metrics['total_queries']} queries "
            f"produced an answer with citations."
        )
        st.progress(min(1.0, max(0.0, metrics["grounding_rate"])))

    section_title("Recent queries")
    recent = metrics.get("recent") or []
    if not recent:
        st.caption("No queries yet. Ask a question in **Ask Medical Manuals**.")
    else:
        st.dataframe(
            [
                {
                    "Time (UTC)": format_timestamp(record["timestamp"]),
                    "Task": record["task"],
                    "Question": record["question"],
                    "Best score": record["best_similarity"],
                    "Retrieval (ms)": record["retrieval_ms"],
                    "Generation (ms)": record["generation_ms"],
                    "Grounded": "✅" if record["grounded"] else "⚠️",
                }
                for record in recent
            ],
            width="stretch",
            hide_index=True,
        )
