"""Upload Documents page: PDF ingestion with duplicate detection."""

from __future__ import annotations

import streamlit as st

from pipeline import MedAssistEngine
from ui.theme import format_timestamp, hero, section_title


def _render_results(results: list[dict]) -> None:
    for result in results:
        if result["status"] == "ingested":
            st.success(result["message"], icon="✅")
        elif result["status"] == "duplicate":
            st.warning(result["message"], icon="♻️")
        else:
            st.error(f"**{result['document_name']}** — {result['message']}", icon="🚫")


def render(engine: MedAssistEngine) -> None:
    hero(
        "Upload device manuals",
        "Add manufacturer PDFs to the knowledge base. Text is extracted page by page with PyMuPDF, "
        "chunked with overlap, embedded with Sentence Transformers, and stored in ChromaDB.",
    )

    with st.expander("Chunking settings", expanded=False):
        col_a, col_b = st.columns(2)
        chunk_size = col_a.number_input(
            "Chunk size (characters)",
            min_value=200,
            max_value=3000,
            value=engine.settings.chunk_size,
            step=50,
            help="Earlier uploads keep the settings they were indexed with.",
        )
        chunk_overlap = col_b.number_input(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=800,
            value=min(engine.settings.chunk_overlap, chunk_size - 1),
            step=10,
        )
        st.caption(
            "Chunks never span pages, so every citation maps to one exact PDF page."
        )

    uploaded = st.file_uploader(
        "Drop one or more PDF manuals",
        type=["pdf"],
        accept_multiple_files=True,
        help="Scanned manuals without a text layer need OCR before upload.",
    )

    valid_settings = chunk_overlap < chunk_size
    if not valid_settings:
        st.error("Chunk overlap must be smaller than the chunk size.")

    if uploaded and st.button("Index documents", type="primary", disabled=not valid_settings):
        results: list[dict] = []
        progress = st.progress(0.0, text="Indexing…")
        for position, file in enumerate(uploaded, start=1):
            progress.progress((position - 1) / len(uploaded), text=f"Processing {file.name}…")
            try:
                result = engine.ingest_pdf(
                    pdf_bytes=file.getvalue(),
                    document_name=file.name,
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                )
            except Exception as exc:  # noqa: BLE001 - never crash the page on one bad file
                results.append(
                    {"status": "failed", "document_name": file.name, "message": str(exc)}
                )
                continue
            results.append(
                {
                    "status": result.status,
                    "document_name": result.document_name,
                    "message": result.message,
                }
            )
        progress.progress(1.0, text="Done")
        st.session_state["upload_results"] = results

    if st.session_state.get("upload_results"):
        section_title("Ingestion results")
        _render_results(st.session_state["upload_results"])

    with st.expander("Demo manual", expanded=False):
        st.caption(
            "A synthetic infusion-pump service manual (fictional MX-500) is bundled for trying "
            "MedAssist without your own documentation. It is generated on demand if missing."
        )
        if st.button("Index demo manual", key="index_sample"):
            with st.spinner("Generating and indexing the demo manual…"):
                result = engine.index_demo_manual()
            _render_results(
                [
                    {
                        "status": result.status,
                        "document_name": result.document_name,
                        "message": result.message,
                    }
                ]
            )

    section_title("Document library")
    documents = engine.list_documents()
    if not documents:
        st.info("The knowledge base is empty. Upload a PDF manual to get started.", icon="📚")
        return

    st.dataframe(
        [
            {
                "Document": record.display_name,
                "File": record.document_name,
                "Pages": record.page_count,
                "Chunks": record.chunk_count,
                "Chunk size": record.chunk_size,
                "Overlap": record.chunk_overlap,
                "SHA-256": record.sha256[:12] + "…",
                "Indexed (UTC)": format_timestamp(record.ingested_at),
            }
            for record in documents
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Documents are de-duplicated by SHA-256 content hash, so uploading the same file twice "
        "does not create duplicate chunks."
    )

    with st.expander("Rename a document", expanded=False):
        st.caption(
            "Give a manual a readable name (for example 'Philips IntelliVue MP5 Service Manual'). "
            "It is used in citations and device selectors; the index is not rebuilt."
        )
        names = {record.doc_id: record.display_name for record in documents}
        col_a, col_b = st.columns([1, 1])
        doc_id = col_a.selectbox(
            "Document", list(names), format_func=lambda value: names[value], key="rename_doc"
        )
        new_title = col_b.text_input("Display name", value=names.get(doc_id, ""), key=f"rename_title_{doc_id}")
        if st.button("Save name", key="rename_save"):
            engine.rename_document(doc_id, new_title)
            st.success("Name saved.")
            st.rerun()
