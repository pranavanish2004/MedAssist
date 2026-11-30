"""Maintenance Assistant page: documented schedules and procedures only."""

from __future__ import annotations

import streamlit as st

from pipeline import MedAssistEngine
from ui.theme import document_scope_selector, hero, render_answer, section_title

SUGGESTIONS = [
    "What preventive maintenance is scheduled every 12 months?",
    "How should the device be cleaned and disinfected between patients?",
    "What are the documented inspection steps before each use?",
    "Which components must be replaced at a specified interval?",
    "What safety instructions apply when servicing the power supply?",
]


def render(engine: MedAssistEngine) -> None:
    hero(
        "Maintenance assistant",
        "Preventive maintenance schedules, inspection steps and replacement procedures — strictly "
        "as documented by the manufacturer. Safety-critical work is escalated to qualified personnel.",
    )

    if not engine.list_documents():
        st.warning("No manuals are indexed yet. Upload a service manual first.", icon="📚")
        return

    section_title("Common maintenance tasks")
    columns = st.columns(2)
    for index, suggestion in enumerate(SUGGESTIONS):
        if columns[index % 2].button(suggestion, key=f"maintenance_{index}", width="stretch"):
            st.session_state["maintenance_question"] = suggestion

    doc_ids = document_scope_selector(engine, key="maintenance_scope", label="Device manual")

    with st.form("maintenance_form"):
        question = st.text_area(
            "Maintenance question",
            key="maintenance_question",
            height=96,
            placeholder="e.g. What is the documented cleaning procedure for the pump housing?",
        )
        submitted = st.form_submit_button("Ask maintenance assistant", type="primary")

    if submitted:
        if len((question or "").strip()) < 3:
            st.error("Please describe the maintenance task.")
            return
        with st.spinner("Checking the maintenance documentation…"):
            try:
                bundle = engine.maintenance_ask(question.strip(), doc_ids=doc_ids)
            except ValueError as exc:
                st.error(str(exc))
                return
            except Exception as exc:  # noqa: BLE001
                st.error(f"Maintenance lookup failed: {exc}")
                return
        st.session_state["maintenance_bundle"] = bundle

    bundle = st.session_state.get("maintenance_bundle")
    if bundle is not None:
        section_title("Answer")
        st.info(
            "Only manufacturer-documented maintenance information is shown. MedAssist never "
            "composes its own repair procedure.",
            icon="🛠️",
        )
        render_answer(bundle, expanded_sources=False)
