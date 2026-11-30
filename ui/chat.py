"""Ask Medical Manuals page: grounded chat over the indexed documentation."""

from __future__ import annotations

import streamlit as st

from pipeline import AnswerBundle, MedAssistEngine
from ui.theme import document_scope_selector, hero, render_answer, section_title

SUGGESTIONS = [
    "How do I clear an occlusion alarm?",
    "Air-in-line sensor maintenance interval",
    "Operating temperature and humidity",
    "What happens during the startup self-test?",
]


def _init_state() -> None:
    st.session_state.setdefault("chat_messages", [])


def _history(messages: list[dict]) -> list[dict]:
    """Previous question/answer turns for follow-up resolution.

    The *standalone* question of each answered turn is used, so a chain of follow-ups
    ("and the battery?" -> "how often?") keeps its subject.
    """
    turns: list[dict] = []
    for message in messages:
        if message["role"] == "assistant":
            bundle: AnswerBundle = message["bundle"]
            turns.append({"question": bundle.question, "answer": bundle.answer})
    return turns


def render(engine: MedAssistEngine) -> None:
    hero(
        "Ask the manuals",
        "Answers come only from the indexed documentation, with page-level citations. "
        "When the manuals do not cover a question, MedAssist says so instead of guessing.",
    )
    _init_state()

    documents = engine.list_documents()
    if not documents:
        st.warning("No manuals are indexed yet. Add a PDF in **Upload Documents** first.", icon="📚")
        return

    control_left, control_right = st.columns([2, 1])
    with control_right:
        top_k = st.slider(
            "Passages retrieved",
            min_value=2,
            max_value=12,
            value=engine.settings.hybrid_top_k,
            help="Number of fused passages shown to the language model.",
        )
        use_reranker = st.toggle(
            "Cross-encoder reranking",
            value=engine.settings.enable_reranker,
            help="Adds a second-stage relevance model on top of RRF fusion.",
        )
        doc_ids = document_scope_selector(engine, key="chat_scope")
        use_history = st.toggle(
            "Follow-up questions",
            value=engine.settings.enable_followup_rewrite,
            help=(
                "Resolve questions such as 'how do I clear it?' using the previous turns "
                "before searching the manuals."
            ),
        )
        if st.button("Clear conversation", width="stretch"):
            st.session_state["chat_messages"] = []
            st.rerun()

    with control_left:
        section_title("Suggested questions")
        columns = st.columns(2)
        for index, suggestion in enumerate(SUGGESTIONS):
            if columns[index % 2].button(suggestion, key=f"suggestion_{index}", width="stretch"):
                st.session_state["pending_question"] = suggestion

    st.divider()

    for message in st.session_state["chat_messages"]:
        with st.chat_message(message["role"], avatar="🧑‍🔧" if message["role"] == "user" else "🩺"):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                bundle: AnswerBundle = message["bundle"]
                render_answer(bundle)

    pending = st.session_state.pop("pending_question", None)
    typed = st.chat_input("Ask about operation, alarms, maintenance, specifications, safety…")
    question = pending or typed
    if not question:
        return

    question = question.strip()
    st.session_state["chat_messages"].append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🔧"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🩺"):
        with st.spinner("Retrieving manual passages and grounding the answer…"):
            try:
                history = _history(st.session_state["chat_messages"][:-1]) if use_history else None
                bundle = engine.ask(
                    question,
                    top_k=top_k,
                    use_reranker=use_reranker,
                    doc_ids=doc_ids,
                    history=history,
                )
            except ValueError as exc:
                st.error(str(exc))
                st.session_state["chat_messages"].pop()
                return
            except Exception as exc:  # noqa: BLE001 - degrade gracefully on unexpected failures
                st.error(
                    "MedAssist could not complete this query. "
                    f"Details: {exc}. Check the terminal logs for the traceback."
                )
                st.session_state["chat_messages"].pop()
                return
        render_answer(bundle)

    st.session_state["chat_messages"].append({"role": "assistant", "bundle": bundle})
