"""Shared visual language: palette, CSS and reusable answer components."""

from __future__ import annotations

import html
from typing import Iterable, Sequence

import streamlit as st

from pipeline import AnswerBundle
from retrieval.schema import RetrievedPassage

NAVY = "#0B2545"
NAVY_LIGHT = "#13315C"
ACCENT = "#1B4965"
TEAL = "#0E7C86"
SURFACE = "#F7F9FC"
BORDER = "#DCE5F0"
TEXT = "#1C2B3A"
MUTED = "#5B6B7C"
DANGER = "#B42318"
WARNING_BG = "#FFF7E6"
SUCCESS = "#0F7B4F"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    color: {TEXT};
}}
.stApp {{ background: {SURFACE}; }}
#MainMenu, footer {{ visibility: hidden; }}

.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {NAVY} 0%, {NAVY_LIGHT} 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}}
section[data-testid="stSidebar"] * {{ color: #E8EEF7; }}
section[data-testid="stSidebar"] .ma-brand {{ padding: 0.2rem 0 1.1rem 0; }}
section[data-testid="stSidebar"] .ma-brand-name {{
    font-size: 1.45rem; font-weight: 700; letter-spacing: 0.2px; color: #FFFFFF;
}}
section[data-testid="stSidebar"] .ma-brand-tag {{
    font-size: 0.76rem; color: #A9BCD6; letter-spacing: 0.08em; text-transform: uppercase;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    padding: 0.45rem 0.6rem; border-radius: 8px; transition: background 0.15s ease;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: rgba(255,255,255,0.08); }}
section[data-testid="stSidebar"] code {{
    background: rgba(255,255,255,0.14); color: #FFFFFF; padding: 0.1rem 0.35rem;
    border-radius: 4px; font-size: 0.78rem;
}}
section[data-testid="stSidebar"] p {{ color: #D6E2F0; font-size: 0.84rem; line-height: 1.55; }}

/* ---------- headers ---------- */
.ma-hero {{
    background: linear-gradient(135deg, {NAVY} 0%, {ACCENT} 100%);
    border-radius: 16px; padding: 1.7rem 2rem; margin-bottom: 1.5rem; color: #FFFFFF;
    box-shadow: 0 10px 26px rgba(11, 37, 69, 0.16);
}}
.ma-hero h1 {{ color: #FFFFFF; font-size: 1.85rem; margin: 0 0 0.4rem 0; font-weight: 700; }}
.ma-hero p {{ color: #CFDCEC; margin: 0; font-size: 0.95rem; max-width: 780px; }}
.ma-eyebrow {{
    display: inline-block; font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: #9DB6D6; margin-bottom: 0.55rem;
}}

/* ---------- metric cards ---------- */
.ma-metrics {{ display: flex; gap: 0.85rem; flex-wrap: wrap; margin: 0.2rem 0 1.3rem 0; }}
.ma-card {{
    flex: 1 1 170px; background: #FFFFFF; border: 1px solid {BORDER}; border-radius: 12px;
    padding: 1rem 1.15rem; box-shadow: 0 1px 2px rgba(16, 35, 60, 0.04);
}}
.ma-card .ma-label {{
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.09em; color: {MUTED};
    font-weight: 600; margin-bottom: 0.35rem;
}}
.ma-card .ma-value {{ font-size: 1.5rem; font-weight: 700; color: {NAVY}; line-height: 1.15; }}
.ma-card .ma-sub {{ font-size: 0.78rem; color: {MUTED}; margin-top: 0.25rem; }}

/* ---------- answer block ---------- */
.ma-answer {{
    background: #FFFFFF; border: 1px solid {BORDER}; border-left: 4px solid {ACCENT};
    border-radius: 12px; padding: 1.15rem 1.35rem; margin: 0.4rem 0 0.9rem 0;
}}
.ma-badge {{
    display: inline-block; padding: 0.16rem 0.55rem; border-radius: 999px; font-size: 0.7rem;
    font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; margin-right: 0.35rem;
}}
.ma-badge-ok {{ background: #E7F6EE; color: {SUCCESS}; }}
.ma-badge-warn {{ background: {WARNING_BG}; color: #8A5A00; }}
.ma-badge-bad {{ background: #FDECEA; color: {DANGER}; }}
.ma-badge-info {{ background: #E8EFFA; color: {ACCENT}; }}
.ma-quote {{
    border-left: 3px solid {BORDER}; padding: 0.35rem 0 0.35rem 0.85rem; margin: 0.55rem 0;
    color: {TEXT}; font-size: 0.9rem; white-space: pre-wrap;
}}
.ma-source {{
    font-size: 0.78rem; color: {MUTED}; margin-top: 0.2rem;
}}
.ma-pill {{
    display: inline-block; background: #EEF3FA; color: {ACCENT}; border-radius: 6px;
    padding: 0.1rem 0.45rem; font-size: 0.72rem; font-weight: 600; margin-right: 0.3rem;
}}
div[data-testid="stExpander"] {{ border: 1px solid {BORDER}; border-radius: 10px; background: #FFFFFF; }}
.stButton > button {{
    border-radius: 8px; border: 1px solid {BORDER}; font-weight: 600; color: {NAVY};
}}
.stButton > button[kind="primary"] {{
    background: {NAVY}; border-color: {NAVY}; color: #FFFFFF;
}}
.stButton > button[kind="primary"]:hover {{ background: {ACCENT}; border-color: {ACCENT}; }}
.ma-section-title {{
    font-size: 1.05rem; font-weight: 700; color: {NAVY}; margin: 1.35rem 0 0.6rem 0;
}}
.ma-footer {{
    margin-top: 2.4rem; padding-top: 0.9rem; border-top: 1px solid {BORDER};
    color: {MUTED}; font-size: 0.76rem;
}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def format_ms(value: float) -> str:
    """Human-readable latency: milliseconds below one second, seconds above."""
    if not value or value <= 0:
        return "—"
    return f"{value:.0f} ms" if value < 1000 else f"{value / 1000:.1f} s"


def format_timestamp(value: str) -> str:
    """Render an ISO-8601 UTC timestamp as 'YYYY-MM-DD HH:MM'."""
    if not value:
        return "—"
    return value.replace("T", " ").replace("+00:00", "")[:16]


def brand_block() -> None:
    st.markdown(
        """
        <div class="ma-brand">
            <div class="ma-brand-name">MedAssist</div>
            <div class="ma-brand-tag">Device documentation intelligence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, eyebrow: str = "MedAssist") -> None:
    st.markdown(
        f"""
        <div class="ma-hero">
            <span class="ma-eyebrow">{html.escape(eyebrow)}</span>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_cards(items: Sequence[tuple[str, str, str]]) -> None:
    """Render metric cards from ``(label, value, sublabel)`` tuples."""
    cards = "".join(
        f'<div class="ma-card"><div class="ma-label">{html.escape(label)}</div>'
        f'<div class="ma-value">{html.escape(value)}</div>'
        f'<div class="ma-sub">{html.escape(sub)}</div></div>'
        for label, value, sub in items
    )
    st.markdown(f'<div class="ma-metrics">{cards}</div>', unsafe_allow_html=True)


def section_title(text: str) -> None:
    st.markdown(f'<div class="ma-section-title">{html.escape(text)}</div>', unsafe_allow_html=True)


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="ma-badge ma-badge-{kind}">{html.escape(text)}</span>'


def answer_header(bundle: AnswerBundle) -> None:
    if bundle.mode == "refused":
        kind, label = "bad", "Insufficient evidence"
    elif not bundle.validation.is_grounded:
        kind, label = "warn", "Unverified · citations missing"
    else:
        kind, label = "ok", "Grounded in manual"

    mode_badges = {
        "gemini": ("info", f"Gemini · {bundle.model}"),
        "extractive": ("warn", "Extractive mode"),
        "refused": ("bad", "No generation"),
    }
    mode_kind, mode_label = mode_badges.get(bundle.mode, ("info", bundle.mode))
    st.markdown(
        badge(label, kind) + badge(mode_label, mode_kind)
        + f'<span class="ma-source">retrieval {bundle.retrieval_ms:.0f} ms · '
        + (
            f"generation {bundle.generation_ms:.0f} ms"
            if bundle.generation_ms
            else "generation skipped"
        )
        + "</span>",
        unsafe_allow_html=True,
    )


def warning_list(messages: Iterable[str]) -> None:
    for message in dict.fromkeys(message for message in messages if message):
        st.warning(message, icon="⚠️")


def render_passages(
    passages: Sequence[RetrievedPassage],
    expanded: bool = False,
    label: str = "Retrieved sources",
    titles: dict[str, str] | None = None,
) -> None:
    """Collapsible list of source passages with document, page and scores."""
    if not passages:
        st.info("No passages were retrieved for this query.", icon="📄")
        return

    with st.expander(f"{label} ({len(passages)})", expanded=expanded):
        for index, passage in enumerate(passages, start=1):
            snippet = " ".join(passage.text.split())
            if len(snippet) > 700:
                snippet = snippet[:700].rsplit(" ", 1)[0] + " …"
            st.markdown(
                f'<div class="ma-pill">S{index}</div>'
                f"<strong>{html.escape((titles or {}).get(passage.doc_id) or passage.document_name)}</strong>"
                f'<span class="ma-source"> · page {passage.page_number} · '
                f"score {passage.similarity:.3f} · {html.escape(passage.score_label)}</span>"
                f'<div class="ma-quote">{html.escape(snippet)}</div>',
                unsafe_allow_html=True,
            )


def render_answer(bundle: AnswerBundle, expanded_sources: bool = False) -> None:
    """Standard answer rendering: badges, text, warnings, sources, citations table."""
    answer_header(bundle)
    titles = getattr(bundle, "document_titles", None) or {}
    context_notes: list[str] = []
    if getattr(bundle, "rewritten", False):
        method = "Gemini" if bundle.rewrite_method == "gemini" else "conversation context"
        context_notes.append(
            f"Follow-up interpreted as: <em>{html.escape(bundle.question)}</em> ({method})"
        )
    if getattr(bundle, "scope_doc_ids", None):
        names = ", ".join(titles.get(doc_id, doc_id) for doc_id in bundle.scope_doc_ids)
        reason = bundle.scope_reason or "scoped"
        context_notes.append(f"Searched only: {html.escape(names)} ({html.escape(reason)})")
    for note in context_notes:
        st.markdown(f'<span class="ma-source">{note}</span>', unsafe_allow_html=True)
    st.markdown(bundle.answer)

    if bundle.warnings:
        warning_list(bundle.warnings)

    st.markdown(
        f'<span class="ma-source">Grounding check: {html.escape(bundle.grounding.summary)}</span>',
        unsafe_allow_html=True,
    )

    render_passages(bundle.passages, expanded=expanded_sources, titles=titles)

    if bundle.citations:
        with st.expander("Citation table", expanded=False):
            st.dataframe(
                [
                    {
                        "Ref": citation["label"],
                        "Document": titles.get(
                            bundle.passages[int(citation["label"][1:]) - 1].doc_id,
                            citation["document_name"],
                        ),
                        "Page": citation["page_number"],
                        "Similarity": round(citation["similarity"], 3),
                        "Semantic": citation["vector_score"],
                        "BM25": None if citation["keyword_score"] is None else round(citation["keyword_score"], 3),
                        "Rerank": citation["rerank_score"],
                    }
                    for citation in bundle.citations
                ],
                width="stretch",
                hide_index=True,
            )


def footer_text() -> None:
    st.markdown(
        '<div class="ma-footer">MedAssist is a technical documentation assistant for medical device '
        "manuals. It does not provide clinical diagnosis or treatment advice, and it does not replace "
        "the manufacturer's service documentation or a qualified biomedical engineer.</div>",
        unsafe_allow_html=True,
    )


def sources_dataframe(passages: Sequence[RetrievedPassage]) -> list[dict]:
    return [
        {
            "Ref": f"S{index}",
            "Document": passage.document_name,
            "Page": passage.page_number,
            "Score": round(passage.similarity, 3),
            "Scores": passage.score_label,
        }
        for index, passage in enumerate(passages, start=1)
    ]


ALL_MANUALS = "All indexed manuals"


def document_scope_selector(engine, key: str, label: str = "Search in") -> list[str]:
    """Selectbox restricting retrieval to one manual. Returns ``[]`` for all manuals."""
    documents = engine.list_documents()
    if len(documents) < 2:
        return []
    options = [ALL_MANUALS] + [record.doc_id for record in documents]
    names = {record.doc_id: record.display_name for record in documents}
    choice = st.selectbox(
        label,
        options,
        format_func=lambda value: value if value == ALL_MANUALS else names.get(value, value),
        key=key,
        help=(
            "Restrict answers to one device manual. With 'All indexed manuals', a question that "
            "names a model number only one manual mentions is scoped automatically."
        ),
    )
    return [] if choice == ALL_MANUALS else [choice]
