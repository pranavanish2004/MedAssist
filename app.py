"""MedAssist — RAG assistant for medical device service manuals (Streamlit entry point)."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import streamlit as st  # noqa: E402


def _export_streamlit_secrets() -> None:
    """Expose Streamlit secrets (Streamlit Cloud, HF Spaces) as environment variables.

    ``config.py`` reads settings from the environment / ``.env``; on a hosted deployment the
    Gemini key lives in ``st.secrets`` instead. Real environment variables keep priority.
    """
    candidates = (BASE_DIR / ".streamlit" / "secrets.toml", Path.home() / ".streamlit" / "secrets.toml")
    if not any(path.exists() for path in candidates):
        return  # local run: .env is used (Streamlit Cloud also exports secrets as env vars)
    try:
        items = dict(st.secrets)
    except Exception:  # malformed secrets file - fall back to the environment
        return
    for key, value in items.items():
        if isinstance(value, (str, int, float, bool)) and key not in os.environ:
            os.environ[key] = str(value)


_export_streamlit_secrets()

from config import get_settings  # noqa: E402
from pipeline import MedAssistEngine  # noqa: E402
from ui import chat, dashboard, error_codes, evaluation, maintenance, upload  # noqa: E402
from ui.theme import brand_block, footer_text, inject_css  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("medassist")

PAGES = {
    "Dashboard": ("📊", dashboard.render),
    "Upload Documents": ("📄", upload.render),
    "Ask Medical Manuals": ("💬", chat.render),
    "Error Code Intelligence": ("🚨", error_codes.render),
    "Maintenance Assistant": ("🛠️", maintenance.render),
    "RAG Evaluation": ("📈", evaluation.render),
}

st.set_page_config(
    page_title="MedAssist · Medical Device Documentation Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()


@st.cache_resource(show_spinner="Opening the MedAssist knowledge base…")
def get_engine() -> MedAssistEngine:
    engine = MedAssistEngine(get_settings())
    engine.ensure_demo_content()
    # Load the embedding model and BM25 index now, while the "Opening the knowledge base"
    # spinner is showing, instead of during the first question.
    engine.warm_up()
    return engine


def sidebar(engine: MedAssistEngine) -> str:
    with st.sidebar:
        brand_block()
        choice = st.radio(
            "Navigation",
            list(PAGES),
            format_func=lambda label: f"{PAGES[label][0]}  {label}",
            label_visibility="collapsed",
            key="navigation",
        )

        st.markdown("---")
        try:
            documents = engine.list_documents()
            chunk_count = engine.store.count()
        except Exception as exc:  # noqa: BLE001 - sidebar must never crash the app
            logger.error("Sidebar status unavailable: %s", exc)
            documents, chunk_count = [], 0

        st.caption("KNOWLEDGE BASE")
        st.markdown(
            f"**{len(documents)}** documents · **{chunk_count}** chunks  \n"
            f"Embeddings: `{engine.settings.embedding_model.split('/')[-1]}`  \n"
            f"LLM: `{engine.settings.gemini_model if engine.settings.has_gemini_key else 'not configured'}`"
        )

        if not engine.settings.has_gemini_key:
            st.warning("No GEMINI_API_KEY — extractive mode.", icon="🔑")

        st.markdown("---")
        st.caption(
            "Technical documentation assistant. Not a diagnostic or clinical decision tool."
        )
    return choice


def main() -> None:
    try:
        engine = get_engine()
    except Exception as exc:  # noqa: BLE001 - surface startup failures clearly
        st.error(
            "MedAssist could not start. Check the terminal for details.\n\n"
            f"**Error:** {exc}"
        )
        st.stop()

    for problem in engine.settings.validate():
        st.warning(problem)

    choice = sidebar(engine)
    _, render_page = PAGES[choice]

    try:
        render_page(engine)
    except Exception as exc:  # noqa: BLE001 - keep one page failure contained
        logger.exception("Page '%s' failed", choice)
        st.error(f"Something went wrong on this page: {exc}")
        st.caption("Full traceback is in the terminal running Streamlit.")

    footer_text()


if __name__ == "__main__":
    main()
