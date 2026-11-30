"""Error Code Intelligence page: exact-code lookup with documented procedures only."""

from __future__ import annotations

import streamlit as st

from pipeline import MedAssistEngine
from ui.theme import hero, render_answer, section_title


def render(engine: MedAssistEngine) -> None:
    hero(
        "Error code intelligence",
        "Enter a device error or alarm code. MedAssist performs an exact code match plus semantic "
        "context retrieval, then reports only the manufacturer's documented description and procedure.",
    )

    if not engine.list_documents():
        st.warning("No manuals are indexed yet. Upload a service manual first.", icon="📚")
        return

    codes = engine.discover_error_codes(limit=24)
    if codes:
        section_title("Codes detected in the indexed manuals")
        st.caption("Select a documented code, or type any code from your device manually.")
        columns = st.columns(min(6, len(codes)))
        for index, (code, mentions) in enumerate(codes[:12]):
            label = f"{code} · {mentions}"
            if columns[index % len(columns)].button(
                label, key=f"code_chip_{code}", width="stretch"
            ):
                st.session_state["error_code_input"] = code

    with st.form("error_code_form", clear_on_submit=False):
        col_a, col_b = st.columns([1, 2])
        code = col_a.text_input(
            "Error / alarm code",
            key="error_code_input",
            placeholder="e.g. E-102",
            help="Codes are matched literally; similar-looking codes are never substituted.",
        )
        documents = engine.list_documents()
        names = {record.doc_id: record.display_name for record in documents}
        device_options = ["(all manuals)"] + [record.doc_id for record in documents]
        device = col_b.selectbox(
            "Limit the lookup to a device manual",
            device_options,
            index=0,
            format_func=lambda value: names.get(value, value),
            help="Only this manual is searched, so a code shared by two devices is not mixed up.",
        )
        submitted = st.form_submit_button("Analyse error code", type="primary")

    if not submitted:
        if st.session_state.get("error_code_bundle") is None:
            st.info(
                "Documented codes are listed above. Unknown codes return an insufficient-evidence "
                "warning rather than a guessed explanation.",
                icon="🔎",
            )
        return

    if not code.strip():
        st.error("Please enter an error code.")
        return

    scope = [] if device == device_options[0] else [device]
    hint = names.get(device) if scope else None
    with st.spinner(f"Searching documentation for {code.strip()}…"):
        try:
            bundle = engine.lookup_error_code(code.strip(), device_hint=hint, doc_ids=scope)
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            st.error(f"Lookup failed: {exc}")
            return

    st.session_state["error_code_bundle"] = bundle

    section_title(f"Result for {code.strip().upper()}")
    if bundle.exact_code_found:
        st.success(
            "The code appears literally in the indexed manuals. The answer below is limited to "
            "those passages.",
            icon="✅",
        )
    else:
        st.error(
            "The exact code does not appear in the indexed manuals. MedAssist will not interpret "
            "an undocumented code.",
            icon="🚫",
        )

    render_answer(bundle, expanded_sources=True)
