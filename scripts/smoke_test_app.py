"""Headless end-to-end smoke test of the Streamlit app (no browser needed).

Usage:
    python -m scripts.smoke_test_app                 # UI test, Gemini disabled (deterministic)
    python -m scripts.smoke_test_app --with-gemini   # also exercise live Gemini calls

Uses Streamlit's AppTest to run ``app.py`` against the real local index, opens every page and
asks a question plus a follow-up in the chat. Exits non-zero if any page raises an exception or
shows an error box. Gemini is disabled by default so a busy Gemini API cannot make the UI test
time out; generation quality is measured by ``evaluation.answer_eval`` instead.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

WITH_GEMINI = "--with-gemini" in sys.argv
if not WITH_GEMINI:
    os.environ["GEMINI_API_KEY"] = ""  # config keeps real environment variables over .env

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = [
    "Dashboard",
    "Upload Documents",
    "Ask Medical Manuals",
    "Error Code Intelligence",
    "Maintenance Assistant",
    "RAG Evaluation",
]


def _problems(at: AppTest) -> list[str]:
    found = [f"exception: {item.value}" for item in at.exception]
    found += [f"error box: {item.value}" for item in at.error]
    return found


def _text(at: AppTest) -> str:
    return " ".join(str(item.value) for item in at.markdown)


def main() -> int:
    failures: list[str] = []
    started = time.perf_counter()
    print(f"Gemini: {'enabled' if WITH_GEMINI else 'disabled (extractive mode)'}")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600 if WITH_GEMINI else 300)
    at.run()
    print(f"[boot] app started in {time.perf_counter() - started:.1f}s")
    if _problems(at):
        failures += [f"boot -> {problem}" for problem in _problems(at)]

    for page in PAGES:
        at.sidebar.radio[0].set_value(page).run()
        problems = _problems(at)
        print(f"[{'FAIL' if problems else ' OK '}] page: {page}")
        failures += [f"{page} -> {problem}" for problem in problems]

    at.sidebar.radio[0].set_value("Ask Medical Manuals").run()
    if not at.chat_input:
        failures.append("chat -> no chat input (are any manuals indexed?)")
    else:
        for question in ("What does error code E-101 mean?", "How do I clear it?"):
            t0 = time.perf_counter()
            at.chat_input[0].set_value(question).run()
            problems = _problems(at)
            print(
                f"[{'FAIL' if problems else ' OK '}] chat: {question!r} "
                f"({time.perf_counter() - t0:.1f}s)"
            )
            failures += [f"chat {question!r} -> {problem}" for problem in problems]
        try:
            messages = at.session_state["chat_messages"]
        except (KeyError, AttributeError):
            messages = []
        answers = [message["bundle"] for message in messages if message.get("role") == "assistant"]
        if len(answers) == 2:
            follow = answers[1]
            print(f"       follow-up interpreted as: {follow.question!r} ({follow.rewrite_method})")
            print(f"       follow-up mode: {follow.mode}, sources: {follow.sources[:3]}")
            if not follow.rewritten:
                failures.append("chat -> follow-up was not rewritten")
        else:
            failures.append(f"chat -> expected 2 answers, got {len(answers)}")

    print("-" * 70)
    if failures:
        print("SMOKE TEST FAILED")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(f"SMOKE TEST PASSED in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
