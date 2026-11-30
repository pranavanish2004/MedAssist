"""Follow-up question handling for multi-turn chat.

Retrieval works on one self-contained question. In a conversation, technicians ask
"How do I clear it?" right after "What does E-101 mean?", and "it" carries no retrieval signal
at all. This module turns such follow-ups into standalone questions before retrieval:

* with Gemini configured, the model rewrites the question using the recent turns (it is told
  to resolve references only, never to answer or add facts);
* without Gemini, or if the rewrite fails, a deterministic fallback appends the previous
  question so its device names, codes and topic words reach BM25 and the grounding gate.

Standalone questions are passed through untouched, so the extra step costs nothing for them.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Sequence

from retrieval.query_analysis import extract_identifiers

logger = logging.getLogger(__name__)

# Pronouns and back-references that only make sense with earlier turns.
_REFERENCE_WORDS = re.compile(
    r"\b(it|its|it's|this|that|these|those|they|them|their|same|above|previous|earlier|"
    r"former|latter|aforementioned)\b",
    re.IGNORECASE,
)
# Openers that continue a previous question: "and the battery?", "what about E-102?".
_CONTINUATION_START = re.compile(
    r"^\s*(and|also|what about|how about|then|so|what if|and if|anything else)\b",
    re.IGNORECASE,
)
_CITATION = re.compile(r"\[[^\]]*S\d+[^\]]*\]")

REWRITE_SYSTEM_PROMPT = """You rewrite follow-up questions from a conversation about medical \
device service manuals into ONE standalone question.

Rules:
- Use the conversation only to resolve references such as "it", "this alarm", "the same device".
- Do NOT answer the question. Do NOT add facts, values, codes, causes or steps.
- Keep device names, model numbers, error codes and alarm labels exactly as written.
- If the question is already standalone, return it unchanged.
- Output only the rewritten question on a single line, with no preamble or quotes."""


@dataclass(frozen=True)
class Turn:
    """One previous exchange: the (standalone) question and the answer text shown."""

    question: str
    answer: str = ""


@dataclass(frozen=True)
class RewriteResult:
    question: str
    method: str  # "none" | "gemini" | "heuristic"

    @property
    def rewritten(self) -> bool:
        return self.method != "none"


def coerce_history(history: Sequence[Any] | None, limit: int = 3) -> list[Turn]:
    """Accept ``Turn`` objects, ``(question, answer)`` pairs or ``{"question", "answer"}`` dicts."""
    turns: list[Turn] = []
    for item in history or []:
        if isinstance(item, Turn):
            turn = item
        elif isinstance(item, dict):
            turn = Turn(str(item.get("question") or ""), str(item.get("answer") or ""))
        elif isinstance(item, (tuple, list)) and item:
            turn = Turn(str(item[0] or ""), str(item[1] if len(item) > 1 else "") or "")
        else:
            continue
        if turn.question.strip():
            turns.append(turn)
    return turns[-max(1, limit):] if turns else []


def is_followup(question: str) -> bool:
    """True when the question depends on earlier turns to be understood."""
    text = (question or "").strip()
    if not text:
        return False
    return bool(_REFERENCE_WORDS.search(text) or _CONTINUATION_START.search(text))


def heuristic_rewrite(question: str, history: Sequence[Turn]) -> str:
    """Deterministic fallback: carry the previous question's vocabulary into this one."""
    question = (question or "").strip()
    if not history:
        return question
    # "What about E-102?" already names what it is about; appending "What does E-101 mean"
    # would pull the previous code's pages into retrieval.
    if any(any(char.isdigit() for char in token) for token in extract_identifiers(question)):
        return question
    previous = history[-1].question.strip().rstrip("?")
    if not previous or previous.lower() in question.lower():
        return question
    return f"{question} (follow-up to: {previous})"


def _clean_answer(answer: str, limit: int = 400) -> str:
    text = _CITATION.sub("", answer or "")
    text = " ".join(text.replace("*", "").replace(">", " ").split())
    return text[:limit] + (" …" if len(text) > limit else "")


def build_rewrite_prompt(question: str, history: Sequence[Turn]) -> str:
    lines = ["CONVERSATION"]
    for index, turn in enumerate(history, start=1):
        lines.append(f"Q{index}: {turn.question.strip()}")
        if turn.answer.strip():
            lines.append(f"A{index}: {_clean_answer(turn.answer)}")
    lines.append("")
    lines.append(f"FOLLOW-UP QUESTION: {question.strip()}")
    lines.append("")
    lines.append("STANDALONE QUESTION:")
    return "\n".join(lines)


def sanitise_rewrite(candidate: str, original: str) -> str | None:
    """Accept a model rewrite only if it looks like a single question, not an answer."""
    lines = [line.strip() for line in (candidate or "").splitlines() if line.strip()]
    if not lines:
        return None
    text = re.sub(r"^(standalone question|rewritten question)\s*:\s*", "", lines[0], flags=re.IGNORECASE)
    text = text.strip().strip('"\'\u201c\u201d').strip()
    if not text or len(text) > max(300, 4 * len(original)):
        return None
    if "[S" in text or "INSUFFICIENT_EVIDENCE" in text:
        return None
    return text


def rewrite_followup(question: str, history: Sequence[Any] | None, generator=None) -> RewriteResult:
    """Return a standalone version of ``question`` and how it was produced."""
    question = (question or "").strip()
    turns = coerce_history(history)
    if not turns or not is_followup(question):
        return RewriteResult(question, "none")

    if generator is not None and getattr(generator, "available", False):
        try:
            result = generator.generate(
                build_rewrite_prompt(question, turns),
                system_prompt=REWRITE_SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=120,
                max_attempts=1,  # a slow rewrite is worse than the heuristic fallback
                timeout_seconds=20,
                allow_fallback=False,
            )
            rewritten = sanitise_rewrite(result.text, question)
            if rewritten:
                return RewriteResult(rewritten, "gemini")
            logger.warning("Discarded unusable follow-up rewrite: %r", result.text[:200])
        except Exception as exc:  # the rewrite is an enhancement, never a failure
            logger.warning("Follow-up rewrite failed, using heuristic: %s", exc)

    fallback = heuristic_rewrite(question, turns)
    return RewriteResult(fallback, "heuristic" if fallback != question else "none")


__all__ = [
    "REWRITE_SYSTEM_PROMPT",
    "RewriteResult",
    "Turn",
    "build_rewrite_prompt",
    "coerce_history",
    "heuristic_rewrite",
    "is_followup",
    "rewrite_followup",
    "sanitise_rewrite",
]
