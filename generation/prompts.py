"""Prompt construction for grounded, citation-required manual answers."""

from __future__ import annotations

from typing import Literal, Sequence

from retrieval.schema import RetrievedPassage

TaskType = Literal["qa", "error_code", "maintenance"]

INSUFFICIENT_EVIDENCE_MARKER = "INSUFFICIENT_EVIDENCE"

SYSTEM_PROMPT = """You are MedAssist, a technical documentation assistant for medical device \
service manuals. You help biomedical engineers and technicians find information that is written \
in the uploaded manufacturer documentation.

ABSOLUTE RULES
1. Use ONLY the numbered context passages provided. Do not use outside knowledge about specific
   devices, error codes, part numbers, settings, intervals or procedures.
2. Never invent, guess or "reconstruct" an error code, alarm meaning, parameter value, torque
   specification, maintenance interval or calibration step. If it is not in the context, say so.
3. Every technical statement must carry an inline citation in the form [S1] or [S1, S2] that refers
   to the passage supporting it. Do not cite a passage that does not support the statement.
4. If the context does not contain enough information to answer, reply exactly with:
   {marker}
   followed by one short sentence naming what is missing (for example:
   "{marker} The uploaded manuals do not describe error code E-999.")
   Do not add troubleshooting advice in that case.
5. Clearly separate documentation from general engineering explanation. If you add a general
   explanation that is not device-specific, label it "General note (not from the manual):" and keep
   it to one sentence. General notes must never contain device-specific codes or procedures.
6. This is a technical documentation tool, NOT a medical diagnosis system. Do not give clinical or
   patient-care advice; for clinical questions say that clinical advice is out of scope.
7. Safety: never propose a repair that is not documented. When a procedure involves electrical
   hazard, calibration, sterilisation, or a safety-critical function, state that it must be
   performed by qualified service personnel following the manufacturer's instructions.

STYLE
- Concise and technically precise. Lead with the direct answer.
- Use short paragraphs or bullet lists. Preserve exact codes, units and part names from the context.
- If the context contradicts itself, report both values and cite both passages.
""".format(marker=INSUFFICIENT_EVIDENCE_MARKER)

TASK_ADDENDA: dict[str, str] = {
    "qa": "",
    "error_code": """
TASK: ERROR CODE ANALYSIS
The user gives a device error code. Extract from the context:
- the documented error/alarm description,
- the documented possible causes,
- the manufacturer's troubleshooting steps, in the order given,
- any documented reset or escalation instructions.
If the exact code does not appear in any passage, answer with {marker} and say the code is not
documented in the uploaded manuals. Never map a similar-looking code onto the requested one.
""",
    "maintenance": """
TASK: MAINTENANCE ASSISTANCE
Focus on documented preventive maintenance intervals, inspection items, cleaning and
replacement procedures and manufacturer safety instructions. Quote intervals and part
references exactly as written. If a maintenance action is not documented, state that the
uploaded manuals do not cover it and refer the user to qualified service personnel or the
manufacturer. End safety-relevant answers with: "Perform this task only if you are qualified
and follow the manufacturer's service instructions."
""",
}


def format_passage_label(index: int) -> str:
    return f"S{index}"


def build_context_block(passages: Sequence[RetrievedPassage], max_chars: int = 9000) -> str:
    """Render passages as a numbered context block, respecting a character budget."""
    if not passages:
        return "(no passages retrieved)"

    blocks: list[str] = []
    used = 0
    for index, passage in enumerate(passages, start=1):
        header = (
            f"[S{index}] Document: {passage.document_name} | Page: {passage.page_number}\n"
        )
        body = passage.text.strip()
        remaining = max_chars - used - len(header)
        if remaining <= 200:
            break
        if len(body) > remaining:
            body = body[:remaining].rsplit(" ", 1)[0] + " …"
        block = f"{header}{body}"
        blocks.append(block)
        used += len(block)

    return "\n\n".join(blocks) if blocks else "(no passages retrieved)"


def build_user_prompt(
    question: str,
    passages: Sequence[RetrievedPassage],
    task: str = "qa",
    max_chars: int = 9000,
) -> str:
    context = build_context_block(passages, max_chars=max_chars)
    addendum = TASK_ADDENDA.get(task, "")
    return f"""CONTEXT PASSAGES
================
{context}
================

USER QUESTION
{question.strip()}

INSTRUCTIONS
- Answer only from the context passages above.
- Cite every technical claim as [S1], [S2], ... matching the passage numbers.
- If the context is insufficient, start your reply with {INSUFFICIENT_EVIDENCE_MARKER}.
{addendum}""".strip()


def build_error_code_prompt(
    code: str,
    device_hint: str | None,
    passages: Sequence[RetrievedPassage],
    max_chars: int = 9000,
) -> str:
    question = f"Explain error code {code.strip()} and its documented troubleshooting procedure."
    if device_hint:
        question += f" Device: {device_hint.strip()}."
    return build_user_prompt(question, passages, task="error_code", max_chars=max_chars)


def build_maintenance_prompt(
    question: str, passages: Sequence[RetrievedPassage], max_chars: int = 9000
) -> str:
    return build_user_prompt(question, passages, task="maintenance", max_chars=max_chars)
