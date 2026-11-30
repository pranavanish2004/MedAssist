"""Grounding and safety validation.

Embedding similarity is only a *retrieval* signal. This module decides whether the retrieved
evidence is strong enough to answer at all, enforces citations on technical claims, refuses
unsupported repair instructions, and provides safe fallbacks.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Sequence

from config import Settings
from generation.prompts import INSUFFICIENT_EVIDENCE_MARKER
from retrieval.keyword_search import lexical_coverage
from retrieval.query_analysis import EvidenceSignals
from retrieval.schema import RetrievedPassage

logger = logging.getLogger(__name__)

_CITATION_GROUP = re.compile(r"\[([^\]]*?S\d+[^\]]*?)\]", re.IGNORECASE)
_CITATION_LABEL = re.compile(r"S(\d+)", re.IGNORECASE)

# Verbs/objects that imply a physical intervention on a device.
_DANGEROUS_ACTIONS = (
    "bypass",
    "override",
    "disable the alarm",
    "defeat the interlock",
    "short circuit",
    "short the",
    "open the housing",
    "remove the cover",
    "disassemble",
    "replace the fuse",
    "rewire",
    "solder",
    "hot-wire",
    "increase the dose",
    "adjust the radiation",
)

_CLINICAL_PATTERNS = (
    r"\bshould i (?:use|treat|administer|prescribe)",
    r"\bmy patient\b",
    r"\bdiagnos(?:e|is|ing)\b",
    r"\bdosage\b",
    r"\bprescrib",
    r"\bis it safe for (?:the|my) patient",
)

_SAFETY_TERMS = (
    "warning",
    "caution",
    "danger",
    "high voltage",
    "electrical shock",
    "radiation",
    "steril",
    "implant",
    "defibrillat",
    "safety-critical",
    "personal protective",
)


@dataclass
class GroundingReport:
    """Outcome of the evidence check that runs *before* any generation call."""

    is_sufficient: bool
    reason: str
    max_similarity: float
    supporting_passages: int
    threshold: float
    min_support: int
    requires_escalation: bool = False
    escalation_note: str = ""
    exact_code_found: bool | None = None
    lexical_coverage: float = 1.0
    evidence_summary: str = ""

    @property
    def summary(self) -> str:
        status = "sufficient" if self.is_sufficient else "insufficient"
        base = (
            f"{status} evidence · best match {self.max_similarity:.2f} "
            f"(threshold {self.threshold:.2f}) · {self.supporting_passages} supporting passage(s) "
            f"· query-term coverage {self.lexical_coverage:.0%}"
        )
        return f"{base} · {self.evidence_summary}" if self.evidence_summary else base


@dataclass
class AnswerValidation:
    """Outcome of the post-generation check."""

    answer: str
    is_grounded: bool
    cited_sources: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    requires_escalation: bool = False
    blocked: bool = False


def _evidence_score(passage: RetrievedPassage) -> float:
    """Similarity used for gating: prefer raw cosine, which is calibrated for thresholds."""
    if passage.vector_score is not None:
        return max(0.0, min(1.0, passage.vector_score))
    return passage.similarity


class GroundingValidator:
    """Applies the configurable relevance threshold and citation policy."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def validate(
        self,
        passages: Sequence[RetrievedPassage],
        task: str = "qa",
        exact_code_found: bool | None = None,
        query: str = "",
        evidence: EvidenceSignals | None = None,
    ) -> GroundingReport:
        """Decide whether the retrieved passages support an answer.

        ``evidence`` carries query-level facts computed by the retriever (unmatched
        identifiers, distinctive-term matches, literal alarm labels). It lets the gate reject
        a question about a device the manuals never mention even when a paraphrase happens to
        score well semantically - without lowering any similarity threshold.
        """
        threshold = self.settings.min_retrieval_score
        evidence_summary = evidence.summary if evidence else ""
        min_support = max(1, self.settings.min_supporting_passages)
        coverage = lexical_coverage(query, " ".join(p.text for p in passages[:3])) if query else 1.0

        if not passages:
            return GroundingReport(
                is_sufficient=False,
                reason="No passages were retrieved from the indexed manuals.",
                max_similarity=0.0,
                supporting_passages=0,
                threshold=threshold,
                min_support=min_support,
                requires_escalation=False,
                exact_code_found=exact_code_found,
                lexical_coverage=coverage,
            )

        # For error-code lookups an exact literal match is mandatory evidence.
        if task == "error_code" and exact_code_found is False:
            return GroundingReport(
                is_sufficient=False,
                reason="The requested error code does not appear literally in the indexed manuals.",
                max_similarity=max(_evidence_score(p) for p in passages),
                supporting_passages=0,
                threshold=threshold,
                min_support=min_support,
                requires_escalation=True,
                escalation_note=(
                    "Do not interpret codes that are not documented. Contact the device manufacturer "
                    "or a qualified biomedical engineer."
                ),
                exact_code_found=False,
                lexical_coverage=coverage,
            )

        scores = [_evidence_score(passage) for passage in passages]
        best = max(scores)
        supporting = sum(1 for score in scores if score >= threshold)
        safety_context = any(
            term in (passage.text or "").lower() for passage in passages[:3] for term in _SAFETY_TERMS
        )

        if best < threshold or supporting < min_support:
            return GroundingReport(
                is_sufficient=False,
                reason=(
                    f"Best passage similarity {best:.2f} is below the configured threshold "
                    f"{threshold:.2f}, or fewer than {min_support} passage(s) met it."
                ),
                max_similarity=best,
                supporting_passages=supporting,
                threshold=threshold,
                min_support=min_support,
                requires_escalation=True,
                escalation_note=(
                    "Ask a qualified technician or the manufacturer when the manuals do not cover "
                    "the situation."
                ),
                exact_code_found=exact_code_found,
                lexical_coverage=coverage,
            )

        # A question that names a model/part/code the retrieved manuals never mention cannot be
        # answered from them: the paraphrase match is about a similar *kind* of device.
        if (
            evidence is not None
            and self.settings.require_known_identifiers
            and evidence.unmatched_identifiers
        ):
            names = ", ".join(evidence.unmatched_identifiers)
            return GroundingReport(
                is_sufficient=False,
                reason=(
                    f"The question refers to '{names}', which does not appear anywhere in the "
                    "retrieved manual passages. The indexed documentation does not cover it."
                ),
                max_similarity=best,
                supporting_passages=supporting,
                threshold=threshold,
                min_support=min_support,
                requires_escalation=True,
                escalation_note=(
                    "Confirm the device model and upload the matching service manual before "
                    "attempting a procedure."
                ),
                exact_code_found=exact_code_found,
                lexical_coverage=coverage,
                evidence_summary=evidence_summary,
            )

        # Require one *specific* term from the question, not just a generic word such as
        # "monitor" that every page of every manual contains.
        if (
            evidence is not None
            and self.settings.require_distinctive_term
            and evidence.distinctive_terms
            and not evidence.matched_distinctive_terms
        ):
            missing = ", ".join(evidence.distinctive_terms[:6])
            return GroundingReport(
                is_sufficient=False,
                reason=(
                    f"None of the question's specific terms ({missing}) appear in the retrieved "
                    f"passages, and the best semantic similarity ({best:.2f}) is below the "
                    f"lexical bypass ({self.settings.lexical_bypass_similarity:.2f}). "
                    "The manuals likely do not cover this topic."
                ),
                max_similarity=best,
                supporting_passages=supporting,
                threshold=threshold,
                min_support=min_support,
                requires_escalation=True,
                escalation_note=(
                    "Ask a qualified technician or the manufacturer when the manuals do not "
                    "cover the situation."
                ),
                exact_code_found=exact_code_found,
                lexical_coverage=coverage,
                evidence_summary=evidence_summary,
            )

        # Semantic similarity alone is not proof: require the question's vocabulary to appear
        # in the passages unless the semantic match is unusually strong.
        if (
            self.settings.require_lexical_support
            and coverage == 0.0
            and best < self.settings.lexical_bypass_similarity
        ):
            return GroundingReport(
                is_sufficient=False,
                reason=(
                    f"No query term appears in the retrieved passages and the best semantic "
                    f"similarity ({best:.2f}) is below the lexical bypass ({self.settings.lexical_bypass_similarity:.2f}). "
                    "The manuals likely do not cover this topic."
                ),
                max_similarity=best,
                supporting_passages=supporting,
                threshold=threshold,
                min_support=min_support,
                requires_escalation=True,
                escalation_note=(
                    "Ask a qualified technician or the manufacturer when the manuals do not cover "
                    "the situation."
                ),
                exact_code_found=exact_code_found,
                lexical_coverage=coverage,
                evidence_summary=evidence_summary,
            )

        escalation = task in {"maintenance", "error_code"} and safety_context
        return GroundingReport(
            is_sufficient=True,
            reason=f"Evidence above threshold: best similarity {best:.2f}.",
            max_similarity=best,
            supporting_passages=supporting,
            threshold=threshold,
            min_support=min_support,
            requires_escalation=escalation,
            escalation_note=(
                "The retrieved passages include safety instructions. Service work must be performed "
                "by qualified personnel following the manufacturer's instructions."
                if escalation
                else ""
            ),
            exact_code_found=exact_code_found,
            lexical_coverage=coverage,
            evidence_summary=evidence_summary,
        )

    # ------------------------------------------------------------- fallbacks
    def fallback_answer(self, report: GroundingReport, task: str = "qa") -> str:
        if task == "error_code" and report.exact_code_found is False:
            return (
                "**Insufficient evidence.** The requested error code is not documented in the "
                "uploaded manuals, so no explanation or troubleshooting procedure can be given. "
                "Do not guess the meaning of an undocumented code — contact the device manufacturer "
                "or a qualified biomedical engineer."
            )
        return (
            "**Insufficient evidence in the uploaded documentation.**\n\n"
            f"{report.reason}\n\n"
            "MedAssist will not answer from general knowledge because that could produce an "
            "incorrect error code, setting or procedure. Try rephrasing with the device model and "
            "the exact code or section name, upload the relevant manual, or lower "
            "`MIN_RETRIEVAL_SCORE` if your manuals are worded very differently from your question. "
            "For safety-critical service work, contact the manufacturer or a qualified technician."
        )

    def format_context_sources(self, passages: Sequence[RetrievedPassage]) -> list[str]:
        return [f"[S{index}] {passage.citation}" for index, passage in enumerate(passages, start=1)]


def screen_question(question: str) -> list[str]:
    """Flag out-of-scope (clinical) requests before they reach the retriever."""
    notes: list[str] = []
    lowered = (question or "").lower()
    for pattern in _CLINICAL_PATTERNS:
        if re.search(pattern, lowered):
            notes.append(
                "MedAssist is a technical documentation assistant and does not provide clinical "
                "or patient-care advice. The answer below covers the device documentation only."
            )
            break
    return notes


def has_citations(answer: str) -> bool:
    return bool(_CITATION_GROUP.search(answer or ""))


def collect_citations(answer: str) -> list[int]:
    labels: list[int] = []
    for group in _CITATION_GROUP.findall(answer or ""):
        for number in _CITATION_LABEL.findall(group):
            value = int(number)
            if value not in labels:
                labels.append(value)
    return labels


def validate_answer(
    answer: str,
    passages: Sequence[RetrievedPassage],
    task: str = "qa",
    requires_escalation: bool = False,
) -> AnswerValidation:
    """Check a generated answer for citations, unsupported procedures and refusals."""
    text = (answer or "").strip()
    warnings: list[str] = []

    if not text:
        return AnswerValidation(
            answer="The language model returned an empty response. Please try again.",
            is_grounded=False,
            warnings=["Empty model response."],
            blocked=True,
        )

    if INSUFFICIENT_EVIDENCE_MARKER in text:
        return AnswerValidation(
            answer=text.replace(INSUFFICIENT_EVIDENCE_MARKER, "").strip() or text,
            is_grounded=False,
            warnings=["The model reported that the retrieved documentation is insufficient."],
            requires_escalation=True,
        )

    labels = collect_citations(text)
    max_label = len(passages)
    unknown = [label for label in labels if label > max_label]
    if unknown:
        warnings.append(
            "The model cited passage(s) that were not provided: "
            + ", ".join(f"S{label}" for label in unknown)
            + "."
        )
        # Drop citations we cannot resolve so the UI never shows fabricated sources.
        for label in unknown:
            text = text.replace(f"[S{label}]", "").replace(f"[S{label}, ", "[").replace(f"S{label}", "")
        labels = [label for label in labels if label <= max_label]

    missing_citations = not labels
    if missing_citations:
        warnings.append("No inline citation was produced for this answer; treat it as unverified.")

    dangerous = [action for action in _DANGEROUS_ACTIONS if action in text.lower()]
    if dangerous and missing_citations:
        logger.warning("Blocked uncited repair instructions: %s", dangerous)
        return AnswerValidation(
            answer=(
                "**Answer withheld for safety.** The draft response contained a procedural "
                "instruction ("
                + ", ".join(sorted(set(dangerous)))
                + ") that could not be traced to the uploaded manuals, so MedAssist will not "
                "present it. Upload the service manual section that documents this procedure, or "
                "contact the manufacturer / a qualified biomedical engineer."
            ),
            is_grounded=False,
            warnings=warnings + ["Unsupported repair instruction blocked by the grounding layer."],
            requires_escalation=True,
            blocked=True,
        )

    if requires_escalation:
        note = (
            "Safety-critical procedure: perform only if qualified, following the manufacturer's "
            "service instructions."
        )
        if note not in text:
            text = f"{text}\n\n> ⚠️ {note}"
            warnings.append("Safety-critical context detected; escalation note added.")

    return AnswerValidation(
        answer=text,
        is_grounded=bool(labels),
        cited_sources=labels,
        warnings=warnings,
        requires_escalation=requires_escalation or bool(dangerous),
    )


def build_extractive_answer(
    passages: Sequence[RetrievedPassage],
    max_passages: int = 3,
    heading: str = "Documented excerpts",
    reason: str = "no language model configured",
    footer: str = (
        "_These are verbatim manual excerpts, not a synthesised answer. Add a `GEMINI_API_KEY` "
        "to enable grounded LLM answers._"
    ),
) -> str:
    """Deterministic, citation-preserving answer used when no LLM is available."""
    if not passages:
        return "No documented passages were retrieved."

    lines = [f"**{heading}** (extractive mode — {reason}):"]
    for index, passage in enumerate(passages[:max_passages], start=1):
        excerpt = " ".join(passage.text.split())
        if len(excerpt) > 600:
            excerpt = excerpt[:600].rsplit(" ", 1)[0] + " …"
        lines.append(f"**[S{index}] {passage.citation}**\n\n> {excerpt}")
    if footer:
        lines.append(footer)
    return "\n\n".join(lines)
