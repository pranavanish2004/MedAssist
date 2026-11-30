"""Query analysis for technical-document retrieval.

Manual queries mix three very different vocabularies:

* **Identifier vocabulary** - model numbers, part numbers and error codes ("MP5", "E-101",
  "M8105-60010"). These must match literally; a paraphrase of a part number is meaningless.
* **Alarm / label vocabulary** - alarm messages appear in the manual as written ("SPEAKER
  MALFUNCTION", "INOP"), often spread over several lines or table cells, so users quote them.
* **Intent vocabulary** - users ask "why is my monitor not producing sound?" while the manual
  says "Alarm Tones ... Symptoms ... Possible Causes of Failure ... Remedy". The words almost
  never overlap.

This module turns a question into a :class:`QueryPlan` that the retrievers can use for all
three cases. It is deliberately vocabulary-driven (document *structure* words, not device
answers) so it generalises to any service manual.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from retrieval.keyword_search import (
    STOPWORDS,
    content_terms,
    identifier_keys,
    normalise_code,
    tokenize,
)

# "SPEAKER MALFUNCTION", 'alarm tones', “INOP”
_QUOTED = re.compile(r"[\"'“‘]([^\"'”’\n]{3,80})[\"'”’]")

# Unquoted ALL-CAPS labels: SPEAKER MALFUNCTION, INOP, ECG LEAD OFF.
_UPPER_PHRASE = re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:[\s/_+-]{1,3}[A-Z0-9]{2,}){1,5}\b")

# Model / part / error codes: MX-900, MP5, E-101, M8105-60010, 12NC.
_IDENTIFIER = re.compile(r"\b(?:[A-Za-z]{1,6}[-_ ]?\d{1,5}[A-Za-z]?|\d{2,}[A-Za-z]{1,4})\b")

# Capitalised words that are ordinary English, not device names.
_COMMON_CAPITALISED = frozenset(
    """
    the this that these those what which who whom whose when where why how is are was were be
    can could should would do does did not no yes if then than there their they it its i you we
    my your our a an and or but for with without from into onto about after before during while
    please tell explain describe list show give find
    """.split()
)

# (question triggers, manual vocabulary the retriever should also look for)
INTENT_PATTERNS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "troubleshooting": (
        (
            "troubleshoot",
            "troubleshooting",
            "not working",
            "doesn't work",
            "does not work",
            "not work",
            "no sound",
            "not producing",
            "failure",
            "failed",
            "fails",
            "faulty",
            "defective",
            "fault",
            "problem",
            "problems",
            "inop",
        ),
        "troubleshooting symptoms possible causes cause of failure failure isolation remedy corrective action inop problem",
    ),
    "interval": (
        ("how often", "frequency", "interval", "schedule", "when should", "periodic", "every"),
        "frequency interval schedule timetable annually yearly monthly once a year months",
    ),
    "procedure": (
        ("how do i", "how to", "steps", "procedure", "remove", "removing", "replace", "install", "clean"),
        "procedure steps removing replacing installation cleaning disassembly reassembly",
    ),
    "parts": (
        ("part number", "part numbers", "spare", "exchange", "spare part"),
        "part number 12nc exchange replacement spare",
    ),
}


@dataclass(frozen=True)
class QueryPlan:
    """Everything the retrievers need to know about one question."""

    raw: str
    terms: tuple[str, ...] = ()
    keyphrases: tuple[str, ...] = ()
    identifiers: tuple[str, ...] = ()
    intents: tuple[str, ...] = ()
    expansions: tuple[str, ...] = ()

    @property
    def expanded_query(self) -> str:
        """The question plus its intent vocabulary, used for a second BM25 pass."""
        return " ".join((*self.expansions, self.raw))

    @property
    def has_signals(self) -> bool:
        return bool(self.terms or self.keyphrases or self.identifiers)


def _clean_phrase(text: str) -> str:
    """Normalise a phrase the same way chunk text is normalised for phrase matching."""
    return " ".join(text.split()).strip().lower()


def extract_keyphrases(query: str, limit: int = 4) -> tuple[str, ...]:
    """Quoted and ALL-CAPS label phrases that must be matched as written.

    ``SPEAKER MALFUNCTION`` stays a phrase; ``MP5`` on its own is handled as an identifier.
    """
    found: list[str] = []
    for match in _QUOTED.findall(query or ""):
        phrase = _clean_phrase(match)
        if len(phrase) >= 2 and phrase not in found:
            found.append(phrase)
    for match in _UPPER_PHRASE.findall(query or ""):
        phrase = _clean_phrase(match)
        if len(phrase.split()) >= 2 and phrase not in found:
            found.append(phrase)
    return tuple(found[:limit])


# A capitalised token that is not the first word of a sentence: Philips, IntelliVue, Dräger.
_PROPER_NOUN = re.compile(r"[^\W\d_][\w\u00c0-\u024f'\u2019-]{1,}")


def extract_identifiers(query: str, limit: int = 12) -> tuple[str, ...]:
    """Model numbers, part numbers, codes and device names mentioned in the question.

    Both shapes matter: ``MX-900`` is a model number, ``Dräger``/``Evita`` are proper nouns.
    If none of them appear in the indexed manuals, the question is about a device the
    documentation does not cover - which is different from a low similarity score.
    """
    raw = query or ""
    found: list[str] = []
    for match in _IDENTIFIER.findall(raw):
        token = match.strip()
        if len(token) < 2 or token.lower() in STOPWORDS:
            continue
        if not any(char.isdigit() for char in token) and not token[:1].isupper():
            continue
        if token.lower() in _COMMON_CAPITALISED:
            continue
        if token not in found:
            found.append(token)

    for match in _PROPER_NOUN.finditer(raw):
        token = match.group(0)
        if len(token) < 3 or not token[:1].isupper():
            continue
        if token.isupper():  # ALL-CAPS labels are handled as keyphrases
            continue
        if token.lower() in _COMMON_CAPITALISED or token.lower() in STOPWORDS:
            continue
        # The first word of the question is capitalised by grammar, not by being a name.
        if raw[: match.start()].strip() == "" and raw[: match.start()].strip(" \"'“‘") == "":
            if not raw[: match.start()].endswith(("\"", "'", "“", "‘")):
                continue
        if token not in found:
            found.append(token)
        if len(found) >= limit:
            break
    return tuple(found[:limit])


def detect_intents(query: str) -> tuple[str, ...]:
    lowered = (query or "").lower()
    intents = (
        name
        for name, (triggers, _expansion) in INTENT_PATTERNS.items()
        if any(trigger in lowered for trigger in triggers)
    )
    return tuple(intents)


def analyse_query(query: str) -> QueryPlan:
    """Build the retrieval plan for one question."""
    raw = (query or "").strip()
    if not raw:
        return QueryPlan(raw="")

    intents = detect_intents(raw)
    expansions: list[str] = []
    for name in intents:
        for term in INTENT_PATTERNS[name][1].split():
            if term not in expansions:
                expansions.append(term)

    keyphrases = extract_keyphrases(raw)
    terms: list[str] = []
    for phrase in keyphrases:
        for term in content_terms(phrase):
            if term not in terms:
                terms.append(term)
    for term in content_terms(raw):
        if term not in terms:
            terms.append(term)

    return QueryPlan(
        raw=raw,
        terms=tuple(terms),
        keyphrases=keyphrases,
        identifiers=extract_identifiers(raw),
        intents=intents,
        expansions=tuple(expansions),
    )


def identifier_present(identifier: str, text: str, text_terms: set[str]) -> bool:
    """True when ``identifier`` occurs in ``text`` literally or dash/space-insensitively."""
    normalised = normalise_code(identifier).lower()
    if not normalised:
        return True
    # Whole-token match ("MX 500" == "MX-500"); never search text with every space removed,
    # where "page 102" would contain "E102".
    if normalised in identifier_keys(text):
        return True
    lowered = identifier.lower()
    return any(term.startswith(lowered) for term in text_terms)


def missing_identifiers(plan: QueryPlan, text: str) -> list[str]:
    """Identifiers from the question that appear nowhere in ``text``.

    A question that names a device or code the indexed manuals never mention cannot be
    answered from them, no matter how similar the embedding looks.
    """
    if not plan.identifiers or not text:
        return []
    text_terms = set(tokenize(text))
    keys = identifier_keys(text)
    missing: list[str] = []
    for identifier in plan.identifiers:
        normalised = normalise_code(identifier).lower()
        lowered = identifier.lower()
        if normalised and normalised in keys:
            continue
        if lowered in text.lower() or lowered in text_terms:
            continue
        missing.append(identifier)
    return missing


@dataclass
class EvidenceSignals:
    """Query-level evidence facts shared by retrieval and the grounding gate."""

    keyphrases: tuple[str, ...] = ()
    matched_keyphrases: tuple[str, ...] = ()
    distinctive_terms: tuple[str, ...] = ()
    matched_distinctive_terms: tuple[str, ...] = ()
    unmatched_identifiers: tuple[str, ...] = ()
    coverage: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def summary(self) -> str:
        parts = [f"coverage {self.coverage:.0%}"]
        if self.keyphrases:
            parts.append(f"phrases {len(self.matched_keyphrases)}/{len(self.keyphrases)}")
        if self.distinctive_terms:
            parts.append(
                f"distinctive terms {len(self.matched_distinctive_terms)}/{len(self.distinctive_terms)}"
            )
        if self.unmatched_identifiers:
            parts.append("unknown identifiers: " + ", ".join(self.unmatched_identifiers))
        return " · ".join(parts)


__all__ = [
    "EvidenceSignals",
    "INTENT_PATTERNS",
    "QueryPlan",
    "analyse_query",
    "detect_intents",
    "extract_identifiers",
    "extract_keyphrases",
    "identifier_present",
    "missing_identifiers",
]
