"""BM25 keyword retrieval over the indexed chunks.

The BM25 index is rebuilt lazily whenever the number of chunks in ChromaDB changes,
which keeps it in sync after uploads without a background service.
"""

from __future__ import annotations

import logging
import re
import threading
import time

from rank_bm25 import BM25Okapi

from ingestion.vector_store import VectorStore
from retrieval.schema import RetrievedPassage, passage_from_chunk

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*")

# Words that carry no retrieval signal and would inflate lexical-overlap scores.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can cannot could did do does doing down during each few for from
    further had has have having he her here hers herself him himself his how i if in into is it
    its itself just me more most my myself no nor not now of off on once only or other our ours
    ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours yourself yourselves
    does do did done please tell explain describe list show give
    use used uses using take takes taking long type types kind way ways need needs needed
    make makes made get gets got like per also may might must shall
    """.split()
)

def content_terms(text: str) -> list[str]:
    """Meaningful query terms: no stopwords, no single characters, de-duplicated."""
    terms: list[str] = []
    for token in tokenize(text):
        if token in STOPWORDS or len(token) < 3:
            continue
        if token not in terms:
            terms.append(token)
    return terms


def _matches_term(term: str, text: str, text_terms: set[str]) -> bool:
    """Prefix-tolerant match so recharge/recharging and filter/filters agree."""
    if term in text_terms or term in text:
        return True
    prefix = term[:5]
    return len(prefix) >= 4 and any(candidate.startswith(prefix) for candidate in text_terms)


def lexical_coverage(query: str, passages_text: str) -> float:
    """Fraction of meaningful query terms that also appear in the retrieved text.

    Used by the grounding layer as an independent signal: high embedding similarity for a
    question whose vocabulary never appears in the manual is not evidence of relevance.
    """
    terms = content_terms(query)
    if not terms:
        return 1.0
    haystack = (passages_text or "").lower()
    haystack_terms = set(tokenize(haystack))
    matched = sum(1 for term in terms if _matches_term(term, haystack, haystack_terms))
    return matched / len(terms)

# Manufacturer error codes: E-101, ERR-204, F12, ALM_03, "C-1001" ...
# A hyphen/underscore separator is required, otherwise prose such as "more than 0.05 mL"
# or "at 25 mL/h" would be misread as codes.
ERROR_CODE_PATTERN = re.compile(r"\b([A-Za-z]{1,5})([-_])(\d{1,4})([A-Za-z]?)\b")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, keeping error codes searchable with or without dashes."""
    tokens: list[str] = []
    for raw in _TOKEN_PATTERN.findall((text or "").lower()):
        tokens.append(raw)
        if "-" in raw or "_" in raw or "/" in raw:
            tokens.append(re.sub(r"[-_/]", "", raw))
    return tokens


def extract_error_codes(text: str) -> list[str]:
    """Return error-code-like tokens found in ``text`` (uppercased, de-duplicated).

    Prefixes that are ordinary English words ("of-10", "than-0") are discarded.
    """
    seen: list[str] = []
    for letters, _separator, digits, suffix in ERROR_CODE_PATTERN.findall(text or ""):
        if letters.lower() in STOPWORDS:
            continue
        code = f"{letters.upper()}-{digits}{suffix.upper()}"
        if code not in seen:
            seen.append(code)
    return seen


def normalise_code(token: str) -> str:
    """Canonical form used for exact error-code comparison: E-101 == E101 == e 101."""
    return re.sub(r"[\s\-_]", "", (token or "").upper())


class KeywordRetriever:
    """Thin, testable wrapper around ``rank_bm25``."""

    def __init__(self, store: VectorStore) -> None:
        self.store = store
        self._lock = threading.Lock()
        self._chunks: list[dict] = []
        self._bm25: BM25Okapi | None = None
        self._built_at_count: int = -1

    # ------------------------------------------------------------------ index
    def _ensure_index(self) -> None:
        current_count = self.store.count()
        if self._bm25 is not None and current_count == self._built_at_count:
            return
        with self._lock:
            if self._bm25 is not None and current_count == self._built_at_count:
                return
            started = time.perf_counter()
            chunks = self.store.all_chunks()
            corpus = [tokenize(chunk["text"]) or ["\u200b"] for chunk in chunks]
            self._chunks = chunks
            self._bm25 = BM25Okapi(corpus) if corpus else None
            self._built_at_count = len(chunks)
            logger.info(
                "Built BM25 index over %s chunks in %.0f ms",
                len(chunks),
                (time.perf_counter() - started) * 1000,
            )

    def invalidate(self) -> None:
        with self._lock:
            self._bm25 = None
            self._chunks = []
            self._built_at_count = -1

    @property
    def indexed_chunks(self) -> int:
        self._ensure_index()
        return len(self._chunks)

    @property
    def vocabulary_size(self) -> int:
        self._ensure_index()
        vocab: set[str] = set()
        for chunk in self._chunks:
            vocab.update(tokenize(chunk["text"]))
        return len(vocab)

    # ----------------------------------------------------------------- query
    def search(self, query: str, top_k: int = 8) -> list[RetrievedPassage]:
        query = (query or "").strip()
        if not query:
            return []
        self._ensure_index()
        if not self._chunks or self._bm25 is None:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        ranked = [index for index in ranked if scores[index] > 0][: max(1, top_k)]
        if not ranked:
            return []

        best = float(scores[ranked[0]]) or 1.0
        passages: list[RetrievedPassage] = []
        for rank, index in enumerate(ranked, start=1):
            chunk = self._chunks[index]
            raw_score = float(scores[index])
            passages.append(
                passage_from_chunk(
                    chunk,
                    keyword_score=raw_score / best,  # normalised 0-1 for display/fusion
                    keyword_rank=rank,
                )
            )
        logger.info("BM25 search '%s' -> %s hits", query[:60], len(passages))
        return passages

    # ------------------------------------------------------- exact code match
    def search_exact_code(self, code: str, top_k: int = 5) -> list[RetrievedPassage]:
        """Find chunks containing the literal error code (dash-insensitive)."""
        target = normalise_code(code)
        if not target:
            return []
        self._ensure_index()
        matches: list[RetrievedPassage] = []
        for chunk in self._chunks:
            normalised_text = normalise_code(chunk["text"])
            if target and target in normalised_text:
                occurrences = normalised_text.count(target)
                matches.append(
                    passage_from_chunk(chunk, keyword_score=float(occurrences))
                )
        matches.sort(key=lambda passage: passage.keyword_score or 0.0, reverse=True)
        logger.info("Exact code search %s -> %s matching chunk(s)", code, len(matches))
        return matches[: max(1, top_k)]

    def count_code_mentions(self, code: str) -> int:
        """Number of chunks that literally contain ``code`` (used for diagnostics)."""
        return len(self.search_exact_code(code, top_k=10_000))
