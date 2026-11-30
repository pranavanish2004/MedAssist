"""BM25 keyword retrieval over the indexed chunks.

The BM25 index is rebuilt lazily whenever the number of chunks in ChromaDB changes,
which keeps it in sync after uploads without a background service.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from typing import Sequence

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


def identifier_keys(text: str) -> set[str]:
    """Dash/space-insensitive keys for model numbers and codes that appear in ``text``.

    ``MX-500``, ``MX 500`` and ``MX500`` all produce ``mx500``. Keys are built from whole
    tokens and adjacent token pairs only, so prose such as "the 101" never yields ``e101``
    (stripping every space from the text would).
    """
    return set(identifier_key_list(text))


def identifier_key_list(text: str) -> list[str]:
    """Like :func:`identifier_keys` but keeps duplicates, for counting occurrences."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return words + [first + second for first, second in zip(words, words[1:])]


def normalise_code(token: str) -> str:
    """Canonical form used for exact error-code comparison: E-101 == E101 == e 101."""
    return re.sub(r"[\s\-_]", "", (token or "").upper())


class KeywordRetriever:
    """Thin, testable wrapper around ``rank_bm25``.

    Beyond BM25 ranking it exposes two extra signals that matter for service manuals but
    that raw BM25 handles badly:

    * :meth:`coverage_search` ranks chunks by how much of the question's *informative*
      vocabulary they contain, weighted by inverse document frequency. Short table rows that
      mention the exact technical noun are not penalised for being short.
    * :meth:`phrase_search` finds literal alarm labels, which are often spread over several
      PDF text lines or table cells (``SPEAKER`` / ``MALFUNCTION is displayed``).
    """

    # A term is "distinctive" when at most 10% of the chunks mention it (and never fewer
    # than two), i.e. it is rare enough that its presence is evidence.
    DISTINCTIVE_DOC_RATIO = 0.1
    DISTINCTIVE_DOC_FLOOR = 2

    def __init__(self, store: VectorStore) -> None:
        self.store = store
        self._lock = threading.Lock()
        self._chunks: list[dict] = []
        self._bm25: BM25Okapi | None = None
        self._built_at_count: int = -1
        self._document_frequency: dict[str, int] = {}
        self._text_terms: list[set[str]] = []
        self._normalised_text: list[str] = []
        self._chunk_doc_ids: list[str] = []
        self._doc_code_text: dict[str, set[str]] = {}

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
            self._document_frequency = {}
            self._text_terms = []
            self._normalised_text = []
            self._chunk_doc_ids = []
            doc_parts: dict[str, set[str]] = {}
            for chunk, terms in zip(chunks, corpus):
                term_set = set(terms)
                self._text_terms.append(term_set)
                for term in term_set:
                    self._document_frequency[term] = self._document_frequency.get(term, 0) + 1
                self._normalised_text.append(" ".join(chunk["text"].split()).lower())
                doc_id = str((chunk.get("metadata") or {}).get("doc_id") or "")
                self._chunk_doc_ids.append(doc_id)
                doc_parts.setdefault(doc_id, set()).update(identifier_keys(chunk["text"]))
            # Identifier keys per document, for "which manual names MX-500?".
            self._doc_code_text = doc_parts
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
            self._document_frequency = {}
            self._text_terms = []
            self._normalised_text = []
            self._chunk_doc_ids = []
            self._doc_code_text = {}

    # ---------------------------------------------------------------- scoping
    def _allowed(self, doc_ids: Sequence[str] | None) -> set[str] | None:
        """Normalise a document scope: ``None`` means every document."""
        scope = {doc_id for doc_id in (doc_ids or []) if doc_id}
        return scope or None

    def _in_scope(self, index: int, scope: set[str] | None) -> bool:
        return scope is None or (
            index < len(self._chunk_doc_ids) and self._chunk_doc_ids[index] in scope
        )

    def documents_mentioning(self, identifiers: Sequence[str]) -> dict[str, set[str]]:
        """Map each identifier (model number, code) to the documents whose text contains it.

        Used for automatic device scoping: if a question names ``MX-500`` and only one indexed
        manual mentions ``MX-500``, the answer can only come from that manual.
        """
        self._ensure_index()
        found: dict[str, set[str]] = {}
        for identifier in identifiers:
            target = normalise_code(identifier)
            if len(target) < 3:
                continue
            key = target.lower()
            found[identifier] = {
                doc_id for doc_id, keys in self._doc_code_text.items() if doc_id and key in keys
            }
        return found

    @property
    def document_ids(self) -> list[str]:
        """Distinct document ids present in the index."""
        self._ensure_index()
        return sorted(doc_id for doc_id in self._doc_code_text if doc_id)

    @property
    def corpus_size(self) -> int:
        self._ensure_index()
        return len(self._chunks)

    def document_frequency(self, term: str) -> int:
        self._ensure_index()
        return self._document_frequency.get((term or "").lower(), 0)

    def idf(self, term: str) -> float:
        """Smoothed inverse document frequency; unseen terms get the largest weight."""
        self._ensure_index()
        total = max(1, len(self._chunks))
        frequency = self._document_frequency.get((term or "").lower(), 0)
        return math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))

    def distinctive_terms(self, terms: list[str]) -> list[str]:
        """Keep only terms rare enough to carry evidence (filler words are dropped)."""
        self._ensure_index()
        cutoff = max(
            self.DISTINCTIVE_DOC_FLOOR, math.ceil(len(self._chunks) * self.DISTINCTIVE_DOC_RATIO)
        )
        return [
            term
            for term in terms
            if 0 < self._document_frequency.get(term.lower(), 0) <= cutoff
        ]

    def term_weights(self, terms: list[str]) -> dict[str, float]:
        """Normalised IDF weight per query term, computed once per search.

        The weights are precomputed because scoring loops over every chunk; calling
        :meth:`idf` inside that loop would re-check the index on each iteration.
        """
        self._ensure_index()
        raw = {term.lower(): self.idf(term) for term in terms}
        total = sum(raw.values()) or 1.0
        return {term: weight / total for term, weight in raw.items()}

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
    def search(
        self, query: str, top_k: int = 8, doc_ids: Sequence[str] | None = None
    ) -> list[RetrievedPassage]:
        query = (query or "").strip()
        if not query:
            return []
        self._ensure_index()
        if not self._chunks or self._bm25 is None:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scope = self._allowed(doc_ids)
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        ranked = [
            index for index in ranked if scores[index] > 0 and self._in_scope(index, scope)
        ][: max(1, top_k)]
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
    def search_exact_code(
        self, code: str, top_k: int = 5, doc_ids: Sequence[str] | None = None
    ) -> list[RetrievedPassage]:
        """Find chunks containing the literal error code (dash/space-insensitive).

        Matching is on whole tokens (``E-101``, ``E101``, ``E 101``), never on text with all
        spaces removed: "see page 102" must not count as a mention of ``E-102``.
        """
        target = normalise_code(code).lower()
        if not target:
            return []
        self._ensure_index()
        scope = self._allowed(doc_ids)
        matches: list[RetrievedPassage] = []
        for index, chunk in enumerate(self._chunks):
            if not self._in_scope(index, scope):
                continue
            occurrences = identifier_key_list(chunk["text"]).count(target)
            if occurrences:
                matches.append(
                    passage_from_chunk(chunk, keyword_score=float(occurrences))
                )
        matches.sort(key=lambda passage: passage.keyword_score or 0.0, reverse=True)
        logger.info("Exact code search %s -> %s matching chunk(s)", code, len(matches))
        return matches[: max(1, top_k)]

    def count_code_mentions(self, code: str) -> int:
        """Number of chunks that literally contain ``code`` (used for diagnostics)."""
        return len(self.search_exact_code(code, top_k=10_000))

    # ------------------------------------------------------------- coverage
    def coverage_score(self, weights: dict[str, float], text_terms: set[str]) -> float:
        """Share of the question's *weight* (IDF) covered by one chunk's vocabulary."""
        return sum(weight for term, weight in weights.items() if term in text_terms)

    def coverage_search(
        self,
        query: str,
        top_k: int = 8,
        terms: list[str] | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> list[RetrievedPassage]:
        """Rank chunks by IDF-weighted coverage of the question's content terms.

        BM25's length normalisation favours long boilerplate pages, so a one-row table entry
        such as "Speaker cable disconnected -> Reconnect speaker cable" can lose to a page
        that merely repeats a common word. Coverage ranking puts the specific chunk first.
        """
        self._ensure_index()
        if not self._chunks:
            return []
        query_terms = terms if terms is not None else content_terms(query)
        if not query_terms:
            return []
        weights = self.term_weights(list(query_terms))
        scope = self._allowed(doc_ids)

        scored: list[tuple[float, int]] = []
        for index, text_terms in enumerate(self._text_terms):
            if not self._in_scope(index, scope):
                continue
            score = self.coverage_score(weights, text_terms)
            if score > 0:
                scored.append((score, index))
        if not scored:
            return []

        scored.sort(key=lambda item: item[0], reverse=True)
        scored = scored[: max(1, top_k)]
        best = scored[0][0] or 1.0
        passages: list[RetrievedPassage] = []
        for rank, (score, index) in enumerate(scored, start=1):
            passages.append(
                passage_from_chunk(
                    self._chunks[index],
                    keyword_score=round(score / best, 4),
                    keyword_rank=rank,
                )
            )
        logger.info("Coverage search '%s' -> %s hits", (query or "")[:60], len(passages))
        return passages

    def coverage_of(self, terms: list[str], passages_text: str) -> float:
        """IDF-weighted coverage of ``terms`` over arbitrary text (used by the gate)."""
        self._ensure_index()
        if not terms:
            return 0.0
        weights = self.term_weights(list(terms))
        return self.coverage_score(weights, set(tokenize(passages_text)))

    def phrase_search(
        self,
        phrases: list[str] | tuple[str, ...],
        top_k: int = 5,
        doc_ids: Sequence[str] | None = None,
    ) -> list[RetrievedPassage]:
        """Rank chunks by literal occurrence of label phrases such as an alarm message."""
        self._ensure_index()
        needles = [" ".join((phrase or "").split()).lower() for phrase in phrases or ()]
        needles = [needle for needle in needles if len(needle) >= 4]
        if not needles or not self._chunks:
            return []

        scope = self._allowed(doc_ids)
        scored: list[tuple[float, int]] = []
        for index, text in enumerate(self._normalised_text):
            if not self._in_scope(index, scope):
                continue
            hits = sum(text.count(needle) for needle in needles)
            if hits:
                scored.append((float(hits), index))
        if not scored:
            return []

        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        scored = scored[: max(1, top_k)]
        best = scored[0][0] or 1.0
        passages: list[RetrievedPassage] = []
        for rank, (hits, index) in enumerate(scored, start=1):
            passages.append(
                passage_from_chunk(
                    self._chunks[index], keyword_score=float(hits / best), keyword_rank=rank
                )
            )
        logger.info("Phrase search %s -> %s hits", needles, len(passages))
        return passages
