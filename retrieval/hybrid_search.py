"""Hybrid retrieval: dense (Chroma), sparse (BM25), coverage, expansion and phrase matching.

Service manuals need more than one sparse view of the question, which is why several ranked
lists are fused:

==========================  ==================================================
list                        why it exists
==========================  ==================================================
vector (dense)              paraphrases, synonyms, natural-language questions
BM25 (question)             exact technical vocabulary
BM25 (question + intent)    "how often" -> frequency/schedule, "not working" -> symptoms
coverage (IDF-weighted)     short table rows that mention the exact technical noun
phrases (alarm labels)      literal "SPEAKER MALFUNCTION" style labels
==========================  ==================================================

The fused list is then de-duplicated per page so that four chunks of one page cannot crowd
out four different pages of evidence.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Sequence

from config import Settings
from retrieval.keyword_search import KeywordRetriever, tokenize
from retrieval.query_analysis import (
    EvidenceSignals,
    QueryPlan,
    analyse_query,
    identifier_present,
    missing_identifiers,
)
from retrieval.reranker import Reranker
from retrieval.schema import RetrievedPassage
from retrieval.vector_search import VectorRetriever

logger = logging.getLogger(__name__)


@dataclass
class RetrievalDiagnostics:
    """Everything needed to explain *why* a query produced these passages.

    Exposed through ``AnswerBundle.diagnostics`` and ``python -m scripts.retrieval_diagnostics``
    so a failure can be attributed to ingestion, ranking or generation instead of guessed at.
    """

    plan: QueryPlan
    vector_hits: list[RetrievedPassage] = field(default_factory=list)
    keyword_hits: list[RetrievedPassage] = field(default_factory=list)
    expanded_hits: list[RetrievedPassage] = field(default_factory=list)
    coverage_hits: list[RetrievedPassage] = field(default_factory=list)
    phrase_hits: list[RetrievedPassage] = field(default_factory=list)
    fused: list[RetrievedPassage] = field(default_factory=list)
    dropped_for_diversity: list[str] = field(default_factory=list)
    evidence: EvidenceSignals | None = None
    scope_doc_ids: list[str] = field(default_factory=list)
    scope_reason: str = ""

    def summary(self) -> dict:
        """Compact, JSON-friendly snapshot for the UI and the diagnostics CLI."""
        evidence = self.evidence
        return {
            "query": self.plan.raw,
            "intents": list(self.plan.intents),
            "expansions": list(self.plan.expansions),
            "keyphrases": list(self.plan.keyphrases),
            "identifiers": list(self.plan.identifiers),
            "evidence": {
                "coverage": round(evidence.coverage, 4) if evidence else 0.0,
                "distinctive_terms": list(evidence.distinctive_terms) if evidence else [],
                "matched_distinctive_terms": (
                    list(evidence.matched_distinctive_terms) if evidence else []
                ),
                "matched_keyphrases": list(evidence.matched_keyphrases) if evidence else [],
                "unmatched_identifiers": (
                    list(evidence.unmatched_identifiers) if evidence else []
                ),
            },
            "vector": _rows(self.vector_hits, "vector_score"),
            "keyword": _rows(self.keyword_hits, "keyword_score"),
            "expanded": _rows(self.expanded_hits, "keyword_score"),
            "coverage": _rows(self.coverage_hits, "keyword_score"),
            "phrase": _rows(self.phrase_hits, "keyword_score"),
            "fused": _rows(self.fused, "rrf_score"),
            "dropped_for_diversity": list(self.dropped_for_diversity),
            "scope": {"doc_ids": list(self.scope_doc_ids), "reason": self.scope_reason},
        }


def _rows(passages: Sequence[RetrievedPassage], score_name: str) -> list[dict]:
    rows: list[dict] = []
    for rank, passage in enumerate(passages, start=1):
        rows.append(
            {
                "rank": rank,
                "page": passage.page_number,
                "document": passage.document_name,
                "chunk_id": passage.chunk_id,
                "score": round(float(getattr(passage, score_name, None) or 0.0), 4),
                "excerpt": " ".join((passage.text or "").split())[:160],
            }
        )
    return rows


@dataclass
class HybridResult:
    """Retrieved passages plus diagnostics for the UI, evaluation and the gate."""

    passages: list[RetrievedPassage]
    vector_hits: int
    keyword_hits: int
    fused_hits: int
    retrieval_ms: float
    reranked: bool
    diagnostics: RetrievalDiagnostics | None = None
    scope_doc_ids: list[str] = field(default_factory=list)
    scope_reason: str = ""

    @property
    def evidence(self) -> EvidenceSignals:
        return (self.diagnostics.evidence if self.diagnostics else None) or EvidenceSignals()


def _rrf_components(
    ranked_lists: list[tuple[list[RetrievedPassage], float]],
    rrf_k: int,
) -> tuple[dict[str, RetrievedPassage], dict[str, float]]:
    """Merge the lists and return ``(passages by chunk_id, score by chunk_id)``.

    Scores are returned instead of written onto the passages so a caller can combine several
    fusion scales without one pass overwriting the previous one.
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")

    merged: dict[str, RetrievedPassage] = {}
    scores: dict[str, float] = {}

    for passages, weight in ranked_lists:
        if weight <= 0:
            continue
        for rank, passage in enumerate(passages, start=1):
            existing = merged.get(passage.chunk_id)
            if existing is None:
                merged[passage.chunk_id] = passage
            else:
                if passage.vector_score is not None:
                    existing.vector_score = max(existing.vector_score or -1.0, passage.vector_score)
                    existing.vector_rank = min(
                        filter(None, [existing.vector_rank, passage.vector_rank]), default=None
                    )
                if passage.keyword_score is not None:
                    existing.keyword_score = max(existing.keyword_score or 0.0, passage.keyword_score)
                    existing.keyword_rank = min(
                        filter(None, [existing.keyword_rank, passage.keyword_rank]), default=None
                    )
            scores[passage.chunk_id] = scores.get(passage.chunk_id, 0.0) + weight / (rrf_k + rank)
    return merged, scores


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[list[RetrievedPassage], float]],
    rrf_k: int = 60,
) -> list[RetrievedPassage]:
    """Fuse ranked passage lists. ``ranked_lists`` holds ``(passages, weight)`` pairs."""
    merged, scores = _rrf_components(ranked_lists, rrf_k)
    for chunk_id, passage in merged.items():
        passage.rrf_score = scores[chunk_id]
    return sorted(merged.values(), key=lambda item: item.rrf_score, reverse=True)


def multi_scale_rank_fusion(
    ranked_lists: list[tuple[list[RetrievedPassage], float]],
    rrf_k: int = 60,
    best_rank_weight: float = 0.5,
) -> list[RetrievedPassage]:
    """RRF at two scales: deep consensus (k=60) plus top-of-list confidence (k=1).

    Plain RRF at k=60 rewards passages that appear in several lists at modest ranks and can
    bury a passage that one retriever ranks first (a one-row table entry, an exact alarm
    label). Adding the k=1 scale keeps that top-of-list evidence competitive without
    discarding the consensus signal.
    """
    merged, deep = _rrf_components(ranked_lists, rrf_k)
    _shallow_merged, shallow = _rrf_components(ranked_lists, 1)
    for chunk_id, passage in merged.items():
        passage.rrf_score = deep[chunk_id] + best_rank_weight * shallow.get(chunk_id, 0.0)
    return sorted(merged.values(), key=lambda item: item.rrf_score, reverse=True)


def _passage_strength(passage: RetrievedPassage) -> float:
    """Best 0-1 score this retriever assigned to the passage."""
    if passage.vector_score is not None:
        return max(0.0, min(1.0, passage.vector_score))
    if passage.keyword_score is not None:
        return max(0.0, min(1.0, passage.keyword_score))
    return 0.0


def normalised_score_fusion(
    ranked_lists: list[tuple[list[RetrievedPassage], float]],
) -> list[RetrievedPassage]:
    """Weighted sum of per-list scores, each normalised by that list's best score.

    Kept as a selectable alternative because it treats a strong score as meaningful, unlike
    pure rank fusion. It is not the default: raw cosine and BM25 scores are not calibrated
    against each other, so a long boilerplate page can out-score a short, exact table row.
    """
    merged: dict[str, RetrievedPassage] = {}
    scores: dict[str, float] = {}

    for passages, weight in ranked_lists:
        if weight <= 0 or not passages:
            continue
        best = max((_passage_strength(passage) for passage in passages), default=0.0) or 1.0
        for passage in passages:
            existing = merged.get(passage.chunk_id)
            if existing is None:
                merged[passage.chunk_id] = passage
            else:
                if passage.vector_score is not None:
                    existing.vector_score = max(existing.vector_score or -1.0, passage.vector_score)
                if passage.keyword_score is not None:
                    existing.keyword_score = max(existing.keyword_score or 0.0, passage.keyword_score)
            scores[passage.chunk_id] = (
                scores.get(passage.chunk_id, 0.0) + weight * (_passage_strength(passage) / best)
            )

    for chunk_id, passage in merged.items():
        passage.rrf_score = scores[chunk_id]
    return sorted(merged.values(), key=lambda item: item.rrf_score, reverse=True)


def fuse(
    ranked_lists: list[tuple[list[RetrievedPassage], float]],
    strategy: str,
    rrf_k: int = 60,
    best_rank_weight: float = 0.5,
) -> list[RetrievedPassage]:
    """Dispatch to the configured fusion strategy."""
    normalised = (strategy or "rrf").strip().lower()
    if normalised in {"score", "normalised", "normalized"}:
        return normalised_score_fusion(ranked_lists)
    if normalised in {"multi_scale", "multi_scale_rrf", "hybrid"}:
        return multi_scale_rank_fusion(ranked_lists, rrf_k=rrf_k, best_rank_weight=best_rank_weight)
    return reciprocal_rank_fusion(ranked_lists, rrf_k=rrf_k)


def diversify_by_page(
    passages: Sequence[RetrievedPassage],
    top_k: int,
    max_per_page: int | None,
) -> tuple[list[RetrievedPassage], list[str]]:
    """Cap how many chunks one page may contribute, preserving rank order.

    Manuals repeat the same paragraph on several chunks of one page (headers, footers,
    continued tables). Without a cap those near-duplicates fill the whole context window and
    the language model never sees the other pages that hold the answer.
    """
    selected: list[RetrievedPassage] = []
    dropped: list[str] = []
    if not max_per_page or max_per_page <= 0:
        return list(passages[:top_k]), dropped

    counts: dict[tuple, int] = {}
    for passage in passages:
        key = (passage.document_name, passage.page_number)
        used = counts.get(key, 0)
        if used >= max_per_page:
            dropped.append(passage.chunk_id)
            continue
        counts[key] = used + 1
        selected.append(passage)
        if len(selected) >= top_k:
            break
    return selected, dropped


class HybridRetriever:
    """Combines semantic, keyword, coverage and phrase retrieval into one ranked list."""

    def __init__(
        self,
        settings: Settings,
        vector_retriever: VectorRetriever,
        keyword_retriever: KeywordRetriever,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.vector_retriever = vector_retriever
        self.keyword_retriever = keyword_retriever
        self.reranker = reranker

    def search(
        self,
        query: str,
        top_k: int | None = None,
        use_reranker: bool | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> list[RetrievedPassage]:
        return self.retrieve(
            query, top_k=top_k, use_reranker=use_reranker, doc_ids=doc_ids
        ).passages

    def resolve_scope(
        self, plan: QueryPlan, doc_ids: Sequence[str] | None = None
    ) -> tuple[list[str], str]:
        """Decide which manuals a question may be answered from.

        An explicit selection always wins. Otherwise, when several manuals are indexed and the
        question names a model number or code (``MX-500``, ``E-101``) that only one manual
        mentions, retrieval is restricted to that manual. This removes the "right topic, wrong
        device" failure where a temperature question about one device is answered from another
        device's specification page.
        """
        explicit = [doc_id for doc_id in (doc_ids or []) if doc_id]
        if explicit:
            return explicit, "selected by user"
        if not getattr(self.settings, "auto_scope_documents", True) or not plan.identifiers:
            return [], ""

        candidates = [
            identifier for identifier in plan.identifiers if any(char.isdigit() for char in identifier)
        ]
        if not candidates:
            return [], ""
        try:
            indexed = self.keyword_retriever.document_ids
            if len(indexed) < 2:
                return [], ""
            mentions = self.keyword_retriever.documents_mentioning(candidates)
        except Exception as exc:  # scoping is an optimisation, never a failure
            logger.warning("Automatic document scoping skipped: %s", exc)
            return [], ""

        matched_docs = set().union(*mentions.values()) if mentions else set()
        if len(matched_docs) != 1:
            return [], ""
        named = ", ".join(identifier for identifier, docs in mentions.items() if docs)
        return sorted(matched_docs), f"auto: only one manual mentions {named}"

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        use_reranker: bool | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> HybridResult:
        query = (query or "").strip()
        top_k = max(1, top_k or self.settings.hybrid_top_k)
        if not query:
            return HybridResult([], 0, 0, 0, 0.0, False)

        plan = analyse_query(query)
        started = time.perf_counter()
        scope, scope_reason = self.resolve_scope(plan, doc_ids)
        # A manual the user picked restricts every retriever up front. Automatic scoping instead
        # filters the fused ranking afterwards: the candidate lists, and therefore the relative
        # ranks inside the chosen manual, stay exactly as in an unscoped search, so scoping can
        # only remove other manuals' passages and never demotes a correct one.
        explicit = [doc_id for doc_id in (doc_ids or []) if doc_id]
        scope_arg = explicit or None

        vector_hits = self.vector_retriever.search(
            query, top_k=self.settings.vector_top_k, doc_ids=scope_arg
        )
        keyword_hits = self.keyword_retriever.search(
            query, top_k=self.settings.keyword_top_k, doc_ids=scope_arg
        )

        expanded_hits: list[RetrievedPassage] = []
        if self.settings.enable_query_expansion and plan.expansions:
            expanded_hits = self.keyword_retriever.search(
                plan.expanded_query, top_k=self.settings.keyword_top_k, doc_ids=scope_arg
            )

        coverage_hits = self.keyword_retriever.coverage_search(
            query, top_k=self.settings.keyword_top_k, terms=list(plan.terms), doc_ids=scope_arg
        )

        phrase_hits: list[RetrievedPassage] = []
        if self.settings.enable_phrase_search and plan.keyphrases:
            phrase_hits = self.keyword_retriever.phrase_search(
                plan.keyphrases, top_k=self.settings.keyword_top_k, doc_ids=scope_arg
            )

        fused = fuse(
            [
                (vector_hits, self.settings.vector_weight),
                (keyword_hits, self.settings.keyword_weight),
                (expanded_hits, self.settings.expansion_weight),
                (coverage_hits, self.settings.coverage_weight),
                (phrase_hits, self.settings.phrase_weight),
            ],
            strategy=self.settings.fusion_strategy,
            rrf_k=self.settings.rrf_k,
            best_rank_weight=self.settings.best_rank_weight,
        )
        if scope and not explicit:
            allowed = set(scope)
            fused = [passage for passage in fused if passage.doc_id in allowed]
        fused = self._boost_named_devices(fused, plan)

        want_rerank = self.settings.enable_reranker if use_reranker is None else use_reranker
        reranked = False
        if want_rerank and self.reranker is not None and fused:
            candidates = fused[: max(top_k, self.settings.rerank_candidates)]
            ranked = self.reranker.rerank(query, candidates, top_k=len(candidates))
            reranked = any(passage.rerank_score is not None for passage in ranked)
        else:
            ranked = fused

        passages, dropped = diversify_by_page(
            ranked, top_k=top_k, max_per_page=self.settings.max_chunks_per_page
        )

        evidence = self._evidence(plan, passages)
        diagnostics = RetrievalDiagnostics(
            plan=plan,
            vector_hits=vector_hits,
            keyword_hits=keyword_hits,
            expanded_hits=expanded_hits,
            coverage_hits=coverage_hits,
            phrase_hits=phrase_hits,
            fused=fused,
            dropped_for_diversity=dropped,
            evidence=evidence,
            scope_doc_ids=list(scope),
            scope_reason=scope_reason,
        )

        elapsed = (time.perf_counter() - started) * 1000
        logger.info(
            "Hybrid retrieval '%s' -> vector=%s keyword=%s expanded=%s coverage=%s phrase=%s "
            "fused=%s kept=%s in %.0f ms (reranked=%s, scope=%s)",
            query[:60],
            len(vector_hits),
            len(keyword_hits),
            len(expanded_hits),
            len(coverage_hits),
            len(phrase_hits),
            len(fused),
            len(passages),
            elapsed,
            reranked,
            scope_reason or "all documents",
        )
        return HybridResult(
            passages=passages,
            vector_hits=len(vector_hits),
            keyword_hits=len(keyword_hits),
            fused_hits=len(fused),
            retrieval_ms=elapsed,
            reranked=reranked,
            diagnostics=diagnostics,
            scope_doc_ids=list(scope),
            scope_reason=scope_reason,
        )

    # ------------------------------------------------------------- evidence
    def _boost_named_devices(
        self, passages: list[RetrievedPassage], plan: QueryPlan
    ) -> list[RetrievedPassage]:
        """Prefer passages that name the device the question asks about.

        With several manuals indexed (for example an MP5 and an MX-500), a question such as
        "operating temperature range of the MX-500" is semantically close to both. Passages
        that actually mention ``MX-500`` are the only ones that can answer it.
        """
        boost = float(self.settings.identifier_boost or 0.0)
        if boost <= 0 or not plan.identifiers or not passages:
            return passages

        # Only *selective* identifiers may re-rank. "MX-500" appears in one manual, so it is
        # evidence; "MP5" appears on hundreds of pages of its own manual and boosting every
        # one of them just drowns the specific page that holds the answer. Manufacturer and
        # product-family names ("Philips", "IntelliVue") are skipped for the same reason: they
        # say which vendor wrote the manual, not which device the question is about.
        selective = [
            identifier
            for identifier in self.keyword_retriever.distinctive_terms(list(plan.identifiers))
            if any(char.isdigit() for char in identifier)
        ]
        if not selective:
            return passages

        total = len(selective)
        for passage in passages:
            text_terms = set(tokenize(passage.text))
            matched = sum(
                1 for identifier in selective if identifier_present(identifier, passage.text, text_terms)
            )
            if matched:
                passage.rrf_score *= 1.0 + boost * (matched / total)
        return sorted(passages, key=lambda item: item.rrf_score, reverse=True)

    def _evidence(
        self, plan: QueryPlan, passages: Sequence[RetrievedPassage]
    ) -> EvidenceSignals:
        """Measure how much of the question the retrieved text actually supports."""
        if not plan.has_signals or not passages:
            return EvidenceSignals(coverage=0.0)

        text = " ".join(passage.text or "" for passage in passages)
        normalised = " ".join(text.split()).lower()
        coverage = self.keyword_retriever.coverage_of(list(plan.terms), text)
        distinctive = tuple(self.keyword_retriever.distinctive_terms(list(plan.terms)))
        matched_distinctive = tuple(term for term in distinctive if term in normalised)
        matched_keyphrases = tuple(phrase for phrase in plan.keyphrases if phrase in normalised)
        return EvidenceSignals(
            keyphrases=plan.keyphrases,
            matched_keyphrases=matched_keyphrases,
            distinctive_terms=distinctive,
            matched_distinctive_terms=matched_distinctive,
            unmatched_identifiers=tuple(missing_identifiers(plan, text)),
            coverage=coverage,
        )
