"""Hybrid retrieval: dense (Chroma) + sparse (BM25), fused with Reciprocal Rank Fusion.

RRF is rank-based and therefore does not require the two retrievers to produce
comparable score scales:

    score(chunk) = Σ_r weight_r / (k + rank_r(chunk))

Optional cross-encoder reranking is applied to the fused candidates afterwards.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from config import Settings
from retrieval.keyword_search import KeywordRetriever
from retrieval.reranker import Reranker
from retrieval.schema import RetrievedPassage
from retrieval.vector_search import VectorRetriever

logger = logging.getLogger(__name__)


@dataclass
class HybridResult:
    """Retrieved passages plus a small amount of diagnostics for the UI."""

    passages: list[RetrievedPassage]
    vector_hits: int
    keyword_hits: int
    fused_hits: int
    retrieval_ms: float
    reranked: bool


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[list[RetrievedPassage], float]],
    rrf_k: int = 60,
) -> list[RetrievedPassage]:
    """Fuse ranked passage lists. ``ranked_lists`` holds ``(passages, weight)`` pairs."""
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
                # Keep the best semantic/keyword signals from either retriever.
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

    for chunk_id, passage in merged.items():
        passage.rrf_score = scores[chunk_id]

    return sorted(merged.values(), key=lambda item: item.rrf_score, reverse=True)


class HybridRetriever:
    """Combines semantic and keyword retrieval into a single ranked list."""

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
    ) -> list[RetrievedPassage]:
        return self.retrieve(query, top_k=top_k, use_reranker=use_reranker).passages

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        use_reranker: bool | None = None,
    ) -> HybridResult:
        query = (query or "").strip()
        top_k = max(1, top_k or self.settings.hybrid_top_k)
        if not query:
            return HybridResult([], 0, 0, 0, 0.0, False)

        started = time.perf_counter()
        vector_hits = self.vector_retriever.search(query, top_k=self.settings.vector_top_k)
        keyword_hits = self.keyword_retriever.search(query, top_k=self.settings.keyword_top_k)
        fused = reciprocal_rank_fusion(
            [
                (vector_hits, self.settings.vector_weight),
                (keyword_hits, self.settings.keyword_weight),
            ],
            rrf_k=self.settings.rrf_k,
        )

        want_rerank = self.settings.enable_reranker if use_reranker is None else use_reranker
        reranked = False
        if want_rerank and self.reranker is not None and fused:
            candidates = fused[: max(top_k, self.settings.rerank_candidates)]
            passages = self.reranker.rerank(query, candidates, top_k=top_k)
            reranked = any(passage.rerank_score is not None for passage in passages)
        else:
            passages = fused[:top_k]
            # No cross-encoder: use fused order but keep a comparable display score.
            for passage in passages:
                if passage.vector_score is not None:
                    passage.rerank_score = None

        elapsed = (time.perf_counter() - started) * 1000
        logger.info(
            "Hybrid retrieval '%s' -> vector=%s keyword=%s fused=%s in %.0f ms (reranked=%s)",
            query[:60],
            len(vector_hits),
            len(keyword_hits),
            len(fused),
            elapsed,
            reranked,
        )
        return HybridResult(
            passages=passages,
            vector_hits=len(vector_hits),
            keyword_hits=len(keyword_hits),
            fused_hits=len(fused),
            retrieval_ms=elapsed,
            reranked=reranked,
        )
