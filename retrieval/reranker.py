"""Optional cross-encoder reranking of fused candidates.

Reranking is a known quality win for RAG, but it is not required for the application
to work: if the model is missing or disabled, the fused order is used unchanged.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache

from retrieval.schema import RetrievedPassage

logger = logging.getLogger(__name__)

_load_lock = threading.Lock()


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    logger.info("Loading reranker model %s", model_name)
    return CrossEncoder(model_name)


class Reranker:
    """Wraps a Sentence-Transformers CrossEncoder for query/passage scoring."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._failed = False

    @property
    def model(self):
        with _load_lock:
            return _load_cross_encoder(self.model_name)

    def rerank(
        self,
        query: str,
        passages: list[RetrievedPassage],
        top_k: int = 6,
    ) -> list[RetrievedPassage]:
        """Score passages with the cross-encoder and return the best ``top_k``."""
        if not passages:
            return []
        if self._failed:
            return passages[:top_k]

        query = (query or "").strip()
        if not query:
            return passages[:top_k]

        try:
            pairs = [(query, passage.text) for passage in passages]
            scores = self.model.predict(pairs, show_progress_bar=False)
        except Exception as exc:  # model download or inference failure
            logger.warning("Reranking unavailable, falling back to RRF order: %s", exc)
            self._failed = True
            return passages[:top_k]

        for passage, score in zip(passages, scores):
            passage.rerank_score = float(score)

        ordered = sorted(passages, key=lambda item: item.rerank_score or 0.0, reverse=True)
        logger.info("Reranked %s candidates -> top %s", len(passages), min(top_k, len(ordered)))
        return ordered[:top_k]
