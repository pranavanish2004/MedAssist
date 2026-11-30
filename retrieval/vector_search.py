"""Semantic retrieval through ChromaDB + Sentence Transformers."""

from __future__ import annotations

import logging
import time
from typing import Sequence

from ingestion.embeddings import Embedder
from ingestion.vector_store import VectorStore
from retrieval.schema import RetrievedPassage, passage_from_chunk

logger = logging.getLogger(__name__)


class VectorRetriever:
    """Embeds the query and asks ChromaDB for the nearest chunks."""

    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def search(
        self,
        query: str,
        top_k: int = 8,
        doc_ids: Sequence[str] | None = None,
    ) -> list[RetrievedPassage]:
        query = (query or "").strip()
        if not query:
            return []

        started = time.perf_counter()
        embedding = self.embedder.embed_query(query)
        hits = self.store.query(embedding, top_k=top_k, doc_ids=doc_ids)
        elapsed = (time.perf_counter() - started) * 1000

        passages = [
            passage_from_chunk(hit, vector_score=hit.get("score"), vector_rank=rank)
            for rank, hit in enumerate(hits, start=1)
        ]
        logger.info("Vector search '%s' -> %s hits in %.0f ms", query[:60], len(passages), elapsed)
        return passages

    def search_many(
        self, query: str, top_k: int = 8, doc_ids: Sequence[str] | None = None
    ) -> list[RetrievedPassage]:
        """Alias kept for readability in scripts and tests."""
        return self.search(query, top_k=top_k, doc_ids=doc_ids)
