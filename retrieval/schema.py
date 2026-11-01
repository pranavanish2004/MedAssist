"""Shared retrieval data structures."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RetrievedPassage:
    """A chunk returned by either retriever, with scoring provenance."""

    chunk_id: str
    text: str
    document_name: str
    page_number: int
    doc_id: str = ""
    vector_score: float | None = None
    keyword_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"{self.document_name}, p. {self.page_number}"

    @property
    def similarity(self) -> float:
        """Best available relevance signal in a 0-1 range, for display and gating."""
        if self.rerank_score is not None:
            # Cross-encoder logits are unbounded; squash them into 0-1.
            return 1.0 / (1.0 + pow(2.718281828, -self.rerank_score))
        if self.vector_score is not None:
            return max(0.0, min(1.0, self.vector_score))
        return 0.0

    @property
    def score_label(self) -> str:
        parts: list[str] = []
        if self.vector_score is not None:
            parts.append(f"semantic {self.vector_score:.3f}")
        if self.keyword_score is not None:
            parts.append(f"BM25 {self.keyword_score:.2f}")
        if self.rerank_score is not None:
            parts.append(f"rerank {self.rerank_score:+.2f}")
        if self.rrf_score:
            parts.append(f"RRF {self.rrf_score:.4f}")
        return " · ".join(parts) if parts else "no score"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["citation"] = self.citation
        payload["similarity"] = round(self.similarity, 4)
        return payload


def passage_from_chunk(hit: dict[str, Any], **scores: Any) -> RetrievedPassage:
    """Build a ``RetrievedPassage`` from a Chroma-style ``{text, metadata}`` dict."""
    metadata = hit.get("metadata") or {}
    return RetrievedPassage(
        chunk_id=str(hit.get("chunk_id") or metadata.get("chunk_id") or ""),
        text=str(hit.get("text") or ""),
        document_name=str(metadata.get("document_name") or "Unknown document"),
        page_number=int(metadata.get("page_number") or 0),
        doc_id=str(metadata.get("doc_id") or ""),
        metadata=dict(metadata),
        **scores,
    )
