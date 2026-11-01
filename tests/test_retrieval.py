"""Retrieval tests: semantic search, BM25, RRF fusion, code matching, lexical signal."""

from __future__ import annotations

import pytest

from pipeline import MedAssistEngine
from retrieval.hybrid_search import reciprocal_rank_fusion
from retrieval.keyword_search import (
    extract_error_codes,
    lexical_coverage,
    normalise_code,
    tokenize,
)
from retrieval.schema import RetrievedPassage


def _passage(chunk_id: str, page: int, text: str, **kwargs) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=chunk_id,
        text=text,
        document_name="manual.pdf",
        page_number=page,
        doc_id="doc_1",
        **kwargs,
    )


def test_vector_search_returns_page_metadata(indexed_engine: MedAssistEngine) -> None:
    hits = indexed_engine.vector_retriever.search(
        "operating temperature range", top_k=3
    )
    assert hits
    assert all(hit.page_number >= 1 for hit in hits)
    assert all(hit.document_name.endswith(".pdf") for hit in hits)
    assert all(hit.vector_score is not None for hit in hits)
    assert hits[0].page_number == 3


def test_empty_query_returns_nothing(indexed_engine: MedAssistEngine) -> None:
    assert indexed_engine.vector_retriever.search("   ") == []
    assert indexed_engine.keyword_retriever.search("") == []
    assert indexed_engine.hybrid_retriever.search("") == []


def test_bm25_exact_code_match(indexed_engine: MedAssistEngine) -> None:
    hits = indexed_engine.keyword_retriever.search_exact_code("E-101")
    assert hits
    assert all("e-101" in hit.text.lower() for hit in hits)
    counts = indexed_engine.keyword_retriever.count_code_mentions("E-101")
    assert counts >= 1


def test_code_matching_is_format_insensitive(indexed_engine: MedAssistEngine) -> None:
    dashed = indexed_engine.keyword_retriever.search_exact_code("E-101")
    compact = indexed_engine.keyword_retriever.search_exact_code("e101")
    assert [hit.chunk_id for hit in dashed] == [hit.chunk_id for hit in compact]
    assert normalise_code("E 101") == "E101"


def test_tokenizer_keeps_error_codes_searchable() -> None:
    tokens = tokenize("Alarm E-101 detected at 300 mmHg")
    assert "e-101" in tokens and "e101" in tokens
    assert extract_error_codes("Fault E-204 and ERR_500 occurred") == ["E-204", "ERR-500"]


def test_prose_is_not_mistaken_for_error_codes() -> None:
    prose = "A single bubble greater than 0.05 mL at 25 mL/h; capacity of 10 percent or more."
    assert extract_error_codes(prose) == []


def test_rrf_fusion_orders_shared_hits_first() -> None:
    semantic = [_passage("a", 1, "alpha"), _passage("b", 2, "beta")]
    keyword = [_passage("b", 2, "beta"), _passage("c", 3, "gamma")]
    fused = reciprocal_rank_fusion([(semantic, 1.0), (keyword, 1.0)], rrf_k=60)
    assert [passage.chunk_id for passage in fused] == ["b", "a", "c"]
    assert fused[0].rrf_score > fused[1].rrf_score > 0


def test_rrf_requires_positive_k() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([([_passage("a", 1, "x")], 1.0)], rrf_k=0)


def test_hybrid_retrieval_combines_signals(indexed_engine: MedAssistEngine) -> None:
    result = indexed_engine.hybrid_retriever.retrieve(
        "E-102 air in line troubleshooting", top_k=4, use_reranker=False
    )
    assert result.passages
    assert result.vector_hits > 0
    assert result.keyword_hits > 0
    assert result.retrieval_ms >= 0
    top = result.passages[0]
    assert top.vector_score is not None or top.keyword_score is not None
    assert top.page_number in {5, 6}


def test_lexical_coverage_detects_offtopic_questions(indexed_engine: MedAssistEngine) -> None:
    result = indexed_engine.hybrid_retriever.retrieve(
        "What is the firmware checksum algorithm used by the MX-900 ventilator?"
    )
    text = " ".join(passage.text for passage in result.passages[:3])
    assert lexical_coverage("What is the firmware checksum algorithm used by MX-900?", text) == 0.0
    assert lexical_coverage("battery recharge time", "Battery recharge time: 4 hours") == 1.0
