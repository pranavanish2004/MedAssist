"""Identifier / error-code matching must use whole tokens, not space-stripped text."""

from __future__ import annotations

from retrieval.keyword_search import KeywordRetriever, identifier_keys
from retrieval.query_analysis import analyse_query, identifier_present, missing_identifiers


class _Store:
    chunks = [
        {"chunk_id": "a", "text": "Table 4-1: E-101 Occlusion detected.", "metadata": {"doc_id": "A", "document_name": "a.pdf", "page_number": 5}},
        {"chunk_id": "b", "text": "Safety tests (see page 102). Line 101 is unused.", "metadata": {"doc_id": "B", "document_name": "b.pdf", "page_number": 37}},
    ]

    def count(self) -> int:
        return len(self.chunks)

    def all_chunks(self):
        return self.chunks


def test_keys_join_adjacent_tokens_only() -> None:
    keys = identifier_keys("Alarm E-101 on the MX 500; see page 102")
    assert {"e101", "mx500"} <= keys
    assert "e102" not in keys  # "page 102" must not become "PAGE102" -> "E102"


def test_exact_code_search_ignores_page_numbers() -> None:
    retriever = KeywordRetriever(_Store())
    assert [hit.chunk_id for hit in retriever.search_exact_code("E-102")] == []
    assert [hit.chunk_id for hit in retriever.search_exact_code("E101")] == ["a"]
    assert [hit.chunk_id for hit in retriever.search_exact_code("e 101")] == ["a"]


def test_documents_mentioning_uses_whole_tokens() -> None:
    retriever = KeywordRetriever(_Store())
    found = retriever.documents_mentioning(["E-101", "E-102"])
    assert found == {"E-101": {"A"}, "E-102": set()}


def test_identifier_helpers_do_not_match_across_words() -> None:
    assert not identifier_present("E-102", "see page 102", set())
    plan = analyse_query("What does error code E-102 mean?")
    assert "E-102" in missing_identifiers(plan, "see page 102 for the test sequence")
