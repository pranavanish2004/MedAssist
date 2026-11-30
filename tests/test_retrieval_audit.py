"""Regression tests for the retrieval audit fixes.

Each test pins one defect found while auditing retrieval against a real service manual:

* query analysis (alarm labels, model numbers, intent vocabulary)
* IDF coverage / phrase ranking and the signals they feed
* fusion (multi-scale RRF) and page diversification
* evidence-based refusals in the grounding gate
* table-aware extraction and chunking
"""

from __future__ import annotations

from pipeline import MedAssistEngine
from retrieval.hybrid_search import (
    diversify_by_page,
    fuse,
    multi_scale_rank_fusion,
    reciprocal_rank_fusion,
)
from retrieval.keyword_search import KeywordRetriever, tokenize
from retrieval.query_analysis import (
    EvidenceSignals,
    analyse_query,
    extract_identifiers,
    identifier_present,
    missing_identifiers,
)
from retrieval.schema import RetrievedPassage
from ingestion.chunker import chunk_page, split_segments, split_table
from ingestion.pdf_loader import TABLE_CLOSE, TABLE_OPEN, PdfPage, render_table


def _passage(chunk_id: str, page: int, text: str, **kwargs) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=chunk_id,
        text=text,
        document_name="manual.pdf",
        page_number=page,
        doc_id="doc_1",
        **kwargs,
    )


# --------------------------------------------------------------- query analysis
def test_all_caps_alarm_label_becomes_keyphrase() -> None:
    plan = analyse_query("What does SPEAKER MALFUNCTION mean?")
    assert "speaker malfunction" in plan.keyphrases
    assert plan.has_signals


def test_quoted_phrase_is_used_verbatim() -> None:
    plan = analyse_query('Why does the monitor show "audible alarm off"?')
    assert "audible alarm off" in plan.keyphrases


def test_model_numbers_and_proper_nouns_are_identifiers() -> None:
    assert "MX-900" in extract_identifiers('What is the operating temperature of the MX-900?')
    names = extract_identifiers("How do I calibrate the Dräger Evita ventilator?")
    assert "Dräger" in names and "Evita" in names


def test_sentence_initial_capital_is_not_an_identifier() -> None:
    assert extract_identifiers("Speaker malfunction is displayed") == ()


def test_missing_identifiers_detects_unknown_device() -> None:
    plan = analyse_query("What is the battery runtime of the MX-900?")
    assert missing_identifiers(plan, "MX-500 battery runtime is 6 hours") == ["MX-900"]
    assert missing_identifiers(plan, "MX-900 battery runtime is 6 hours") == []


def test_identifier_present_is_dash_insensitive() -> None:
    assert identifier_present("MX-900", "the mx 900 ventilator", set())
    assert not identifier_present("MX-900", "the mx-500 pump", set(tokenize("the mx-500 pump")))


def test_intent_vocabulary_bridges_question_and_manual_wording() -> None:
    plan = analyse_query("Why is my monitor not producing any sound?")
    assert "troubleshooting" in plan.intents
    assert "remedy" in plan.expansions
    interval = analyse_query("How often should the NBP test be done?")
    assert "interval" in interval.intents
    assert "frequency" in interval.expansions


# ------------------------------------------------------------- keyword ranking
def test_coverage_search_finds_the_specific_chunk(indexed_engine: MedAssistEngine) -> None:
    hits = indexed_engine.keyword_retriever.coverage_search("leakage test", top_k=3)
    assert hits
    assert "leakage" in hits[0].text.lower()


def test_phrase_search_matches_multi_word_labels(indexed_engine: MedAssistEngine) -> None:
    hits = indexed_engine.keyword_retriever.phrase_search(["technical service manual"])
    assert hits
    assert all("technical service manual" in " ".join(h.text.split()).lower() for h in hits)


def test_distinctive_terms_drop_common_words(indexed_engine: MedAssistEngine) -> None:
    retriever: KeywordRetriever = indexed_engine.keyword_retriever
    assert "e-101" in retriever.distinctive_terms(["e-101", "the"])
    assert "the" not in retriever.distinctive_terms(["the"])


def test_coverage_of_reports_absent_terms(indexed_engine: MedAssistEngine) -> None:
    retriever: KeywordRetriever = indexed_engine.keyword_retriever
    assert retriever.coverage_of(["e-101"], "E-101 self-test failure") > 0
    assert retriever.coverage_of(["e-101"], "unrelated text") == 0.0


# -------------------------------------------------------------------- fusion
def test_multi_scale_fusion_rewards_a_single_list_top_hit() -> None:
    top_single = _passage("x", 1, "speaker cable disconnected reconnect speaker cable")
    consensus_a = _passage("a", 2, "generic alarm text")
    consensus_b = _passage("b", 3, "generic alarm text two")

    lists = [
        ([top_single, consensus_a, consensus_b], 1.0),
        ([consensus_a, consensus_b], 1.0),
        ([consensus_a, consensus_b], 1.0),
    ]
    plain = {p.chunk_id: p.rrf_score for p in reciprocal_rank_fusion(lists)}
    scaled = {p.chunk_id: p.rrf_score for p in multi_scale_rank_fusion(lists, best_rank_weight=0.3)}
    assert scaled["x"] / scaled["a"] > plain["x"] / plain["a"]


def test_fuse_dispatches_to_every_strategy() -> None:
    lists = [([_passage("x", 1, "speaker")], 1.0)]
    for strategy in ("rrf", "score", "multi_scale_rrf"):
        assert len(fuse(lists, strategy=strategy)) == 1


def test_diversify_by_page_caps_chunks_per_page() -> None:
    passages = [_passage(f"p1_{index}", 1, f"chunk {index}") for index in range(4)]
    passages.append(_passage("p2_0", 2, "other page"))
    kept, dropped = diversify_by_page(passages, top_k=3, max_per_page=1)
    assert [p.chunk_id for p in kept] == ["p1_0", "p2_0"]
    assert len(passages) - 2 == len(dropped) + 0  # three page-1 chunks were skipped


def test_diversify_without_cap_preserves_rank_order() -> None:
    passages = [_passage(f"p1_{index}", 1, "text") for index in range(3)]
    kept, dropped = diversify_by_page(passages, top_k=2, max_per_page=0)
    assert [p.chunk_id for p in kept] == ["p1_0", "p1_1"]
    assert dropped == []


# ------------------------------------------------------------------ grounding
def test_unknown_identifier_is_refused(indexed_engine: MedAssistEngine) -> None:
    passages = [
        _passage("x", 3, "Operating temperature: 5 to 40 degrees Celsius", vector_score=0.7)
    ]
    evidence = EvidenceSignals(
        distinctive_terms=("temperature",), matched_distinctive_terms=("temperature",),
        unmatched_identifiers=("MX-900",), coverage=0.5,
    )
    report = indexed_engine.grounding.validate(passages, query="MX-900 temperature", evidence=evidence)
    assert not report.is_sufficient
    assert "MX-900" in report.reason


def test_absent_distinctive_terms_are_refused(indexed_engine: MedAssistEngine) -> None:
    passages = [_passage("x", 3, "Battery handling and disposal", vector_score=0.7)]
    evidence = EvidenceSignals(
        distinctive_terms=("ventilator", "checksum"), matched_distinctive_terms=(), coverage=0.0
    )
    report = indexed_engine.grounding.validate(
        passages, query="ventilator checksum", evidence=evidence
    )
    assert not report.is_sufficient
    assert "specific terms" in report.reason


def test_supported_evidence_still_passes(indexed_engine: MedAssistEngine) -> None:
    passages = [_passage("x", 3, "Battery runtime: 6 hours at 125 mL/h", vector_score=0.8)]
    evidence = EvidenceSignals(
        distinctive_terms=("battery",), matched_distinctive_terms=("battery",), coverage=1.0
    )
    report = indexed_engine.grounding.validate(passages, query="battery runtime", evidence=evidence)
    assert report.is_sufficient


def test_gate_without_evidence_keeps_previous_behaviour(indexed_engine: MedAssistEngine) -> None:
    passages = [_passage("x", 3, "Battery runtime: 6 hours", vector_score=0.8)]
    report = indexed_engine.grounding.validate(passages, query="battery runtime")
    assert report.is_sufficient


# ------------------------------------------------------- table-aware ingestion
class _FakeTable:
    def __init__(self, rows: list[list[str]]) -> None:
        self._rows = rows

    def extract(self) -> list[list[str]]:
        return self._rows


def test_render_table_keeps_rows_with_their_headings() -> None:
    table = _FakeTable(
        [["Symptoms", "Possible Causes of Failure", "Remedy"],
         ["Speaker cable disconnected", "Sound amplifier defective", "Reconnect speaker cable"]]
    )
    rendered = render_table(table)
    lines = rendered.splitlines()
    assert "Symptoms" in lines[0]
    assert "Speaker cable disconnected" in lines[1]
    assert "Remedy: Reconnect speaker cable" in lines[1]


def test_split_segments_separates_tables_from_prose() -> None:
    text = f"Intro sentence.\n{TABLE_OPEN}\nA | B\n1 | 2\n{TABLE_CLOSE}\nClosing sentence."
    segments = split_segments(text)
    assert [kind for kind, _ in segments] == ["text", "table", "text"]


def test_chunk_page_keeps_table_atomic_and_strips_markers() -> None:
    body = "\n".join(["Symptoms | Remedy"] + [f"symptom {i} | remedy {i}" for i in range(6)])
    page = PdfPage(page_number=5, text=f"{TABLE_OPEN}\n{body}\n{TABLE_CLOSE}", table_count=1)
    chunks = chunk_page(page, "doc_1", "manual.pdf", chunk_size=700, chunk_overlap=0)
    assert len(chunks) == 1
    assert TABLE_OPEN not in chunks[0].text and TABLE_CLOSE not in chunks[0].text
    assert "Symptoms | Remedy" in chunks[0].text
    for index in range(6):
        assert f"symptom {index}" in chunks[0].text


def test_split_table_repeats_header_when_a_table_is_long() -> None:
    body = "\n".join(["Symptoms | Remedy"] + [f"symptom {i} | " + "x" * 60 for i in range(10)])
    pieces = split_table(body, chunk_size=200)
    assert len(pieces) > 1
    assert all(piece.startswith("Symptoms | Remedy") for piece in pieces)


def test_short_table_chunk_survives_min_length_filter() -> None:
    page = PdfPage(page_number=6, text=f"{TABLE_OPEN}\nSpeaker | Replace\n{TABLE_CLOSE}")
    chunks = chunk_page(page, "doc_1", "manual.pdf", chunk_size=700, chunk_overlap=0)
    assert len(chunks) == 1


# --------------------------------------------------------------- integration
def test_device_boost_prefers_the_named_model(
    indexed_engine: MedAssistEngine, monkeypatch
) -> None:
    # In a single-manual index the model name is everywhere, so pretend the retriever reported
    # it as selective (as it is in a two-manual index: MX-500 is on 18 of 723 chunks).
    monkeypatch.setattr(
        indexed_engine.keyword_retriever,
        "distinctive_terms",
        lambda terms: [term.lower() for term in terms if term.lower() == "mx-500"],
    )
    passages = [
        _passage("a", 1, "Generic alarm text", rrf_score=0.50),
        _passage("b", 3, "MX-500 battery runtime is 6 hours", rrf_score=0.48),
    ]
    plan = analyse_query("battery runtime of the MX-500")
    boosted = indexed_engine.hybrid_retriever._boost_named_devices(list(passages), plan)
    assert boosted[0].chunk_id == "b"


def test_manufacturer_name_does_not_reorder(
    indexed_engine: MedAssistEngine, monkeypatch
) -> None:
    """A vendor name says who wrote the manual, not which device the question is about."""
    monkeypatch.setattr(
        indexed_engine.keyword_retriever,
        "distinctive_terms",
        lambda terms: [term.lower() for term in terms if term.lower() == "philips"],
    )
    passages = [
        _passage("a", 1, "Generic alarm text", rrf_score=0.50),
        _passage("b", 3, "MX-500 battery runtime is 6 hours", rrf_score=0.48),
    ]
    plan = analyse_query("battery runtime of the Philips monitor")
    boosted = indexed_engine.hybrid_retriever._boost_named_devices(list(passages), plan)
    assert boosted[0].chunk_id == "a"


def test_chunks_for_page_returns_ordered_page_chunks(indexed_engine: MedAssistEngine) -> None:
    doc = next(record for record in indexed_engine.list_documents())
    chunks = indexed_engine.store.chunks_for_page(doc.doc_id, 3)
    assert chunks
    indexes = [int(chunk["metadata"]["chunk_index"]) for chunk in chunks]
    assert indexes == sorted(indexes)
    assert indexed_engine.store.chunks_for_page(doc.doc_id, 999) == []


def test_context_expansion_keeps_every_retrieved_passage(indexed_engine: MedAssistEngine) -> None:
    """Neighbours are appended, never substituted for the retrieved top-k."""
    result = indexed_engine.hybrid_retriever.retrieve(
        "What is the operating temperature range?", top_k=5, use_reranker=False
    )
    expanded = indexed_engine._expand_context(result.passages)
    expanded_ids = {passage.chunk_id for passage in expanded}
    assert {passage.chunk_id for passage in result.passages} <= expanded_ids
    assert len(expanded) >= len(result.passages)


def test_ask_refuses_question_about_unindexed_device(indexed_engine: MedAssistEngine) -> None:
    bundle = indexed_engine.ask("What is the firmware checksum algorithm of the MX-900?")
    assert bundle.mode == "refused"
    assert bundle.diagnostics is not None
    assert bundle.grounding.evidence_summary


def test_ask_returns_diagnostics_for_answered_question(indexed_engine: MedAssistEngine) -> None:
    bundle = indexed_engine.ask("What is the operating temperature range?")
    assert bundle.diagnostics is not None
    assert bundle.diagnostics.summary()["query"]
    assert bundle.passages
