"""End-to-end answer tests: grounding, citations, error codes, failures, safety."""

from __future__ import annotations

import pytest

from config import Settings
from generation.gemini import GenerationError
from generation.grounding import (
    GroundingValidator,
    build_extractive_answer,
    screen_question,
    validate_answer,
)
from pipeline import MedAssistEngine
from retrieval.schema import RetrievedPassage


def _passage(page: int, text: str, score: float, chunk_id: str = "c1") -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=chunk_id,
        text=text,
        document_name="manual.pdf",
        page_number=page,
        doc_id="doc_1",
        vector_score=score,
    )


# --------------------------------------------------------------------- answers
def test_answer_from_manual_has_citations_and_pages(indexed_engine: MedAssistEngine) -> None:
    bundle = indexed_engine.ask("What is the operating temperature range of the MX-500?")
    assert bundle.mode in {"extractive", "gemini"}
    assert bundle.grounding.is_sufficient
    assert bundle.passages
    assert 3 in {passage.page_number for passage in bundle.passages}
    assert "5 to 40" in " ".join(passage.text for passage in bundle.passages)
    assert any(source.endswith(", p. 3") for source in bundle.sources)
    assert bundle.validation.is_grounded
    assert bundle.citations[0]["label"] == "S1"


def test_page_level_citation_matches_content(indexed_engine: MedAssistEngine) -> None:
    bundle = indexed_engine.ask("Which disinfectants are approved for cleaning the pump?")
    cited = {passage.page_number for passage in bundle.passages}
    assert 8 in cited
    text = " ".join(passage.text for passage in bundle.passages)
    assert "isopropyl" in text.lower()


def test_question_outside_documentation_is_refused(indexed_engine: MedAssistEngine) -> None:
    bundle = indexed_engine.ask(
        "What is the firmware checksum algorithm used by the MX-900 ventilator?"
    )
    assert bundle.mode == "refused"
    assert not bundle.answered
    assert "Insufficient evidence" in bundle.answer
    assert bundle.generation_ms == 0.0


def test_empty_question_rejected(indexed_engine: MedAssistEngine) -> None:
    with pytest.raises(ValueError):
        indexed_engine.ask("  ")


# ------------------------------------------------------------------ error codes
def test_error_code_lookup_is_exact(indexed_engine: MedAssistEngine) -> None:
    bundle = indexed_engine.lookup_error_code("E-101")
    assert bundle.exact_code_found is True
    assert bundle.mode in {"extractive", "gemini"}
    assert bundle.grounding.is_sufficient
    assert any("e-101" in passage.text.lower() for passage in bundle.passages)
    assert bundle.passages[0].page_number in {5, 6}


def test_undocumented_error_code_is_refused(indexed_engine: MedAssistEngine) -> None:
    bundle = indexed_engine.lookup_error_code("E-999")
    assert bundle.exact_code_found is False
    assert bundle.mode == "refused"
    assert "not documented" in bundle.answer
    assert "manufacturer" in bundle.answer.lower()


def test_error_code_requires_input(indexed_engine: MedAssistEngine) -> None:
    with pytest.raises(ValueError):
        indexed_engine.lookup_error_code("   ")


# ------------------------------------------------------------------ maintenance
def test_maintenance_answer_is_documented(indexed_engine: MedAssistEngine) -> None:
    bundle = indexed_engine.maintenance_ask("What maintenance is required every 12 months?")
    assert bundle.grounding.is_sufficient
    assert bundle.task == "maintenance"
    assert any(passage.page_number == 7 for passage in bundle.passages)


# ------------------------------------------------------------------ LLM failure
def test_gemini_failure_falls_back_to_extractive(
    indexed_engine: MedAssistEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        type(indexed_engine.generator),
        "available",
        property(lambda self: True),
    )

    def boom(*args, **kwargs):
        raise GenerationError("simulated API outage")

    monkeypatch.setattr(indexed_engine.generator, "generate", boom)
    bundle = indexed_engine.ask("What is the operating temperature range of the MX-500?")
    assert bundle.mode == "extractive"
    assert bundle.error and "simulated API outage" in bundle.error
    assert bundle.validation.is_grounded  # excerpts still cite real passages
    assert bundle.generation_ms == 0.0


# --------------------------------------------------------------------- grounding
def test_low_similarity_is_insufficient() -> None:
    validator = GroundingValidator(
        Settings(min_retrieval_score=0.9, enable_reranker=False, gemini_api_key="")
    )
    report = validator.validate([_passage(2, "battery specifications", 0.2)], query="battery")
    assert not report.is_sufficient
    assert report.supporting_passages == 0
    assert "below the configured threshold" in report.reason
    assert "Insufficient evidence" in validator.fallback_answer(report)


def test_semantic_similarity_alone_is_not_enough() -> None:
    validator = GroundingValidator(
        Settings(min_retrieval_score=0.25, lexical_bypass_similarity=0.6, enable_reranker=False)
    )
    report = validator.validate(
        [_passage(4, "The pump performs a self-test at startup.", 0.45)],
        query="firmware checksum algorithm MX-900 ventilator",
    )
    assert not report.is_sufficient
    assert report.lexical_coverage == 0.0


def test_empty_passages_are_insufficient() -> None:
    report = GroundingValidator(Settings(enable_reranker=False)).validate([])
    assert not report.is_sufficient
    assert report.max_similarity == 0.0


def test_uncited_dangerous_instruction_is_blocked() -> None:
    passages = [_passage(5, "The occlusion sensor measures pressure.", 0.5)]
    result = validate_answer("Open the housing and bypass the door interlock to reset it.", passages)
    assert result.blocked
    assert "withheld for safety" in result.answer
    assert result.requires_escalation


def test_cited_dangerous_instruction_is_allowed_with_escalation() -> None:
    passages = [_passage(9, "8.2 Fuse replacement: only qualified personnel may replace it.", 0.5)]
    result = validate_answer(
        "Only qualified service personnel may replace the fuse [S1].", passages, requires_escalation=True
    )
    assert not result.blocked
    assert result.is_grounded
    assert result.requires_escalation
    assert "Safety-critical procedure" in result.answer


def test_unknown_citations_are_removed() -> None:
    passages = [_passage(3, "Operating temperature: 5 to 40 degrees Celsius.", 0.5)]
    result = validate_answer("It operates from 5 to 40 °C [S1] and weighs 3.2 kg [S7].", passages)
    assert result.cited_sources == [1]
    assert "S7" not in result.answer
    assert any("S7" in warning for warning in result.warnings)


def test_insufficient_marker_is_surfaced() -> None:
    result = validate_answer(
        "INSUFFICIENT_EVIDENCE The manual does not describe this.", [_passage(1, "x", 0.4)]
    )
    assert not result.is_grounded
    assert result.requires_escalation
    assert any("insufficient" in warning.lower() for warning in result.warnings)


def test_clinical_questions_are_flagged() -> None:
    notes = screen_question("Should I prescribe this infusion rate for my patient?")
    assert notes and "clinical" in notes[0].lower()
    assert screen_question("How do I clear an occlusion alarm?") == []


def test_extractive_answer_cites_sources() -> None:
    answer = build_extractive_answer([_passage(3, "Spec text.", 0.5)])
    assert "[S1] manual.pdf, p. 3" in answer
    assert "extractive mode" in answer
    assert build_extractive_answer([]) == "No documented passages were retrieved."
