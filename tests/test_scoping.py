"""Document scoping: explicit manual selection and automatic device detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import Settings
from pipeline import MedAssistEngine

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover - older PyMuPDF releases
    import fitz

SECOND_MANUAL = [
    (
        "ZX-900 Syringe Pump - Service Manual",
        [
            "Applies to: ZX-900 syringe pump (fictional device).",
            "Operating temperature: 10 to 35 degrees Celsius",
            "Operating humidity: 30 to 75 percent relative humidity",
            "Battery: nickel-metal hydride, part number ZB-90",
        ],
    ),
    (
        "Alarms",
        [
            "Code S-17  Syringe plunger not engaged.",
            "Code S-21  Near end of infusion.",
            "Occlusion alarm threshold: 600 mmHg",
        ],
    ),
]


def _build_second_manual(path: Path) -> bytes:
    document = fitz.open()
    for heading, lines in SECOND_MANUAL:
        page = document.new_page(width=595, height=842)
        page.insert_text((56, 70), heading, fontsize=14, fontname="hebo")
        y = 110
        for line in lines:
            page.insert_text((56, y), line, fontsize=10, fontname="helv")
            y += 16
    document.save(path)
    return path.read_bytes()


@pytest.fixture
def two_manual_engine(tmp_path: Path, sample_pdf_bytes: bytes) -> MedAssistEngine:
    engine = MedAssistEngine(
        Settings(
            data_dir=tmp_path / "data",
            gemini_api_key="",
            enable_reranker=False,
            auto_index_demo=False,
        )
    )
    assert engine.ingest_pdf(sample_pdf_bytes, "MX-500_Infusion_Pump_Service_Manual.pdf").status == "ingested"
    second = _build_second_manual(tmp_path / "ZX-900_Syringe_Pump.pdf")
    assert engine.ingest_pdf(second, "ZX-900_Syringe_Pump.pdf").status == "ingested"
    return engine


def _doc_id(engine: MedAssistEngine, name: str) -> str:
    return next(record.doc_id for record in engine.list_documents() if record.document_name == name)


def test_explicit_scope_only_returns_that_manual(two_manual_engine: MedAssistEngine) -> None:
    zx = _doc_id(two_manual_engine, "ZX-900_Syringe_Pump.pdf")
    bundle = two_manual_engine.ask("What is the operating temperature range?", doc_ids=[zx])
    assert bundle.passages
    assert {passage.doc_id for passage in bundle.passages} == {zx}
    assert bundle.scope_doc_ids == [zx]
    assert "10 to 35" in " ".join(passage.text for passage in bundle.passages)


def test_naming_a_model_scopes_automatically(two_manual_engine: MedAssistEngine) -> None:
    mx = _doc_id(two_manual_engine, "MX-500_Infusion_Pump_Service_Manual.pdf")
    bundle = two_manual_engine.ask("What is the operating temperature range of the MX-500?")
    assert bundle.scope_doc_ids == [mx]
    assert bundle.scope_reason.startswith("auto")
    assert {passage.doc_id for passage in bundle.passages} == {mx}
    assert "5 to 40" in " ".join(passage.text for passage in bundle.passages)


def test_unnamed_question_searches_every_manual(two_manual_engine: MedAssistEngine) -> None:
    result = two_manual_engine.hybrid_retriever.retrieve("What is the operating temperature range?", top_k=8)
    assert result.scope_doc_ids == []
    assert len({passage.doc_id for passage in result.passages}) == 2


def test_auto_scope_can_be_disabled(tmp_path: Path, two_manual_engine: MedAssistEngine) -> None:
    from dataclasses import replace

    two_manual_engine.hybrid_retriever.settings = replace(
        two_manual_engine.settings, auto_scope_documents=False
    )
    result = two_manual_engine.hybrid_retriever.retrieve("operating temperature of the MX-500")
    assert result.scope_doc_ids == []


def test_error_code_lookup_respects_scope(two_manual_engine: MedAssistEngine) -> None:
    zx = _doc_id(two_manual_engine, "ZX-900_Syringe_Pump.pdf")
    bundle = two_manual_engine.lookup_error_code("E-101", doc_ids=[zx])
    assert not bundle.exact_code_found
    assert bundle.mode == "refused"


def test_rename_document_changes_display_name(two_manual_engine: MedAssistEngine) -> None:
    zx = _doc_id(two_manual_engine, "ZX-900_Syringe_Pump.pdf")
    two_manual_engine.rename_document(zx, "ZX-900 Syringe Pump Manual")
    bundle = two_manual_engine.ask("What is the operating temperature range?", doc_ids=[zx])
    assert bundle.document_titles[zx] == "ZX-900 Syringe Pump Manual"
    assert bundle.source_label(bundle.passages[0]).startswith("ZX-900 Syringe Pump Manual, p. ")
