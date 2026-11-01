"""Shared pytest fixtures: a real engine on a temporary index with the demo manual."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import Settings
from pipeline import MedAssistEngine
from scripts.generate_sample_manual import build_manual

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def sample_pdf_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_manual(tmp_path_factory.mktemp("manual") / "MX-500_Infusion_Pump_Service_Manual.pdf")


@pytest.fixture(scope="session")
def sample_pdf_bytes(sample_pdf_path: Path) -> bytes:
    return sample_pdf_path.read_bytes()


@pytest.fixture(scope="session")
def test_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """Isolated index, no network calls, reranker off to keep the suite fast."""
    return Settings(
        data_dir=tmp_path_factory.mktemp("medassist-data"),
        gemini_api_key="",
        enable_reranker=False,
        chunk_size=700,
        chunk_overlap=120,
    )


@pytest.fixture(scope="session")
def engine(test_settings: Settings) -> MedAssistEngine:
    return MedAssistEngine(test_settings)


@pytest.fixture
def fresh_engine(tmp_path: Path) -> MedAssistEngine:
    """Isolated engine per test, for tests that mutate the index."""
    return MedAssistEngine(
        Settings(
            data_dir=tmp_path / "data",
            gemini_api_key="",
            enable_reranker=False,
            chunk_size=700,
            chunk_overlap=120,
        )
    )


@pytest.fixture(scope="session")
def indexed_engine(engine: MedAssistEngine, sample_pdf_bytes: bytes) -> MedAssistEngine:
    result = engine.ingest_pdf(sample_pdf_bytes, "MX-500_Infusion_Pump_Service_Manual.pdf")
    assert result.status == "ingested", result.message
    return engine
