"""Ingestion tests: valid PDFs, invalid PDFs, duplicate detection, page provenance."""

from __future__ import annotations

import pytest

from ingestion.chunker import chunk_document
from ingestion.pdf_loader import PdfLoadError, extract_document
from pipeline import MedAssistEngine


def test_extract_preserves_pages(sample_pdf_bytes: bytes) -> None:
    document = extract_document(sample_pdf_bytes, "manual.pdf")
    assert document.page_count == 10
    assert len(document.pages) == 10
    assert [page.page_number for page in document.pages] == list(range(1, 11))
    assert document.doc_id.startswith("doc_")
    assert "Operating temperature" in document.pages[2].text


def test_chunks_keep_document_and_page_metadata(sample_pdf_bytes: bytes) -> None:
    document = extract_document(sample_pdf_bytes, "manual.pdf")
    chunks = chunk_document(document, chunk_size=700, chunk_overlap=120)
    assert len(chunks) >= 10
    for chunk in chunks:
        assert chunk.document_name == "manual.pdf"
        assert chunk.doc_id == document.doc_id
        assert 1 <= chunk.page_number <= document.page_count
        assert chunk.chunk_id.startswith(f"{document.doc_id}_p{chunk.page_number}_")
        assert len(chunk.text) <= 700
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_overlap_is_clamped_below_chunk_size() -> None:
    from ingestion.chunker import chunk_page
    from ingestion.pdf_loader import PdfPage

    page = PdfPage(page_number=1, text=("infusion pump specification. " * 200).strip())
    chunks = chunk_page(page, "doc_x", "x.pdf", chunk_size=200, chunk_overlap=500)
    assert chunks
    assert all(chunk.page_number == 1 for chunk in chunks)


@pytest.mark.parametrize(
    "payload, filename, expected",
    [
        (b"", "empty.pdf", "is empty"),
        (b"this is definitely not a pdf", "fake.pdf", "not a valid PDF"),
        (b"%PDF-1.4 truncated garbage", "broken.pdf", "could not be opened"),
    ],
)
def test_invalid_pdfs_raise(payload: bytes, filename: str, expected: str) -> None:
    with pytest.raises(PdfLoadError) as excinfo:
        extract_document(payload, filename)
    assert expected.lower() in str(excinfo.value).lower()


def test_pdf_without_text_layer_is_rejected(tmp_path) -> None:
    import pymupdf

    path = tmp_path / "scanned.pdf"
    document = pymupdf.open()
    document.new_page()  # blank page, no text layer
    document.save(path)
    document.close()

    with pytest.raises(PdfLoadError) as excinfo:
        extract_document(path.read_bytes(), "scanned.pdf")
    assert "no extractable text" in str(excinfo.value)


def test_ingest_indexes_chunks(fresh_engine: MedAssistEngine, sample_pdf_bytes: bytes) -> None:
    result = fresh_engine.ingest_pdf(sample_pdf_bytes, "MX-500_Infusion_Pump_Service_Manual.pdf")
    assert result.status == "ingested"
    assert result.chunks_added > 0
    assert result.record is not None
    assert fresh_engine.store.count() == result.chunks_added
    assert fresh_engine.list_documents()[0].document_name == "MX-500_Infusion_Pump_Service_Manual.pdf"


def test_duplicate_upload_is_skipped(fresh_engine: MedAssistEngine, sample_pdf_bytes: bytes) -> None:
    fresh_engine.ingest_pdf(sample_pdf_bytes, "MX-500_Infusion_Pump_Service_Manual.pdf")
    before = fresh_engine.store.count()
    result = fresh_engine.ingest_pdf(sample_pdf_bytes, "MX-500_copy.pdf")
    assert result.status == "duplicate"
    assert "already been indexed" in result.message
    assert fresh_engine.store.count() == before
    assert len(fresh_engine.list_documents()) == 1


def test_failed_ingestion_leaves_index_untouched(indexed_engine: MedAssistEngine) -> None:
    before = indexed_engine.store.count()
    result = indexed_engine.ingest_pdf(b"not a pdf", "junk.pdf")
    assert result.status == "failed"
    assert indexed_engine.store.count() == before


def test_delete_document_removes_chunks(
    fresh_engine: MedAssistEngine, sample_pdf_bytes: bytes
) -> None:
    fresh_engine.ingest_pdf(sample_pdf_bytes, "MX-500_Infusion_Pump_Service_Manual.pdf")
    record = fresh_engine.list_documents()[0]
    before = fresh_engine.store.count()
    fresh_engine.delete_document(record.doc_id)
    assert fresh_engine.store.count() == 0
    assert fresh_engine.list_documents() == []
    assert before > 0
