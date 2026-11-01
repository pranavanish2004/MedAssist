"""PDF text extraction with page-level metadata (PyMuPDF)."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Text below this many non-whitespace characters is treated as an empty page.
MIN_PAGE_CHARS = 3


class PdfLoadError(ValueError):
    """Raised when a PDF cannot be opened or contains no usable text."""


@dataclass(frozen=True)
class PdfPage:
    """A single extracted page."""

    page_number: int  # 1-based, matching what a reader sees in a PDF viewer
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text.strip())


@dataclass(frozen=True)
class LoadedDocument:
    """A PDF that has been successfully parsed."""

    doc_id: str
    document_name: str
    sha256: str
    pages: list[PdfPage]
    page_count: int
    title: str | None = None
    empty_pages: list[int] = field(default_factory=list)

    @property
    def total_chars(self) -> int:
        return sum(page.char_count for page in self.pages)


class DuplicateDocumentError(ValueError):
    """Raised when a file with an identical SHA-256 is already indexed."""

    def __init__(self, document_name: str, existing_name: str) -> None:
        super().__init__(
            f"'{document_name}' is identical to the already indexed document '{existing_name}'. "
            "Duplicate ingestion skipped."
        )
        self.document_name = document_name
        self.existing_name = existing_name


def compute_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def normalise_text(text: str) -> str:
    """Collapse whitespace noise from PDF line breaking while keeping paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_document(pdf_bytes: bytes, document_name: str) -> LoadedDocument:
    """Extract text page by page from raw PDF bytes.

    Raises:
        PdfLoadError: if the file is not a readable PDF or holds no extractable text
            (for example a purely scanned manual, which requires OCR).
    """
    # PyMuPDF is imported lazily so config/tests stay lightweight.
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24.3
    except ImportError:  # pragma: no cover - older PyMuPDF releases
        import fitz

    if not pdf_bytes:
        raise PdfLoadError(f"'{document_name}' is empty.")
    if not pdf_bytes.lstrip()[:5].startswith(b"%PDF"):
        raise PdfLoadError(f"'{document_name}' is not a valid PDF file (missing %PDF header).")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:  # pragma: no cover - depends on the malformed input
        raise PdfLoadError(f"'{document_name}' could not be opened: {exc}") from exc

    try:
        if doc.needs_pass:
            raise PdfLoadError(f"'{document_name}' is password protected and cannot be indexed.")
        if doc.page_count == 0:
            raise PdfLoadError(f"'{document_name}' contains no pages.")

        pages: list[PdfPage] = []
        empty_pages: list[int] = []
        for index, page in enumerate(doc):
            page_number = index + 1
            try:
                raw = page.get_text("text") or ""
            except Exception as exc:  # pragma: no cover - corrupt page stream
                logger.warning("Page %s of %s failed to extract: %s", page_number, document_name, exc)
                raw = ""
            text = normalise_text(raw)
            if len(text) < MIN_PAGE_CHARS:
                empty_pages.append(page_number)
                continue
            pages.append(PdfPage(page_number=page_number, text=text))

        metadata = doc.metadata or {}
        page_count = doc.page_count
    finally:
        doc.close()

    if not pages:
        raise PdfLoadError(
            f"'{document_name}' contains no extractable text. Scanned PDFs need OCR before upload."
        )

    sha = compute_sha256(pdf_bytes)
    title = (metadata.get("title") or "").strip() or None
    logger.info(
        "Extracted %s page(s) (%s with text) from %s", page_count, len(pages), document_name
    )
    return LoadedDocument(
        doc_id=f"doc_{sha[:16]}",
        document_name=document_name,
        sha256=sha,
        pages=pages,
        page_count=page_count,
        title=title,
        empty_pages=empty_pages,
    )


def load_pdf(path: str | Path) -> LoadedDocument:
    """Convenience wrapper for extracting a PDF from disk."""
    path = Path(path)
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise PdfLoadError(f"Could not read '{path.name}': {exc}") from exc
    return extract_document(payload, path.name)
