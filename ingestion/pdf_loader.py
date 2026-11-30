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

# Tables are rendered into the page text between these markers so the chunker can keep a
# whole table together and a reader can tell table rows from flowing prose.
TABLE_OPEN = "<<TABLE>>"
TABLE_CLOSE = "<</TABLE>>"


class PdfLoadError(ValueError):
    """Raised when a PDF cannot be opened or contains no usable text."""


@dataclass(frozen=True)
class PdfPage:
    """A single extracted page."""

    page_number: int  # 1-based, matching what a reader sees in a PDF viewer
    text: str
    table_count: int = 0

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

    @property
    def table_count(self) -> int:
        """Number of tables that were converted into row-per-line text."""
        return sum(page.table_count for page in self.pages)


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


def _overlaps_table(rect, table_rects) -> bool:
    """True when a text block mostly sits inside a detected table region."""
    if not table_rects:
        return False
    x0, y0, x1, y1 = (float(value) for value in rect)
    area = abs((x1 - x0) * (y1 - y0)) or 1e-6
    for table_rect in table_rects:
        if getattr(table_rect, "is_empty", False):
            continue
        overlap_width = max(0.0, min(x1, table_rect.x1) - max(x0, table_rect.x0))
        overlap_height = max(0.0, min(y1, table_rect.y1) - max(y0, table_rect.y0))
        if (overlap_width * overlap_height) / area >= 0.3:
            return True
    return False


def render_table(table) -> str:
    """Render a detected table as one line per row, prefixed with its column headings.

    Reading-order extraction flattens a troubleshooting table into a stream where the symptom,
    the possible cause and the remedy are no longer associated, e.g. ``Speaker cable
    disconnected Reconnect speaker cable Speaker defective Replace speaker``. Keeping the row
    together - and repeating the heading - is what lets a retrieval chunk make sense on its own.
    """
    try:
        rows = table.extract()
    except Exception:  # pragma: no cover - depends on the PDF
        return ""
    if not rows:
        return ""

    cleaned = [
        [" ".join(str(cell or "").split()) for cell in row or []] for row in rows
    ]
    cleaned = [row for row in cleaned if any(cell for cell in row)]
    if not cleaned:
        return ""

    header = cleaned[0]
    if not any(header):
        header = [str(name or "") for name in getattr(table, "names", []) or []]

    lines: list[str] = []
    if any(header):
        lines.append(" | ".join(cell for cell in header if cell))
    for row in cleaned[1:]:
        parts: list[str] = []
        for index, cell in enumerate(row):
            if not cell:
                continue
            label = header[index] if index < len(header) else ""
            parts.append(f"{label}: {cell}" if label else cell)
        if parts:
            lines.append(" | ".join(parts))
    return "\n".join(lines)


def page_text_with_tables(page) -> tuple[str, int]:
    """Extract page text with tables rendered row-wise and de-duplicated from the flow."""
    try:
        blocks = [block for block in page.get_text("blocks") or [] if len(block) >= 5]
    except Exception:  # pragma: no cover - corrupt page stream
        blocks = []

    rendered: list[tuple[float, str]] = []
    table_rects: list = []
    if hasattr(page, "find_tables"):
        try:
            found = page.find_tables()
            for table in found.tables:
                body = render_table(table)
                rect = getattr(table, "bbox", None)
                if body and rect is not None:
                    table_rects.append(rect)
                    rendered.append((float(rect[1]), f"{TABLE_OPEN}\n{body}\n{TABLE_CLOSE}"))
        except Exception as exc:  # pragma: no cover - depends on the PDF
            logger.debug("Table detection failed on page %s: %s", getattr(page, "number", "?"), exc)

    if not rendered:
        try:
            return normalise_text(page.get_text("text") or ""), 0
        except Exception:  # pragma: no cover
            return "", 0

    pieces: list[tuple[float, str]] = []
    for block in blocks:
        rect = block[:4]
        text = str(block[4]).strip()
        if not text or _overlaps_table(rect, table_rects):
            continue
        pieces.append((float(rect[1]), text))
    pieces.extend(rendered)
    pieces.sort(key=lambda item: item[0])
    return normalise_text("\n".join(text for _position, text in pieces)), len(rendered)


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
                text, table_count = page_text_with_tables(page)
            except Exception as exc:  # pragma: no cover - corrupt page stream
                logger.warning("Page %s of %s failed to extract: %s", page_number, document_name, exc)
                text, table_count = "", 0
            if len(text) < MIN_PAGE_CHARS:
                empty_pages.append(page_number)
                continue
            pages.append(PdfPage(page_number=page_number, text=text, table_count=table_count))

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
        "Extracted %s page(s) (%s with text, %s table(s)) from %s",
        page_count,
        len(pages),
        sum(page.table_count for page in pages),
        document_name,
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
