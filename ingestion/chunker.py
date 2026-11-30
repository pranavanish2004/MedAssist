"""Page-aware text chunking.

Chunking is performed *per page* so that every chunk can be attributed to an exact
page number. Nothing is allowed to span pages, which keeps citations trustworthy.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingestion.pdf_loader import TABLE_CLOSE, TABLE_OPEN, LoadedDocument, PdfPage

logger = logging.getLogger(__name__)

# Chunks shorter than this are almost always headers/footers and add retrieval noise.
MIN_CHUNK_CHARS = 40

# One table block as produced by ``pdf_loader.page_text_with_tables``.
_TABLE_BLOCK = re.compile(re.escape(TABLE_OPEN) + r"(.*?)" + re.escape(TABLE_CLOSE), re.S)


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text with full provenance metadata."""

    chunk_id: str
    doc_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str

    def to_metadata(self) -> dict[str, str | int]:
        return {
            "doc_id": self.doc_id,
            "document_name": self.document_name,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "chunk_id": self.chunk_id,
        }


def _clean_chunk(text: str) -> str:
    text = text.replace("\x00", "").replace(TABLE_OPEN, "").replace(TABLE_CLOSE, "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_segments(text: str) -> list[tuple[str, str]]:
    """Split page text into flow text and table blocks (see ``pdf_loader.TABLE_OPEN``)."""
    segments: list[tuple[str, str]] = []
    position = 0
    for match in _TABLE_BLOCK.finditer(text or ""):
        if match.start() > position:
            segments.append(("text", text[position : match.start()]))
        body = match.group(1).strip()
        if body:
            segments.append(("table", body))
        position = match.end()
    if position < len(text or ""):
        segments.append(("text", text[position:]))
    return [(kind, body) for kind, body in segments if body.strip()]


def split_table(body: str, chunk_size: int) -> list[str]:
    """Keep a table intact; if it is long, split by rows and repeat the header row."""
    lines = [line for line in body.splitlines() if line.strip()]
    if not lines:
        return []
    total = sum(len(line) + 1 for line in lines)
    if total <= max(chunk_size, chunk_size * 2):
        return ["\n".join(lines)]

    header, rows = lines[0], lines[1:]
    pieces: list[str] = []
    current: list[str] = [header]
    size = len(header) + 1
    for row in rows:
        if size + len(row) + 1 > chunk_size and len(current) > 1:
            pieces.append("\n".join(current))
            current = [header]
            size = len(header) + 1
        current.append(row)
        size += len(row) + 1
    if len(current) > 1:
        pieces.append("\n".join(current))
    return pieces


def _make_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    # Overlap must stay strictly below the chunk size or the splitter cannot progress.
    chunk_overlap = max(0, min(chunk_overlap, chunk_size - 1))
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        keep_separator=True,
        separators=["\n\n", "\n", ". ", "; ", ", ", " "],
    )


def chunk_page(
    page: PdfPage,
    doc_id: str,
    document_name: str,
    chunk_size: int,
    chunk_overlap: int,
    start_index: int = 0,
) -> list[Chunk]:
    """Split a single page into chunks, preserving page provenance and table integrity.

    Tables are emitted as whole blocks (split by rows with the header repeated only when they
    exceed the chunk budget) so a row can never end up separated from its column headings.
    """
    splitter = _make_splitter(chunk_size, chunk_overlap)
    pieces: list[tuple[str, bool]] = []
    for kind, body in split_segments(page.text):
        if kind == "table":
            pieces.extend((piece, True) for piece in split_table(body, chunk_size))
        else:
            pieces.extend((piece, False) for piece in splitter.split_text(body))

    chunks: list[Chunk] = []
    for piece, is_table in pieces:
        text = _clean_chunk(piece)
        # A short table row is still valuable evidence, so the header/footer filter is skipped.
        if len(text) < MIN_CHUNK_CHARS and not is_table:
            continue
        if not text:
            continue
        index = start_index + len(chunks)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}_p{page.page_number}_c{index}",
                doc_id=doc_id,
                document_name=document_name,
                page_number=page.page_number,
                chunk_index=index,
                text=text,
            )
        )
    return chunks


def chunk_document(document: LoadedDocument, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Chunk every page of a document.

    Raises:
        ValueError: if no chunk survives filtering (for example a near-empty manual).
    """
    chunks: list[Chunk] = []
    for page in document.pages:
        chunks.extend(
            chunk_page(
                page=page,
                doc_id=document.doc_id,
                document_name=document.document_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                start_index=len(chunks),
            )
        )

    if not chunks:
        raise ValueError(
            f"'{document.document_name}' produced no usable text chunks; "
            "the document may contain only headers or images."
        )

    logger.info("Chunked %s into %s chunk(s)", document.document_name, len(chunks))
    return chunks
