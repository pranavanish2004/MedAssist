"""Page-aware text chunking.

Chunking is performed *per page* so that every chunk can be attributed to an exact
page number. Nothing is allowed to span pages, which keeps citations trustworthy.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingestion.pdf_loader import LoadedDocument, PdfPage

logger = logging.getLogger(__name__)

# Chunks shorter than this are almost always headers/footers and add retrieval noise.
MIN_CHUNK_CHARS = 40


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
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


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
    """Split a single page into chunks, preserving page provenance."""
    splitter = _make_splitter(chunk_size, chunk_overlap)
    pieces = splitter.split_text(page.text)
    chunks: list[Chunk] = []
    for offset, piece in enumerate(pieces):
        text = _clean_chunk(piece)
        if len(text) < MIN_CHUNK_CHARS:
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
