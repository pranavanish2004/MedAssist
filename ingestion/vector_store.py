"""ChromaDB persistence plus a small JSON registry of indexed documents."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from config import Settings
from ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class VectorStoreError(RuntimeError):
    """Raised for ChromaDB failures (corrupt index, incompatible schema, ...)."""


@dataclass
class DocumentRecord:
    """Metadata about one indexed document."""

    doc_id: str
    document_name: str
    sha256: str
    page_count: int
    pages_with_text: int
    chunk_count: int
    file_size_bytes: int
    ingested_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    title: str | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None

    @property
    def display_name(self) -> str:
        """Human-friendly name: the title if one is known, otherwise the file name."""
        return (self.title or "").strip() or self.document_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentRecord":
        known = {key: data[key] for key in cls.__dataclass_fields__ if key in data}
        return cls(**known)


class DocumentRegistry:
    """Thread-safe JSON registry used for duplicate detection and the dashboard."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _read(self) -> dict[str, DocumentRecord]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read document registry (%s); starting empty.", exc)
            return {}
        documents = payload if isinstance(payload, list) else payload.get("documents", [])
        records: dict[str, DocumentRecord] = {}
        for item in documents:
            try:
                record = DocumentRecord.from_dict(item)
            except TypeError:
                logger.warning("Skipping malformed registry entry: %s", item)
                continue
            records[record.doc_id] = record
        return records

    def _write(self, records: dict[str, DocumentRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"documents": [record.to_dict() for record in records.values()]}
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.path)

    def all(self) -> list[DocumentRecord]:
        with self._lock:
            records = list(self._read().values())
        return sorted(records, key=lambda record: record.ingested_at, reverse=True)

    def get(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            return self._read().get(doc_id)

    def find_by_sha(self, sha256: str) -> DocumentRecord | None:
        with self._lock:
            for record in self._read().values():
                if record.sha256 == sha256:
                    return record
        return None

    def find_by_name(self, document_name: str) -> DocumentRecord | None:
        target = document_name.strip().lower()
        with self._lock:
            for record in self._read().values():
                if record.document_name.strip().lower() == target:
                    return record
        return None

    def add(self, record: DocumentRecord) -> None:
        with self._lock:
            records = self._read()
            records[record.doc_id] = record
            self._write(records)

    def set_title(self, doc_id: str, title: str | None) -> DocumentRecord | None:
        """Rename a document for display (citations, selectors) without re-indexing it."""
        with self._lock:
            records = self._read()
            record = records.get(doc_id)
            if record is None:
                return None
            record.title = (title or "").strip() or None
            self._write(records)
            return record

    def remove(self, doc_id: str) -> None:
        with self._lock:
            records = self._read()
            records.pop(doc_id, None)
            self._write(records)

    def __len__(self) -> int:
        with self._lock:
            return len(self._read())


class VectorStore:
    """Persistent ChromaDB collection storing chunk text, metadata and vectors."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = None
        self._collection = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ setup
    @property
    def collection(self):
        if self._collection is None:
            try:
                import chromadb
                from chromadb.config import Settings as ChromaSettings
            except ImportError as exc:  # pragma: no cover - dependency guard
                raise VectorStoreError("chromadb is not installed. Run: pip install -r requirements.txt") from exc

            self.settings.ensure_dirs()
            try:
                self._client = chromadb.PersistentClient(
                    path=str(self.settings.chroma_dir),
                    settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
                )
                self._collection = self._client.get_or_create_collection(
                    name=self.settings.chroma_collection,
                    metadata={"hnsw:space": "cosine", "description": "MedAssist manual chunks"},
                )
            except Exception as exc:
                raise VectorStoreError(f"Could not open the ChromaDB index: {exc}") from exc
        return self._collection

    # ------------------------------------------------------------------ write
    def add_chunks(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> int:
        """Insert chunks. Existing chunk ids are upserted so re-ingestion is idempotent."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Mismatch between chunk count and embedding count.")
        with self._lock:
            try:
                self.collection.upsert(
                    ids=[chunk.chunk_id for chunk in chunks],
                    documents=[chunk.text for chunk in chunks],
                    metadatas=[chunk.to_metadata() for chunk in chunks],
                    embeddings=[vector.tolist() for vector in embeddings],
                )
            except Exception as exc:
                raise VectorStoreError(f"Failed to write chunks to ChromaDB: {exc}") from exc
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            try:
                self.collection.delete(where={"doc_id": doc_id})
            except Exception as exc:
                raise VectorStoreError(f"Failed to delete document {doc_id}: {exc}") from exc

    def reset(self) -> None:
        """Drop every chunk (used by the "rebuild index" action in the UI)."""
        with self._lock:
            try:
                name = self.settings.chroma_collection
                self._client.delete_collection(name) if self._client else None
                self._collection = None
                self._client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
            except Exception as exc:
                raise VectorStoreError(f"Failed to reset the index: {exc}") from exc

    # ------------------------------------------------------------------- read
    def count(self) -> int:
        try:
            return int(self.collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Could not count indexed chunks: {exc}") from exc

    def query(
        self,
        embedding: np.ndarray,
        top_k: int,
        doc_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the nearest chunks with cosine similarity in ``score``.

        ``doc_ids`` restricts the search to those documents (device scoping); ``None`` or an
        empty list searches the whole collection.
        """
        top_k = max(1, top_k)
        total = self.count()
        if total == 0:
            return []
        kwargs: dict[str, Any] = {}
        scope = [doc_id for doc_id in (doc_ids or []) if doc_id]
        if scope:
            kwargs["where"] = {"doc_id": scope[0]} if len(scope) == 1 else {"doc_id": {"$in": scope}}
        try:
            result = self.collection.query(
                query_embeddings=[embedding.tolist()],
                n_results=min(top_k, total),
                include=["documents", "metadatas", "distances"],
                **kwargs,
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB query failed: {exc}") from exc

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        ids = (result.get("ids") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            similarity = 1.0 - float(distance) if distance is not None else 0.0
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "text": text or "",
                    "metadata": metadata or {},
                    "score": max(-1.0, min(1.0, similarity)),
                }
            )
        return hits

    def chunks_for_page(self, doc_id: str, page_number: int) -> list[dict[str, Any]]:
        """Every chunk of one page, ordered by chunk index (used for neighbour context)."""
        if not doc_id:
            return []
        try:
            result = self.collection.get(
                where={"$and": [{"doc_id": doc_id}, {"page_number": int(page_number)}]},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Could not read chunks for page {page_number}: {exc}") from exc

        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        chunks = [
            {
                "chunk_id": chunk_id,
                "text": text or "",
                "metadata": metadata or {},
            }
            for chunk_id, text, metadata in zip(ids, documents, metadatas)
        ]
        chunks.sort(key=lambda chunk: int(chunk["metadata"].get("chunk_index", 0)))
        return chunks

    def all_chunks(self) -> list[dict[str, Any]]:
        """Return every stored chunk; used to build the BM25 index."""
        total = self.count()
        if total == 0:
            return []
        try:
            result = self.collection.get(include=["documents", "metadatas"], limit=None)
        except Exception as exc:
            raise VectorStoreError(f"Could not read chunks from ChromaDB: {exc}") from exc

        ids: Iterable[str] = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        return [
            {
                "chunk_id": chunk_id,
                "text": text or "",
                "metadata": metadata or {},
            }
            for chunk_id, text, metadata in zip(ids, documents, metadatas)
        ]
