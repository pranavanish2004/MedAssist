"""MedAssist engine: one object that the UI and scripts talk to.

It owns ingestion, hybrid retrieval, grounding validation, generation, and metrics so that
Streamlit pages stay thin and the pipeline can be exercised headlessly in tests.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from config import Settings, get_settings
from evaluation.rag_metrics import MetricsRecorder, QueryMetric, utc_timestamp
from generation.gemini import GeminiGenerator, GenerationError
from generation.grounding import (
    AnswerValidation,
    GroundingReport,
    GroundingValidator,
    build_extractive_answer,
    screen_question,
    validate_answer,
)
from generation.prompts import (
    build_error_code_prompt,
    build_maintenance_prompt,
    build_user_prompt,
)
from ingestion.chunker import chunk_document
from ingestion.embeddings import Embedder, get_embedder
from ingestion.pdf_loader import LoadedDocument, PdfLoadError, extract_document
from ingestion.vector_store import (
    DocumentRecord,
    DocumentRegistry,
    VectorStore,
    VectorStoreError,
)
from retrieval.hybrid_search import HybridRetriever, reciprocal_rank_fusion
from retrieval.keyword_search import (
    KeywordRetriever,
    extract_error_codes,
    normalise_code,
)
from retrieval.reranker import Reranker
from retrieval.schema import RetrievedPassage
from retrieval.vector_search import VectorRetriever

logger = logging.getLogger(__name__)

Task = Literal["qa", "error_code", "maintenance"]


@dataclass
class IngestionResult:
    status: Literal["ingested", "duplicate", "failed"]
    message: str
    document_name: str
    record: DocumentRecord | None = None
    chunks_added: int = 0
    pages_with_text: int = 0
    elapsed_ms: float = 0.0


@dataclass
class AnswerBundle:
    """Everything the UI needs to render an answer with provenance."""

    question: str
    task: str
    answer: str
    passages: list[RetrievedPassage]
    grounding: GroundingReport
    validation: AnswerValidation
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    mode: str = "gemini"  # gemini | extractive | refused
    model: str = ""
    exact_code_found: bool | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def answered(self) -> bool:
        return self.mode != "refused"

    @property
    def citations(self) -> list[dict[str, Any]]:
        return [
            {
                "label": f"S{index}",
                "document_name": passage.document_name,
                "page_number": passage.page_number,
                "chunk_id": passage.chunk_id,
                "similarity": round(passage.similarity, 4),
                "vector_score": None if passage.vector_score is None else round(passage.vector_score, 4),
                "keyword_score": None if passage.keyword_score is None else round(passage.keyword_score, 4),
                "rerank_score": None if passage.rerank_score is None else round(passage.rerank_score, 4),
                "rrf_score": round(passage.rrf_score, 6),
            }
            for index, passage in enumerate(self.passages, start=1)
        ]

    @property
    def sources(self) -> list[str]:
        seen: list[str] = []
        for passage in self.passages:
            label = passage.citation
            if label not in seen:
                seen.append(label)
        return seen


class MedAssistEngine:
    """Facade over the ingestion, retrieval and generation modules."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = VectorStore(self.settings)
        self.registry = DocumentRegistry(self.settings.registry_file)
        self.embedder: Embedder = get_embedder(self.settings.embedding_model)
        self.vector_retriever = VectorRetriever(self.store, self.embedder)
        self.keyword_retriever = KeywordRetriever(self.store)
        self.reranker = Reranker(self.settings.reranker_model) if self.settings.enable_reranker else None
        self.hybrid_retriever = HybridRetriever(
            settings=self.settings,
            vector_retriever=self.vector_retriever,
            keyword_retriever=self.keyword_retriever,
            reranker=self.reranker,
        )
        self.generator = GeminiGenerator(self.settings)
        self.grounding = GroundingValidator(self.settings)
        self.metrics = MetricsRecorder(self.settings.metrics_file)

    # ------------------------------------------------------------------ ingest
    def ingest_pdf(
        self,
        pdf_bytes: bytes,
        document_name: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestionResult:
        """Extract, chunk, embed and store one PDF. Duplicates are skipped by content hash."""
        started = time.perf_counter()
        chunk_size = chunk_size or self.settings.chunk_size
        chunk_overlap = self.settings.chunk_overlap if chunk_overlap is None else chunk_overlap

        try:
            document = extract_document(pdf_bytes, document_name)
        except PdfLoadError as exc:
            logger.warning("Rejected PDF %s: %s", document_name, exc)
            return IngestionResult("failed", str(exc), document_name)

        existing = self.registry.find_by_sha(document.sha256)
        if existing is not None:
            return IngestionResult(
                status="duplicate",
                message=(
                    f"'{document_name}' has already been indexed as '{existing.document_name}' "
                    f"({existing.chunk_count} chunks). Duplicate ingestion skipped."
                ),
                document_name=document_name,
                record=existing,
            )

        try:
            chunks = chunk_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            embeddings = self.embedder.embed_documents(
                [chunk.text for chunk in chunks], batch_size=self.settings.embedding_batch_size
            )
            added = self.store.add_chunks(chunks, embeddings)
        except (ValueError, RuntimeError) as exc:
            logger.error("Ingestion failed for %s: %s", document_name, exc)
            return IngestionResult("failed", str(exc), document_name)

        record = DocumentRecord(
            doc_id=document.doc_id,
            document_name=document.document_name,
            sha256=document.sha256,
            page_count=document.page_count,
            pages_with_text=len(document.pages),
            chunk_count=added,
            file_size_bytes=len(pdf_bytes),
            title=document.title,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.registry.add(record)
        self.keyword_retriever.invalidate()

        elapsed = (time.perf_counter() - started) * 1000
        logger.info("Indexed %s: %s chunks in %.0f ms", document_name, added, elapsed)
        return IngestionResult(
            status="ingested",
            message=f"Indexed '{document.document_name}' — {added} chunks from {len(document.pages)} pages.",
            document_name=document.document_name,
            record=record,
            chunks_added=added,
            pages_with_text=len(document.pages),
            elapsed_ms=elapsed,
        )

    def discover_error_codes(self, limit: int = 40) -> list[tuple[str, int]]:
        """Scan the index for manufacturer-style error codes and count occurrences.

        Device model and part numbers from the document titles are excluded, because they match
        the same pattern but are not alarm codes.
        """
        try:
            chunks = self.store.all_chunks()
        except VectorStoreError as exc:
            logger.warning("Could not scan for error codes: %s", exc)
            return []

        excluded = {
            normalise_code(code)
            for record in self.registry.all()
            for code in extract_error_codes(record.document_name.replace("_", " "))
        }
        counts: dict[str, int] = {}
        for chunk in chunks:
            for code in extract_error_codes(chunk.get("text") or ""):
                if normalise_code(code) in excluded:
                    continue
                counts[code] = counts.get(code, 0) + 1
        return sorted(counts.items(), key=lambda item: item[1], reverse=True)[:limit]

    def delete_document(self, doc_id: str) -> None:
        self.store.delete_document(doc_id)
        self.registry.remove(doc_id)
        self.keyword_retriever.invalidate()

    def list_documents(self) -> list[DocumentRecord]:
        return self.registry.all()

    # --------------------------------------------------------------- answering
    def ask(
        self,
        question: str,
        task: Task = "qa",
        top_k: int | None = None,
        use_reranker: bool | None = None,
        device_hint: str | None = None,
    ) -> AnswerBundle:
        question = (question or "").strip()
        if len(question) < 3:
            raise ValueError("Please enter a longer question.")

        retrieval = self.hybrid_retriever.retrieve(
            question, top_k=top_k, use_reranker=use_reranker
        )
        passages = retrieval.passages
        report = self.grounding.validate(passages, task=task, query=question)

        if not report.is_sufficient:
            answer = self.grounding.fallback_answer(report, task=task)
            return self._finish(
                question=question,
                task=task,
                answer=answer,
                passages=passages,
                report=report,
                validation=AnswerValidation(
                    answer=answer,
                    is_grounded=False,
                    warnings=["Insufficient evidence — no answer generated."],
                    requires_escalation=True,
                ),
                retrieval_ms=retrieval.retrieval_ms,
                generation_ms=0.0,
                mode="refused",
                exact_code_found=report.exact_code_found,
                warnings=screen_question(question),
                error=None,
            )

        prompt = build_user_prompt(question, passages, task=task)
        return self._generate_and_finish(
            question=question,
            task=task,
            prompt=prompt,
            passages=passages,
            report=report,
            retrieval_ms=retrieval.retrieval_ms,
            notes=screen_question(question),
        )

    def lookup_error_code(
        self,
        code: str,
        device_hint: str | None = None,
        top_k: int | None = None,
    ) -> AnswerBundle:
        """Exact-code lookup fused with semantic context; never invents a meaning."""
        code = (code or "").strip()
        if not code:
            raise ValueError("Please enter an error code.")
        top_k = max(1, top_k or self.settings.hybrid_top_k)

        started = time.perf_counter()
        exact_hits = self.keyword_retriever.search_exact_code(code, top_k=top_k * 2)
        query = f"error code {code} description cause alarm troubleshooting procedure"
        if device_hint:
            query += f" {device_hint}"
        semantic_hits = self.vector_retriever.search(query, top_k=self.settings.vector_top_k)

        fused = reciprocal_rank_fusion(
            [(exact_hits, 3.0), (semantic_hits, 1.0)],
            rrf_k=self.settings.rrf_k,
        )
        passages = fused[:top_k]
        exact_found = bool(exact_hits)
        retrieval_ms = (time.perf_counter() - started) * 1000

        report = self.grounding.validate(
            passages, task="error_code", exact_code_found=exact_found, query=query
        )
        question = f"Explain error code {code}" + (f" on {device_hint}" if device_hint else "")

        if not report.is_sufficient:
            answer = self.grounding.fallback_answer(report, task="error_code")
            return self._finish(
                question=question,
                task="error_code",
                answer=answer,
                passages=passages,
                report=report,
                validation=AnswerValidation(
                    answer=answer,
                    is_grounded=False,
                    warnings=["Error code not documented — no answer generated."],
                    requires_escalation=True,
                ),
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                mode="refused",
                exact_code_found=exact_found,
                warnings=[],
                error=None,
            )

        prompt = build_error_code_prompt(code, device_hint, passages)
        return self._generate_and_finish(
            question=question,
            task="error_code",
            prompt=prompt,
            passages=passages,
            report=report,
            retrieval_ms=retrieval_ms,
            notes=[],
            exact_code_found=exact_found,
        )

    def maintenance_ask(self, question: str, top_k: int | None = None) -> AnswerBundle:
        """Maintenance questions use the same grounded pipeline with a stricter task prompt."""
        question = (question or "").strip()
        if len(question) < 3:
            raise ValueError("Please describe the maintenance task you need information about.")

        retrieval = self.hybrid_retriever.retrieve(question, top_k=top_k)
        passages = retrieval.passages
        report = self.grounding.validate(passages, task="maintenance", query=question)

        if not report.is_sufficient:
            answer = self.grounding.fallback_answer(report, task="maintenance")
            return self._finish(
                question=question,
                task="maintenance",
                answer=answer,
                passages=passages,
                report=report,
                validation=AnswerValidation(
                    answer=answer,
                    is_grounded=False,
                    warnings=["Insufficient evidence — no maintenance instructions generated."],
                    requires_escalation=True,
                ),
                retrieval_ms=retrieval.retrieval_ms,
                generation_ms=0.0,
                mode="refused",
                exact_code_found=None,
                warnings=[],
                error=None,
            )

        prompt = build_maintenance_prompt(question, passages)
        return self._generate_and_finish(
            question=question,
            task="maintenance",
            prompt=prompt,
            passages=passages,
            report=report,
            retrieval_ms=retrieval.retrieval_ms,
            notes=[],
        )

    # ------------------------------------------------------------- generation
    def _generate_and_finish(
        self,
        question: str,
        task: str,
        prompt: str,
        passages: list[RetrievedPassage],
        report: GroundingReport,
        retrieval_ms: float,
        notes: list[str],
        exact_code_found: bool | None = None,
    ) -> AnswerBundle:
        generation_ms = 0.0
        mode = "gemini"
        model = self.settings.gemini_model
        error: str | None = None

        if not self.generator.available:
            answer = build_extractive_answer(passages)
            mode = "extractive"
            model = "extractive"
            error = "GEMINI_API_KEY is not set — showing verbatim manual excerpts instead of a synthesised answer."
        else:
            try:
                result = self.generator.generate(prompt)
                answer = result.text
                generation_ms = result.latency_ms
                model = result.model
            except GenerationError as exc:
                logger.error("Generation failed, falling back to extractive answer: %s", exc)
                answer = build_extractive_answer(
                    passages,
                    heading="Grounded fallback: documented excerpts",
                )
                mode = "extractive"
                model = "extractive"
                error = f"Gemini request failed: {exc} Showing verbatim manual excerpts instead."

        validation = validate_answer(
            answer,
            passages,
            task=task,
            requires_escalation=report.requires_escalation,
        )
        warnings = list(notes)
        warnings.extend(validation.warnings)
        if report.escalation_note and validation.requires_escalation:
            warnings.append(report.escalation_note)
        if error:
            warnings.append(error)

        return self._finish(
            question=question,
            task=task,
            answer=validation.answer,
            passages=passages,
            report=report,
            validation=validation,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            mode=mode,
            model=model,
            exact_code_found=exact_code_found,
            warnings=warnings,
            error=error,
        )

    def _finish(
        self,
        question: str,
        task: str,
        answer: str,
        passages: list[RetrievedPassage],
        report: GroundingReport,
        validation: AnswerValidation,
        retrieval_ms: float,
        generation_ms: float,
        mode: str,
        warnings: list[str],
        error: str | None,
        model: str | None = None,
        exact_code_found: bool | None = None,
    ) -> AnswerBundle:
        bundle = AnswerBundle(
            question=question,
            task=task,
            answer=answer,
            passages=passages,
            grounding=report,
            validation=validation,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            mode=mode,
            model=model or self.settings.gemini_model,
            exact_code_found=exact_code_found,
            warnings=warnings,
            error=error,
        )
        try:
            self.metrics.record(
                QueryMetric(
                    timestamp=utc_timestamp(),
                    task=task,
                    question=question[:500],
                    retrieval_ms=round(retrieval_ms, 2),
                    generation_ms=round(generation_ms, 2),
                    passages=len(passages),
                    supporting_passages=report.supporting_passages,
                    best_similarity=round(report.max_similarity, 4),
                    grounded=validation.is_grounded,
                    mode=mode,
                    model=bundle.model,
                    sources=bundle.sources,
                )
            )
        except Exception as exc:  # metrics must never break answering
            logger.warning("Could not record metrics: %s", exc)
        return bundle

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, Any]:
        """Live index + performance statistics for the dashboard."""
        documents = self.registry.all()
        try:
            total_chunks = self.store.count()
            index_error = None
        except VectorStoreError as exc:
            total_chunks = 0
            index_error = str(exc)

        return {
            "total_documents": len(documents),
            "total_chunks": total_chunks,
            "total_pages": sum(record.page_count for record in documents),
            "pages_with_text": sum(record.pages_with_text for record in documents),
            "documents": documents,
            "metrics": self.metrics.snapshot(),
            "index_error": index_error,
            "collection": self.settings.chroma_collection,
            "embedding_model": self.settings.embedding_model,
            "reranker_enabled": self.settings.enable_reranker,
            "reranker_model": self.settings.reranker_model,
            "gemini_configured": self.settings.has_gemini_key,
            "gemini_model": self.settings.gemini_model,
            "min_retrieval_score": self.settings.min_retrieval_score,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }


def make_engine(settings: Settings | None = None) -> MedAssistEngine:
    """Factory used by the Streamlit app (wrapped in ``st.cache_resource`` there)."""
    return MedAssistEngine(settings)


def is_error_code_like(text: str) -> bool:
    """Utility for the UI: does this look like a manufacturer code rather than a question?"""
    return bool(re.fullmatch(r"\s*[A-Za-z]{1,5}[-_ ]?\d{1,4}[A-Za-z]?\s*", text or "")) or bool(
        re.fullmatch(r"\s*\d{1,4}\s*", text or "")
    )


__all__ = [
    "AnswerBundle",
    "IngestionResult",
    "MedAssistEngine",
    "make_engine",
    "is_error_code_like",
    "normalise_code",
    "LoadedDocument",
]
