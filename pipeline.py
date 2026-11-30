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
from typing import Any, Literal, Sequence

from config import Settings, get_settings
from evaluation.rag_metrics import MetricsRecorder, QueryMetric, utc_timestamp
from generation.followup import RewriteResult, rewrite_followup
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
from retrieval.hybrid_search import HybridRetriever, RetrievalDiagnostics, reciprocal_rank_fusion
from retrieval.keyword_search import (
    KeywordRetriever,
    extract_error_codes,
    normalise_code,
)
from retrieval.reranker import Reranker
from retrieval.schema import RetrievedPassage, passage_from_chunk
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
    diagnostics: RetrievalDiagnostics | None = None
    # Multi-turn chat: what the user typed vs. the standalone question that was retrieved.
    original_question: str = ""
    rewrite_method: str = "none"  # none | gemini | heuristic
    # Manuals the question was restricted to (empty = all) and why.
    scope_doc_ids: list[str] = field(default_factory=list)
    scope_reason: str = ""
    # doc_id -> display title, so citations can show "Philips IntelliVue MP5" instead of a hash name.
    document_titles: dict[str, str] = field(default_factory=dict)

    def source_label(self, passage: RetrievedPassage) -> str:
        name = self.document_titles.get(passage.doc_id) or passage.document_name
        return f"{name}, p. {passage.page_number}"

    @property
    def rewritten(self) -> bool:
        return self.rewrite_method != "none" and self.original_question != self.question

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
        # Benchmarks switch this off so evaluation runs do not pollute the runtime dashboard.
        self.record_metrics = True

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

    def index_demo_manual(self) -> IngestionResult:
        """Index the bundled synthetic MX-500 manual, generating the PDF first if needed."""
        from scripts.generate_sample_manual import DEFAULT_OUTPUT, build_manual

        path = DEFAULT_OUTPUT
        if not path.exists():
            build_manual(path)
        return self.ingest_pdf(path.read_bytes(), path.name)

    def ensure_demo_content(self) -> IngestionResult | None:
        """On an empty knowledge base, index the demo manual (if ``AUTO_INDEX_DEMO``)."""
        if not self.settings.auto_index_demo or self.registry.all():
            return None
        try:
            result = self.index_demo_manual()
        except Exception as exc:  # a missing demo must never stop the app from starting
            logger.warning("Demo manual could not be indexed: %s", exc)
            return None
        logger.info("Empty knowledge base: %s", result.message)
        return result

    def warm_up(self) -> None:
        """Load the embedding model and build indexes before the first user query.

        Without this, the first query pays for torch/model initialization (seconds) and the
        retrieval latency recorded in the dashboard includes that one-off cost.
        """
        try:
            self.store.count()
        except VectorStoreError as exc:
            logger.warning("Vector store not ready during warm-up: %s", exc)
        try:
            self.embedder.embed_query("medassist warm-up")
        except Exception as exc:  # warm-up must never prevent the app from starting
            logger.warning("Embedding warm-up skipped: %s", exc)
        try:
            self.keyword_retriever.indexed_chunks
        except Exception as exc:
            logger.warning("BM25 warm-up skipped: %s", exc)
        if self.reranker is not None:
            try:
                self.reranker.model
            except Exception as exc:
                logger.warning("Reranker warm-up skipped: %s", exc)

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

    def rename_document(self, doc_id: str, title: str | None) -> DocumentRecord | None:
        """Set the display title used in selectors and citations (no re-indexing needed)."""
        return self.registry.set_title(doc_id, title)

    def document_titles(self) -> dict[str, str]:
        try:
            return {record.doc_id: record.display_name for record in self.registry.all()}
        except Exception as exc:  # display names are cosmetic
            logger.debug("Could not read document titles: %s", exc)
            return {}

    # --------------------------------------------------------------- answering
    def contextualise(self, question: str, history: Sequence[Any] | None = None) -> RewriteResult:
        """Turn a follow-up ("how do I clear it?") into a standalone question."""
        question = (question or "").strip()
        if not history or not self.settings.enable_followup_rewrite:
            return RewriteResult(question, "none")
        turns = list(history)[-max(1, int(self.settings.followup_history_turns)):]
        return rewrite_followup(question, turns, generator=self.generator)

    def ask(
        self,
        question: str,
        task: Task = "qa",
        top_k: int | None = None,
        use_reranker: bool | None = None,
        device_hint: str | None = None,
        doc_ids: Sequence[str] | None = None,
        history: Sequence[Any] | None = None,
    ) -> AnswerBundle:
        """Answer one question from the manuals.

        ``doc_ids`` restricts retrieval to specific manuals; ``history`` holds earlier
        ``{"question", "answer"}`` turns so follow-up questions can be resolved.
        """
        original = (question or "").strip()
        if len(original) < 3:
            raise ValueError("Please enter a longer question.")

        rewrite = self.contextualise(original, history)
        question = rewrite.question or original
        if device_hint and device_hint.strip() and device_hint.strip().lower() not in question.lower():
            question = f"{question} ({device_hint.strip()})"
        extras = {"original_question": original, "rewrite_method": rewrite.method}

        retrieval = self.hybrid_retriever.retrieve(
            question, top_k=top_k, use_reranker=use_reranker, doc_ids=doc_ids
        )
        extras.update(scope_doc_ids=retrieval.scope_doc_ids, scope_reason=retrieval.scope_reason)
        passages = retrieval.passages
        report = self.grounding.validate(
            passages, task=task, query=question, evidence=retrieval.evidence
        )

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
                warnings=screen_question(original),
                error=None,
                diagnostics=retrieval.diagnostics,
                extras=extras,
            )

        # Only the answering context is widened; the gate above saw exactly the retrieved top-k.
        passages = self._expand_context(passages)
        prompt = build_user_prompt(
            question, passages, task=task, max_chars=self.settings.max_context_chars
        )
        return self._generate_and_finish(
            question=question,
            task=task,
            prompt=prompt,
            passages=passages,
            report=report,
            retrieval_ms=retrieval.retrieval_ms,
            notes=screen_question(original),
            diagnostics=retrieval.diagnostics,
            extras=extras,
        )

    def lookup_error_code(
        self,
        code: str,
        device_hint: str | None = None,
        top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> AnswerBundle:
        """Exact-code lookup fused with semantic context; never invents a meaning."""
        code = (code or "").strip()
        if not code:
            raise ValueError("Please enter an error code.")
        top_k = max(1, top_k or self.settings.hybrid_top_k)

        started = time.perf_counter()
        scope = [doc_id for doc_id in (doc_ids or []) if doc_id] or None
        exact_hits = self.keyword_retriever.search_exact_code(code, top_k=top_k * 2, doc_ids=scope)
        query = f"error code {code} description cause alarm troubleshooting procedure"
        if device_hint:
            query += f" {device_hint}"
        semantic_hits = self.vector_retriever.search(
            query, top_k=self.settings.vector_top_k, doc_ids=scope
        )
        extras = {
            "scope_doc_ids": list(scope or []),
            "scope_reason": "selected by user" if scope else "",
        }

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
                extras=extras,
            )

        prompt = build_error_code_prompt(
            code, device_hint, passages, max_chars=self.settings.max_context_chars
        )
        return self._generate_and_finish(
            question=question,
            task="error_code",
            prompt=prompt,
            passages=passages,
            report=report,
            retrieval_ms=retrieval_ms,
            notes=[],
            exact_code_found=exact_found,
            extras=extras,
        )

    def maintenance_ask(
        self,
        question: str,
        top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> AnswerBundle:
        """Maintenance questions use the same grounded pipeline with a stricter task prompt."""
        question = (question or "").strip()
        if len(question) < 3:
            raise ValueError("Please describe the maintenance task you need information about.")

        retrieval = self.hybrid_retriever.retrieve(question, top_k=top_k, doc_ids=doc_ids)
        extras = {"scope_doc_ids": retrieval.scope_doc_ids, "scope_reason": retrieval.scope_reason}
        passages = retrieval.passages
        report = self.grounding.validate(
            passages, task="maintenance", query=question, evidence=retrieval.evidence
        )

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
                diagnostics=retrieval.diagnostics,
                extras=extras,
            )

        passages = self._expand_context(passages)
        prompt = build_maintenance_prompt(
            question, passages, max_chars=self.settings.max_context_chars
        )
        return self._generate_and_finish(
            question=question,
            task="maintenance",
            prompt=prompt,
            passages=passages,
            report=report,
            retrieval_ms=retrieval.retrieval_ms,
            notes=[],
            diagnostics=retrieval.diagnostics,
            extras=extras,
        )

    # ------------------------------------------------------------ context arms
    def _page_neighbours(self, passage: RetrievedPassage, window: int) -> list[RetrievedPassage]:
        """Adjacent chunks of the same page (same citation), for table continuity."""
        try:
            chunks = self.store.chunks_for_page(passage.doc_id, passage.page_number)
        except (VectorStoreError, ValueError, TypeError) as exc:
            logger.debug("Neighbour expansion skipped: %s", exc)
            return []
        try:
            index = int(passage.metadata.get("chunk_index"))
        except (TypeError, ValueError):
            return []

        neighbours: list[RetrievedPassage] = []
        for chunk in chunks:
            if chunk.get("chunk_id") == passage.chunk_id:
                continue
            try:
                position = int(chunk.get("metadata", {}).get("chunk_index"))
            except (TypeError, ValueError):
                continue
            if abs(position - index) <= window:
                neighbours.append(passage_from_chunk(chunk))
        neighbours.sort(key=lambda item: int(item.metadata.get("chunk_index", 0)))
        return neighbours

    def _expand_context(self, passages: list[RetrievedPassage]) -> list[RetrievedPassage]:
        """Append neighbouring chunks of the best pages so split tables stay intact."""
        window = max(0, int(self.settings.context_neighbour_chunks))
        if window == 0 or not passages:
            return list(passages)

        # Every retrieved passage must survive; neighbours are appended afterwards. Expanding
        # inside the first loop could fill the budget with one page's chunks and silently drop
        # the rest of the retrieved evidence before it ever reached the prompt.
        expanded: list[RetrievedPassage] = []
        seen: set[str] = set()
        for passage in passages:
            if passage.chunk_id not in seen:
                expanded.append(passage)
                seen.add(passage.chunk_id)

        # Give every retrieved passage its neighbour budget, otherwise the first pages consume
        # the whole allowance and a split table on the last page is never completed.
        limit = len(expanded) * (1 + window)
        for passage in passages:
            for neighbour in self._page_neighbours(passage, window):
                if len(expanded) >= limit:
                    return expanded
                if neighbour.chunk_id in seen:
                    continue
                expanded.append(neighbour)
                seen.add(neighbour.chunk_id)
        return expanded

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
        diagnostics: RetrievalDiagnostics | None = None,
        extras: dict[str, Any] | None = None,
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
                    reason="Gemini was unavailable for this question",
                    footer=(
                        "_These are verbatim manual excerpts, not a synthesised answer. "
                        "Ask again in a moment for a Gemini answer._"
                    ),
                )
                mode = "extractive"
                model = "extractive"
                detail = str(exc)
                if not detail.lower().startswith("gemini"):
                    detail = f"Gemini request failed: {detail}"
                error = f"{detail} Showing verbatim manual excerpts instead."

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
            diagnostics=diagnostics,
            extras=extras,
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
        diagnostics: RetrievalDiagnostics | None = None,
        extras: dict[str, Any] | None = None,
    ) -> AnswerBundle:
        extras = dict(extras or {})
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
            diagnostics=diagnostics,
            original_question=str(extras.get("original_question") or question),
            rewrite_method=str(extras.get("rewrite_method") or "none"),
            scope_doc_ids=list(extras.get("scope_doc_ids") or []),
            scope_reason=str(extras.get("scope_reason") or ""),
            document_titles=self.document_titles(),
        )
        if not self.record_metrics:
            return bundle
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
