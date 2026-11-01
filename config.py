"""Central configuration for MedAssist.

All tunables can be overridden through environment variables (see ``.env.example``).
Nothing in this module performs network or disk-heavy work; it is safe to import
from tests and scripts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"

# ``override=False`` keeps real environment variables authoritative (useful in CI).
load_dotenv(ENV_FILE, override=False)


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings shared by the ingestion, retrieval and UI layers."""

    # --- Paths -----------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: Path(_env_str("MEDASSIST_DATA_DIR", str(PROJECT_ROOT / "data"))))

    # --- Gemini ----------------------------------------------------------
    gemini_api_key: str = field(default_factory=lambda: _env_str("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: _env_str("GEMINI_MODEL", "gemini-2.5-flash"))
    generation_temperature: float = field(default_factory=lambda: _env_float("GEMINI_TEMPERATURE", 0.2))
    generation_max_output_tokens: int = field(default_factory=lambda: _env_int("GEMINI_MAX_OUTPUT_TOKENS", 1200))
    request_timeout_seconds: float = field(default_factory=lambda: _env_float("GEMINI_TIMEOUT_SECONDS", 60.0))

    # --- Chunking ---------------------------------------------------------
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 700))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 120))

    # --- Embeddings -------------------------------------------------------
    embedding_model: str = field(
        default_factory=lambda: _env_str("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    embedding_batch_size: int = field(default_factory=lambda: _env_int("EMBEDDING_BATCH_SIZE", 32))

    # --- Retrieval --------------------------------------------------------
    vector_top_k: int = field(default_factory=lambda: _env_int("VECTOR_TOP_K", 8))
    keyword_top_k: int = field(default_factory=lambda: _env_int("KEYWORD_TOP_K", 8))
    hybrid_top_k: int = field(default_factory=lambda: _env_int("HYBRID_TOP_K", 6))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    vector_weight: float = field(default_factory=lambda: _env_float("VECTOR_WEIGHT", 1.0))
    keyword_weight: float = field(default_factory=lambda: _env_float("KEYWORD_WEIGHT", 1.0))

    # --- Reranking --------------------------------------------------------
    # Off by default: RRF order is fast and deterministic, and the cross-encoder occasionally
    # promotes a less relevant passage. Enable it, or flip the toggle in the chat page, to compare.
    enable_reranker: bool = field(default_factory=lambda: _env_bool("ENABLE_RERANKER", False))
    reranker_model: str = field(
        default_factory=lambda: _env_str("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )
    rerank_candidates: int = field(default_factory=lambda: _env_int("RERANK_CANDIDATES", 12))

    # --- Grounding / safety ----------------------------------------------
    # Minimum cosine similarity of the best semantic hit for an answer attempt.
    min_retrieval_score: float = field(default_factory=lambda: _env_float("MIN_RETRIEVAL_SCORE", 0.25))
    # Minimum number of passages that must clear ``min_retrieval_score``.
    min_supporting_passages: int = field(default_factory=lambda: _env_int("MIN_SUPPORTING_PASSAGES", 1))
    # Require the query's own vocabulary to appear in the retrieved passages: semantic
    # similarity alone is not treated as proof of relevance.
    require_lexical_support: bool = field(default_factory=lambda: _env_bool("REQUIRE_LEXICAL_SUPPORT", True))
    # Above this semantic similarity the lexical check is bypassed (strong, unambiguous match).
    lexical_bypass_similarity: float = field(
        default_factory=lambda: _env_float("LEXICAL_BYPASS_SIMILARITY", 0.60)
    )
    max_context_chars: int = field(default_factory=lambda: _env_int("MAX_CONTEXT_CHARS", 9000))

    # --- ChromaDB ---------------------------------------------------------
    chroma_collection: str = field(default_factory=lambda: _env_str("CHROMA_COLLECTION", "medassist_chunks"))

    # --- Derived paths ----------------------------------------------------
    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def registry_file(self) -> Path:
        return self.data_dir / "documents.json"

    @property
    def metrics_file(self) -> Path:
        return self.data_dir / "metrics.json"

    @property
    def eval_dataset_file(self) -> Path:
        return PROJECT_ROOT / "evaluation" / "eval_questions.json"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.chroma_dir, self.upload_dir):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key)

    def validate(self) -> list[str]:
        """Return human-readable warnings about the current configuration."""
        problems: list[str] = []
        if self.chunk_overlap >= self.chunk_size:
            problems.append("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.hybrid_top_k < 1:
            problems.append("HYBRID_TOP_K must be at least 1.")
        if not 0.0 <= self.min_retrieval_score <= 1.0:
            problems.append("MIN_RETRIEVAL_SCORE must be between 0 and 1.")
        if not 0.0 <= self.lexical_bypass_similarity <= 1.0:
            problems.append("LEXICAL_BYPASS_SIMILARITY must be between 0 and 1.")
        return problems


def get_settings() -> Settings:
    """Return settings, creating the data directories on first use."""
    settings = Settings()
    settings.ensure_dirs()
    return settings
