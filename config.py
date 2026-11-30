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
    gemini_model: str = field(default_factory=lambda: _env_str("GEMINI_MODEL", "gemini-3.5-flash"))
    # Tried once when the primary model is overloaded (503), rate-limited or times out.
    # Set to an empty value to disable.
    gemini_fallback_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    )
    generation_temperature: float = field(default_factory=lambda: _env_float("GEMINI_TEMPERATURE", 0.2))
    generation_max_output_tokens: int = field(default_factory=lambda: _env_int("GEMINI_MAX_OUTPUT_TOKENS", 1200))
    request_timeout_seconds: float = field(default_factory=lambda: _env_float("GEMINI_TIMEOUT_SECONDS", 45.0))
    # Transient failures (timeouts, 429/5xx) are retried with exponential backoff.
    gemini_max_attempts: int = field(default_factory=lambda: _env_int("GEMINI_MAX_ATTEMPTS", 3))
    gemini_retry_base_delay: float = field(default_factory=lambda: _env_float("GEMINI_RETRY_BASE_DELAY", 1.5))
    gemini_retry_max_delay: float = field(default_factory=lambda: _env_float("GEMINI_RETRY_MAX_DELAY", 12.0))
    gemini_total_timeout_seconds: float = field(
        default_factory=lambda: _env_float("GEMINI_TOTAL_TIMEOUT_SECONDS", 240.0)
    )

    # --- Chunking ---------------------------------------------------------
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 700))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 120))

    # --- Embeddings -------------------------------------------------------
    embedding_model: str = field(
        default_factory=lambda: _env_str("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    embedding_batch_size: int = field(default_factory=lambda: _env_int("EMBEDDING_BATCH_SIZE", 32))

    # --- Retrieval --------------------------------------------------------
    # Deep candidate pools: a table row that answers a question is often outside the top 8
    # by cosine similarity but inside the top 30 by BM25/coverage.
    vector_top_k: int = field(default_factory=lambda: _env_int("VECTOR_TOP_K", 20))
    keyword_top_k: int = field(default_factory=lambda: _env_int("KEYWORD_TOP_K", 20))
    hybrid_top_k: int = field(default_factory=lambda: _env_int("HYBRID_TOP_K", 6))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    vector_weight: float = field(default_factory=lambda: _env_float("VECTOR_WEIGHT", 1.0))
    keyword_weight: float = field(default_factory=lambda: _env_float("KEYWORD_WEIGHT", 1.0))
    # Extra ranked lists: IDF-weighted coverage, intent-expanded BM25 and literal phrases.
    coverage_weight: float = field(default_factory=lambda: _env_float("COVERAGE_WEIGHT", 1.2))
    expansion_weight: float = field(default_factory=lambda: _env_float("EXPANSION_WEIGHT", 0.7))
    phrase_weight: float = field(default_factory=lambda: _env_float("PHRASE_WEIGHT", 1.0))
    # Multiplier for passages that name the device/model mentioned in the question.
    identifier_boost: float = field(default_factory=lambda: _env_float("IDENTIFIER_BOOST", 0.6))
    # How the ranked lists are combined: rrf (rank only), score (normalised scores),
    # multi_scale_rrf (consensus at k=60 plus top-of-list confidence at k=1).
    # Measured on both manuals: multi_scale_rrf beats plain RRF and score fusion on recall and
    # is the only strategy that both finds short table rows and keeps the consensus signal.
    fusion_strategy: str = field(
        default_factory=lambda: _env_str("FUSION_STRATEGY", "multi_scale_rrf")
    )
    # Weight of the top-of-list (k=1) term inside multi_scale_rrf.
    best_rank_weight: float = field(default_factory=lambda: _env_float("BEST_RANK_WEIGHT", 0.3))
    enable_query_expansion: bool = field(default_factory=lambda: _env_bool("ENABLE_QUERY_EXPANSION", True))
    enable_phrase_search: bool = field(default_factory=lambda: _env_bool("ENABLE_PHRASE_SEARCH", True))
    # At most this many chunks per page reach the context window (0 disables the cap).
    max_chunks_per_page: int = field(default_factory=lambda: _env_int("MAX_CHUNKS_PER_PAGE", 2))
    # When several manuals are indexed and the question names a model number or code that only
    # one manual mentions, search only that manual.
    auto_scope_documents: bool = field(default_factory=lambda: _env_bool("AUTO_SCOPE_DOCUMENTS", True))
    # Rewrite follow-up questions ("how do I fix it?") into standalone ones using the chat history.
    enable_followup_rewrite: bool = field(
        default_factory=lambda: _env_bool("ENABLE_FOLLOWUP_REWRITE", True)
    )
    # Number of previous question/answer turns considered when rewriting a follow-up.
    followup_history_turns: int = field(default_factory=lambda: _env_int("FOLLOWUP_HISTORY_TURNS", 3))
    # Neighbouring chunks of the same page added around each retrieved chunk.
    context_neighbour_chunks: int = field(default_factory=lambda: _env_int("CONTEXT_NEIGHBOUR_CHUNKS", 1))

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
    # A question naming a model/code that appears nowhere in the retrieved evidence cannot be
    # answered from the manuals, however similar the embedding looks.
    require_known_identifiers: bool = field(
        default_factory=lambda: _env_bool("REQUIRE_KNOWN_IDENTIFIERS", True)
    )
    # Require at least one *distinctive* (rare) query term to appear in the evidence, so that
    # a question matched only on "monitor" is not treated as documented.
    require_distinctive_term: bool = field(
        default_factory=lambda: _env_bool("REQUIRE_DISTINCTIVE_TERM", True)
    )
    max_context_chars: int = field(default_factory=lambda: _env_int("MAX_CONTEXT_CHARS", 9000))

    # --- Demo -------------------------------------------------------------
    # Index the bundled synthetic MX-500 manual on first start when the knowledge base is
    # empty, so a fresh deployment is usable immediately.
    auto_index_demo: bool = field(default_factory=lambda: _env_bool("AUTO_INDEX_DEMO", True))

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
        if self.fusion_strategy not in {"rrf", "score", "multi_scale_rrf", "hybrid"}:
            problems.append("FUSION_STRATEGY must be one of rrf, score, multi_scale_rrf, hybrid.")
        if self.max_chunks_per_page < 0:
            problems.append("MAX_CHUNKS_PER_PAGE must be zero or positive.")
        return problems


def get_settings() -> Settings:
    """Return settings, creating the data directories on first use."""
    settings = Settings()
    settings.ensure_dirs()
    return settings
