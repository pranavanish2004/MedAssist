"""Sentence-Transformer embedding wrapper.

The model is loaded lazily and cached per process: importing this module never
downloads anything, so unit tests and the evaluation dashboard stay fast.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache

import numpy as np

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot be loaded or applied."""


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model %s", model_name)
    try:
        # Use the locally cached copy without contacting Hugging Face; this avoids slow
        # network checks (and the HF_TOKEN warning) on every start once the model is cached.
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        logger.info("Model %s not cached yet; downloading it once from Hugging Face", model_name)
        return SentenceTransformer(model_name)


class Embedder:
    """Thin, typed wrapper around a SentenceTransformer model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @property
    def model(self):
        with _model_lock:
            try:
                return _load_sentence_transformer(self.model_name)
            except Exception as exc:  # network, cache or version problems
                raise EmbeddingError(
                    f"Could not load embedding model '{self.model_name}': {exc}. "
                    "The first run downloads the model from Hugging Face and needs internet access."
                ) from exc

    @property
    def dimension(self) -> int:
        try:
            return int(self.model.get_sentence_embedding_dimension())
        except EmbeddingError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            raise EmbeddingError(f"Could not determine embedding dimension: {exc}") from exc

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed passages. Returns a float32 array of shape (n, dim), L2-normalised."""
        texts = [text for text in texts if text and text.strip()]
        if not texts:
            raise EmbeddingError("No text provided for embedding.")
        try:
            vectors = self.model.encode(
                texts,
                batch_size=max(1, batch_size),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != len(texts):
            raise EmbeddingError("Embedding model returned an unexpected shape.")
        return array

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string; returns a 1-D float32 vector."""
        query = (query or "").strip()
        if not query:
            raise EmbeddingError("Query text is empty.")
        try:
            vector = self.model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
        return np.asarray(vector, dtype=np.float32)[0]


def get_embedder(model_name: str) -> Embedder:
    """Factory kept trivial on purpose so it can be swapped in tests."""
    return Embedder(model_name)
