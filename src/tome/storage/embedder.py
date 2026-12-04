"""Lazy-loaded ONNX embedding wrapper built on fastembed with batching support."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from tome.config import DEFAULT_EMBEDDING_DIM, DEFAULT_EMBEDDING_MODEL


class EmbedderProtocol(Protocol):
    """Minimal contract for dense text embedders."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class FastEmbedder:
    """CPU-friendly ONNX embedder backed by fastembed with lazy model initialization."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        dimension: int = DEFAULT_EMBEDDING_DIM,
        batch_size: int = 32,
        cache_dir: str | None = None,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.model_name = model_name
        self._dimension = dimension
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self._model: Any | None = None

    @property
    def dimension(self) -> int:
        """Expected output embedding dimension."""
        return self._dimension

    @property
    def is_loaded(self) -> bool:
        """Return True if the underlying ONNX model has been instantiated."""
        return self._model is not None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError(
                    "fastembed is required for FastEmbedder. "
                    "Install project dependencies with `pip install -e .`."
                ) from exc

            kwargs: dict[str, Any] = {"model_name": self.model_name}
            if self.cache_dir is not None:
                kwargs["cache_dir"] = self.cache_dir
            self._model = TextEmbedding(**kwargs)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of document passages in configured batches."""
        if not texts:
            return []

        model = self._get_model()
        vectors: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            if hasattr(model, "passage_embed"):
                raw_vecs = model.passage_embed(batch, batch_size=self.batch_size)
            else:
                raw_vecs = model.embed(batch, batch_size=self.batch_size)
            for vec in raw_vecs:
                vectors.append([float(x) for x in vec])

        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query string."""
        model = self._get_model()
        if hasattr(model, "query_embed"):
            raw_vecs = list(model.query_embed([query]))
        else:
            raw_vecs = list(model.embed([query]))
        if not raw_vecs:
            raise RuntimeError("Embedding model returned no vector for query.")
        return [float(x) for x in raw_vecs[0]]
