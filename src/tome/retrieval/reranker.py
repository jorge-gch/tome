"""Cross-Encoder reranker built on fastembed with lazy loading and toggle support."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from tome.config import DEFAULT_RERANKER_MODEL
from tome.models import SearchResult


class RerankerProtocol(Protocol):
    """Minimal contract for candidate rerankers."""

    @property
    def enabled(self) -> bool: ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        top_k: int | None = None,
    ) -> list[SearchResult]: ...


class CrossEncoderReranker:
    """Rerank top-N retrieval candidates using a CPU ONNX Cross-Encoder via fastembed."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        enabled: bool = True,
        batch_size: int = 32,
        cache_dir: str | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.model_name = model_name
        self._enabled = enabled
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self._model: Any | None = None

    @property
    def enabled(self) -> bool:
        """Whether cross-encoder reranking is active."""
        return self._enabled

    @property
    def is_loaded(self) -> bool:
        """Return True if the ONNX cross-encoder model has been instantiated."""
        return self._model is not None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "fastembed is required for CrossEncoderReranker. "
                    "Install project dependencies with `pip install -e .`."
                ) from exc

            kwargs: dict[str, Any] = {"model_name": self.model_name}
            if self.cache_dir is not None:
                kwargs["cache_dir"] = self.cache_dir
            self._model = TextCrossEncoder(**kwargs)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """Score and reorder ``candidates`` against ``query``, preserving upstream scores."""
        if not candidates:
            return []
        if top_k is not None and top_k < 1:
            return []

        if not self._enabled or not query.strip():
            sliced = list(candidates[:top_k]) if top_k is not None else list(candidates)
            return [
                SearchResult(
                    chunk=item.chunk,
                    bm25_score=item.bm25_score,
                    vector_score=item.vector_score,
                    rrf_score=item.rrf_score,
                    rerank_score=item.rerank_score,
                    final_rank=rank,
                )
                for rank, item in enumerate(sliced, start=1)
            ]

        model = self._get_model()
        documents = [item.chunk.content for item in candidates]
        raw_scores = list(
            model.rerank(query=query, documents=documents, batch_size=self.batch_size)
        )

        if len(raw_scores) != len(candidates):
            raise RuntimeError(
                f"Cross-encoder returned {len(raw_scores)} scores for {len(candidates)} candidates"
            )

        scored = [(item, float(score)) for item, score in zip(candidates, raw_scores, strict=True)]
        scored.sort(
            key=lambda pair: (
                -pair[1],
                -(pair[0].rrf_score if pair[0].rrf_score is not None else 0.0),
                pair[0].chunk.chunk_id,
            )
        )

        if top_k is not None:
            scored = scored[:top_k]

        return [
            SearchResult(
                chunk=item.chunk,
                bm25_score=item.bm25_score,
                vector_score=item.vector_score,
                rrf_score=item.rrf_score,
                rerank_score=score,
                final_rank=rank,
            )
            for rank, (item, score) in enumerate(scored, start=1)
        ]
