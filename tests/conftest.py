"""Shared test doubles and pytest fixtures for offline Tome test suite."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import pytest

from tome.models import SearchResult


class DeterministicTestEmbedder:
    """Fast, deterministic L2-normalized token-bucket embedder (no model download)."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim
        self.doc_calls: int = 0

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        normalized = text.lower().replace(":", " ").replace("(", " ").replace(")", " ")
        tokens = normalized.split() or text.lower().split()
        for token in tokens:
            bucket = sum(ord(ch) for ch in token) % self._dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [self._encode(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class KeywordOverlapReranker:
    """Deterministic cross-encoder stub scoring exact query-token overlap."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        top_k: int | None = None,
    ) -> list[SearchResult]:
        if not self._enabled:
            sliced = list(candidates[:top_k]) if top_k is not None else list(candidates)
            return [
                SearchResult(
                    chunk=item.chunk,
                    bm25_score=item.bm25_score,
                    vector_score=item.vector_score,
                    rrf_score=item.rrf_score,
                    rerank_score=None,
                    final_rank=rank,
                )
                for rank, item in enumerate(sliced, start=1)
            ]

        q_tokens = set(query.lower().split())
        scored: list[tuple[SearchResult, float]] = []
        for item in candidates:
            doc_tokens = set(item.chunk.content.lower().split())
            overlap = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
            scored.append((item, float(overlap)))

        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk.chunk_id))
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


@pytest.fixture
def make_embedder() -> Callable[[int], DeterministicTestEmbedder]:
    """Return a factory creating deterministic embedders of the requested dimension."""

    def _factory(dim: int = 8) -> DeterministicTestEmbedder:
        return DeterministicTestEmbedder(dim=dim)

    return _factory


@pytest.fixture
def make_reranker() -> Callable[[bool], KeywordOverlapReranker]:
    """Return a factory creating deterministic keyword-overlap reranker stubs."""

    def _factory(enabled: bool = True) -> KeywordOverlapReranker:
        return KeywordOverlapReranker(enabled=enabled)

    return _factory
