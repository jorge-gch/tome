"""Reference ranking and evaluation primitives for hybrid retrieval."""

from __future__ import annotations

import math
from collections.abc import Sequence


def compute_bm25_idf(doc_freq: int, total_docs: int) -> float:
    """Compute smoothed BM25 inverse document frequency."""
    return math.log(1.0 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def reciprocal_rank_fusion(ranks: Sequence[int], k: int = 60) -> float:
    """Aggregate 1-based ranks from multiple retrievers using RRF."""
    return sum(1.0 / (k + rank) for rank in ranks if rank >= 1)


def mean_reciprocal_rank(first_relevant_ranks: Sequence[int | None]) -> float:
    """Compute MRR given the 1-based rank of the first relevant hit per query."""
    if not first_relevant_ranks:
        return 0.0
    total = sum(1.0 / rank for rank in first_relevant_ranks if rank is not None and rank >= 1)
    return total / len(first_relevant_ranks)
