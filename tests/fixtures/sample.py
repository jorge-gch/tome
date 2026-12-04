"""Sample Python module fixture for AST-based code chunking."""

from __future__ import annotations


def bm25_idf(doc_freq: int, total_docs: int) -> float:
    """Compute smoothed BM25 inverse document frequency."""
    import math

    return math.log(1.0 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))


class HybridRanker:
    """Small ranker class used to verify class/method extraction."""

    def __init__(self, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k

    def score_rank(self, rank: int) -> float:
        return 1.0 / (self.rrf_k + rank)
