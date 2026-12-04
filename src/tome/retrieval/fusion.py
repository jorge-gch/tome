"""Pure, deterministic Reciprocal Rank Fusion (RRF) for combining heterogeneous rankings."""

from __future__ import annotations

from collections.abc import Sequence

from tome.models import Chunk, SearchResult


def reciprocal_rank_fusion(
    bm25_results: Sequence[tuple[Chunk, float]],
    vector_results: Sequence[tuple[Chunk, float]],
    k: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    top_k: int | None = None,
) -> list[SearchResult]:
    """Fuse lexical (BM25) and dense (vector) ranked lists via weighted RRF.

    For each unique chunk ``d``:
        ``rrf(d) = bm25_weight / (k + rank_bm25(d)) + vector_weight / (k + rank_vec(d))``
    where ranks are 1-based and omitted terms contribute 0.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if bm25_weight < 0.0 or vector_weight < 0.0:
        raise ValueError("bm25_weight and vector_weight must be >= 0.0")
    if top_k is not None and top_k < 1:
        return []

    chunks_by_id: dict[str, Chunk] = {}
    bm25_scores: dict[str, float] = {}
    vector_scores: dict[str, float] = {}
    rrf_scores: dict[str, float] = {}

    for rank, (chunk, score) in enumerate(bm25_results, start=1):
        cid = chunk.chunk_id
        if cid in bm25_scores:
            continue
        chunks_by_id[cid] = chunk
        bm25_scores[cid] = float(score)
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (bm25_weight / (k + rank))

    for rank, (chunk, score) in enumerate(vector_results, start=1):
        cid = chunk.chunk_id
        if cid in vector_scores:
            continue
        chunks_by_id.setdefault(cid, chunk)
        vector_scores[cid] = float(score)
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (vector_weight / (k + rank))

    # Deterministic tie-breaking by chunk_id
    ordered_ids = sorted(rrf_scores.keys(), key=lambda cid: (-rrf_scores[cid], cid))
    if top_k is not None:
        ordered_ids = ordered_ids[:top_k]

    return [
        SearchResult(
            chunk=chunks_by_id[cid],
            bm25_score=bm25_scores.get(cid),
            vector_score=vector_scores.get(cid),
            rrf_score=rrf_scores[cid],
            rerank_score=None,
            final_rank=rank,
        )
        for rank, cid in enumerate(ordered_ids, start=1)
    ]
