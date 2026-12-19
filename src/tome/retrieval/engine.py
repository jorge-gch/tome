"""Hybrid retrieval orchestrator supporting BM25, Vector, Hybrid (RRF), and Hybrid+Rerank."""

from __future__ import annotations

import time
from enum import StrEnum

from tome.config import TomeConfig
from tome.models import DocType, SearchMetrics, SearchResult
from tome.retrieval.bm25 import BM25Retriever
from tome.retrieval.fusion import reciprocal_rank_fusion
from tome.retrieval.reranker import CrossEncoderReranker, RerankerProtocol
from tome.retrieval.vector import VectorRetriever
from tome.storage.database import HybridDatabase
from tome.storage.embedder import EmbedderProtocol


class SearchMode(StrEnum):
    """Selectable retrieval strategies for evaluation and interactive search."""

    BM25 = "bm25"
    VECTOR = "vector"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class HybridSearchEngine:
    """Orchestrate lexical, vector, RRF fusion, and cross-encoder reranking with latency metrics."""

    def __init__(
        self,
        db: HybridDatabase,
        embedder: EmbedderProtocol,
        config: TomeConfig | None = None,
        reranker: RerankerProtocol | None = None,
        bm25_weight: float | None = None,
        vector_weight: float | None = None,
    ) -> None:
        self.db = db
        self.config = config or TomeConfig()
        self.bm25 = BM25Retriever(db=db)
        self.vector = VectorRetriever(db=db, embedder=embedder)
        self.reranker: RerankerProtocol = (
            reranker
            if reranker is not None
            else CrossEncoderReranker(
                model_name=self.config.reranker_model,
                enabled=self.config.enable_rerank,
            )
        )
        self.bm25_weight = self.config.bm25_weight if bm25_weight is None else bm25_weight
        self.vector_weight = self.config.vector_weight if vector_weight is None else vector_weight

    def search(
        self,
        query: str,
        mode: SearchMode | str = SearchMode.HYBRID_RERANK,
        top_k: int | None = None,
        doc_type: DocType | None = None,
        path_prefix: str | None = None,
        tag: str | None = None,
    ) -> tuple[list[SearchResult], SearchMetrics]:
        """Run retrieval in the requested mode and return ranked results plus stage latencies."""
        resolved_mode = mode if isinstance(mode, SearchMode) else SearchMode(mode)
        limit = self.config.final_top_k if top_k is None else top_k

        total_start = time.perf_counter()
        bm25_ms = 0.0
        vector_ms = 0.0
        rrf_ms = 0.0
        rerank_ms = 0.0

        if not query.strip() or limit < 1:
            total_ms = (time.perf_counter() - total_start) * 1000.0
            return [], SearchMetrics(total_ms=total_ms)

        if resolved_mode is SearchMode.BM25:
            t0 = time.perf_counter()
            bm25_hits = self.bm25.search(
                query=query,
                top_k=limit,
                doc_type=doc_type,
                path_prefix=path_prefix,
                tag=tag,
            )
            bm25_ms = (time.perf_counter() - t0) * 1000.0
            results = [
                SearchResult(chunk=chunk, bm25_score=score, final_rank=rank)
                for rank, (chunk, score) in enumerate(bm25_hits, start=1)
            ]
        elif resolved_mode is SearchMode.VECTOR:
            t0 = time.perf_counter()
            vector_hits = self.vector.search(
                query=query,
                top_k=limit,
                doc_type=doc_type,
                path_prefix=path_prefix,
                tag=tag,
            )
            vector_ms = (time.perf_counter() - t0) * 1000.0
            results = [
                SearchResult(chunk=chunk, vector_score=score, final_rank=rank)
                for rank, (chunk, score) in enumerate(vector_hits, start=1)
            ]
        else:
            t0 = time.perf_counter()
            bm25_hits = self.bm25.search(
                query=query,
                top_k=max(self.config.bm25_top_k, limit),
                doc_type=doc_type,
                path_prefix=path_prefix,
                tag=tag,
            )
            bm25_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            vector_hits = self.vector.search(
                query=query,
                top_k=max(self.config.vector_top_k, limit),
                doc_type=doc_type,
                path_prefix=path_prefix,
                tag=tag,
            )
            vector_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            fusion_limit = (
                max(self.config.rerank_top_k, limit)
                if resolved_mode is SearchMode.HYBRID_RERANK
                else limit
            )
            results = reciprocal_rank_fusion(
                bm25_results=bm25_hits,
                vector_results=vector_hits,
                k=self.config.rrf_k,
                bm25_weight=self.bm25_weight,
                vector_weight=self.vector_weight,
                top_k=fusion_limit,
            )
            rrf_ms = (time.perf_counter() - t0) * 1000.0

            if resolved_mode is SearchMode.HYBRID_RERANK:
                t0 = time.perf_counter()
                results = self.reranker.rerank(query=query, candidates=results, top_k=limit)
                rerank_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - total_start) * 1000.0
        metrics = SearchMetrics(
            bm25_ms=bm25_ms,
            vector_ms=vector_ms,
            rrf_ms=rrf_ms,
            rerank_ms=rerank_ms,
            total_ms=total_ms,
        )
        return results, metrics
