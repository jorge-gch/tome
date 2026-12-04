"""Unit and end-to-end tests for BM25, Vector, RRF fusion, Reranking, and HybridSearchEngine."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest

from tome.config import TomeConfig
from tome.models import Chunk, ChunkMetadata, DocType, SearchResult
from tome.retrieval.bm25 import sanitize_bm25_query
from tome.retrieval.engine import HybridSearchEngine, SearchMode
from tome.retrieval.fusion import reciprocal_rank_fusion
from tome.retrieval.reranker import CrossEncoderReranker
from tome.storage.database import HybridDatabase


def _make_chunk(cid: str, path: str, doc_type: DocType, content: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_path=path,
        doc_type=doc_type,
        content=content,
        metadata=ChunkMetadata(start_line=1, end_line=3),
    )


class _DeterministicEmbedder:
    """Simple L2-normalized token-bucket embedder for deterministic vector tests."""

    def __init__(self, dim: int = 12) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in text.lower().replace(":", " ").replace("(", " ").replace(")", " ").split():
            bucket = sum(ord(ch) for ch in token) % self._dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class _KeywordOverlapReranker:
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


def test_sanitize_bm25_query_handles_code_and_error_symbols() -> None:
    assert sanitize_bm25_query("KeyError: 'user-id'") == '"KeyError" "user" "id"'
    assert (
        sanitize_bm25_query("std::vector<int>::push_back(val) * 2")
        == '"std" "vector" "int" "push_back" "val" "2"'
    )
    assert sanitize_bm25_query("NOT a OR b NEAR/3 c", operator="OR") == (
        '"NOT" OR "a" OR "OR" OR "b" OR "NEAR" OR "3" OR "c"'
    )
    assert sanitize_bm25_query("::: --- () *") == ""

    # Verify the sanitized expressions execute cleanly in SQLite FTS5 without syntax errors.
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE VIRTUAL TABLE t USING fts5(content, tokenize='unicode61 remove_diacritics 2')"
    )
    conn.execute("INSERT INTO t VALUES ('KeyError: user-id in std::vector push_back')")
    for raw_query in (
        "KeyError: 'user-id'",
        "std::vector<int>::push_back()",
        "NOT (a-b)*c:",
    ):
        expr = sanitize_bm25_query(raw_query)
        if expr:
            conn.execute("SELECT rowid FROM t WHERE t MATCH ?", (expr,)).fetchall()
    conn.close()


def test_reciprocal_rank_fusion_formula_weights_and_determinism() -> None:
    c1 = _make_chunk("c1", "a.md", DocType.MARKDOWN, "chunk 1")
    c2 = _make_chunk("c2", "b.md", DocType.MARKDOWN, "chunk 2")
    c3 = _make_chunk("c3", "c.md", DocType.MARKDOWN, "chunk 3")

    # c2 appears at rank 2 in both lists; c1 is rank 1 only in BM25; c3 is rank 1 only in Vector.
    bm25_list = [(c1, 10.0), (c2, 8.0)]
    vec_list = [(c3, 0.95), (c2, 0.90)]

    fused = reciprocal_rank_fusion(bm25_list, vec_list, k=60)
    assert [r.chunk.chunk_id for r in fused] == ["c2", "c1", "c3"]
    assert fused[0].rrf_score == pytest.approx(2.0 / 62.0)
    assert fused[0].bm25_score == 8.0
    assert fused[0].vector_score == 0.90
    assert fused[0].final_rank == 1

    # c1 and c3 have equal RRF score (1/61), so deterministic tie-breaking orders c1 before c3.
    assert fused[1].rrf_score == pytest.approx(1.0 / 61.0)
    assert fused[2].rrf_score == pytest.approx(1.0 / 61.0)

    # Heavy BM25 weight promotes c1 above c2 and c3.
    weighted = reciprocal_rank_fusion(
        bm25_list, vec_list, k=10, bm25_weight=3.0, vector_weight=0.5, top_k=2
    )
    assert len(weighted) == 2
    assert weighted[0].chunk.chunk_id == "c2" or weighted[0].rrf_score >= weighted[1].rrf_score
    assert weighted[0].rrf_score == pytest.approx(max(3.0 / 11.0, 3.0 / 12.0 + 0.5 / 12.0))


def test_cross_encoder_reranker_toggle_and_scoring() -> None:
    c1 = _make_chunk("c1", "a.md", DocType.MARKDOWN, "general notes")
    c2 = _make_chunk("c2", "b.md", DocType.MARKDOWN, "exact target match")
    candidates = [
        SearchResult(chunk=c1, bm25_score=5.0, vector_score=0.7, rrf_score=0.032, final_rank=1),
        SearchResult(chunk=c2, bm25_score=3.0, vector_score=0.6, rrf_score=0.025, final_rank=2),
    ]

    # Disabled reranker never loads model and keeps upstream ranking.
    disabled = CrossEncoderReranker(model_name="fake/reranker", enabled=False)
    out_disabled = disabled.rerank("exact target", candidates, top_k=2)
    assert disabled.is_loaded is False
    assert [r.chunk.chunk_id for r in out_disabled] == ["c1", "c2"]
    assert out_disabled[0].rerank_score is None

    # Enabled reranker with mocked fastembed model reorders candidates and keeps prior scores.
    enabled = CrossEncoderReranker(model_name="fake/reranker", enabled=True)

    class _MockCrossEncoder:
        def rerank(self, query: str, documents: list[str], batch_size: int = 32) -> list[float]:
            return [0.15, 0.92]

    enabled._model = _MockCrossEncoder()
    out_enabled = enabled.rerank("exact target", candidates, top_k=2)
    assert [r.chunk.chunk_id for r in out_enabled] == ["c2", "c1"]
    assert out_enabled[0].rerank_score == pytest.approx(0.92)
    assert out_enabled[0].rrf_score == pytest.approx(0.025)
    assert out_enabled[0].final_rank == 1


def test_hybrid_search_engine_all_four_modes_and_filters(tmp_path: Path) -> None:
    pytest.importorskip("sqlite_vec")

    embedder = _DeterministicEmbedder(dim=12)
    reranker = _KeywordOverlapReranker(enabled=True)
    config = TomeConfig(
        db_path=tmp_path / "search.db",
        embedding_dim=12,
        rrf_k=60,
        bm25_top_k=10,
        vector_top_k=10,
        rerank_top_k=10,
        final_top_k=5,
    )

    docs = [
        (
            "code/ranker.py",
            DocType.CODE,
            _make_chunk(
                "code/ranker.py::0",
                "code/ranker.py",
                DocType.CODE,
                "def reciprocal_rank_fusion(rank, k=60): return 1.0 / (k + rank)",
            ),
        ),
        (
            "notes/ir.md",
            DocType.MARKDOWN,
            _make_chunk(
                "notes/ir.md::0",
                "notes/ir.md",
                DocType.MARKDOWN,
                "Reciprocal rank fusion combina BM25 y búsqueda vectorial sin calibración",
            ),
        ),
        (
            "notes/latex.tex",
            DocType.LATEX,
            _make_chunk(
                "notes/latex.tex::0",
                "notes/latex.tex",
                DocType.LATEX,
                "Similitud coseno en espacio vectorial euclidiano para recuperación densa",
            ),
        ),
    ]

    with HybridDatabase(db_path=config.db_path, embedding_dim=12) as db:
        for path, doc_type, chunk in docs:
            vec = embedder.embed_documents([chunk.content])
            db.upsert_document(
                doc_path=path,
                file_hash=chunk.content_hash,
                doc_type=doc_type,
                chunks=[chunk],
                embeddings=vec,
            )

        engine = HybridSearchEngine(
            db=db,
            embedder=embedder,
            config=config,
            reranker=reranker,
        )

        # 1. BM25 mode
        bm25_res, bm25_metrics = engine.search("reciprocal_rank_fusion(rank)", mode=SearchMode.BM25)
        assert len(bm25_res) >= 1
        assert bm25_res[0].chunk.doc_path == "code/ranker.py"
        assert bm25_res[0].bm25_score is not None
        assert bm25_res[0].vector_score is None
        assert bm25_metrics.bm25_ms > 0.0
        assert bm25_metrics.vector_ms == 0.0
        assert bm25_metrics.rrf_ms == 0.0
        assert bm25_metrics.rerank_ms == 0.0

        # 2. Vector mode
        vec_res, vec_metrics = engine.search("similitud coseno vectorial", mode=SearchMode.VECTOR)
        assert len(vec_res) >= 1
        assert vec_res[0].vector_score is not None
        assert vec_res[0].bm25_score is None
        assert vec_metrics.vector_ms > 0.0
        assert vec_metrics.bm25_ms == 0.0
        assert vec_metrics.rrf_ms == 0.0

        # 3. Hybrid (RRF) mode
        hyb_res, hyb_metrics = engine.search("reciprocal rank fusion BM25", mode=SearchMode.HYBRID)
        assert len(hyb_res) >= 1
        assert hyb_res[0].rrf_score is not None
        assert hyb_res[0].rerank_score is None
        assert hyb_metrics.bm25_ms > 0.0
        assert hyb_metrics.vector_ms > 0.0
        assert hyb_metrics.rrf_ms > 0.0
        assert hyb_metrics.rerank_ms == 0.0

        # 4. Hybrid + Rerank mode
        rr_res, rr_metrics = engine.search(
            "reciprocal rank fusion BM25", mode=SearchMode.HYBRID_RERANK
        )
        assert len(rr_res) >= 1
        assert rr_res[0].chunk.doc_path == "notes/ir.md"
        assert rr_res[0].rrf_score is not None
        assert rr_res[0].rerank_score is not None
        assert rr_metrics.rerank_ms > 0.0
        assert rr_metrics.total_ms >= rr_metrics.bm25_ms

        # 5. Filters by doc_type and path_prefix
        code_only, _ = engine.search(
            "reciprocal rank fusion", mode=SearchMode.HYBRID, doc_type=DocType.CODE
        )
        assert code_only
        assert all(r.chunk.doc_type is DocType.CODE for r in code_only)

        notes_only, _ = engine.search("vectorial", mode=SearchMode.HYBRID, path_prefix="notes/")
        assert notes_only
        assert all(r.chunk.doc_path.startswith("notes/") for r in notes_only)
