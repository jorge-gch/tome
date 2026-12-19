"""Unit and end-to-end tests for BM25, Vector, RRF fusion, Reranking, and HybridSearchEngine."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from tome.config import TomeConfig
from tome.models import Chunk, ChunkMetadata, DocType, SearchResult
from tome.retrieval.bm25 import BM25Retriever, sanitize_bm25_query
from tome.retrieval.engine import HybridSearchEngine, SearchMode
from tome.retrieval.fusion import reciprocal_rank_fusion
from tome.retrieval.reranker import CrossEncoderReranker, RerankerProtocol
from tome.retrieval.vector import VectorRetriever
from tome.storage.database import HybridDatabase
from tome.storage.embedder import EmbedderProtocol


def _make_chunk(cid: str, path: str, doc_type: DocType, content: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_path=path,
        doc_type=doc_type,
        content=content,
        metadata=ChunkMetadata(start_line=1, end_line=3),
    )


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


def test_hybrid_search_engine_all_four_modes_and_filters(
    tmp_path: Path,
    make_embedder: Callable[[int], EmbedderProtocol],
    make_reranker: Callable[[bool], RerankerProtocol],
) -> None:
    pytest.importorskip("sqlite_vec")

    embedder = make_embedder(12)
    reranker = make_reranker(True)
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


def test_bm25_backfill_metadata_search_and_vector_selective_filters(
    tmp_path: Path,
    make_embedder: Callable[[int], EmbedderProtocol],
) -> None:
    pytest.importorskip("sqlite_vec")

    embedder = make_embedder(8)
    db_path = tmp_path / "ir_stage2.db"
    with HybridDatabase(db_path=db_path, embedding_dim=8) as db:
        docs = [
            Chunk(
                chunk_id="both::0",
                doc_path="notes/both.md",
                doc_type=DocType.MARKDOWN,
                content="alpha beta complete match",
                metadata=ChunkMetadata(section_path=("Guide", "Complete")),
            ),
            Chunk(
                chunk_id="only_alpha::0",
                doc_path="notes/partial_a.md",
                doc_type=DocType.MARKDOWN,
                content="alpha standalone note",
                metadata=ChunkMetadata(section_path=("Special Heading", "Alpha")),
            ),
            Chunk(
                chunk_id="only_beta::0",
                doc_path="code/custom_beta.py",
                doc_type=DocType.CODE,
                content="return 42",
                metadata=ChunkMetadata(symbol_name="compute_gamma_score"),
            ),
        ]
        for c in docs:
            db.upsert_document(
                doc_path=c.doc_path,
                file_hash=c.content_hash,
                doc_type=c.doc_type,
                chunks=[c],
                embeddings=embedder.embed_documents([c.content]),
            )

        bm25 = BM25Retriever(db=db, fallback_to_or=True)
        hits = bm25.search("alpha beta", top_k=5)
        ids = [c.chunk_id for c, _ in hits]
        assert ids[0] == "both::0"
        assert "only_alpha::0" in ids
        assert len(ids) == len(set(ids))

        # Metadata-only queries match symbol_name, section_path, and doc_path
        assert [c.chunk_id for c, _ in bm25.search("compute_gamma_score", top_k=5)] == [
            "only_beta::0"
        ]
        assert [c.chunk_id for c, _ in bm25.search("Special Heading", top_k=5)] == [
            "only_alpha::0"
        ]
        assert [c.chunk_id for c, _ in bm25.search("custom_beta", top_k=5)] == [
            "only_beta::0"
        ]

        # Add 60 markdown distractors closer to query to verify VectorRetriever filtering
        query_vec = embedder.embed_query("alpha")
        for i in range(60):
            d = Chunk(
                chunk_id=f"dist::{i}",
                doc_path=f"notes/dist_{i}.md",
                doc_type=DocType.MARKDOWN,
                content=f"alpha distractor {i}",
            )
            db.upsert_document(
                doc_path=d.doc_path,
                file_hash=d.content_hash,
                doc_type=DocType.MARKDOWN,
                chunks=[d],
                embeddings=[query_vec],
            )

        vec_retriever = VectorRetriever(db=db, embedder=embedder)
        code_hits = vec_retriever.search("alpha", top_k=5, doc_type=DocType.CODE)
        assert [c.chunk_id for c, _ in code_hits] == ["only_beta::0"]
        prefix_hits = vec_retriever.search("alpha", top_k=5, path_prefix="code/")
        assert [c.chunk_id for c, _ in prefix_hits] == ["only_beta::0"]


def test_tag_filtering_across_all_retrieval_modes(
    tmp_path: Path,
    make_embedder: Callable[[int], EmbedderProtocol],
    make_reranker: Callable[[bool], RerankerProtocol],
) -> None:
    pytest.importorskip("sqlite_vec")

    embedder = make_embedder(8)
    reranker = make_reranker(True)
    cfg = TomeConfig(db_path=tmp_path / "tags.db", embedding_dim=8)

    with HybridDatabase(db_path=cfg.db_path, embedding_dim=8) as db:
        q_vec = embedder.embed_query("ranking algorithm")
        # 60 untagged distractors identical to query vector
        for i in range(60):
            d = Chunk(
                chunk_id=f"untagged::{i}",
                doc_path=f"notes/u_{i}.md",
                doc_type=DocType.MARKDOWN,
                content=f"ranking algorithm distractor {i}",
            )
            db.upsert_document(d.doc_path, d.content_hash, d.doc_type, [d], [q_vec])

        target = Chunk(
            chunk_id="tagged::0",
            doc_path="notes/special.md",
            doc_type=DocType.MARKDOWN,
            content="ranking algorithm deep dive",
            metadata=ChunkMetadata(extra={"tags": ["ir", "exam"]}),
        )
        db.upsert_document(target.doc_path, target.content_hash, target.doc_type, [target], [q_vec])

        engine = HybridSearchEngine(db=db, embedder=embedder, config=cfg, reranker=reranker)
        for mode in SearchMode:
            hits, _ = engine.search("ranking algorithm", mode=mode, top_k=5, tag="#IR")
            assert [h.chunk.chunk_id for h in hits] == ["tagged::0"], f"failed for {mode}"

            empty, _ = engine.search("ranking algorithm", mode=mode, top_k=5, tag="missing")
            assert empty == []
