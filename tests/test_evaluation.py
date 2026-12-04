"""Unit and integration tests for the IR evaluation suite and reproducible benchmark."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import pytest

from tome.config import TomeConfig
from tome.evaluation.benchmark import (
    DEFAULT_MODES,
    EvalQuery,
    ModeBenchmarkResult,
    compute_query_metrics,
    format_markdown_table,
    load_eval_queries,
    percentile,
    run_benchmark,
)
from tome.models import Chunk, ChunkMetadata, DocType, SearchResult
from tome.retrieval.engine import HybridSearchEngine, SearchMode
from tome.storage.database import HybridDatabase
from tome.storage.indexer import IncrementalIndexer

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS_DIR = REPO_ROOT / "examples" / "sample_corpus"
EVAL_QUERIES_PATH = REPO_ROOT / "examples" / "eval_queries.json"


class _BenchTestEmbedder:
    def __init__(self, dim: int = 16) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in text.lower().split():
            bucket = sum(ord(ch) for ch in token) % self._dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class _BenchTestReranker:
    @property
    def enabled(self) -> bool:
        return True

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        top_k: int | None = None,
    ) -> list[SearchResult]:
        q_tokens = set(query.lower().split())
        scored = []
        for item in candidates:
            doc_tokens = set(item.chunk.content.lower().split())
            score = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
            scored.append((item, float(score)))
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


def test_percentile_p50_and_p95() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(values, 50.0) == pytest.approx(30.0)
    assert percentile(values, 95.0) == pytest.approx(48.0)
    assert percentile([], 50.0) == 0.0
    assert percentile([7.5], 95.0) == pytest.approx(7.5)


def test_compute_query_metrics_recall_and_mrr() -> None:
    expected = EvalQuery(
        query="RRF formula",
        expected_doc="notes/rrf_and_reranking.tex",
        expected_section="Reciprocal Rank Fusion",
    )
    wrong = SearchResult(
        chunk=Chunk(
            chunk_id="other::0",
            doc_path="notes/other.md",
            doc_type=DocType.MARKDOWN,
            content="unrelated",
        ),
        final_rank=1,
    )
    right = SearchResult(
        chunk=Chunk(
            chunk_id="rrf::0",
            doc_path="notes/rrf_and_reranking.tex",
            doc_type=DocType.LATEX,
            content="RRF(d) formula",
            metadata=ChunkMetadata(section_path=("Fusión Híbrida", "Reciprocal Rank Fusion")),
        ),
        final_rank=4,
    )

    h3, h5, rr = compute_query_metrics([wrong, wrong, wrong, right], expected)
    assert h3 is False
    assert h5 is True
    assert rr == pytest.approx(0.25)

    assert compute_query_metrics([right], expected) == (True, True, 1.0)
    assert compute_query_metrics([wrong], expected) == (False, False, 0.0)


def test_eval_dataset_integrity_and_markdown_table() -> None:
    queries = load_eval_queries(EVAL_QUERIES_PATH)
    assert len(queries) >= 20

    categories = {q.category for q in queries}
    assert {"concept", "identifier", "formula"}.issubset(categories)

    for item in queries:
        assert (SAMPLE_CORPUS_DIR / item.expected_doc).is_file(), (
            f"Missing expected_doc in sample_corpus: {item.expected_doc}"
        )

    table = format_markdown_table(
        [
            ModeBenchmarkResult(
                mode=SearchMode.BM25,
                num_queries=20,
                recall_at_3=0.80,
                recall_at_5=0.90,
                mrr=0.75,
                latency_p50_ms=1.2,
                latency_p95_ms=2.8,
            )
        ]
    )
    assert (
        "| Estrategia | Recall@3 | Recall@5 | MRR | Latencia p50 (ms) | Latencia p95 (ms) |"
        in table
    )
    assert "| `bm25` | 0.800 | 0.900 | 0.750 | 1.2 | 2.8 |" in table


def test_run_benchmark_across_all_four_modes(tmp_path: Path) -> None:
    pytest.importorskip("sqlite_vec")
    pytest.importorskip("tree_sitter_language_pack")

    queries = load_eval_queries(EVAL_QUERIES_PATH)
    config = TomeConfig(
        db_path=tmp_path / "bench.db",
        embedding_dim=16,
        bm25_top_k=15,
        vector_top_k=15,
        rerank_top_k=10,
        final_top_k=5,
    )
    embedder = _BenchTestEmbedder(dim=16)
    reranker = _BenchTestReranker()

    with HybridDatabase(db_path=config.db_path, embedding_dim=16) as db:
        indexer = IncrementalIndexer(db=db, embedder=embedder, config=config)
        stats = indexer.index_directory(SAMPLE_CORPUS_DIR)
        assert stats.failed_files == ()
        assert stats.indexed_new == 6

        engine = HybridSearchEngine(
            db=db,
            embedder=embedder,
            config=config,
            reranker=reranker,
        )
        reports = run_benchmark(engine=engine, queries=queries, modes=DEFAULT_MODES, top_k=5)

    assert [r.mode for r in reports] == list(DEFAULT_MODES)
    for report in reports:
        assert report.num_queries == len(queries)
        assert 0.0 <= report.recall_at_3 <= report.recall_at_5 <= 1.0
        assert 0.0 <= report.mrr <= 1.0
        assert report.latency_p50_ms >= 0.0
        assert report.latency_p95_ms >= report.latency_p50_ms
