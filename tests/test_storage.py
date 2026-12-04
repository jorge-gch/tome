"""Integration tests for SQLite hybrid storage (FTS5 + sqlite-vec), embedder, and indexer."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import pytest

from tome.ingestion.notes_parser import NotesParser
from tome.storage.database import HybridDatabase
from tome.storage.embedder import FastEmbedder
from tome.storage.indexer import IncrementalIndexer


class DeterministicTestEmbedder:
    """Fast, deterministic L2-normalized embedder for integration tests (no model download)."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim
        self.doc_calls: int = 0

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
        self.doc_calls += 1
        return [self._encode(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


def test_fast_embedder_lazy_loading_and_batching() -> None:
    embedder = FastEmbedder(model_name="fake/model", dimension=4, batch_size=2)
    assert embedder.is_loaded is False

    batches_seen: list[list[str]] = []

    class _MockModel:
        def passage_embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
            batches_seen.append(list(texts))
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def query_embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    embedder._model = _MockModel()
    assert embedder.is_loaded is True

    vecs = embedder.embed_documents(["a", "b", "c", "d", "e"])
    assert len(vecs) == 5
    assert batches_seen == [["a", "b"], ["c", "d"], ["e"]]
    assert embedder.embed_query("consulta") == [0.5, 0.5, 0.5, 0.5]


def test_hybrid_database_and_incremental_indexer_lifecycle(tmp_path: Path) -> None:
    pytest.importorskip("sqlite_vec")

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    note_ir = corpus_dir / "ir.md"
    note_sql = corpus_dir / "sqlite.md"

    note_ir.write_text(
        "# Recuperación de Información\n\nBM25 usa frecuencia de término y normalización.\n",
        encoding="utf-8",
    )
    note_sql.write_text(
        "# SQLite FTS5\n\nÍndice invertido embebido con tokenizador unicode61.\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "tome.db"
    embedder = DeterministicTestEmbedder(dim=8)

    with HybridDatabase(db_path=db_path, embedding_dim=8) as db:
        indexer = IncrementalIndexer(
            db=db,
            embedder=embedder,
            parsers=[NotesParser(max_chunk_chars=1000, chunk_overlap_chars=100)],
        )

        # 1. Initial indexing
        stats1 = indexer.index_directory(corpus_dir)
        assert stats1.indexed_new == 2
        assert stats1.reindexed_modified == 0
        assert stats1.deleted == 0
        assert stats1.skipped_unchanged == 0
        assert stats1.failed_files == ()
        assert db.count_documents() == 2
        assert db.count_chunks() == stats1.chunks_written
        assert db.count_vectors() == db.count_chunks()
        db.check_fts_integrity()

        # 2. Basic lexical BM25 search (handles Spanish diacritics via unicode61)
        bm25_hits = db.search_bm25("recuperacion BM25", top_k=5)
        assert len(bm25_hits) == 1
        assert bm25_hits[0][0].doc_path == "ir.md"
        assert bm25_hits[0][1] > 0.0

        # 3. Basic vector KNN search via sqlite-vec
        query_vec = embedder.embed_query("SQLite FTS5 unicode61")
        vec_hits = db.search_vector(query_vec, top_k=2)
        assert len(vec_hits) == 2
        assert vec_hits[0][0].doc_path == "sqlite.md"

        # 4. Second run without file changes must skip everything and avoid re-embedding
        embedder.doc_calls = 0
        stats2 = indexer.index_directory(corpus_dir)
        assert stats2.indexed_new == 0
        assert stats2.reindexed_modified == 0
        assert stats2.deleted == 0
        assert stats2.skipped_unchanged == 2
        assert embedder.doc_calls == 0

        # 5. Modify ir.md -> atomic reindex without duplicates or stale FTS/vec rows
        note_ir.write_text(
            "# Fusión Híbrida\n\nReciprocal Rank Fusion combina rankings heterogéneos.\n",
            encoding="utf-8",
        )
        stats3 = indexer.index_directory(corpus_dir)
        assert stats3.indexed_new == 0
        assert stats3.reindexed_modified == 1
        assert stats3.skipped_unchanged == 1
        assert db.count_documents() == 2
        assert db.count_chunks() == db.count_vectors()
        db.check_fts_integrity()

        assert db.search_bm25("BM25", top_k=5) == []
        rrf_hits = db.search_bm25("Reciprocal Rank Fusion", top_k=5)
        assert len(rrf_hits) == 1
        assert rrf_hits[0][0].doc_path == "ir.md"

        # 6. Delete sqlite.md from disk -> clean removal from documents, chunks, FTS5, and vec
        note_sql.unlink()
        stats4 = indexer.index_directory(corpus_dir)
        assert stats4.deleted == 1
        assert stats4.skipped_unchanged == 1
        assert db.count_documents() == 1
        assert db.count_chunks() == 1
        assert db.count_vectors() == 1
        db.check_fts_integrity()

        assert db.search_bm25("unicode61", top_k=5) == []
