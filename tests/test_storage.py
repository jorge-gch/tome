"""Integration tests for SQLite hybrid storage (FTS5 + sqlite-vec), embedder, and indexer."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.conftest import DeterministicTestEmbedder
from tome.ingestion.notes_parser import NotesParser
from tome.models import Chunk, ChunkMetadata, DocType
from tome.storage.database import SCHEMA_VERSION, HybridDatabase, serialize_f32
from tome.storage.embedder import FastEmbedder
from tome.storage.indexer import IncrementalIndexer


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


def test_hybrid_database_and_incremental_indexer_lifecycle(
    tmp_path: Path,
    make_embedder: Callable[[int], DeterministicTestEmbedder],
) -> None:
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
    embedder = make_embedder(8)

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


def test_multi_directory_sources_isolated_and_collision_safe(
    tmp_path: Path,
    make_embedder: Callable[[int], DeterministicTestEmbedder],
) -> None:
    pytest.importorskip("sqlite_vec")

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()

    (dir_a / "readme.md").write_text("# Alpha\n\nContenido exclusivo alfa.\n", encoding="utf-8")
    (dir_a / "a.md").write_text("# Nota A\n\nDocumento en carpeta A.\n", encoding="utf-8")
    (dir_b / "readme.md").write_text("# Beta\n\nContenido exclusivo beta.\n", encoding="utf-8")
    (dir_b / "b.md").write_text("# Nota B\n\nDocumento en carpeta B.\n", encoding="utf-8")

    db_path = tmp_path / "multi.db"
    embedder = make_embedder(8)

    with HybridDatabase(db_path=db_path, embedding_dim=8, embedding_model="test/model-a") as db:
        indexer = IncrementalIndexer(
            db=db,
            embedder=embedder,
            parsers=[NotesParser(max_chunk_chars=1000, chunk_overlap_chars=100)],
        )

        stats_a = indexer.index_directory(dir_a)
        assert stats_a.indexed_new == 2
        assert stats_a.deleted == 0

        stats_b = indexer.index_directory(dir_b)
        assert stats_b.indexed_new == 2
        assert stats_b.deleted == 0

        assert db.count_documents() == 4
        assert db.count_chunks() == 4
        assert db.count_vectors() == 4
        assert len(db.list_sources()) == 2
        assert len(db.search_bm25("alfa", top_k=5)) == 1
        assert len(db.search_bm25("beta", top_k=5)) == 1

        # Deleting b.md and reindexing dir_b must only affect dir_b.
        (dir_b / "b.md").unlink()
        stats_b2 = indexer.index_directory(dir_b)
        assert stats_b2.deleted == 1
        assert stats_b2.skipped_unchanged == 1

        assert db.count_documents() == 3
        assert db.count_chunks() == 3
        assert db.count_vectors() == 3
        assert len(db.search_bm25("alfa", top_k=5)) == 1
        assert len(db.search_bm25("beta", top_k=5)) == 1
        assert db.search_bm25("carpeta B", top_k=5) == []
        db.check_fts_integrity()


def test_migration_v1_to_v2_preserves_data_and_indices(
    tmp_path: Path,
    make_embedder: Callable[[int], DeterministicTestEmbedder],
) -> None:
    sqlite_vec = pytest.importorskip("sqlite_vec")

    db_path = tmp_path / "legacy_v1.db"
    embedder = make_embedder(4)
    content = "Apunte heredado sobre fusión recíproca en esquema v1."
    vec = embedder.embed_documents([content])[0]

    conn = sqlite3.connect(str(db_path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.executescript(
        """
        CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE documents (
            path TEXT PRIMARY KEY,
            file_hash TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chunk_id TEXT NOT NULL UNIQUE,
            doc_path TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            content TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            FOREIGN KEY (doc_path) REFERENCES documents(path) ON DELETE CASCADE
        );
        CREATE INDEX idx_chunks_doc_path ON chunks(doc_path);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            content,
            content='chunks',
            content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );
        CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
        END;
        CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, content)
            VALUES ('delete', old.id, old.content);
        END;
        CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, content)
            VALUES ('delete', old.id, old.content);
            INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
        END;
        CREATE VIRTUAL TABLE chunks_vec USING vec0(
            chunk_rowid INTEGER PRIMARY KEY,
            embedding float[4] distance_metric=cosine
        );
        """
    )
    conn.execute("INSERT INTO index_meta(key, value) VALUES ('embedding_dim', '4')")
    conn.execute(
        "INSERT INTO documents(path, file_hash, doc_type, updated_at) VALUES (?, ?, ?, ?)",
        ("legacy.md", "hash123", DocType.MARKDOWN.value, "2026-01-01T00:00:00+00:00"),
    )
    cur = conn.execute(
        """
        INSERT INTO chunks(chunk_id, doc_path, doc_type, content, metadata_json, content_hash)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            "legacy.md::0",
            "legacy.md",
            DocType.MARKDOWN.value,
            content,
            json.dumps({"start_line": 1, "end_line": 2}),
            "chash123",
        ),
    )
    rowid = cur.lastrowid
    conn.execute(
        "INSERT INTO chunks_vec(chunk_rowid, embedding) VALUES (?, ?)",
        (rowid, serialize_f32(vec)),
    )
    conn.execute("PRAGMA user_version = 1;")
    conn.commit()
    conn.close()

    with HybridDatabase(db_path=db_path, embedding_dim=4, embedding_model="test/migrated") as db:
        version = int(db.conn.execute("PRAGMA user_version;").fetchone()[0])
        assert version == SCHEMA_VERSION
        assert db.count_documents() == 1
        assert db.count_chunks() == 1
        assert db.count_vectors() == 1
        db.check_fts_integrity()

        bm25_hits = db.search_bm25("fusion reciproca", top_k=5)
        assert len(bm25_hits) == 1
        assert bm25_hits[0][0].doc_path == "legacy.md"

        vec_hits = db.search_vector(embedder.embed_query("esquema v1"), top_k=5)
        assert len(vec_hits) == 1
        assert vec_hits[0][0].doc_path == "legacy.md"

        filtered_hits = db.search_vector(
            embedder.embed_query("esquema v1"), top_k=5, doc_type=DocType.MARKDOWN
        )
        assert len(filtered_hits) == 1
        assert (
            db.search_vector(embedder.embed_query("esquema v1"), top_k=5, doc_type=DocType.CODE)
            == []
        )


def test_migration_v2_to_v3_backfills_fts_and_vec_metadata(
    tmp_path: Path,
    make_embedder: Callable[[int], DeterministicTestEmbedder],
) -> None:
    sqlite_vec = pytest.importorskip("sqlite_vec")

    db_path = tmp_path / "legacy_v2.db"
    embedder = make_embedder(4)
    content = "Implementación minimalista de fusión."
    vec = embedder.embed_documents([content])[0]

    conn = sqlite3.connect(str(db_path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.executescript(
        """
        CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE sources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            root_path TEXT NOT NULL UNIQUE,
            name TEXT UNIQUE,
            created_at TEXT NOT NULL
        );
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id INTEGER NOT NULL DEFAULT 0,
            path TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(source_id, path),
            FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
        );
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chunk_id TEXT NOT NULL UNIQUE,
            document_id INTEGER NOT NULL,
            doc_path TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            content TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            content,
            content='chunks',
            content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );
        CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
        END;
        CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, content)
            VALUES ('delete', old.id, old.content);
        END;
        CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, content)
            VALUES ('delete', old.id, old.content);
            INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
        END;
        CREATE VIRTUAL TABLE chunks_vec USING vec0(
            chunk_rowid INTEGER PRIMARY KEY,
            embedding float[4] distance_metric=cosine
        );
        """
    )
    conn.execute("INSERT INTO index_meta(key, value) VALUES ('embedding_dim', '4')")
    conn.execute(
        "INSERT INTO index_meta(key, value) VALUES ('embedding_model', 'test/v2-model')"
    )
    conn.execute(
        "INSERT INTO sources(id, root_path, name, created_at) VALUES (0, '', '__default__', 't')"
    )
    doc_cur = conn.execute(
        "INSERT INTO documents(source_id, path, file_hash, doc_type, updated_at) "
        "VALUES (0, 'algo/rrf_core.py', 'h1', 'code', '2026-01-01T00:00:00+00:00')"
    )
    chunk_cur = conn.execute(
        "INSERT INTO chunks(chunk_id, document_id, doc_path, doc_type, content, "
        "metadata_json, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "s0/algo/rrf_core.py::0",
            doc_cur.lastrowid,
            "algo/rrf_core.py",
            DocType.CODE.value,
            content,
            json.dumps(
                {
                    "symbol_name": "reciprocal_rank_kernel",
                    "section_path": ["Retrieval", "Fusion Stage"],
                }
            ),
            "ch1",
        ),
    )
    conn.execute(
        "INSERT INTO chunks_vec(chunk_rowid, embedding) VALUES (?, ?)",
        (chunk_cur.lastrowid, serialize_f32(vec)),
    )
    conn.execute("PRAGMA user_version = 2;")
    conn.commit()
    conn.close()

    with HybridDatabase(db_path=db_path, embedding_dim=4, embedding_model="test/v2-model") as db:
        assert int(db.conn.execute("PRAGMA user_version;").fetchone()[0]) == 3
        db.check_fts_integrity()
        assert db.count_vectors() == 1
        assert len(db.search_bm25("reciprocal_rank_kernel", top_k=5)) == 1
        assert len(db.search_bm25("Fusion Stage", top_k=5)) == 1
        assert len(db.search_bm25("rrf_core", top_k=5)) == 1
        assert len(db.search_vector(vec, top_k=5, doc_type=DocType.CODE)) == 1
        assert db.search_vector(vec, top_k=5, doc_type=DocType.MARKDOWN) == []


def test_multicolumn_fts_selective_vec_filters_and_zero_vector(tmp_path: Path) -> None:
    pytest.importorskip("sqlite_vec")

    db_path = tmp_path / "v3_filters.db"
    with HybridDatabase(db_path=db_path, embedding_dim=4, embedding_model="test/v3") as db:
        # 80 markdown distractors very close to query [1, 0, 0, 0]
        for i in range(80):
            c = Chunk(
                chunk_id=f"md::{i}",
                doc_path=f"notes/doc_{i}.md",
                doc_type=DocType.MARKDOWN,
                content=f"General note number {i}",
                metadata=ChunkMetadata(section_path=("Notes", f"Topic {i}")),
            )
            db.upsert_document(
                doc_path=c.doc_path,
                file_hash=c.content_hash,
                doc_type=DocType.MARKDOWN,
                chunks=[c],
                embeddings=[[0.99, 0.01, 0.0, 0.0]],
            )

        # 3 code targets further from query [1, 0, 0, 0] under rare/ prefix
        for i in range(3):
            c = Chunk(
                chunk_id=f"code::{i}",
                doc_path=f"rare/engine_{i}.py",
                doc_type=DocType.CODE,
                content="return x + 1",
                metadata=ChunkMetadata(
                    symbol_name=f"unique_symbol_{i}",
                    section_path=("Core Architecture", "Special Pipeline"),
                ),
            )
            db.upsert_document(
                doc_path=c.doc_path,
                file_hash=c.content_hash,
                doc_type=DocType.CODE,
                chunks=[c],
                embeddings=[[0.0, 1.0, 0.0, 0.0]],
            )

        # Multi-column FTS5 matches symbol_name, section_path, doc_path without content match
        assert len(db.search_bm25("unique_symbol_1", top_k=5)) == 1
        assert len(db.search_bm25("Special Pipeline", top_k=5)) == 3
        assert len(db.search_bm25("engine_2", top_k=5)) == 1

        # Native vec0 doc_type pre-filtering bypasses all 80 closer markdown distractors
        code_hits = db.search_vector([1.0, 0.0, 0.0, 0.0], top_k=3, doc_type=DocType.CODE)
        assert len(code_hits) == 3
        assert all(chunk.doc_type is DocType.CODE for chunk, _ in code_hits)

        # Adaptive over-fetching finds all 3 rare/ chunks behind 80 closer distractors
        rare_hits = db.search_vector([1.0, 0.0, 0.0, 0.0], top_k=3, path_prefix="rare/")
        assert len(rare_hits) == 3
        assert all(chunk.doc_path.startswith("rare/") for chunk, _ in rare_hits)

        # Zero-vector query must not raise TypeError on NULL cosine distance
        zero_hits = db.search_vector([0.0, 0.0, 0.0, 0.0], top_k=3)
        assert isinstance(zero_hits, list)
        assert all(isinstance(score, float) for _, score in zero_hits)


def test_indexer_global_batching_and_corrupt_file_isolation(
    tmp_path: Path,
    make_embedder: Callable[[int], DeterministicTestEmbedder],
) -> None:
    pytest.importorskip("sqlite_vec")
    pytest.importorskip("pymupdf")

    corpus = tmp_path / "batch_corpus"
    corpus.mkdir()
    for i in range(10):
        (corpus / f"note_{i}.md").write_text(
            f"# Note {i}\n\nCompact content for global batching test {i}.\n",
            encoding="utf-8",
        )
    (corpus / "corrupt.pdf").write_bytes(b"not a valid pdf")

    embedder = make_embedder(8)
    db_path = tmp_path / "batch.db"
    progress_events: list[tuple[int, int, str]] = []

    with HybridDatabase(db_path=db_path, embedding_dim=8) as db:
        indexer = IncrementalIndexer(db=db, embedder=embedder)
        stats = indexer.index_directory(
            corpus,
            on_progress=lambda c, t, f: progress_events.append((c, t, f)),
        )

        assert stats.indexed_new == 10
        assert len(stats.failed_files) == 1
        assert stats.failed_files[0][0] == "corrupt.pdf"
        # All 10 small files must be embedded in a single global batch call.
        assert embedder.doc_calls == 1
        assert len(progress_events) == 11
        assert progress_events[-1][0] == 11
        assert progress_events[-1][1] == 11
        assert db.count_documents() == 10
        assert db.count_chunks() == db.count_vectors()
        db.check_fts_integrity()


def test_database_list_documents_status_wal_and_check_integrity(tmp_path: Path) -> None:
    pytest.importorskip("sqlite_vec")

    db_path = tmp_path / "ops.db"
    with HybridDatabase(db_path=db_path, embedding_dim=4, embedding_model="test/ops") as db:
        src_id = db.register_source(tmp_path)
        c1 = Chunk(
            chunk_id="s1/code/a.py::0",
            doc_path="code/a.py",
            doc_type=DocType.CODE,
            content="def alpha(): return 1",
        )
        c2 = Chunk(
            chunk_id="s1/notes/b.md::0",
            doc_path="notes/b.md",
            doc_type=DocType.MARKDOWN,
            content="# Beta\n\nSome notes.",
        )
        db.upsert_document(
            c1.doc_path,
            c1.content_hash,
            c1.doc_type,
            [c1],
            [[1.0, 0.0, 0.0, 0.0]],
            source_id=src_id,
        )
        db.upsert_document(
            c2.doc_path,
            c2.content_hash,
            c2.doc_type,
            [c2],
            [[0.0, 1.0, 0.0, 0.0]],
            source_id=src_id,
        )

        # Simulate a WAL sidecar file to verify status includes its size.
        wal_path = db_path.with_name(f"{db_path.name}-wal")
        if not wal_path.exists():
            wal_path.write_bytes(b"0" * 1024)

        status = db.get_status()
        assert status.embedding_model == "test/ops"
        assert status.embedding_dim == 4
        assert status.sources_count == 1
        assert status.db_size_bytes >= db_path.stat().st_size

        all_docs = db.list_documents()
        assert [d["path"] for d in all_docs] == ["code/a.py", "notes/b.md"]
        assert all_docs[0]["chunk_count"] == 1
        assert all_docs[0]["source_root"] == tmp_path.resolve().as_posix()

        code_docs = db.list_documents(doc_type=DocType.CODE)
        assert [d["path"] for d in code_docs] == ["code/a.py"]
        prefix_docs = db.list_documents(path_prefix="notes/", limit=1)
        assert [d["path"] for d in prefix_docs] == ["notes/b.md"]

        assert db.check_integrity() == []

        # Deleting a vector without deleting its chunk triggers an integrity mismatch.
        db.conn.execute("DELETE FROM chunks_vec WHERE chunk_rowid = 1")
        db.conn.commit()
        issues = db.check_integrity()
        assert any("mismatch" in issue.lower() for issue in issues)


def test_embedding_model_and_dim_mismatch_and_posix_permissions(tmp_path: Path) -> None:
    pytest.importorskip("sqlite_vec")

    db_path = tmp_path / "secure" / "tome.db"
    with HybridDatabase(db_path=db_path, embedding_dim=8, embedding_model="model-alpha") as db:
        assert db.embedding_dim == 8

    if os.name == "posix":
        assert (db_path.stat().st_mode & 0o777) == 0o600
        assert (db_path.parent.stat().st_mode & 0o777) == 0o700

    with pytest.raises(ValueError, match="embedding_model"):
        with HybridDatabase(db_path=db_path, embedding_dim=8, embedding_model="model-beta"):
            pass

    with pytest.raises(ValueError, match="embedding_dim"):
        with HybridDatabase(db_path=db_path, embedding_dim=16, embedding_model="model-alpha"):
            pass
