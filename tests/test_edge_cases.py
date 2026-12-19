"""Edge-case regression tests for FTS5 symbols, problematic files, and filtered searches."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from tome.config import TomeConfig
from tome.models import Chunk, DocType
from tome.retrieval.engine import HybridSearchEngine, SearchMode
from tome.storage.database import HybridDatabase
from tome.storage.embedder import EmbedderProtocol
from tome.storage.indexer import IncrementalIndexer


def test_bm25_and_hybrid_survive_code_math_and_malformed_queries(
    tmp_path: Path,
    make_embedder: Callable[[int], EmbedderProtocol],
) -> None:
    db_path = tmp_path / "queries.db"
    embedder = make_embedder(8)
    cfg = TomeConfig(db_path=db_path, embedding_dim=8, enable_rerank=False)

    with HybridDatabase(db_path=db_path, embedding_dim=8) as db:
        engine = HybridSearchEngine(db=db, embedder=embedder, config=cfg)

        # Empty index must return [] across all modes without SQLite/vec0 errors
        for mode in SearchMode:
            results, metrics = engine.search("std::vector", mode=mode, top_k=10)
            assert results == []
            assert metrics.total_ms >= 0.0

        chunk = Chunk(
            chunk_id="cpp.md::0",
            doc_path="cpp.md",
            doc_type=DocType.MARKDOWN,
            content='std::vector<int> foo-bar() C++ a*b "quoted"',
        )
        db.upsert_document(
            doc_path="cpp.md",
            file_hash=chunk.content_hash,
            doc_type=DocType.MARKDOWN,
            chunks=[chunk],
            embeddings=embedder.embed_documents([chunk.content]),
        )

        tricky_queries = [
            "std::vector",
            "foo-bar()",
            "C++",
            "a*b",
            '"',
            '"""',
            'foo"bar',
            "",
            "   ",
            "AND",
            "OR",
            "NOT",
            "NEAR/3",
            "((()))",
            ":::---***",
            "KeyError: 'user-id'",
        ]
        for query in tricky_queries:
            for mode in SearchMode:
                res, _ = engine.search(query, mode=mode, top_k=10)
                assert isinstance(res, list)

        # Zero-result and fewer-than-top_k filtered searches
        res_zero, _ = engine.search(
            "vector", mode=SearchMode.HYBRID, top_k=10, doc_type=DocType.PDF
        )
        assert res_zero == []

        res_prefix_zero, _ = engine.search(
            "vector", mode=SearchMode.VECTOR, top_k=10, path_prefix="missing/"
        )
        assert res_prefix_zero == []

        res_fewer, _ = engine.search(
            "vector", mode=SearchMode.HYBRID_RERANK, top_k=25, path_prefix="cpp"
        )
        assert len(res_fewer) == 1


def test_indexer_handles_empty_dirs_zero_bytes_binary_and_scanned_pdfs(
    tmp_path: Path,
    make_embedder: Callable[[int], EmbedderProtocol],
) -> None:
    pymupdf = pytest.importorskip("pymupdf")

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()

    corpus = tmp_path / "tricky_corpus"
    corpus.mkdir()
    (corpus / "zero.md").write_text("", encoding="utf-8")
    (corpus / "zero.py").write_text("", encoding="utf-8")
    (corpus / "spaces.tex").write_text("   \n\t\n", encoding="utf-8")
    (corpus / "binary_fake.md").write_bytes(b"\x00\x01\xff\xfe\x80not text")
    (corpus / "binary_fake.py").write_bytes(b"\x00\x02\x03def fake(): pass")
    (corpus / "corrupt.pdf").write_bytes(b"not a valid pdf header\x00\xff")

    # Valid scanned-like PDF with 2 blank pages (no selectable text)
    scanned_pdf = corpus / "scanned.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    doc.save(scanned_pdf)
    doc.close()

    # One valid note to verify healthy files still index alongside bad ones
    (corpus / "valid.md").write_text("# Valid\n\nContenido útil indexable.\n", encoding="utf-8")

    db_path = tmp_path / "tricky.db"
    embedder = make_embedder(8)
    cfg = TomeConfig(db_path=db_path, embedding_dim=8)

    with HybridDatabase(db_path=db_path, embedding_dim=8) as db:
        indexer = IncrementalIndexer(db=db, embedder=embedder, config=cfg)

        # 1. Empty directory
        empty_stats = indexer.index_directory(empty_dir)
        assert empty_stats.indexed_new == 0
        assert empty_stats.failed_files == ()

        # 2. Corpus with problematic files
        stats = indexer.index_directory(corpus)
        assert [name for name, _ in stats.failed_files] == ["corrupt.pdf"]
        assert stats.indexed_new == 7  # all non-corrupt files recorded in documents
        assert stats.chunks_written == 1  # only valid.md produced a chunk; binary/empty produced 0
        assert db.count_chunks() == 1
        assert db.count_vectors() == 1
        db.check_fts_integrity()

        # 3. Re-running skips all unchanged valid/empty/binary/scanned files
        stats2 = indexer.index_directory(corpus)
        assert stats2.skipped_unchanged == 7
        assert [name for name, _ in stats2.failed_files] == ["corrupt.pdf"]


def test_scanner_and_indexer_survive_broken_symlink_and_unreadable_file(
    tmp_path: Path,
    make_embedder: Callable[[int], EmbedderProtocol],
) -> None:
    pytest.importorskip("sqlite_vec")

    corpus = tmp_path / "io_errors"
    corpus.mkdir()
    healthy = corpus / "healthy.md"
    healthy.write_text("# Healthy\n\nContenido accesible.\n", encoding="utf-8")

    db_path = tmp_path / "io_errors.db"
    embedder = make_embedder(8)
    cfg = TomeConfig(db_path=db_path, embedding_dim=8)

    with HybridDatabase(db_path=db_path, embedding_dim=8) as db:
        indexer = IncrementalIndexer(db=db, embedder=embedder, config=cfg)

        # First index healthy file (plus one file we'll make unreadable if non-root).
        secret = corpus / "secret.md"
        secret.write_text("# Secret\n\nContenido previo.\n", encoding="utf-8")
        initial = indexer.index_directory(corpus)
        assert initial.indexed_new == 2
        assert initial.failed_files == ()

        # Add a broken symlink with a supported extension.
        broken = corpus / "broken.md"
        broken.symlink_to(corpus / "does_not_exist.md")

        check_perms = os.name == "posix" and os.geteuid() != 0
        if check_perms:
            secret.chmod(0o000)

        try:
            stats = indexer.index_directory(corpus)
            failed_names = {name for name, _ in stats.failed_files}
            assert "broken.md" in failed_names
            assert stats.skipped_unchanged >= 1
            if check_perms:
                assert "secret.md" in failed_names
                # Transient permission error must not delete previously indexed secret.md.
                assert stats.deleted == 0
                assert db.count_documents() == 2
        finally:
            if check_perms:
                secret.chmod(0o600)
