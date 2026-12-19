"""Unit tests for DirectoryWatcher incremental re-indexing."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from tome.storage.database import HybridDatabase
from tome.storage.embedder import EmbedderProtocol
from tome.storage.indexer import IncrementalIndexer, IndexStats
from tome.watch import DirectoryWatcher


def test_directory_watcher_detects_changes_and_stays_silent_when_idle(
    tmp_path: Path,
    make_embedder: Callable[[int], EmbedderProtocol],
) -> None:
    pytest.importorskip("sqlite_vec")

    corpus = tmp_path / "watched"
    corpus.mkdir()
    note = corpus / "note.md"
    note.write_text("# First\n\nInitial version.\n", encoding="utf-8")

    events: list[IndexStats] = []
    embedder = make_embedder(8)
    db_path = tmp_path / "watch.db"

    with HybridDatabase(db_path=db_path, embedding_dim=8) as db:
        indexer = IncrementalIndexer(db=db, embedder=embedder)
        watcher = DirectoryWatcher(
            root=corpus,
            indexer=indexer,
            interval_s=0.05,
            on_indexed=events.append,
        )

        # 1. Initial scan indexes note.md
        s1 = watcher.watch_once()
        assert s1.indexed_new == 1
        assert len(events) == 1

        # 2. Idle pass emits no event
        s2 = watcher.watch_once()
        assert s2.skipped_unchanged == 1
        assert len(events) == 1

        # 3. Modify note.md -> triggers reindex
        note.write_text("# First\n\nUpdated much longer version of the note.\n", encoding="utf-8")
        s3 = watcher.watch_once()
        assert s3.reindexed_modified == 1
        assert len(events) == 2

        # 4. Delete note.md -> triggers delete
        note.unlink()
        s4 = watcher.watch_once()
        assert s4.deleted == 1
        assert len(events) == 3

        # 5. Bounded polling run completes cleanly
        watcher.run(max_cycles=2)
        assert len(events) == 3
