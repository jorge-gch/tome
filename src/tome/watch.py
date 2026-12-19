"""Incremental directory watcher using watchfiles (optional) or stat polling fallback."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from tome.storage.indexer import IncrementalIndexer, IndexStats


class DirectoryWatcher:
    """Watch a directory tree and trigger incremental re-indexing on changes."""

    def __init__(
        self,
        root: Path,
        indexer: IncrementalIndexer,
        interval_s: float = 1.0,
        on_indexed: Callable[[IndexStats], None] | None = None,
    ) -> None:
        if interval_s <= 0.0:
            raise ValueError("interval_s must be > 0.0")
        resolved = root.expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Watch root does not exist or is not a directory: {root}")
        self.root = resolved
        self.indexer = indexer
        self.interval_s = interval_s
        self.on_indexed = on_indexed

    def watch_once(self) -> IndexStats:
        """Run one incremental indexing pass and invoke ``on_indexed`` only if changes occurred."""
        stats = self.indexer.index_directory(self.root)
        has_activity = bool(
            stats.indexed_new
            or stats.reindexed_modified
            or stats.deleted
            or stats.failed_files
        )
        if has_activity and self.on_indexed is not None:
            self.on_indexed(stats)
        return stats

    def run(self, max_cycles: int | None = None) -> None:
        """Continuously watch ``root`` until Ctrl-C (or ``max_cycles`` polling iterations)."""
        try:
            self.watch_once()
            if max_cycles == 1:
                return

            if max_cycles is None:
                try:
                    import watchfiles
                except ImportError:
                    watchfiles = None
                if watchfiles is not None:
                    debounce_ms = max(100, int(self.interval_s * 1000))
                    for _changes in watchfiles.watch(self.root, debounce=debounce_ms):
                        self.watch_once()
                    return

            cycles = 1
            while max_cycles is None or cycles < max_cycles:
                time.sleep(self.interval_s)
                self.watch_once()
                cycles += 1
        except KeyboardInterrupt:
            return
