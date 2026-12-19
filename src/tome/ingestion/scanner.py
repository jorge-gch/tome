"""Incremental directory scanner with SHA-256 change detection."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tome.formats import SUPPORTED_EXTENSIONS
from tome.ingestion.ignore import IGNORE_FILENAMES, IgnoreMatcher

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "dist",
        "build",
        ".next",
        "target",
        ".tome",
    }
)

DEFAULT_SUPPORTED_EXTENSIONS: frozenset[str] = SUPPORTED_EXTENSIONS


def compute_file_sha256(path: Path, buffer_size: int = 65_536) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(buffer_size):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class ScannedFile:
    """Metadata for a discovered file on disk."""

    path: Path
    relative_path: str
    sha256: str
    mtime_ns: int | None = None
    size_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Diff between current filesystem state and previously indexed file hashes."""

    new_files: tuple[ScannedFile, ...]
    modified_files: tuple[ScannedFile, ...]
    deleted_paths: tuple[str, ...]
    unchanged_paths: tuple[str, ...]
    skipped_errors: tuple[tuple[str, str], ...] = ()


class DirectoryScanner:
    """Recursively scan a directory and detect new, modified, or deleted files."""

    def __init__(
        self,
        ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
        supported_extensions: frozenset[str] = DEFAULT_SUPPORTED_EXTENSIONS,
        respect_gitignore: bool = True,
    ) -> None:
        self.ignored_dirs = ignored_dirs
        self.supported_extensions = frozenset(ext.lower() for ext in supported_extensions)
        self.respect_gitignore = respect_gitignore

    def scan(
        self,
        root: Path,
        known_hashes: Mapping[str, str] | None = None,
        known_stats: Mapping[str, tuple[str, int | None, int | None]] | None = None,
        verify_hashes: bool = False,
    ) -> ScanResult:
        """Scan ``root`` and classify files against known hashes or ``(hash, mtime_ns, size)``."""
        root_resolved = root.resolve()
        if not root_resolved.is_dir():
            raise FileNotFoundError(f"Scan root does not exist or is not a directory: {root}")

        if known_stats is not None:
            previous: dict[str, str] = {path: entry[0] for path, entry in known_stats.items()}
        else:
            previous = dict(known_hashes or {})

        discovered: dict[str, ScannedFile] = {}
        skipped_errors: list[tuple[str, str]] = []
        errored_rel_paths: set[str] = set()
        ignore_matcher = IgnoreMatcher() if self.respect_gitignore else None

        def on_walk_error(exc: OSError) -> None:
            raw_path = Path(exc.filename) if exc.filename else root_resolved
            try:
                rel = raw_path.relative_to(root_resolved).as_posix()
            except ValueError:
                rel = raw_path.as_posix()
            skipped_errors.append((rel, str(exc)))

        for current_dir, dirnames, filenames in os.walk(root_resolved, onerror=on_walk_error):
            current_path = Path(current_dir)
            dir_rel = (
                ""
                if current_path == root_resolved
                else current_path.relative_to(root_resolved).as_posix()
            )

            if ignore_matcher is not None:
                for ignore_name in IGNORE_FILENAMES:
                    ignore_file = current_path / ignore_name
                    if ignore_file.is_file():
                        ignore_matcher.add_file(ignore_file, base_rel=dir_rel)

            # Prune ignored directories in place so os.walk never descends into them.
            kept_dirs: list[str] = []
            for dirname in sorted(dirnames):
                if dirname in self.ignored_dirs:
                    continue
                if ignore_matcher is not None:
                    child_rel = f"{dir_rel}/{dirname}" if dir_rel else dirname
                    if ignore_matcher.is_ignored(child_rel, is_dir=True):
                        continue
                kept_dirs.append(dirname)
            dirnames[:] = kept_dirs

            for filename in sorted(filenames):
                file_path = current_path / filename
                if file_path.suffix.lower() not in self.supported_extensions:
                    continue
                rel_path = file_path.relative_to(root_resolved).as_posix()
                if ignore_matcher is not None and ignore_matcher.is_ignored(rel_path, is_dir=False):
                    continue
                try:
                    if file_path.is_symlink() and not file_path.exists():
                        skipped_errors.append((rel_path, "Broken symbolic link"))
                        errored_rel_paths.add(rel_path)
                        continue
                    st = file_path.stat()
                    file_hash: str | None = None
                    if known_stats is not None and not verify_hashes:
                        stat_entry = known_stats.get(rel_path)
                        if stat_entry is not None:
                            prev_hash, prev_mtime, prev_size = stat_entry
                            if (
                                prev_mtime is not None
                                and prev_size is not None
                                and st.st_mtime_ns == prev_mtime
                                and st.st_size == prev_size
                                and os.access(file_path, os.R_OK)
                            ):
                                file_hash = prev_hash
                    if file_hash is None:
                        file_hash = compute_file_sha256(file_path)
                except OSError as exc:
                    skipped_errors.append((rel_path, str(exc)))
                    errored_rel_paths.add(rel_path)
                    continue
                discovered[rel_path] = ScannedFile(
                    path=file_path,
                    relative_path=rel_path,
                    sha256=file_hash,
                    mtime_ns=st.st_mtime_ns,
                    size_bytes=st.st_size,
                )

        new_files: list[ScannedFile] = []
        modified_files: list[ScannedFile] = []
        unchanged_paths: list[str] = []

        for rel_path in sorted(discovered):
            entry = discovered[rel_path]
            prev_hash = previous.get(rel_path)
            if prev_hash is None:
                new_files.append(entry)
            elif prev_hash != entry.sha256:
                modified_files.append(entry)
            else:
                unchanged_paths.append(rel_path)

        deleted_paths = sorted(
            path for path in previous if path not in discovered and path not in errored_rel_paths
        )

        return ScanResult(
            new_files=tuple(new_files),
            modified_files=tuple(modified_files),
            deleted_paths=tuple(deleted_paths),
            unchanged_paths=tuple(unchanged_paths),
            skipped_errors=tuple(skipped_errors),
        )
