"""Incremental directory scanner with SHA-256 change detection."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "__pycache__",
    }
)

DEFAULT_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".ts",
        ".cpp",
        ".sql",
        ".md",
        ".tex",
        ".pdf",
    }
)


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
    ) -> None:
        self.ignored_dirs = ignored_dirs
        self.supported_extensions = frozenset(ext.lower() for ext in supported_extensions)

    def scan(
        self,
        root: Path,
        known_hashes: Mapping[str, str] | None = None,
    ) -> ScanResult:
        """Scan ``root`` and classify files against ``known_hashes`` (POSIX relative paths)."""
        root_resolved = root.resolve()
        if not root_resolved.is_dir():
            raise FileNotFoundError(f"Scan root does not exist or is not a directory: {root}")

        previous = known_hashes or {}
        discovered: dict[str, ScannedFile] = {}
        skipped_errors: list[tuple[str, str]] = []
        errored_rel_paths: set[str] = set()

        def on_walk_error(exc: OSError) -> None:
            raw_path = Path(exc.filename) if exc.filename else root_resolved
            try:
                rel = raw_path.relative_to(root_resolved).as_posix()
            except ValueError:
                rel = raw_path.as_posix()
            skipped_errors.append((rel, str(exc)))

        for current_dir, dirnames, filenames in os.walk(root_resolved, onerror=on_walk_error):
            # Prune ignored directories in place so os.walk never descends into them.
            dirnames[:] = sorted(d for d in dirnames if d not in self.ignored_dirs)
            current_path = Path(current_dir)

            for filename in sorted(filenames):
                file_path = current_path / filename
                if file_path.suffix.lower() not in self.supported_extensions:
                    continue
                rel_path = file_path.relative_to(root_resolved).as_posix()
                try:
                    if file_path.is_symlink() and not file_path.exists():
                        skipped_errors.append((rel_path, "Broken symbolic link"))
                        errored_rel_paths.add(rel_path)
                        continue
                    file_hash = compute_file_sha256(file_path)
                except OSError as exc:
                    skipped_errors.append((rel_path, str(exc)))
                    errored_rel_paths.add(rel_path)
                    continue
                discovered[rel_path] = ScannedFile(
                    path=file_path,
                    relative_path=rel_path,
                    sha256=file_hash,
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
