"""Base parser interface and shared chunking utilities for ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from tome.models import Chunk


def make_chunk_id(doc_path: str, index: int) -> str:
    """Build a deterministic chunk identifier from document path and chunk index."""
    return f"{doc_path}::{index}"


def is_binary_file(path: Path, sample_size: int = 8192) -> bool:
    """Return True if the file contains null bytes in its initial sample (binary heuristic)."""
    with path.open("rb") as handle:
        sample = handle.read(sample_size)
    return b"\x00" in sample


def split_lines_with_overlap(
    lines: list[str],
    start_line: int,
    max_chars: int,
    overlap_chars: int = 0,
) -> list[tuple[str, int, int]]:
    """Split a list of lines into chunks respecting line boundaries.

    Returns a list of ``(text, chunk_start_line, chunk_end_line)`` tuples using
    1-based inclusive line numbers. A single line longer than ``max_chars`` is
    kept intact to avoid corrupting syntax or tokens.
    """
    if not lines:
        return []
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must be >= 0")

    chunks: list[tuple[str, int, int]] = []
    n = len(lines)
    idx = 0

    while idx < n:
        end = idx
        current_len = 0

        while end < n:
            line = lines[end]
            added_len = len(line) + (1 if end > idx else 0)
            if end > idx and current_len + added_len > max_chars:
                break
            current_len += added_len
            end += 1

        raw_slice = lines[idx:end]
        if any(line.strip() for line in raw_slice):
            chunk_text = "\n".join(raw_slice).strip("\r\n")
            chunks.append((chunk_text, start_line + idx, start_line + end - 1))

        if end >= n:
            break

        if overlap_chars == 0:
            idx = end
        else:
            back_idx = end - 1
            acc = len(lines[back_idx])
            while back_idx > idx and acc < overlap_chars:
                back_idx -= 1
                acc += len(lines[back_idx]) + 1
            # Guarantee forward progress even when overlap covers the whole window.
            idx = back_idx if back_idx > idx else end

    return chunks


class BaseParser(ABC):
    """Abstract contract for format-specific document parsers."""

    supported_extensions: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, max_chunk_chars: int = 1500, chunk_overlap_chars: int = 200) -> None:
        if max_chunk_chars < 1:
            raise ValueError("max_chunk_chars must be >= 1")
        if chunk_overlap_chars < 0 or chunk_overlap_chars >= max_chunk_chars:
            raise ValueError("chunk_overlap_chars must be in [0, max_chunk_chars)")
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap_chars = chunk_overlap_chars

    def can_parse(self, path: Path) -> bool:
        """Return True if this parser handles the file's extension."""
        return path.suffix.lower() in self.supported_extensions

    @abstractmethod
    def parse(self, path: Path) -> list[Chunk]:
        """Parse a file on disk into structured Chunks."""
