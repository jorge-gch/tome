"""PDF parser built on PyMuPDF (fitz) with page preservation and header/footer deduplication."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import ClassVar

from tome.ingestion.base import BaseParser, make_chunk_id, split_lines_with_overlap
from tome.models import Chunk, ChunkMetadata, DocType

_DIGITS_RE = re.compile(r"\d+")
_WS_RE = re.compile(r"\s+")


def _normalize_margin_line(line: str) -> str:
    """Normalize a header/footer candidate so page numbers match across pages."""
    without_digits = _DIGITS_RE.sub("#", line.strip())
    return _WS_RE.sub(" ", without_digits).lower()


def strip_repetitive_headers_footers(
    pages: list[str],
    margin_lines: int = 2,
    min_pages: int = 3,
    min_ratio: float = 0.5,
) -> list[str]:
    """Remove repetitive running headers and footers detected across multiple pages."""
    num_pages = len(pages)
    if num_pages < min_pages:
        return [page.strip() for page in pages]

    page_lines: list[list[str]] = [
        [line.strip() for line in page.splitlines() if line.strip()] for page in pages
    ]

    header_counts: Counter[str] = Counter()
    footer_counts: Counter[str] = Counter()

    for lines in page_lines:
        effective_margin = min(margin_lines, max(0, (len(lines) - 1) // 2))
        if effective_margin == 0:
            continue
        top_seen = {_normalize_margin_line(line) for line in lines[:effective_margin]}
        bottom_seen = {_normalize_margin_line(line) for line in lines[-effective_margin:]}
        header_counts.update(top_seen)
        footer_counts.update(bottom_seen)

    threshold = max(min_pages, math.ceil(num_pages * min_ratio))
    repetitive_headers = {key for key, count in header_counts.items() if count >= threshold}
    repetitive_footers = {key for key, count in footer_counts.items() if count >= threshold}

    cleaned_pages: list[str] = []
    for lines in page_lines:
        if not lines:
            cleaned_pages.append("")
            continue

        effective_margin = min(margin_lines, max(0, (len(lines) - 1) // 2))
        start_idx = 0
        while (
            start_idx < effective_margin
            and _normalize_margin_line(lines[start_idx]) in repetitive_headers
        ):
            start_idx += 1

        end_idx = len(lines)
        limit_bottom = max(start_idx, len(lines) - effective_margin)
        while (
            end_idx > limit_bottom
            and _normalize_margin_line(lines[end_idx - 1]) in repetitive_footers
        ):
            end_idx -= 1

        cleaned_pages.append("\n".join(lines[start_idx:end_idx]).strip())

    return cleaned_pages


class PdfParser(BaseParser):
    """Extract per-page chunks from PDF documents while filtering running headers/footers."""

    supported_extensions: ClassVar[frozenset[str]] = frozenset({".pdf"})

    def parse(self, path: Path) -> list[Chunk]:
        """Parse a PDF file on disk into page-attributed chunks."""
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported PDF extension: {path.suffix!r}")

        try:
            import pymupdf
        except ImportError as exc:
            raise RuntimeError(
                "pymupdf is required for PdfParser. "
                "Install project dependencies with `pip install -e .`."
            ) from exc

        raw_pages: list[str] = []
        with pymupdf.open(path) as document:
            for page in document:
                raw_pages.append(page.get_text("text"))

        return self.parse_pages(raw_pages=raw_pages, doc_path=path.as_posix())

    def parse_pages(self, raw_pages: list[str], doc_path: str) -> list[Chunk]:
        """Convert extracted page texts into cleaned, size-bounded chunks."""
        cleaned_pages = strip_repetitive_headers_footers(raw_pages)
        chunks: list[Chunk] = []
        chunk_idx = 0

        for page_num, page_text in enumerate(cleaned_pages, start=1):
            if not page_text:
                continue

            if len(page_text) <= self.max_chunk_chars:
                chunks.append(
                    Chunk(
                        chunk_id=make_chunk_id(doc_path, chunk_idx),
                        doc_path=doc_path,
                        doc_type=DocType.PDF,
                        content=page_text,
                        metadata=ChunkMetadata(page=page_num),
                    )
                )
                chunk_idx += 1
            else:
                parts = split_lines_with_overlap(
                    lines=page_text.splitlines(),
                    start_line=1,
                    max_chars=self.max_chunk_chars,
                    overlap_chars=self.chunk_overlap_chars,
                )
                for part_idx, (part_text, _, _) in enumerate(parts):
                    chunks.append(
                        Chunk(
                            chunk_id=make_chunk_id(doc_path, chunk_idx),
                            doc_path=doc_path,
                            doc_type=DocType.PDF,
                            content=part_text,
                            metadata=ChunkMetadata(
                                page=page_num,
                                extra={"part": part_idx},
                            ),
                        )
                    )
                    chunk_idx += 1

        return chunks
