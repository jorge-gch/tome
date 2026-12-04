"""Document ingestion, parsing, and chunking pipeline."""

from tome.ingestion.base import BaseParser, make_chunk_id, split_lines_with_overlap
from tome.ingestion.code_parser import CodeParser
from tome.ingestion.notes_parser import NotesParser
from tome.ingestion.pdf_parser import PdfParser, strip_repetitive_headers_footers
from tome.ingestion.scanner import (
    DEFAULT_IGNORED_DIRS,
    DEFAULT_SUPPORTED_EXTENSIONS,
    DirectoryScanner,
    ScannedFile,
    ScanResult,
    compute_file_sha256,
)

__all__ = [
    "BaseParser",
    "CodeParser",
    "DEFAULT_IGNORED_DIRS",
    "DEFAULT_SUPPORTED_EXTENSIONS",
    "DirectoryScanner",
    "NotesParser",
    "PdfParser",
    "ScanResult",
    "ScannedFile",
    "compute_file_sha256",
    "make_chunk_id",
    "split_lines_with_overlap",
    "strip_repetitive_headers_footers",
]
