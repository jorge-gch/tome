"""Incremental indexing orchestrator connecting scanner, parsers, embedder, and SQLite."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from tome.config import TomeConfig
from tome.formats import EXTENSION_TO_DOCTYPE
from tome.ingestion.base import BaseParser, make_chunk_id
from tome.ingestion.code_parser import CodeParser
from tome.ingestion.notes_parser import NotesParser
from tome.ingestion.pdf_parser import PdfParser
from tome.ingestion.scanner import DirectoryScanner, ScannedFile
from tome.models import Chunk, ChunkMetadata, DocType
from tome.storage.database import HybridDatabase
from tome.storage.embedder import EmbedderProtocol


@dataclass(frozen=True, slots=True)
class IndexStats:
    """Summary of work performed during an incremental indexing run."""

    indexed_new: int = 0
    reindexed_modified: int = 0
    deleted: int = 0
    skipped_unchanged: int = 0
    chunks_written: int = 0
    failed_files: tuple[tuple[str, str], ...] = ()


class IncrementalIndexer:
    """Synchronize a directory tree into HybridDatabase using SHA-256 change detection."""

    def __init__(
        self,
        db: HybridDatabase,
        embedder: EmbedderProtocol,
        config: TomeConfig | None = None,
        parsers: Sequence[BaseParser] | None = None,
        scanner: DirectoryScanner | None = None,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.config = config or TomeConfig()

        if parsers is None:
            self.parsers: tuple[BaseParser, ...] = (
                CodeParser(
                    max_chunk_chars=self.config.max_chunk_chars,
                    chunk_overlap_chars=self.config.chunk_overlap_chars,
                ),
                NotesParser(
                    max_chunk_chars=self.config.max_chunk_chars,
                    chunk_overlap_chars=self.config.chunk_overlap_chars,
                ),
                PdfParser(
                    max_chunk_chars=self.config.max_chunk_chars,
                    chunk_overlap_chars=self.config.chunk_overlap_chars,
                ),
            )
        else:
            self.parsers = tuple(parsers)

        self.scanner = scanner or DirectoryScanner()

    def index_directory(
        self,
        root: Path,
        on_progress: Callable[[int, int, str], None] | None = None,
        verify_hashes: bool = False,
    ) -> IndexStats:
        """Incrementally index all supported files under ``root``.

        Uses global chunk batching to maximize ONNX embedding throughput and wraps
        batches in single SQLite transactions, falling back per file on error.
        If provided, ``on_progress(completed, total, current_rel_path)`` is invoked
        after each new or modified file is processed.
        """
        root_resolved = root.resolve()
        source_id = self.db.register_source(root_resolved)
        source_root = root_resolved.as_posix()
        known_stats = self.db.get_document_stats(source_id=source_id)
        scan_result = self.scanner.scan(
            root_resolved,
            known_stats=known_stats,
            verify_hashes=verify_hashes,
        )

        deleted_count = 0
        for deleted_path in scan_result.deleted_paths:
            if self.db.delete_document(deleted_path, source_id=source_id):
                deleted_count += 1

        indexed_new = 0
        reindexed_modified = 0
        chunks_written = 0
        failed: list[tuple[str, str]] = list(scan_result.skipped_errors)

        work_items: list[tuple[bool, ScannedFile]] = [
            *((True, item) for item in scan_result.new_files),
            *((False, item) for item in scan_result.modified_files),
        ]
        total_work = len(work_items)
        completed = 0
        chunk_batch_limit = max(self.config.embedding_batch_size * 4, 64)

        buffer: list[tuple[bool, ScannedFile, DocType, list[Chunk]]] = []
        buffered_chunk_count = 0

        def flush_buffer() -> None:
            nonlocal indexed_new, reindexed_modified, chunks_written, completed
            nonlocal buffer, buffered_chunk_count
            if not buffer:
                return

            pending = buffer
            buffer = []
            buffered_chunk_count = 0

            all_texts = [chunk.content for _, _, _, chunks in pending for chunk in chunks]
            try:
                all_embeddings = self.embedder.embed_documents(all_texts) if all_texts else []
                batch_items: list[
                    tuple[
                        str,
                        str,
                        DocType,
                        Sequence[Chunk],
                        Sequence[Sequence[float]],
                        int | None,
                        int | None,
                    ]
                ] = []
                cursor = 0
                for _is_new, scanned_file, doc_type, norm_chunks in pending:
                    count = len(norm_chunks)
                    file_embs = all_embeddings[cursor : cursor + count]
                    cursor += count
                    batch_items.append(
                        (
                            scanned_file.relative_path,
                            scanned_file.sha256,
                            doc_type,
                            norm_chunks,
                            file_embs,
                            scanned_file.mtime_ns,
                            scanned_file.size_bytes,
                        )
                    )
                self.db.upsert_documents_batch(batch_items, source_id=source_id)
                for is_new, scanned_file, _doc_type, norm_chunks in pending:
                    chunks_written += len(norm_chunks)
                    if is_new:
                        indexed_new += 1
                    else:
                        reindexed_modified += 1
                    completed += 1
                    if on_progress is not None:
                        on_progress(completed, total_work, scanned_file.relative_path)
            except Exception:
                # Isolate failures at file granularity if the batch embed/write failed.
                for is_new, scanned_file, doc_type, norm_chunks in pending:
                    try:
                        file_embs = (
                            self.embedder.embed_documents([c.content for c in norm_chunks])
                            if norm_chunks
                            else []
                        )
                        written = self.db.upsert_document(
                            doc_path=scanned_file.relative_path,
                            file_hash=scanned_file.sha256,
                            doc_type=doc_type,
                            chunks=norm_chunks,
                            embeddings=file_embs,
                            source_id=source_id,
                            mtime_ns=scanned_file.mtime_ns,
                            size_bytes=scanned_file.size_bytes,
                        )
                        chunks_written += written
                        if is_new:
                            indexed_new += 1
                        else:
                            reindexed_modified += 1
                    except Exception as file_exc:
                        failed.append((scanned_file.relative_path, str(file_exc)))
                    finally:
                        completed += 1
                        if on_progress is not None:
                            on_progress(completed, total_work, scanned_file.relative_path)

        for is_new, scanned_file in work_items:
            try:
                doc_type, normalized_chunks = self._parse_file(
                    scanned_file=scanned_file,
                    source_id=source_id,
                    source_root=source_root,
                )
            except Exception as exc:
                failed.append((scanned_file.relative_path, str(exc)))
                completed += 1
                if on_progress is not None:
                    on_progress(completed, total_work, scanned_file.relative_path)
                continue

            buffer.append((is_new, scanned_file, doc_type, normalized_chunks))
            buffered_chunk_count += len(normalized_chunks)
            if buffered_chunk_count >= chunk_batch_limit:
                flush_buffer()

        flush_buffer()

        return IndexStats(
            indexed_new=indexed_new,
            reindexed_modified=reindexed_modified,
            deleted=deleted_count,
            skipped_unchanged=len(scan_result.unchanged_paths),
            chunks_written=chunks_written,
            failed_files=tuple(failed),
        )

    def _find_parser(self, path: Path) -> BaseParser | None:
        for parser in self.parsers:
            if parser.can_parse(path):
                return parser
        return None

    def _parse_file(
        self,
        scanned_file: ScannedFile,
        source_id: int = 0,
        source_root: str | None = None,
    ) -> tuple[DocType, list[Chunk]]:
        parser = self._find_parser(scanned_file.path)
        if parser is None:
            raise ValueError(f"No parser registered for file: {scanned_file.relative_path}")

        raw_chunks = parser.parse(scanned_file.path)
        normalized_chunks: list[Chunk] = []
        for idx, chunk in enumerate(raw_chunks):
            meta = chunk.metadata
            if source_root is not None:
                meta = ChunkMetadata(
                    start_line=meta.start_line,
                    end_line=meta.end_line,
                    page=meta.page,
                    symbol_name=meta.symbol_name,
                    section_path=meta.section_path,
                    language=meta.language,
                    extra={**meta.extra, "source_root": source_root},
                )
            normalized_chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(f"s{source_id}/{scanned_file.relative_path}", idx),
                    doc_path=scanned_file.relative_path,
                    doc_type=chunk.doc_type,
                    content=chunk.content,
                    metadata=meta,
                    content_hash=chunk.content_hash,
                )
            )

        doc_type = (
            normalized_chunks[0].doc_type
            if normalized_chunks
            else EXTENSION_TO_DOCTYPE.get(scanned_file.path.suffix.lower(), DocType.MARKDOWN)
        )
        return doc_type, normalized_chunks

    def _index_file(
        self,
        scanned_file: ScannedFile,
        source_id: int = 0,
        source_root: str | None = None,
    ) -> int:
        doc_type, normalized_chunks = self._parse_file(
            scanned_file=scanned_file,
            source_id=source_id,
            source_root=source_root,
        )
        embeddings = (
            self.embedder.embed_documents([chunk.content for chunk in normalized_chunks])
            if normalized_chunks
            else []
        )
        return self.db.upsert_document(
            doc_path=scanned_file.relative_path,
            file_hash=scanned_file.sha256,
            doc_type=doc_type,
            chunks=normalized_chunks,
            embeddings=embeddings,
            source_id=source_id,
            mtime_ns=scanned_file.mtime_ns,
            size_bytes=scanned_file.size_bytes,
        )
