"""Core domain models for the Tome hybrid search engine."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class DocType(StrEnum):
    """Supported source document categories."""

    CODE = "code"
    MARKDOWN = "markdown"
    LATEX = "latex"
    PDF = "pdf"


def compute_content_hash(content: str) -> str:
    """Compute a deterministic SHA-256 hex digest for chunk content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ChunkMetadata:
    """Structured location and semantic metadata attached to a Chunk."""

    start_line: int | None = None
    end_line: int | None = None
    page: int | None = None
    symbol_name: str | None = None
    section_path: tuple[str, ...] = ()
    language: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.start_line is not None and self.start_line < 1:
            raise ValueError("start_line must be >= 1")
        if self.end_line is not None and self.end_line < 1:
            raise ValueError("end_line must be >= 1")
        if (
            self.start_line is not None
            and self.end_line is not None
            and self.end_line < self.start_line
        ):
            raise ValueError("end_line must be >= start_line")
        if self.page is not None and self.page < 1:
            raise ValueError("page must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return {
            "start_line": self.start_line,
            "end_line": self.end_line,
            "page": self.page,
            "symbol_name": self.symbol_name,
            "section_path": list(self.section_path),
            "language": self.language,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkMetadata:
        """Deserialize metadata from a dictionary."""
        raw_section_path = data.get("section_path") or ()
        raw_extra = data.get("extra") or {}
        return cls(
            start_line=data.get("start_line"),
            end_line=data.get("end_line"),
            page=data.get("page"),
            symbol_name=data.get("symbol_name"),
            section_path=tuple(str(item) for item in raw_section_path),
            language=data.get("language"),
            extra=dict(raw_extra),
        )


@dataclass(frozen=True, slots=True)
class Chunk:
    """Atomic indexed unit extracted from a source document."""

    chunk_id: str
    doc_path: str
    doc_type: DocType
    content: str
    metadata: ChunkMetadata = field(default_factory=ChunkMetadata)
    content_hash: str = ""

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string")
        if not self.doc_path.strip():
            raise ValueError("doc_path must be a non-empty string")
        if not self.content.strip():
            raise ValueError("content must be a non-empty string")
        if not isinstance(self.doc_type, DocType):
            object.__setattr__(self, "doc_type", DocType(self.doc_type))
        if not self.content_hash:
            object.__setattr__(self, "content_hash", compute_content_hash(self.content))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the chunk to a JSON-compatible dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "doc_path": self.doc_path,
            "doc_type": self.doc_type.value,
            "content": self.content,
            "metadata": self.metadata.to_dict(),
            "content_hash": self.content_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        """Deserialize a chunk from a dictionary."""
        raw_meta = data.get("metadata") or {}
        metadata = (
            raw_meta if isinstance(raw_meta, ChunkMetadata) else ChunkMetadata.from_dict(raw_meta)
        )
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_path=str(data["doc_path"]),
            doc_type=DocType(data["doc_type"]),
            content=str(data["content"]),
            metadata=metadata,
            content_hash=str(data.get("content_hash", "")),
        )

    def to_json(self) -> str:
        """Serialize the chunk to a JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload: str) -> Chunk:
        """Deserialize a chunk from a JSON string."""
        return cls.from_dict(json.loads(payload))


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Single ranked retrieval hit with per-stage scores."""

    chunk: Chunk
    bm25_score: float | None = None
    vector_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_rank: int = 1

    def __post_init__(self) -> None:
        if self.final_rank < 1:
            raise ValueError("final_rank must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the search result to a JSON-compatible dictionary."""
        return {
            "chunk": self.chunk.to_dict(),
            "bm25_score": self.bm25_score,
            "vector_score": self.vector_score,
            "rrf_score": self.rrf_score,
            "rerank_score": self.rerank_score,
            "final_rank": self.final_rank,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchResult:
        """Deserialize a search result from a dictionary."""
        raw_chunk = data["chunk"]
        chunk = raw_chunk if isinstance(raw_chunk, Chunk) else Chunk.from_dict(raw_chunk)
        return cls(
            chunk=chunk,
            bm25_score=data.get("bm25_score"),
            vector_score=data.get("vector_score"),
            rrf_score=data.get("rrf_score"),
            rerank_score=data.get("rerank_score"),
            final_rank=int(data.get("final_rank", 1)),
        )


@dataclass(frozen=True, slots=True)
class SearchMetrics:
    """Latency breakdown in milliseconds for each retrieval stage."""

    bm25_ms: float = 0.0
    vector_ms: float = 0.0
    rrf_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0

    def __post_init__(self) -> None:
        for field_name in ("bm25_ms", "vector_ms", "rrf_ms", "rerank_ms", "total_ms"):
            value = getattr(self, field_name)
            if value < 0.0:
                raise ValueError(f"{field_name} must be >= 0.0")

    def to_dict(self) -> dict[str, float]:
        """Serialize timing metrics to a JSON-compatible dictionary."""
        return {
            "bm25_ms": self.bm25_ms,
            "vector_ms": self.vector_ms,
            "rrf_ms": self.rrf_ms,
            "rerank_ms": self.rerank_ms,
            "total_ms": self.total_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchMetrics:
        """Deserialize timing metrics from a dictionary."""
        return cls(
            bm25_ms=float(data.get("bm25_ms", 0.0)),
            vector_ms=float(data.get("vector_ms", 0.0)),
            rrf_ms=float(data.get("rrf_ms", 0.0)),
            rerank_ms=float(data.get("rerank_ms", 0.0)),
            total_ms=float(data.get("total_ms", 0.0)),
        )
