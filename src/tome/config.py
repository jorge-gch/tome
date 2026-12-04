"""Centralized configuration for the Tome hybrid search engine."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path.home() / ".tome" / "index.db"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3-int8"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"


def _parse_bool(raw: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


@dataclass(frozen=True, slots=True)
class TomeConfig:
    """Immutable runtime configuration for indexing, retrieval, and generation."""

    # Storage
    db_path: Path = DEFAULT_DB_PATH

    # Models (ONNX CPU via fastembed)
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    embedding_batch_size: int = 32
    reranker_model: str = DEFAULT_RERANKER_MODEL

    # Chunking
    max_chunk_chars: int = 1500
    chunk_overlap_chars: int = 200
    min_chunk_chars: int = 50

    # Retrieval & RRF
    rrf_k: int = 60
    bm25_top_k: int = 50
    vector_top_k: int = 50
    rerank_top_k: int = 20
    final_top_k: int = 10
    enable_rerank: bool = True

    # Optional local LLM (Ollama)
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if not isinstance(self.db_path, Path):
            object.__setattr__(self, "db_path", Path(self.db_path))

        if self.embedding_dim < 1:
            raise ValueError("embedding_dim must be >= 1")
        if self.embedding_batch_size < 1:
            raise ValueError("embedding_batch_size must be >= 1")
        if self.min_chunk_chars < 1:
            raise ValueError("min_chunk_chars must be >= 1")
        if self.max_chunk_chars < self.min_chunk_chars:
            raise ValueError("max_chunk_chars must be >= min_chunk_chars")
        if self.chunk_overlap_chars < 0:
            raise ValueError("chunk_overlap_chars must be >= 0")
        if self.chunk_overlap_chars >= self.max_chunk_chars:
            raise ValueError("chunk_overlap_chars must be < max_chunk_chars")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if self.bm25_top_k < 1 or self.vector_top_k < 1:
            raise ValueError("bm25_top_k and vector_top_k must be >= 1")
        if self.rerank_top_k < 1 or self.final_top_k < 1:
            raise ValueError("rerank_top_k and final_top_k must be >= 1")
        if self.ollama_timeout_s <= 0.0:
            raise ValueError("ollama_timeout_s must be > 0.0")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> TomeConfig:
        """Build configuration from defaults overridden by TOME_* environment variables."""
        source = os.environ if env is None else env
        kwargs: dict[str, Any] = {}

        if "TOME_DB_PATH" in source:
            kwargs["db_path"] = Path(source["TOME_DB_PATH"]).expanduser()
        if "TOME_EMBEDDING_MODEL" in source:
            kwargs["embedding_model"] = source["TOME_EMBEDDING_MODEL"]
        if "TOME_EMBEDDING_DIM" in source:
            kwargs["embedding_dim"] = int(source["TOME_EMBEDDING_DIM"])
        if "TOME_EMBEDDING_BATCH_SIZE" in source:
            kwargs["embedding_batch_size"] = int(source["TOME_EMBEDDING_BATCH_SIZE"])
        if "TOME_RERANKER_MODEL" in source:
            kwargs["reranker_model"] = source["TOME_RERANKER_MODEL"]
        if "TOME_MAX_CHUNK_CHARS" in source:
            kwargs["max_chunk_chars"] = int(source["TOME_MAX_CHUNK_CHARS"])
        if "TOME_CHUNK_OVERLAP_CHARS" in source:
            kwargs["chunk_overlap_chars"] = int(source["TOME_CHUNK_OVERLAP_CHARS"])
        if "TOME_MIN_CHUNK_CHARS" in source:
            kwargs["min_chunk_chars"] = int(source["TOME_MIN_CHUNK_CHARS"])
        if "TOME_RRF_K" in source:
            kwargs["rrf_k"] = int(source["TOME_RRF_K"])
        if "TOME_BM25_TOP_K" in source:
            kwargs["bm25_top_k"] = int(source["TOME_BM25_TOP_K"])
        if "TOME_VECTOR_TOP_K" in source:
            kwargs["vector_top_k"] = int(source["TOME_VECTOR_TOP_K"])
        if "TOME_RERANK_TOP_K" in source:
            kwargs["rerank_top_k"] = int(source["TOME_RERANK_TOP_K"])
        if "TOME_FINAL_TOP_K" in source:
            kwargs["final_top_k"] = int(source["TOME_FINAL_TOP_K"])
        if "TOME_ENABLE_RERANK" in source:
            kwargs["enable_rerank"] = _parse_bool(source["TOME_ENABLE_RERANK"])
        if "TOME_OLLAMA_BASE_URL" in source:
            kwargs["ollama_base_url"] = source["TOME_OLLAMA_BASE_URL"]
        if "TOME_OLLAMA_MODEL" in source:
            kwargs["ollama_model"] = source["TOME_OLLAMA_MODEL"]
        if "TOME_OLLAMA_TIMEOUT_S" in source:
            kwargs["ollama_timeout_s"] = float(source["TOME_OLLAMA_TIMEOUT_S"])

        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "db_path": str(self.db_path),
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "embedding_batch_size": self.embedding_batch_size,
            "reranker_model": self.reranker_model,
            "max_chunk_chars": self.max_chunk_chars,
            "chunk_overlap_chars": self.chunk_overlap_chars,
            "min_chunk_chars": self.min_chunk_chars,
            "rrf_k": self.rrf_k,
            "bm25_top_k": self.bm25_top_k,
            "vector_top_k": self.vector_top_k,
            "rerank_top_k": self.rerank_top_k,
            "final_top_k": self.final_top_k,
            "enable_rerank": self.enable_rerank,
            "ollama_base_url": self.ollama_base_url,
            "ollama_model": self.ollama_model,
            "ollama_timeout_s": self.ollama_timeout_s,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TomeConfig:
        """Deserialize configuration from a dictionary."""
        parsed = dict(data)
        if "db_path" in parsed:
            parsed["db_path"] = Path(parsed["db_path"])
        return cls(**parsed)
