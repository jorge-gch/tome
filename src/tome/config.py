"""Centralized configuration for the Tome hybrid search engine."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_DB_PATH = Path.home() / ".tome" / "index.db"
DEFAULT_CONFIG_PATH = Path.home() / ".tome" / "config.toml"
PROJECT_CONFIG_FILENAME = ".tome.toml"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3-int8"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def _parse_bool(raw: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def is_local_url(url: str) -> bool:
    """Return True if ``url`` targets a loopback/local host."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in _LOCAL_HOSTS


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
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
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
        if self.bm25_weight < 0.0:
            raise ValueError("bm25_weight must be >= 0.0")
        if self.vector_weight < 0.0:
            raise ValueError("vector_weight must be >= 0.0")
        if self.bm25_top_k < 1 or self.vector_top_k < 1:
            raise ValueError("bm25_top_k and vector_top_k must be >= 1")
        if self.rerank_top_k < 1 or self.final_top_k < 1:
            raise ValueError("rerank_top_k and final_top_k must be >= 1")
        if self.ollama_timeout_s <= 0.0:
            raise ValueError("ollama_timeout_s must be > 0.0")

        parsed_url = urlparse(self.ollama_base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError(
                f"ollama_base_url must be a valid http(s) URL: {self.ollama_base_url!r}"
            )

    @classmethod
    def _parse_env_overrides(cls, env: Mapping[str, str]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}

        if "TOME_DB_PATH" in env:
            kwargs["db_path"] = Path(env["TOME_DB_PATH"]).expanduser()
        if "TOME_EMBEDDING_MODEL" in env:
            kwargs["embedding_model"] = env["TOME_EMBEDDING_MODEL"]
        if "TOME_EMBEDDING_DIM" in env:
            kwargs["embedding_dim"] = int(env["TOME_EMBEDDING_DIM"])
        if "TOME_EMBEDDING_BATCH_SIZE" in env:
            kwargs["embedding_batch_size"] = int(env["TOME_EMBEDDING_BATCH_SIZE"])
        if "TOME_RERANKER_MODEL" in env:
            kwargs["reranker_model"] = env["TOME_RERANKER_MODEL"]
        if "TOME_MAX_CHUNK_CHARS" in env:
            kwargs["max_chunk_chars"] = int(env["TOME_MAX_CHUNK_CHARS"])
        if "TOME_CHUNK_OVERLAP_CHARS" in env:
            kwargs["chunk_overlap_chars"] = int(env["TOME_CHUNK_OVERLAP_CHARS"])
        if "TOME_MIN_CHUNK_CHARS" in env:
            kwargs["min_chunk_chars"] = int(env["TOME_MIN_CHUNK_CHARS"])
        if "TOME_RRF_K" in env:
            kwargs["rrf_k"] = int(env["TOME_RRF_K"])
        if "TOME_BM25_WEIGHT" in env:
            kwargs["bm25_weight"] = float(env["TOME_BM25_WEIGHT"])
        if "TOME_VECTOR_WEIGHT" in env:
            kwargs["vector_weight"] = float(env["TOME_VECTOR_WEIGHT"])
        if "TOME_BM25_TOP_K" in env:
            kwargs["bm25_top_k"] = int(env["TOME_BM25_TOP_K"])
        if "TOME_VECTOR_TOP_K" in env:
            kwargs["vector_top_k"] = int(env["TOME_VECTOR_TOP_K"])
        if "TOME_RERANK_TOP_K" in env:
            kwargs["rerank_top_k"] = int(env["TOME_RERANK_TOP_K"])
        if "TOME_FINAL_TOP_K" in env:
            kwargs["final_top_k"] = int(env["TOME_FINAL_TOP_K"])
        if "TOME_ENABLE_RERANK" in env:
            kwargs["enable_rerank"] = _parse_bool(env["TOME_ENABLE_RERANK"])
        if "TOME_OLLAMA_BASE_URL" in env:
            kwargs["ollama_base_url"] = env["TOME_OLLAMA_BASE_URL"]
        if "TOME_OLLAMA_MODEL" in env:
            kwargs["ollama_model"] = env["TOME_OLLAMA_MODEL"]
        if "TOME_OLLAMA_TIMEOUT_S" in env:
            kwargs["ollama_timeout_s"] = float(env["TOME_OLLAMA_TIMEOUT_S"])

        return kwargs

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> TomeConfig:
        """Build configuration from defaults overridden by TOME_* environment variables."""
        source = os.environ if env is None else env
        return cls(**cls._parse_env_overrides(source))

    @classmethod
    def from_toml(cls, path: Path) -> dict[str, Any]:
        """Load configuration overrides from a TOML file (``[tome]`` table or flat keys)."""
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ValueError(f"Failed to parse config file {path}: {exc}") from exc

        table = raw.get("tome") if isinstance(raw.get("tome"), dict) else raw
        valid_keys = {f.name for f in fields(cls)}
        unknown = sorted(set(table.keys()) - valid_keys)
        if unknown:
            raise ValueError(
                f"Unknown configuration key(s) in {path}: {', '.join(unknown)}"
            )

        parsed = dict(table)
        if "db_path" in parsed:
            parsed["db_path"] = Path(str(parsed["db_path"])).expanduser()
        return parsed

    @classmethod
    def load(
        cls,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
        user_config_path: Path | None = DEFAULT_CONFIG_PATH,
    ) -> TomeConfig:
        """Load config: defaults < user config.toml < project .tome.toml < TOME_* env vars."""
        merged: dict[str, Any] = {}

        if user_config_path is not None and user_config_path.is_file():
            merged.update(cls.from_toml(user_config_path))

        project_config_path = (cwd or Path.cwd()) / PROJECT_CONFIG_FILENAME
        if project_config_path.is_file():
            merged.update(cls.from_toml(project_config_path))

        source = os.environ if env is None else env
        merged.update(cls._parse_env_overrides(source))
        return cls(**merged)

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
            "bm25_weight": self.bm25_weight,
            "vector_weight": self.vector_weight,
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
