"""Unit tests for domain models and configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from tome.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL, TomeConfig
from tome.models import (
    Chunk,
    ChunkMetadata,
    DocType,
    SearchMetrics,
    SearchResult,
    compute_content_hash,
)


def test_chunk_serialization_roundtrip_and_auto_hash() -> None:
    content = (
        "def reciprocal_rank_fusion(rank: int, k: int = 60) -> float:\n    return 1.0 / (k + rank)"
    )
    metadata = ChunkMetadata(
        start_line=10,
        end_line=11,
        symbol_name="reciprocal_rank_fusion",
        section_path=("retrieval", "fusion"),
        language="python",
        extra={"signature": "(rank: int, k: int = 60) -> float"},
    )
    chunk = Chunk(
        chunk_id="src/tome/retrieval/rrf.py::0",
        doc_path="src/tome/retrieval/rrf.py",
        doc_type=DocType.CODE,
        content=content,
        metadata=metadata,
    )

    assert chunk.content_hash == compute_content_hash(content)

    serialized = chunk.to_json()
    restored = Chunk.from_json(serialized)

    assert restored == chunk
    assert restored.doc_type is DocType.CODE
    assert restored.metadata.section_path == ("retrieval", "fusion")


def test_search_result_and_metrics_serialization() -> None:
    chunk = Chunk(
        chunk_id="notes/ir.md::1",
        doc_path="notes/ir.md",
        doc_type=DocType.MARKDOWN,
        content="BM25 combina frecuencia de término con longitud normalizada.",
        metadata=ChunkMetadata(start_line=1, end_line=4, section_path=("IR", "BM25")),
    )
    result = SearchResult(
        chunk=chunk,
        bm25_score=-4.12,
        vector_score=0.87,
        rrf_score=0.0325,
        rerank_score=0.94,
        final_rank=1,
    )
    restored_result = SearchResult.from_dict(result.to_dict())
    assert restored_result == result

    metrics = SearchMetrics(
        bm25_ms=2.4,
        vector_ms=11.8,
        rrf_ms=0.3,
        rerank_ms=34.5,
        total_ms=49.0,
    )
    restored_metrics = SearchMetrics.from_dict(metrics.to_dict())
    assert restored_metrics == metrics


def test_model_validation_errors() -> None:
    with pytest.raises(ValueError, match="end_line must be >= start_line"):
        ChunkMetadata(start_line=20, end_line=10)

    with pytest.raises(ValueError, match="content must be a non-empty string"):
        Chunk(
            chunk_id="empty::0",
            doc_path="notes/empty.md",
            doc_type=DocType.MARKDOWN,
            content="   ",
        )

    chunk = Chunk(
        chunk_id="paper.pdf::0",
        doc_path="paper.pdf",
        doc_type=DocType.PDF,
        content="Abstract text",
        metadata=ChunkMetadata(page=1),
    )
    with pytest.raises(ValueError, match="final_rank must be >= 1"):
        SearchResult(chunk=chunk, final_rank=0)

    with pytest.raises(ValueError, match="bm25_ms must be >= 0.0"):
        SearchMetrics(bm25_ms=-1.0)


def test_config_defaults_and_roundtrip() -> None:
    cfg = TomeConfig()

    assert cfg.rrf_k == 60
    assert cfg.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert cfg.reranker_model == DEFAULT_RERANKER_MODEL
    assert cfg.max_chunk_chars == 1500
    assert cfg.chunk_overlap_chars == 200
    assert isinstance(cfg.db_path, Path)

    restored = TomeConfig.from_dict(cfg.to_dict())
    assert restored == cfg


def test_config_from_env_overrides_and_validation(tmp_path: Path) -> None:
    db_file = tmp_path / "custom.db"
    env = {
        "TOME_DB_PATH": str(db_file),
        "TOME_RRF_K": "45",
        "TOME_MAX_CHUNK_CHARS": "2000",
        "TOME_CHUNK_OVERLAP_CHARS": "250",
        "TOME_ENABLE_RERANK": "false",
        "TOME_OLLAMA_MODEL": "qwen2.5:7b",
    }
    cfg = TomeConfig.from_env(env)

    assert cfg.db_path == db_file
    assert cfg.rrf_k == 45
    assert cfg.max_chunk_chars == 2000
    assert cfg.chunk_overlap_chars == 250
    assert cfg.enable_rerank is False
    assert cfg.ollama_model == "qwen2.5:7b"

    with pytest.raises(ValueError, match="chunk_overlap_chars must be < max_chunk_chars"):
        TomeConfig(max_chunk_chars=500, chunk_overlap_chars=500)

    with pytest.raises(ValueError, match="rrf_k must be >= 1"):
        TomeConfig(rrf_k=0)


def test_default_models_are_supported_by_fastembed() -> None:
    fastembed = pytest.importorskip("fastembed")
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    supported_embedders = {
        m["model"]: m.get("dim") for m in fastembed.TextEmbedding.list_supported_models()
    }
    supported_rerankers = {
        m["model"] for m in TextCrossEncoder.list_supported_models()
    }

    assert DEFAULT_EMBEDDING_MODEL in supported_embedders
    assert supported_embedders[DEFAULT_EMBEDDING_MODEL] == TomeConfig().embedding_dim
    assert DEFAULT_RERANKER_MODEL in supported_rerankers


def test_config_toml_hierarchy_weights_and_url_validation(tmp_path: Path) -> None:
    from tome.config import is_local_url

    user_cfg = tmp_path / "user_config.toml"
    user_cfg.write_text(
        "[tome]\nrrf_k = 40\nbm25_weight = 1.5\nollama_model = 'phi3'\n",
        encoding="utf-8",
    )
    proj_dir = tmp_path / "project"
    proj_dir.mkdir()
    proj_cfg = proj_dir / ".tome.toml"
    proj_cfg.write_text(
        "rrf_k = 55\nvector_weight = 2.0\n",
        encoding="utf-8",
    )

    loaded = TomeConfig.load(
        env={"TOME_OLLAMA_MODEL": "qwen2.5:7b"},
        cwd=proj_dir,
        user_config_path=user_cfg,
    )
    assert loaded.rrf_k == 55  # project overrides user
    assert loaded.bm25_weight == pytest.approx(1.5)  # inherited from user
    assert loaded.vector_weight == pytest.approx(2.0)  # from project
    assert loaded.ollama_model == "qwen2.5:7b"  # env overrides user

    bad_key_cfg = tmp_path / "bad_key.toml"
    bad_key_cfg.write_text("nonexistent_key = 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown configuration key"):
        TomeConfig.from_toml(bad_key_cfg)

    with pytest.raises(ValueError, match="ollama_base_url"):
        TomeConfig(ollama_base_url="ftp://localhost:11434")

    with pytest.raises(ValueError, match="bm25_weight must be >= 0.0"):
        TomeConfig(bm25_weight=-0.5)

    assert is_local_url("http://localhost:11434") is True
    assert is_local_url("http://127.0.0.1:11434") is True
    assert is_local_url("http://[::1]:11434") is True
    assert is_local_url("https://example.com:11434") is False
