"""CLI integration tests using typer.testing.CliRunner."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import pytest

from tome.models import SearchResult


class _CliTestEmbedder:
    """Fast deterministic embedder used in CLI tests."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in text.lower().split():
            bucket = sum(ord(ch) for ch in token) % self._dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class _CliTestReranker:
    """Deterministic reranker stub used in CLI tests."""

    @property
    def enabled(self) -> bool:
        return True

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        top_k: int | None = None,
    ) -> list[SearchResult]:
        q_tokens = set(query.lower().split())
        scored = []
        for item in candidates:
            doc_tokens = set(item.chunk.content.lower().split())
            score = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
            scored.append((item, float(score)))
        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk.chunk_id))
        if top_k is not None:
            scored = scored[:top_k]
        return [
            SearchResult(
                chunk=item.chunk,
                bm25_score=item.bm25_score,
                vector_score=item.vector_score,
                rrf_score=item.rrf_score,
                rerank_score=score,
                final_rank=rank,
            )
            for rank, (item, score) in enumerate(scored, start=1)
        ]


def test_cli_index_search_and_status_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("typer")
    pytest.importorskip("rich")
    pytest.importorskip("sqlite_vec")
    pytest.importorskip("tree_sitter_language_pack")

    from typer.testing import CliRunner

    from tome.cli import main as cli_main

    monkeypatch.setattr(cli_main, "build_embedder", lambda cfg: _CliTestEmbedder(dim=8))
    monkeypatch.setattr(cli_main, "build_reranker", lambda cfg: _CliTestReranker())

    corpus = tmp_path / "notes"
    corpus.mkdir()
    (corpus / "guide.md").write_text(
        "# BM25 y RRF\n\nLa fusión recíproca combina rankings léxicos y vectoriales.\n",
        encoding="utf-8",
    )
    (corpus / "ranker.py").write_text(
        "def rrf_score(rank: int, k: int = 60) -> float:\n    return 1.0 / (k + rank)\n",
        encoding="utf-8",
    )

    db_file = tmp_path / "tome.db"
    runner = CliRunner()

    # 1. Index directory
    res_index = runner.invoke(cli_main.app, ["index", str(corpus), "--db", str(db_file)])
    assert res_index.exit_code == 0, res_index.output
    assert "Nuevos indexados" in res_index.output
    assert db_file.exists()

    # 2. Re-index unchanged directory -> skipped
    res_reindex = runner.invoke(cli_main.app, ["index", str(corpus), "--db", str(db_file)])
    assert res_reindex.exit_code == 0, res_reindex.output
    assert "Omitidos (sin cambios)" in res_reindex.output

    # 3. Search with hybrid_rerank + --show-scores
    res_search = runner.invoke(
        cli_main.app,
        [
            "search",
            "fusión recíproca BM25",
            "--mode",
            "hybrid_rerank",
            "--top-k",
            "5",
            "--show-scores",
            "--db",
            str(db_file),
        ],
    )
    assert res_search.exit_code == 0, res_search.output
    assert "guide.md" in res_search.output
    assert "RRF=" in res_search.output
    assert "total=" in res_search.output

    # 4. Search filtered by --type code and --path ranker
    res_code = runner.invoke(
        cli_main.app,
        [
            "search",
            "rrf_score",
            "--mode",
            "bm25",
            "--type",
            "code",
            "--path",
            "ranker",
            "--db",
            str(db_file),
        ],
    )
    assert res_code.exit_code == 0, res_code.output
    assert "ranker.py" in res_code.output
    assert "guide.md" not in res_code.output

    # 5. Status command
    res_status = runner.invoke(cli_main.app, ["status", "--db", str(db_file)])
    assert res_status.exit_code == 0, res_status.output
    assert "Estado del índice Tome" in res_status.output
    assert "MB" in res_status.output
    assert "Total documentos" in res_status.output


def test_cli_missing_db_exits_cleanly(tmp_path: Path) -> None:
    pytest.importorskip("typer")
    pytest.importorskip("rich")

    from typer.testing import CliRunner

    from tome.cli import main as cli_main

    runner = CliRunner()
    missing_db = tmp_path / "does_not_exist.db"

    res_status = runner.invoke(cli_main.app, ["status", "--db", str(missing_db)])
    assert res_status.exit_code == 1
    assert "No existe el índice" in res_status.output

    res_search = runner.invoke(cli_main.app, ["search", "bm25", "--db", str(missing_db)])
    assert res_search.exit_code == 1
    assert "No existe el índice" in res_search.output
