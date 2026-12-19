"""CLI integration tests using typer.testing.CliRunner."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from tome.retrieval.reranker import RerankerProtocol
from tome.storage.embedder import EmbedderProtocol


def test_cli_index_search_and_status_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_embedder: Callable[[int], EmbedderProtocol],
    make_reranker: Callable[[bool], RerankerProtocol],
) -> None:
    pytest.importorskip("typer")
    pytest.importorskip("rich")
    pytest.importorskip("sqlite_vec")
    pytest.importorskip("tree_sitter_language_pack")

    from typer.testing import CliRunner

    from tome.cli import main as cli_main

    monkeypatch.setattr(cli_main, "build_embedder", lambda cfg: make_embedder(8))
    monkeypatch.setattr(cli_main, "build_reranker", lambda cfg: make_reranker(True))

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


def test_cli_status_ignores_embedding_env_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("typer")
    pytest.importorskip("rich")
    pytest.importorskip("sqlite_vec")

    from typer.testing import CliRunner

    from tome.cli import main as cli_main
    from tome.storage.database import HybridDatabase

    db_file = tmp_path / "status_mismatch.db"
    with HybridDatabase(db_path=db_file, embedding_dim=8, embedding_model="model-original"):
        pass

    monkeypatch.setenv("TOME_EMBEDDING_DIM", "768")
    monkeypatch.setenv("TOME_EMBEDDING_MODEL", "model-different")

    runner = CliRunner()
    res = runner.invoke(cli_main.app, ["status", "--db", str(db_file)])
    assert res.exit_code == 0, res.output
    assert "Estado del índice Tome" in res.output


def test_cli_invalid_env_var_exits_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("typer")
    pytest.importorskip("rich")

    from typer.testing import CliRunner

    from tome.cli import main as cli_main

    monkeypatch.setenv("TOME_RRF_K", "abc")
    runner = CliRunner()
    res = runner.invoke(cli_main.app, ["status", "--db", str(tmp_path / "any.db")])
    assert res.exit_code == 1
    assert "Error de configuración" in res.output
