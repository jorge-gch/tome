"""CLI integration tests using typer.testing.CliRunner."""

from __future__ import annotations

import json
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
        "# BM25 and RRF\n\nReciprocal rank fusion combines lexical and vector rankings.\n",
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
    assert "New indexed" in res_index.output
    assert db_file.exists()

    # 2. Re-index unchanged directory -> skipped
    res_reindex = runner.invoke(cli_main.app, ["index", str(corpus), "--db", str(db_file)])
    assert res_reindex.exit_code == 0, res_reindex.output
    assert "Skipped (unchanged)" in res_reindex.output

    # 3. Search with hybrid_rerank + --show-scores
    res_search = runner.invoke(
        cli_main.app,
        [
            "search",
            "reciprocal rank fusion BM25",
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
    assert "Tome Index Status" in res_status.output
    assert "MB" in res_status.output
    assert "Total documents" in res_status.output


def test_cli_missing_db_exits_cleanly(tmp_path: Path) -> None:
    pytest.importorskip("typer")
    pytest.importorskip("rich")

    from typer.testing import CliRunner

    from tome.cli import main as cli_main

    runner = CliRunner()
    missing_db = tmp_path / "does_not_exist.db"

    res_status = runner.invoke(cli_main.app, ["status", "--db", str(missing_db)])
    assert res_status.exit_code == 1
    assert "Index not found" in res_status.output

    res_search = runner.invoke(cli_main.app, ["search", "bm25", "--db", str(missing_db)])
    assert res_search.exit_code == 1
    assert "Index not found" in res_search.output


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
    assert "Tome Index Status" in res.output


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
    assert "Configuration error" in res.output


def test_cli_version_formats_markup_escape_and_ops_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_embedder: Callable[[int], EmbedderProtocol],
    make_reranker: Callable[[bool], RerankerProtocol],
) -> None:
    pytest.importorskip("typer")
    pytest.importorskip("rich")
    pytest.importorskip("sqlite_vec")

    from typer.testing import CliRunner

    from tome.cli import main as cli_main

    monkeypatch.setattr(cli_main, "build_embedder", lambda cfg: make_embedder(8))
    monkeypatch.setattr(cli_main, "build_reranker", lambda cfg: make_reranker(True))

    runner = CliRunner()

    # --version
    res_ver = runner.invoke(cli_main.app, ["--version"])
    assert res_ver.exit_code == 0
    assert res_ver.output.strip().startswith("tome ")

    # Corpus with bracket filename (Rich markup test) and long note (truncation test)
    corpus = tmp_path / "ux_corpus"
    corpus.mkdir()
    long_lines = ["# Bracket Note"] + [f"Line {i} filler text." for i in range(1, 30)]
    long_lines[15] = "Special target arr[0] match line."
    (corpus / "notes[1].md").write_text("\n".join(long_lines), encoding="utf-8")

    db_file = tmp_path / "ux.db"
    res_idx = runner.invoke(
        cli_main.app, ["index", str(corpus), "--verify-hashes", "--db", str(db_file)]
    )
    assert res_idx.exit_code == 0, res_idx.output

    # JSON output must parse cleanly
    res_json = runner.invoke(
        cli_main.app,
        ["search", "arr[0]", "--no-rerank", "--format", "json", "--db", str(db_file)],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["mode"] == "hybrid"
    assert len(payload["results"]) == 1
    assert payload["results"][0]["chunk"]["doc_path"] == "notes[1].md"

    # Plain grep-like output
    res_plain = runner.invoke(
        cli_main.app,
        ["search", "arr[0]", "--mode", "bm25", "--format", "plain", "--db", str(db_file)],
    )
    assert res_plain.exit_code == 0, res_plain.output
    assert "notes[1].md" in res_plain.output
    assert "\t" in res_plain.output

    # Rich truncated output preserves brackets and displays --full hint
    res_trunc = runner.invoke(
        cli_main.app,
        ["search", "arr[0]", "--mode", "bm25", "--max-lines", "5", "--db", str(db_file)],
    )
    assert res_trunc.exit_code == 0, res_trunc.output
    assert "notes[1].md" in res_trunc.output
    assert "--full" in res_trunc.output

    # --full shows all lines without truncation notice
    res_full = runner.invoke(
        cli_main.app,
        ["search", "arr[0]", "--mode", "bm25", "--full", "--db", str(db_file)],
    )
    assert res_full.exit_code == 0, res_full.output
    assert "Line 29 filler text." in res_full.output
    assert "use --full" not in res_full.output

    # list command (JSON + rich)
    res_list = runner.invoke(cli_main.app, ["list", "--format", "json", "--db", str(db_file)])
    assert res_list.exit_code == 0, res_list.output
    listed = json.loads(res_list.output)
    assert listed["count"] == 1
    assert listed["documents"][0]["path"] == "notes[1].md"

    # doctor command
    res_doc = runner.invoke(cli_main.app, ["doctor", "--db", str(db_file)])
    assert res_doc.exit_code == 0, res_doc.output
    assert "OK" in res_doc.output

    # remove command
    res_rm = runner.invoke(cli_main.app, ["remove", "notes[1].md", "--db", str(db_file)])
    assert res_rm.exit_code == 0, res_rm.output
    assert "Removed document" in res_rm.output

    # removing missing doc exits 1
    res_rm_missing = runner.invoke(cli_main.app, ["remove", "nope.md", "--db", str(db_file)])
    assert res_rm_missing.exit_code == 1
