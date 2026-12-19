"""Unit and CLI tests for the interactive TomeShell REPL."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from rich.console import Console

from tome.cli.shell import TomeShell
from tome.config import TomeConfig
from tome.generation.synthesizer import OllamaSynthesizer
from tome.models import Chunk, ChunkMetadata, DocType
from tome.retrieval.engine import HybridSearchEngine, SearchMode
from tome.retrieval.reranker import RerankerProtocol
from tome.storage.database import HybridDatabase
from tome.storage.embedder import EmbedderProtocol


def test_tome_shell_commands_search_and_ask(
    tmp_path: Path,
    make_embedder: Callable[[int], EmbedderProtocol],
    make_reranker: Callable[[bool], RerankerProtocol],
) -> None:
    pytest.importorskip("sqlite_vec")
    httpx = pytest.importorskip("httpx")

    db_path = tmp_path / "shell.db"
    embedder = make_embedder(8)
    reranker = make_reranker(True)
    cfg = TomeConfig(db_path=db_path, embedding_dim=8)
    console = Console(force_terminal=False, width=120, record=True)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        ndjson = json.dumps(
            {
                "message": {"role": "assistant", "content": "RRF uses k=60 [notes.md:L1-L2]."},
                "done": True,
            }
        )
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    with HybridDatabase(db_path=db_path, embedding_dim=8) as db:
        c = Chunk(
            chunk_id="s1/notes.md::0",
            doc_path="notes.md",
            doc_type=DocType.MARKDOWN,
            content="# RRF\nReciprocal rank fusion uses k=60.",
            metadata=ChunkMetadata(start_line=1, end_line=2, extra={"tags": ["ir"]}),
        )
        db.upsert_document(
            c.doc_path,
            c.content_hash,
            c.doc_type,
            [c],
            embedder.embed_documents([c.content]),
        )
        engine = HybridSearchEngine(db=db, embedder=embedder, config=cfg, reranker=reranker)
        synth = OllamaSynthesizer(transport=httpx.MockTransport(ok_handler))

        shell = TomeShell(
            db=db,
            engine=engine,
            synthesizer=synth,
            config=cfg,
            console=console,
            mode=SearchMode.HYBRID_RERANK,
            top_k=5,
        )

        assert shell.handle_line("") is True
        assert shell.handle_line("/help") is True
        assert shell.handle_line("/mode bm25") is True
        assert shell.mode is SearchMode.BM25
        assert shell.handle_line("/k 3") is True
        assert shell.top_k == 3
        assert shell.handle_line("/type markdown") is True
        assert shell.doc_type is DocType.MARKDOWN
        assert shell.handle_line("/path notes") is True
        assert shell.path_prefix == "notes"
        assert shell.handle_line("/tag #ir") is True
        assert shell.tag == "ir"
        assert shell.handle_line("/scores on") is True
        assert shell.show_scores is True
        assert shell.handle_line("/filters") is True
        assert shell.handle_line("/status") is True
        assert shell.handle_line("/unknowncmd") is True
        assert shell.handle_line("reciprocal rank") is True
        assert shell.handle_line("/ask What is k?") is True

        # Ollama failure must not crash the shell
        def down_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down", request=request)

        shell.synthesizer = OllamaSynthesizer(transport=httpx.MockTransport(down_handler))
        assert shell.handle_line("/ask What is k?") is True
        assert shell.handle_line("/type clear") is True
        assert shell.handle_line("/path clear") is True
        assert shell.handle_line("/tag clear") is True
        assert shell.handle_line("/quit") is False

    output = console.export_text()
    assert "Shell commands" in output
    assert "notes.md" in output
    assert "RRF uses k=60" in output
    assert "Unknown command" in output
    assert "Ollama error" in output


def test_cli_shell_scripted_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_embedder: Callable[[int], EmbedderProtocol],
    make_reranker: Callable[[bool], RerankerProtocol],
) -> None:
    pytest.importorskip("typer")
    pytest.importorskip("sqlite_vec")

    from typer.testing import CliRunner

    from tome.cli import main as cli_main

    monkeypatch.setattr(cli_main, "build_embedder", lambda cfg: make_embedder(8))
    monkeypatch.setattr(cli_main, "build_reranker", lambda cfg: make_reranker(True))

    db_file = tmp_path / "cli_shell.db"
    with HybridDatabase(db_path=db_file, embedding_dim=8) as db:
        c = Chunk(
            chunk_id="s1/doc.md::0",
            doc_path="doc.md",
            doc_type=DocType.MARKDOWN,
            content="bm25 lexical search engine",
        )
        db.upsert_document(c.doc_path, c.content_hash, c.doc_type, [c], [[1.0] * 8])

    runner = CliRunner()
    res = runner.invoke(
        cli_main.app,
        ["shell", "--mode", "bm25", "--db", str(db_file)],
        input="bm25\n/status\n/exit\n",
    )
    assert res.exit_code == 0, res.output
    assert "doc.md" in res.output
    assert "Bye." in res.output
