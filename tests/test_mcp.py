"""Unit tests for the local stdlib-only MCP JSON-RPC 2.0 stdio server."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from tome.config import TomeConfig
from tome.generation.synthesizer import OllamaSynthesizer
from tome.mcp.server import PROTOCOL_VERSION, TomeMcpServer
from tome.models import Chunk, ChunkMetadata, DocType
from tome.retrieval.engine import HybridSearchEngine
from tome.retrieval.reranker import RerankerProtocol
from tome.storage.database import HybridDatabase
from tome.storage.embedder import EmbedderProtocol


def test_mcp_server_stdio_protocol_and_tools(
    tmp_path: Path,
    make_embedder: Callable[[int], EmbedderProtocol],
    make_reranker: Callable[[bool], RerankerProtocol],
) -> None:
    pytest.importorskip("sqlite_vec")
    httpx = pytest.importorskip("httpx")

    db_path = tmp_path / "mcp.db"
    embedder = make_embedder(8)
    reranker = make_reranker(True)
    cfg = TomeConfig(db_path=db_path, embedding_dim=8)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        ndjson = json.dumps(
            {
                "message": {"role": "assistant", "content": "BM25 uses k1 [notes/bm25.md:L1-L2]."},
                "done": True,
            }
        )
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    requests = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "tome_status", "arguments": {}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "tome_list_documents", "arguments": {"doc_type": "markdown"}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "tome_search",
                    "arguments": {"query": "BM25", "mode": "bm25", "tag": "ir"},
                },
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "tome_ask", "arguments": {"question": "What does BM25 use?"}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "unknown_tool", "arguments": {}},
            }
        ),
        json.dumps({"jsonrpc": "2.0", "id": 9, "method": "nonexistent/method"}),
        "{not valid json",
    ]
    stdin = io.StringIO("\n".join(requests) + "\n")
    stdout = io.StringIO()

    with HybridDatabase(db_path=db_path, embedding_dim=8) as db:
        c = Chunk(
            chunk_id="s1/notes/bm25.md::0",
            doc_path="notes/bm25.md",
            doc_type=DocType.MARKDOWN,
            content="# BM25\nBM25 uses term saturation parameter k1.",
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
        server = TomeMcpServer(db=db, engine=engine, synthesizer=synth)
        server.serve(stdin=stdin, stdout=stdout)

    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    # notification produces no response -> 10 responses total
    assert len(responses) == 10
    by_id = {r["id"]: r for r in responses}

    assert by_id[1]["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert by_id[2]["result"] == {}
    tool_names = [t["name"] for t in by_id[3]["result"]["tools"]]
    assert set(tool_names) == {"tome_search", "tome_status", "tome_list_documents", "tome_ask"}

    status_payload = json.loads(by_id[4]["result"]["content"][0]["text"])
    assert status_payload["total_documents"] == 1

    list_payload = json.loads(by_id[5]["result"]["content"][0]["text"])
    assert list_payload["count"] == 1

    search_payload = json.loads(by_id[6]["result"]["content"][0]["text"])
    assert len(search_payload["results"]) == 1
    assert search_payload["results"][0]["chunk"]["doc_path"] == "notes/bm25.md"

    ask_payload = json.loads(by_id[7]["result"]["content"][0]["text"])
    assert "BM25 uses k1" in ask_payload["answer"]
    assert ask_payload["sources"] == ["[notes/bm25.md:L1-L2]"]

    assert by_id[8]["result"]["isError"] is True
    assert by_id[9]["error"]["code"] == -32601
    assert by_id[None]["error"]["code"] == -32700
