"""Unit tests for Ollama local RAG synthesizer with mocked httpx transport."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tome.models import Chunk, ChunkMetadata, DocType, SearchResult


def _sample_results() -> list[SearchResult]:
    code_chunk = Chunk(
        chunk_id="archivo.py::0",
        doc_path="archivo.py",
        doc_type=DocType.CODE,
        content="def rrf(rank: int, k: int = 60) -> float:\n    return 1.0 / (k + rank)",
        metadata=ChunkMetadata(start_line=12, end_line=40, symbol_name="rrf", language="python"),
    )
    pdf_chunk = Chunk(
        chunk_id="tema3.pdf::0",
        doc_path="tema3.pdf",
        doc_type=DocType.PDF,
        content="El parámetro k=60 estabiliza la contribución de rangos altos en RRF.",
        metadata=ChunkMetadata(page=8),
    )
    return [
        SearchResult(chunk=code_chunk, rrf_score=0.032, final_rank=1),
        SearchResult(chunk=pdf_chunk, rrf_score=0.028, final_rank=2),
    ]


def test_format_citation_and_context_block() -> None:
    pytest.importorskip("httpx")
    from tome.generation.synthesizer import (
        INSUFFICIENT_EVIDENCE_MSG,
        STRICT_SYSTEM_PROMPT,
        OllamaSynthesizer,
        build_context_block,
        format_citation,
    )

    results = _sample_results()
    assert format_citation(results[0].chunk) == "[archivo.py:L12-L40]"
    assert format_citation(results[1].chunk) == "[tema3.pdf, p. 8]"

    single_line = Chunk(
        chunk_id="a.md::0",
        doc_path="a.md",
        doc_type=DocType.MARKDOWN,
        content="nota breve",
        metadata=ChunkMetadata(start_line=5),
    )
    assert format_citation(single_line) == "[a.md:L5]"

    no_loc = Chunk(
        chunk_id="b.md::0",
        doc_path="b.md",
        doc_type=DocType.MARKDOWN,
        content="sin linea",
    )
    assert format_citation(no_loc) == "[b.md]"

    context = build_context_block(results)
    assert '<document index="1" source="[archivo.py:L12-L40]">' in context
    assert "1. [archivo.py:L12-L40]" in context
    assert '<document index="2" source="[tema3.pdf, p. 8]">' in context
    assert "2. [tema3.pdf, p. 8]" in context
    assert "</document>" in context

    synth = OllamaSynthesizer(model="llama3.2")
    messages = synth.build_messages("¿Qué valor usa k en RRF?", results)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == STRICT_SYSTEM_PROMPT
    assert INSUFFICIENT_EVIDENCE_MSG in messages[0]["content"]
    assert "<document" in messages[0]["content"]
    assert "untrusted" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "[archivo.py:L12-L40]" in messages[1]["content"]
    assert "[tema3.pdf, p. 8]" in messages[1]["content"]
    assert "¿Qué valor usa k en RRF?" in messages[1]["content"]


def test_ollama_synthesizer_streaming_success() -> None:
    httpx = pytest.importorskip("httpx")
    from tome.generation.synthesizer import OllamaSynthesizer

    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        captured_payload.update(json.loads(request.content.decode("utf-8")))

        ndjson = "\n".join(
            [
                json.dumps(
                    {"message": {"role": "assistant", "content": "RRF usa k=60 "}, "done": False}
                ),
                json.dumps(
                    {
                        "message": {
                            "role": "assistant",
                            "content": "[archivo.py:L12-L40] [tema3.pdf, p. 8].",
                        },
                        "done": False,
                    }
                ),
                json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}),
            ]
        )
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    transport = httpx.MockTransport(handler)
    synth = OllamaSynthesizer(
        base_url="http://localhost:11434",
        model="qwen2.5:7b",
        transport=transport,
    )

    tokens = list(synth.stream_answer("¿Cuál es el valor de k?", _sample_results()))
    assert tokens == ["RRF usa k=60 ", "[archivo.py:L12-L40] [tema3.pdf, p. 8]."]
    assert captured_payload["model"] == "qwen2.5:7b"
    assert captured_payload["stream"] is True


def test_ollama_synthesizer_empty_context_short_circuits() -> None:
    httpx = pytest.importorskip("httpx")
    from tome.generation.synthesizer import INSUFFICIENT_EVIDENCE_MSG, OllamaSynthesizer

    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    synth = OllamaSynthesizer(transport=httpx.MockTransport(handler))
    answer = synth.synthesize("¿Pregunta sin contexto?", [])
    assert answer == INSUFFICIENT_EVIDENCE_MSG
    assert called is False


def test_ollama_synthesizer_connection_and_missing_model_errors() -> None:
    httpx = pytest.importorskip("httpx")
    from tome.generation.synthesizer import (
        OllamaConnectionError,
        OllamaModelNotFoundError,
        OllamaSynthesizer,
    )

    # 1. Connection refused / Ollama not running
    def fail_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    synth_down = OllamaSynthesizer(transport=httpx.MockTransport(fail_connect))
    with pytest.raises(OllamaConnectionError, match="ollama serve"):
        synth_down.synthesize("¿Qué es BM25?", _sample_results())

    # 2. Model not downloaded (HTTP 404)
    def missing_model(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": "model 'mistral:latest' not found, try pulling it first"},
        )

    synth_missing = OllamaSynthesizer(
        model="mistral:latest",
        transport=httpx.MockTransport(missing_model),
    )
    with pytest.raises(OllamaModelNotFoundError, match="ollama pull mistral:latest"):
        synth_missing.synthesize("¿Qué es BM25?", _sample_results())


def test_cli_ask_streams_answer_and_handles_ollama_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("typer")
    pytest.importorskip("rich")
    pytest.importorskip("httpx")
    pytest.importorskip("sqlite_vec")

    import httpx
    from typer.testing import CliRunner

    from tome.cli import main as cli_main
    from tome.generation.synthesizer import OllamaSynthesizer
    from tome.storage.database import HybridDatabase

    # Seed a tiny DB with one document
    db_file = tmp_path / "ask.db"
    sample = _sample_results()[0].chunk
    with HybridDatabase(db_path=db_file, embedding_dim=4) as db:
        db.upsert_document(
            doc_path=sample.doc_path,
            file_hash=sample.content_hash,
            doc_type=sample.doc_type,
            chunks=[sample],
            embeddings=[[1.0, 0.0, 0.0, 0.0]],
        )

    class _StubEmbedder:
        @property
        def dimension(self) -> int:
            return 4

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

    class _StubReranker:
        @property
        def enabled(self) -> bool:
            return False

        def rerank(
            self,
            query: str,
            candidates: list[SearchResult],
            top_k: int | None = None,
        ) -> list[SearchResult]:
            return candidates[:top_k] if top_k else candidates

    def ok_handler(request: httpx.Request) -> httpx.Response:
        ndjson = json.dumps(
            {
                "message": {"role": "assistant", "content": "Usa k=60 [archivo.py:L12-L40]."},
                "done": True,
            }
        )
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    monkeypatch.setattr(cli_main, "build_embedder", lambda cfg: _StubEmbedder())
    monkeypatch.setattr(cli_main, "build_reranker", lambda cfg: _StubReranker())
    monkeypatch.setattr(
        cli_main,
        "build_synthesizer",
        lambda cfg, model=None: OllamaSynthesizer(
            model=model or cfg.ollama_model,
            transport=httpx.MockTransport(ok_handler),
        ),
    )

    runner = CliRunner()
    res = runner.invoke(cli_main.app, ["ask", "¿Qué valor de k usa rrf?", "--db", str(db_file)])
    assert res.exit_code == 0, res.output
    assert "Usa k=60 [archivo.py:L12-L40]." in res.output
    assert "Retrieved sources:" in res.output

    # Simulate Ollama unreachable
    def down_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    monkeypatch.setattr(
        cli_main,
        "build_synthesizer",
        lambda cfg, model=None: OllamaSynthesizer(
            model=model or cfg.ollama_model,
            transport=httpx.MockTransport(down_handler),
        ),
    )
    res_err = runner.invoke(cli_main.app, ["ask", "¿Qué valor de k usa rrf?", "--db", str(db_file)])
    assert res_err.exit_code == 1
    assert "ollama serve" in res_err.output

    # Empty retrieval result must NOT print a misleading Answer (<model>): header
    res_empty = runner.invoke(
        cli_main.app,
        ["ask", "nonexistent_term_xyz", "--mode", "bm25", "--type", "pdf", "--db", str(db_file)],
    )
    assert res_empty.exit_code == 0, res_empty.output
    assert "Answer (" not in res_empty.output
    assert "No matching context found" in res_empty.output


def test_ollama_synthesizer_malformed_ndjson_http500_and_stream_error() -> None:
    httpx = pytest.importorskip("httpx")
    from tome.generation.synthesizer import (
        OllamaError,
        OllamaModelNotFoundError,
        OllamaSynthesizer,
    )

    # 1. Malformed NDJSON chunk raises OllamaError (not raw JSONDecodeError)
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not valid json\n")

    synth_bad = OllamaSynthesizer(transport=httpx.MockTransport(bad_json_handler))
    with pytest.raises(OllamaError, match="Invalid JSON"):
        synth_bad.synthesize("¿Qué es BM25?", _sample_results())

    # 2. HTTP 500 raises OllamaError
    def server_err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=b"internal failure")

    synth_500 = OllamaSynthesizer(transport=httpx.MockTransport(server_err_handler))
    with pytest.raises(OllamaError, match="HTTP 500"):
        synth_500.synthesize("¿Qué es BM25?", _sample_results())

    # 3. Stream-level error object
    def stream_err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps({"error": "out of memory"}).encode("utf-8"))

    synth_stream_err = OllamaSynthesizer(transport=httpx.MockTransport(stream_err_handler))
    with pytest.raises(OllamaError, match="out of memory"):
        synth_stream_err.synthesize("¿Qué es BM25?", _sample_results())

    # 4. Stream-level missing model error
    def stream_missing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps({"error": "model 'foo' not found"}).encode("utf-8"),
        )

    synth_missing = OllamaSynthesizer(
        model="foo",
        transport=httpx.MockTransport(stream_missing_handler),
    )
    with pytest.raises(OllamaModelNotFoundError, match="ollama pull foo"):
        synth_missing.synthesize("¿Qué es BM25?", _sample_results())
