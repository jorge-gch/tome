"""Local MCP (Model Context Protocol) stdio server exposing Tome search tools."""

from __future__ import annotations

import json
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from typing import Any, TextIO

from tome.generation.synthesizer import (
    INSUFFICIENT_EVIDENCE_MSG,
    OllamaError,
    OllamaSynthesizer,
    format_citation,
)
from tome.models import DocType
from tome.retrieval.engine import HybridSearchEngine, SearchMode
from tome.storage.database import HybridDatabase

PROTOCOL_VERSION = "2024-11-05"


def _server_version() -> str:
    try:
        return pkg_version("tome")
    except PackageNotFoundError:
        return "0.1.0"


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_text_result(payload: Any, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


def _build_tool_definitions() -> list[dict[str, Any]]:
    doc_type_enum = [t.value for t in DocType]
    mode_enum = [m.value for m in SearchMode]
    return [
        {
            "name": "tome_search",
            "description": (
                "Search the local Tome hybrid index (BM25 + vector + RRF + optional rerank) "
                "across technical notes, PDFs, and source code."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "mode": {
                        "type": "string",
                        "enum": mode_enum,
                        "default": SearchMode.HYBRID_RERANK.value,
                    },
                    "top_k": {"type": "integer", "minimum": 1, "default": 5},
                    "doc_type": {"type": "string", "enum": doc_type_enum},
                    "path_prefix": {"type": "string"},
                    "tag": {"type": "string"},
                },
                "required": ["query"],
            },
        },
        {
            "name": "tome_status",
            "description": "Return statistics for the local Tome SQLite index.",
            "inputSchema": {
                "type": "object",
                "properties": {},
            },
        },
        {
            "name": "tome_list_documents",
            "description": "List documents currently indexed in Tome.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "doc_type": {"type": "string", "enum": doc_type_enum},
                    "path_prefix": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1},
                },
            },
        },
        {
            "name": "tome_ask",
            "description": (
                "Answer a technical question strictly from indexed Tome fragments with exact "
                "citations using the local Ollama server."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Technical question."},
                    "mode": {
                        "type": "string",
                        "enum": mode_enum,
                        "default": SearchMode.HYBRID_RERANK.value,
                    },
                    "top_k": {"type": "integer", "minimum": 1, "default": 5},
                    "doc_type": {"type": "string", "enum": doc_type_enum},
                    "path_prefix": {"type": "string"},
                    "tag": {"type": "string"},
                    "model": {"type": "string"},
                },
                "required": ["question"],
            },
        },
    ]


class TomeMcpServer:
    """Line-delimited JSON-RPC 2.0 MCP server over stdio."""

    def __init__(
        self,
        db: HybridDatabase,
        engine: HybridSearchEngine,
        synthesizer: OllamaSynthesizer | None = None,
    ) -> None:
        self.db = db
        self.engine = engine
        self.synthesizer = synthesizer

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Handle a single parsed JSON-RPC 2.0 message. Returns None for notifications."""
        method = request.get("method")
        has_id = "id" in request
        req_id = request.get("id")
        params = request.get("params") or {}

        if not has_id or (isinstance(method, str) and method.startswith("notifications/")):
            return None

        if method == "initialize":
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "tome", "version": _server_version()},
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": _build_tool_definitions()})

        if method == "tools/call":
            if not isinstance(params, dict):
                return _jsonrpc_error(req_id, -32602, "Invalid params")
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                return _jsonrpc_error(req_id, -32602, "Invalid tool call params")
            return _jsonrpc_result(req_id, self._dispatch_tool(tool_name, arguments))

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "tome_status":
                st = self.db.get_status()
                return _tool_text_result(
                    {
                        "db_path": str(st.db_path),
                        "db_size_bytes": st.db_size_bytes,
                        "embedding_model": st.embedding_model,
                        "embedding_dim": st.embedding_dim,
                        "sources_count": st.sources_count,
                        "last_updated_at": st.last_updated_at,
                        "total_documents": st.total_documents,
                        "documents_by_type": st.documents_by_type,
                        "total_chunks": st.total_chunks,
                        "total_vectors": st.total_vectors,
                    }
                )

            if name == "tome_list_documents":
                raw_type = args.get("doc_type")
                doc_type = DocType(raw_type) if raw_type is not None else None
                path_prefix = str(args["path_prefix"]) if args.get("path_prefix") else None
                raw_limit = args.get("limit")
                limit = int(raw_limit) if raw_limit is not None else None
                docs = self.db.list_documents(
                    doc_type=doc_type,
                    path_prefix=path_prefix,
                    limit=limit,
                )
                return _tool_text_result({"count": len(docs), "documents": docs})

            if name == "tome_search":
                query = args.get("query")
                if not isinstance(query, str) or not query.strip():
                    return _tool_text_result("Argument 'query' must be a non-empty string.", True)
                mode = SearchMode(args.get("mode", SearchMode.HYBRID_RERANK.value))
                top_k = int(args.get("top_k", 5))
                raw_type = args.get("doc_type")
                doc_type = DocType(raw_type) if raw_type is not None else None
                path_prefix = str(args["path_prefix"]) if args.get("path_prefix") else None
                tag = str(args["tag"]) if args.get("tag") else None

                results, metrics = self.engine.search(
                    query=query,
                    mode=mode,
                    top_k=top_k,
                    doc_type=doc_type,
                    path_prefix=path_prefix,
                    tag=tag,
                )
                return _tool_text_result(
                    {
                        "query": query,
                        "mode": mode.value,
                        "metrics": metrics.to_dict(),
                        "results": [r.to_dict() for r in results],
                    }
                )

            if name == "tome_ask":
                question = args.get("question")
                if not isinstance(question, str) or not question.strip():
                    return _tool_text_result(
                        "Argument 'question' must be a non-empty string.", True
                    )
                if self.synthesizer is None:
                    return _tool_text_result("Ollama synthesizer is not configured.", True)
                mode = SearchMode(args.get("mode", SearchMode.HYBRID_RERANK.value))
                top_k = int(args.get("top_k", 5))
                raw_type = args.get("doc_type")
                doc_type = DocType(raw_type) if raw_type is not None else None
                path_prefix = str(args["path_prefix"]) if args.get("path_prefix") else None
                tag = str(args["tag"]) if args.get("tag") else None
                model_override = args.get("model")

                synth = self.synthesizer
                if isinstance(model_override, str) and model_override.strip():
                    synth = OllamaSynthesizer(
                        base_url=self.synthesizer.base_url,
                        model=model_override.strip(),
                        timeout_s=self.synthesizer.timeout_s,
                        transport=self.synthesizer.transport,
                    )

                results, metrics = self.engine.search(
                    query=question,
                    mode=mode,
                    top_k=top_k,
                    doc_type=doc_type,
                    path_prefix=path_prefix,
                    tag=tag,
                )
                answer = (
                    INSUFFICIENT_EVIDENCE_MSG
                    if not results
                    else synth.synthesize(question=question, results=results)
                )
                return _tool_text_result(
                    {
                        "question": question,
                        "model": synth.model,
                        "answer": answer,
                        "sources": [format_citation(r.chunk) for r in results],
                        "metrics": metrics.to_dict(),
                    }
                )

            return _tool_text_result(f"Unknown tool: {name}", is_error=True)
        except (ValueError, OllamaError) as exc:
            return _tool_text_result(str(exc), is_error=True)

    def serve(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Read line-delimited JSON-RPC 2.0 requests from stdin and write responses to stdout."""
        in_stream = sys.stdin if stdin is None else stdin
        out_stream = sys.stdout if stdout is None else stdout

        for raw_line in in_stream:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                message = json.loads(stripped)
            except json.JSONDecodeError as exc:
                response = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
                out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            if not isinstance(message, dict):
                response = _jsonrpc_error(None, -32600, "Invalid Request")
                out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            reply = self.handle_request(message)
            if reply is not None:
                out_stream.write(json.dumps(reply, ensure_ascii=False) + "\n")
                out_stream.flush()
