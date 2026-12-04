"""Lexical BM25 retriever backed by SQLite FTS5 with safe code/error query sanitization."""

from __future__ import annotations

import json
import re
import sqlite3

from tome.models import Chunk, ChunkMetadata, DocType
from tome.storage.database import HybridDatabase

# Matches Unicode word tokens (letters, digits, underscores) while stripping
# FTS5 syntax operators such as :, -, (, ), *, ^, +, ", [, ], {, }, /, \.
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _escape_like_prefix(prefix: str) -> str:
    escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"{escaped}%"


def sanitize_bm25_query(query: str, operator: str = "AND") -> str:
    """Sanitize raw query text into a safe FTS5 MATCH expression.

    Quoting every extracted token neutralizes FTS5 syntax characters
    (``:``, ``-``, ``(``, ``)``, ``*``, ``^``, ``"``) as well as reserved
    boolean keywords (``AND``, ``OR``, ``NOT``, ``NEAR``).
    """
    op = operator.upper()
    if op not in {"AND", "OR"}:
        raise ValueError(f"Unsupported FTS operator: {operator!r}")

    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return ""

    quoted = [f'"{token}"' for token in tokens]
    if op == "AND":
        return " ".join(quoted)
    return " OR ".join(quoted)


class BM25Retriever:
    """Execute lexical BM25 retrieval against HybridDatabase's FTS5 index."""

    def __init__(self, db: HybridDatabase, fallback_to_or: bool = True) -> None:
        self.db = db
        self.fallback_to_or = fallback_to_or

    def search(
        self,
        query: str,
        top_k: int = 50,
        doc_type: DocType | None = None,
        path_prefix: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Retrieve top-k chunks ranked by descending BM25 relevance."""
        if top_k < 1:
            return []

        and_expr = sanitize_bm25_query(query, operator="AND")
        if not and_expr:
            return []

        hits = self._run_query(and_expr, top_k=top_k, doc_type=doc_type, path_prefix=path_prefix)
        if not hits and self.fallback_to_or:
            or_expr = sanitize_bm25_query(query, operator="OR")
            if or_expr and or_expr != and_expr:
                hits = self._run_query(
                    or_expr, top_k=top_k, doc_type=doc_type, path_prefix=path_prefix
                )
        return hits

    def _run_query(
        self,
        fts_expr: str,
        top_k: int,
        doc_type: DocType | None,
        path_prefix: str | None,
    ) -> list[tuple[Chunk, float]]:
        where_clauses = ["chunks_fts MATCH ?"]
        params: list[object] = [fts_expr]

        if doc_type is not None:
            where_clauses.append("c.doc_type = ?")
            params.append(doc_type.value)

        if path_prefix:
            where_clauses.append(r"c.doc_path LIKE ? ESCAPE '\'")
            params.append(_escape_like_prefix(path_prefix))

        params.append(top_k)
        sql = f"""
            SELECT
                c.chunk_id,
                c.doc_path,
                c.doc_type,
                c.content,
                c.metadata_json,
                c.content_hash,
                -bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE {" AND ".join(where_clauses)}
            ORDER BY bm25(chunks_fts) ASC, c.chunk_id ASC
            LIMIT ?
        """
        rows = self.db.conn.execute(sql, params).fetchall()
        return [(self._row_to_chunk(row), float(row["score"])) for row in rows]

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=str(row["chunk_id"]),
            doc_path=str(row["doc_path"]),
            doc_type=DocType(row["doc_type"]),
            content=str(row["content"]),
            metadata=ChunkMetadata.from_dict(json.loads(row["metadata_json"])),
            content_hash=str(row["content_hash"]),
        )
