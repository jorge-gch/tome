"""Dense vector nearest-neighbor retriever backed by sqlite-vec."""

from __future__ import annotations

import json
import sqlite3

from tome.models import Chunk, ChunkMetadata, DocType
from tome.storage.database import HybridDatabase, serialize_f32
from tome.storage.embedder import EmbedderProtocol


def _escape_like_prefix(prefix: str) -> str:
    escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"{escaped}%"


class VectorRetriever:
    """Execute dense cosine similarity KNN retrieval against sqlite-vec."""

    def __init__(self, db: HybridDatabase, embedder: EmbedderProtocol) -> None:
        self.db = db
        self.embedder = embedder

    def search(
        self,
        query: str,
        top_k: int = 50,
        doc_type: DocType | None = None,
        path_prefix: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Encode ``query`` and return top-k chunks ordered by descending cosine similarity."""
        if not query.strip() or top_k < 1:
            return []

        query_vec = self.embedder.embed_query(query)
        if len(query_vec) != self.db.embedding_dim:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.db.embedding_dim}, "
                f"got {len(query_vec)}"
            )

        has_filters = doc_type is not None or bool(path_prefix)
        # sqlite-vec applies k before post-join filters; over-fetch when filtering.
        knn_k = top_k * 5 if has_filters else top_k

        where_clauses = ["v.embedding MATCH ?", "k = ?"]
        params: list[object] = [serialize_f32(query_vec), knn_k]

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
                v.distance AS distance
            FROM chunks_vec v
            JOIN chunks c ON c.id = v.chunk_rowid
            WHERE {" AND ".join(where_clauses)}
            ORDER BY v.distance ASC, c.chunk_id ASC
            LIMIT ?
        """
        rows = self.db.conn.execute(sql, params).fetchall()
        return [(self._row_to_chunk(row), 1.0 - float(row["distance"])) for row in rows]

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
