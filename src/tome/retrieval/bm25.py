"""Lexical BM25 retriever backed by SQLite FTS5 with safe code/error query sanitization."""

from __future__ import annotations

from tome.models import Chunk, DocType
from tome.storage.database import HybridDatabase, sanitize_fts_query

sanitize_bm25_query = sanitize_fts_query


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
        tag: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Retrieve top-k chunks ranked by descending BM25 relevance."""
        if top_k < 1:
            return []

        and_expr = sanitize_bm25_query(query, operator="AND")
        if not and_expr:
            return []

        hits = self.db.search_bm25(
            query=query,
            top_k=top_k,
            doc_type=doc_type,
            path_prefix=path_prefix,
            operator="AND",
            tag=tag,
        )
        if self.fallback_to_or and len(hits) < top_k:
            or_expr = sanitize_bm25_query(query, operator="OR")
            if or_expr and or_expr != and_expr:
                or_hits = self.db.search_bm25(
                    query=query,
                    top_k=top_k,
                    doc_type=doc_type,
                    path_prefix=path_prefix,
                    operator="OR",
                    tag=tag,
                )
                seen_ids = {chunk.chunk_id for chunk, _ in hits}
                for chunk, score in or_hits:
                    if chunk.chunk_id in seen_ids:
                        continue
                    hits.append((chunk, score))
                    seen_ids.add(chunk.chunk_id)
                    if len(hits) >= top_k:
                        break
        return hits
