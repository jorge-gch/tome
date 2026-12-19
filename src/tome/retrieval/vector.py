"""Dense vector nearest-neighbor retriever backed by sqlite-vec."""

from __future__ import annotations

from tome.models import Chunk, DocType
from tome.storage.database import HybridDatabase
from tome.storage.embedder import EmbedderProtocol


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
        tag: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Encode ``query`` and return top-k chunks ordered by descending cosine similarity."""
        if not query.strip() or top_k < 1:
            return []

        query_vec = self.embedder.embed_query(query)
        return self.db.search_vector(
            query_embedding=query_vec,
            top_k=top_k,
            doc_type=doc_type,
            path_prefix=path_prefix,
            tag=tag,
        )
