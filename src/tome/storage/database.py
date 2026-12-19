"""Single-file SQLite hybrid storage combining relational metadata, FTS5 (BM25), and sqlite-vec."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tome.config import DEFAULT_DB_PATH
from tome.models import Chunk, ChunkMetadata, DocType

SCHEMA_VERSION = 2


@dataclass(frozen=True, slots=True)
class DatabaseStatus:
    """Snapshot of index statistics for CLI status reporting."""

    db_path: Path
    db_size_bytes: int
    total_documents: int
    documents_by_type: dict[str, int]
    total_chunks: int
    total_vectors: int
    last_updated_at: str | None


_FTS_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def serialize_f32(vector: Sequence[float]) -> bytes:
    """Pack a float sequence into IEEE-754 little-endian float32 bytes for sqlite-vec."""
    return struct.pack(f"<{len(vector)}f", *vector)


def sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 MATCH expression."""
    tokens = _FTS_TOKEN_RE.findall(query)
    if not tokens:
        return ""
    return " ".join(f'"{token}"' for token in tokens)


def _load_sqlite_vec(conn: sqlite3.Connection) -> None:
    """Load the sqlite-vec extension onto an open SQLite connection."""
    try:
        import sqlite_vec
    except ImportError as exc:
        raise RuntimeError(
            "sqlite-vec is required for HybridDatabase. "
            "Install project dependencies with `pip install -e .`."
        ) from exc

    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)


class HybridDatabase:
    """SQLite database storing documents, chunks, FTS5 inverted index, and sqlite-vec vectors."""

    def __init__(
        self,
        db_path: Path | str,
        embedding_dim: int | None = 384,
        embedding_model: str | None = None,
    ) -> None:
        if embedding_dim is not None and embedding_dim < 1:
            raise ValueError("embedding_dim must be >= 1")
        self.db_path = Path(db_path)
        self._configured_embedding_dim = embedding_dim
        self._resolved_embedding_dim = embedding_dim
        self.embedding_model = embedding_model
        self._conn: sqlite3.Connection | None = None

    @property
    def embedding_dim(self) -> int:
        """Resolved embedding dimension for the database."""
        if self._resolved_embedding_dim is None:
            self.initialize()
        assert self._resolved_embedding_dim is not None
        return self._resolved_embedding_dim

    @property
    def conn(self) -> sqlite3.Connection:
        """Return the active SQLite connection, initializing if needed."""
        if self._conn is None:
            self.initialize()
        assert self._conn is not None
        return self._conn

    def __enter__(self) -> HybridDatabase:
        self.initialize()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def initialize(self) -> None:
        """Open the database, load sqlite-vec, and create/migrate the schema."""
        if self._conn is not None:
            return

        is_memory = str(self.db_path) == ":memory:"
        if not is_memory:
            parent_dir = self.db_path.parent
            parent_existed = parent_dir.exists()
            parent_dir.mkdir(parents=True, exist_ok=True)
            if os.name == "posix" and (
                not parent_existed or parent_dir.resolve() == DEFAULT_DB_PATH.parent.resolve()
            ):
                os.chmod(parent_dir, 0o700)

        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")

        try:
            _load_sqlite_vec(conn)
            self._migrate(conn)
        except Exception:
            conn.close()
            raise

        if not is_memory and os.name == "posix" and self.db_path.exists():
            os.chmod(self.db_path, 0o600)

        self._conn = conn

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _migrate(self, conn: sqlite3.Connection) -> None:
        current_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])

        if current_version == 0:
            self._create_schema_v2(conn)
        elif current_version == 1:
            self._migrate_v1_to_v2(conn)
        elif current_version != SCHEMA_VERSION:
            raise RuntimeError(
                f"Unsupported database schema version {current_version} "
                f"(expected {SCHEMA_VERSION})."
            )

        self._validate_and_sync_meta(conn)

    def _create_schema_v2(self, conn: sqlite3.Connection) -> None:
        if self._configured_embedding_dim is None:
            raise ValueError("embedding_dim must be provided when creating a new database")

        now_iso = datetime.now(tz=UTC).isoformat()
        conn.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                root_path TEXT NOT NULL UNIQUE,
                name TEXT UNIQUE,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL DEFAULT 0,
                path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(source_id, path),
                FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_documents_source_id ON documents(source_id);

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT NOT NULL UNIQUE,
                document_id INTEGER NOT NULL,
                doc_path TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc_path ON chunks(doc_path);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                content,
                content='chunks',
                content_rowid='id',
                tokenize='unicode61 remove_diacritics 2'
            );

            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, content)
                VALUES ('delete', old.id, old.content);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, content)
                VALUES ('delete', old.id, old.content);
                INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
            END;

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
                chunk_rowid INTEGER PRIMARY KEY,
                embedding float[{self._configured_embedding_dim}] distance_metric=cosine
            );
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO sources(id, root_path, name, created_at) "
            "VALUES (0, '', '__default__', ?)",
            (now_iso,),
        )
        conn.execute(
            "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('embedding_dim', ?)",
            (str(self._configured_embedding_dim),),
        )
        if self.embedding_model is not None:
            conn.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('embedding_model', ?)",
                (self.embedding_model,),
            )
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
        conn.commit()
        self._resolved_embedding_dim = self._configured_embedding_dim

    def _migrate_v1_to_v2(self, conn: sqlite3.Connection) -> None:
        """Incrementally migrate a schema v1 database to v2 without losing existing data."""
        now_iso = datetime.now(tz=UTC).isoformat()

        # SQLite ignores PRAGMA foreign_keys = OFF inside an active transaction.
        if conn.in_transaction:
            conn.commit()
        conn.execute("PRAGMA foreign_keys = OFF;")

        try:
            conn.execute("BEGIN;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    root_path TEXT NOT NULL UNIQUE,
                    name TEXT UNIQUE,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO sources(id, root_path, name, created_at) "
                "VALUES (0, '', '__default__', ?)",
                (now_iso,),
            )

            conn.execute(
                """
                CREATE TABLE documents_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL DEFAULT 0,
                    path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(source_id, path),
                    FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                INSERT INTO documents_new(source_id, path, file_hash, doc_type, updated_at)
                SELECT 0, path, file_hash, doc_type, updated_at FROM documents
                """
            )

            # Drop old FTS triggers before rebuilding chunks so chunks_fts is not duplicated.
            conn.execute("DROP TRIGGER IF EXISTS chunks_ai;")
            conn.execute("DROP TRIGGER IF EXISTS chunks_ad;")
            conn.execute("DROP TRIGGER IF EXISTS chunks_au;")

            conn.execute(
                """
                CREATE TABLE chunks_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT NOT NULL UNIQUE,
                    document_id INTEGER NOT NULL,
                    doc_path TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                INSERT INTO chunks_new(
                    id, chunk_id, document_id, doc_path, doc_type,
                    content, metadata_json, content_hash
                )
                SELECT
                    c.id, c.chunk_id, d.id, c.doc_path, c.doc_type,
                    c.content, c.metadata_json, c.content_hash
                FROM chunks c
                JOIN documents_new d ON d.path = c.doc_path AND d.source_id = 0
                """
            )

            conn.execute("DROP TABLE chunks;")
            conn.execute("DROP TABLE documents;")
            conn.execute("ALTER TABLE documents_new RENAME TO documents;")
            conn.execute("ALTER TABLE chunks_new RENAME TO chunks;")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_source_id ON documents(source_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_path ON chunks(doc_path);")

            conn.execute(
                """
                CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
                END
                """
            )
            conn.execute(
                """
                CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                END
                """
            )
            conn.execute(
                """
                CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                    INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
                END
                """
            )

            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
            conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON;")

        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            raise RuntimeError(
                "Foreign key check failed after v1->v2 migration: "
                f"{len(fk_violations)} violation(s)"
            )

    def _validate_and_sync_meta(self, conn: sqlite3.Connection) -> None:
        dim_row = conn.execute(
            "SELECT value FROM index_meta WHERE key = 'embedding_dim'"
        ).fetchone()
        if dim_row is not None:
            stored_dim = int(dim_row["value"])
            if self._configured_embedding_dim is None:
                self._resolved_embedding_dim = stored_dim
            elif stored_dim != self._configured_embedding_dim:
                raise ValueError(
                    f"Database embedding_dim={stored_dim} does not match configured "
                    f"embedding_dim={self._configured_embedding_dim}."
                )
            else:
                self._resolved_embedding_dim = stored_dim

        model_row = conn.execute(
            "SELECT value FROM index_meta WHERE key = 'embedding_model'"
        ).fetchone()
        if self.embedding_model is not None:
            if model_row is not None:
                stored_model = str(model_row["value"])
                if stored_model != self.embedding_model:
                    raise ValueError(
                        f"Database embedding_model={stored_model!r} does not match configured "
                        f"embedding_model={self.embedding_model!r}."
                    )
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('embedding_model', ?)",
                    (self.embedding_model,),
                )
                conn.commit()

    def register_source(self, root_path: Path | str, name: str | None = None) -> int:
        """Register or fetch an indexed root directory source and return its source_id."""
        resolved = Path(root_path).resolve()
        root_str = resolved.as_posix()

        row = self.conn.execute(
            "SELECT id FROM sources WHERE root_path = ?",
            (root_str,),
        ).fetchone()
        if row is not None:
            return int(row["id"])

        now_iso = datetime.now(tz=UTC).isoformat()
        if name is not None:
            source_name = name
        else:
            base_name = resolved.name or root_str
            existing_names = {
                str(r["name"])
                for r in self.conn.execute(
                    "SELECT name FROM sources WHERE name IS NOT NULL"
                ).fetchall()
            }
            source_name = base_name
            suffix = 2
            while source_name in existing_names:
                source_name = f"{base_name}-{suffix}"
                suffix += 1

        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO sources(root_path, name, created_at) VALUES (?, ?, ?)",
                (root_str, source_name, now_iso),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    def list_sources(self) -> list[dict[str, Any]]:
        """List registered directory sources (excluding the internal sentinel source)."""
        rows = self.conn.execute(
            "SELECT id, root_path, name, created_at FROM sources WHERE id != 0 ORDER BY id"
        ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "root_path": str(row["root_path"]),
                "name": str(row["name"]) if row["name"] is not None else None,
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def get_document_hashes(self, source_id: int | None = None) -> dict[str, str]:
        """Return a mapping of indexed document paths to their stored SHA-256 hashes."""
        if source_id is not None:
            rows = self.conn.execute(
                "SELECT path, file_hash FROM documents WHERE source_id = ?",
                (source_id,),
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT path, file_hash FROM documents").fetchall()
        return {str(row["path"]): str(row["file_hash"]) for row in rows}

    def upsert_document(
        self,
        doc_path: str,
        file_hash: str,
        doc_type: DocType,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        source_id: int = 0,
    ) -> int:
        """Atomically replace a document's chunks, FTS entries, and vector embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) must have equal length"
            )

        expected_dim = self.embedding_dim
        for emb in embeddings:
            if len(emb) != expected_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {expected_dim}, got {len(emb)}"
                )

        now_iso = datetime.now(tz=UTC).isoformat()

        with self.conn:
            # 1. Remove previous vector entries for this document before cascading chunk delete.
            self.conn.execute(
                "DELETE FROM chunks_vec WHERE chunk_rowid IN ("
                "SELECT c.id FROM chunks c "
                "JOIN documents d ON d.id = c.document_id "
                "WHERE d.source_id = ? AND d.path = ?"
                ")",
                (source_id, doc_path),
            )
            # 2. Remove previous document (ON DELETE CASCADE cleans chunks + chunks_fts trigger).
            self.conn.execute(
                "DELETE FROM documents WHERE source_id = ? AND path = ?",
                (source_id, doc_path),
            )

            # 3. Insert updated document record.
            doc_cursor = self.conn.execute(
                "INSERT INTO documents(source_id, path, file_hash, doc_type, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (source_id, doc_path, file_hash, doc_type.value, now_iso),
            )
            document_id = doc_cursor.lastrowid

            # 4. Insert chunks (triggers sync chunks_fts) and corresponding vectors.
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                cursor = self.conn.execute(
                    """
                    INSERT INTO chunks(
                        chunk_id, document_id, doc_path, doc_type,
                        content, metadata_json, content_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        document_id,
                        doc_path,
                        chunk.doc_type.value,
                        chunk.content,
                        json.dumps(chunk.metadata.to_dict(), ensure_ascii=False),
                        chunk.content_hash,
                    ),
                )
                rowid = cursor.lastrowid
                self.conn.execute(
                    "INSERT INTO chunks_vec(chunk_rowid, embedding) VALUES (?, ?)",
                    (rowid, serialize_f32(embedding)),
                )

        return len(chunks)

    def delete_document(self, doc_path: str, source_id: int | None = None) -> bool:
        """Atomically remove a document and all of its chunks, FTS entries, and vectors."""
        with self.conn:
            if source_id is not None:
                self.conn.execute(
                    "DELETE FROM chunks_vec WHERE chunk_rowid IN ("
                    "SELECT c.id FROM chunks c "
                    "JOIN documents d ON d.id = c.document_id "
                    "WHERE d.source_id = ? AND d.path = ?"
                    ")",
                    (source_id, doc_path),
                )
                cursor = self.conn.execute(
                    "DELETE FROM documents WHERE source_id = ? AND path = ?",
                    (source_id, doc_path),
                )
            else:
                self.conn.execute(
                    "DELETE FROM chunks_vec WHERE chunk_rowid IN ("
                    "SELECT c.id FROM chunks c "
                    "JOIN documents d ON d.id = c.document_id "
                    "WHERE d.path = ?"
                    ")",
                    (doc_path,),
                )
                cursor = self.conn.execute("DELETE FROM documents WHERE path = ?", (doc_path,))
            return cursor.rowcount > 0

    def search_bm25(self, query: str, top_k: int = 20) -> list[tuple[Chunk, float]]:
        """Run lexical BM25 search via FTS5. Higher returned score means better relevance."""
        fts_query = sanitize_fts_query(query)
        if not fts_query or top_k < 1:
            return []

        rows = self.conn.execute(
            """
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
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts) ASC
            LIMIT ?
            """,
            (fts_query, top_k),
        ).fetchall()

        return [(self._row_to_chunk(row), float(row["score"])) for row in rows]

    def search_vector(
        self,
        query_embedding: Sequence[float],
        top_k: int = 20,
    ) -> list[tuple[Chunk, float]]:
        """Run dense cosine similarity search via sqlite-vec."""
        if top_k < 1:
            return []
        if len(query_embedding) != self.embedding_dim:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {len(query_embedding)}"
            )

        rows = self.conn.execute(
            """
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
            WHERE v.embedding MATCH ?
              AND k = ?
            ORDER BY v.distance ASC
            """,
            (serialize_f32(query_embedding), top_k),
        ).fetchall()

        return [(self._row_to_chunk(row), 1.0 - float(row["distance"])) for row in rows]

    def count_documents(self) -> int:
        """Return total number of indexed documents."""
        return int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def count_chunks(self) -> int:
        """Return total number of indexed chunks."""
        return int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def count_vectors(self) -> int:
        """Return total number of stored vectors in chunks_vec."""
        return int(self.conn.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0])

    def check_fts_integrity(self) -> None:
        """Run SQLite FTS5 integrity-check on chunks_fts."""
        self.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")

    def get_status(self) -> DatabaseStatus:
        """Return aggregate index statistics (counts by type, chunks, size, last update)."""
        rows = self.conn.execute(
            "SELECT doc_type, COUNT(*) AS cnt FROM documents GROUP BY doc_type ORDER BY doc_type"
        ).fetchall()
        docs_by_type = {str(row["doc_type"]): int(row["cnt"]) for row in rows}
        last_row = self.conn.execute("SELECT MAX(updated_at) AS last_ts FROM documents").fetchone()
        last_updated = str(last_row["last_ts"]) if (last_row and last_row["last_ts"]) else None

        size_bytes = 0
        if str(self.db_path) != ":memory:" and self.db_path.exists():
            size_bytes = self.db_path.stat().st_size

        return DatabaseStatus(
            db_path=self.db_path,
            db_size_bytes=size_bytes,
            total_documents=sum(docs_by_type.values()),
            documents_by_type=docs_by_type,
            total_chunks=self.count_chunks(),
            total_vectors=self.count_vectors(),
            last_updated_at=last_updated,
        )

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
