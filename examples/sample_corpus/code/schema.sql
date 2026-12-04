CREATE TABLE documents (
    path TEXT PRIMARY KEY,
    file_hash TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id TEXT NOT NULL UNIQUE,
    doc_path TEXT NOT NULL,
    content TEXT NOT NULL,
    FOREIGN KEY (doc_path) REFERENCES documents(path) ON DELETE CASCADE
);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
    content,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
