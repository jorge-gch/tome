# Tome

[![CI](https://github.com/jorge-gch/tome/actions/workflows/ci.yml/badge.svg)](https://github.com/jorge-gch/tome/actions/workflows/ci.yml)

A **100% local** hybrid search engine for technical notes (`.md`, `.tex`), PDFs, and source code (`.py`, `.js`, `.ts`, `.cpp`, `.sql`), built from scratch in Python without heavy RAG frameworks.

- **Explicit IR pipeline:** structure-aware parsing + `SQLite FTS5` (4-column weighted BM25) + `sqlite-vec` (dense vector search with native `doc_type` pre-filtering) + **Reciprocal Rank Fusion (RRF)** + **Cross-Encoder Reranking** on CPU via ONNX.
- **Single `.db` file (schema v3):** multi-directory `sources`, relational metadata, inverted index, and vector embeddings live in one local SQLite file (`0600` permissions on POSIX) — no Docker, no GPU, and no API keys required.
- **Optional local RAG synthesis with Ollama:** streaming answers grounded strictly in `<document>`-delimited retrieved chunks with exact citations (`[file.py:L12-L40]`, `[chapter3.pdf, p. 8]`).

---

## Architecture

```text
  Notes (.md, .tex)     PDFs (.pdf)    Code (.py, .js, .ts, .cpp, .sql)
          │                  │                         │
          ▼                  ▼                         ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  formats.py  (Single registry: ext → DocType, language, lexer)  │
  │  ingestion/  (mtime+size+SHA-256 scanner + Format Parsers)      │
  │  · tree-sitter AST + top-level/class headers + SQLite DDL       │
  │  · LaTeX/MD State Machine  · PyMuPDF header/footer stripping    │
  └──────────────────────────────┬──────────────────────────────────┘
                                 │ Typed Chunks + Metadata
                                 ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  storage/  (Single SQLite v3 DB + Global Batched FastEmbed)     │
  │  · sources / documents / chunks (ON DELETE CASCADE, v1→v2→v3)   │
  │  · chunks_fts (content, symbol, section, path; unicode61)       │
  │  · chunks_vec (vec0 cosine + doc_type metadata pre-filtering)   │
  └──────────────────────────────┬──────────────────────────────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
        BM25Retriever                        VectorRetriever
  (weighted FTS5 + AND→OR backfill)   (native doc_type + adaptive k)
              └──────────────────┬──────────────────┘
                                 ▼
                   Reciprocal Rank Fusion (RRF, k=60)
                                 │
                                 ▼
                 Cross-Encoder Reranker (fastembed ONNX)
                                 │
                ┌────────────────┴────────────────┐
                ▼                                 ▼
       CLI (Typer + Rich)              OllamaSynthesizer (httpx)
  index · search · status · list     ask (strict citations + anti-
  remove · doctor · benchmark            prompt-injection tags)
  shell (warm REPL) · watch · mcp
```

---

## Installation (3 Commands)

Requires **Python 3.11+**.

```bash
git clone https://github.com/jorge-gch/tome.git && cd tome
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
tome index examples/sample_corpus
```

*(With `uv`: `uv venv && uv pip install -e ".[dev]"` and `uv run tome index examples/sample_corpus`.)*

---

## Usage

### 1. Incremental Multi-Directory Indexing
Indexes multiple directories safely under isolated `sources`, respects `.gitignore` and `.tomeignore` rules, skips unchanged files via `mtime_ns + size_bytes` fast-path (or `--verify-hashes` for full SHA-256 verification), globally batches embeddings, and cleans up deleted files only within their own source:
```bash
tome index ~/notes
tome index ~/projects/my-app
tome index ~/notes --verify-hashes
tome status
```

Markdown YAML frontmatter (`title`, `tags` in inline `[a, b]` or bullet list format) is automatically stripped from indexed content while preserving exact original line numbers for citations.

### 2. Hybrid Terminal Search
```bash
# Default mode: hybrid (BM25 + Vector + RRF) + Cross-Encoder reranking
tome search "BM25 term frequency saturation k1 and length normalization b" --show-scores

# Exact identifier search filtered by document type, path prefix, or frontmatter tag
tome search "compute_bm25_idf(doc_freq)" --mode bm25 --type code --path code/
tome search "reciprocal rank" --tag ir

# Fast hybrid search without cross-encoder reranking, JSON/plain scripting output
tome search "bi-encoder vs cross-encoder" --no-rerank --format json
tome search "rrf_score" --mode bm25 --format plain

# Control snippet length (default: 20 lines centered on first match)
tome search "TomeConfig" --max-lines 12
tome search "TomeConfig" --full
```

### 3. Local RAG Synthesis with Ollama (Optional)
Requires a running local Ollama server (`ollama serve`) and any downloaded model (e.g., `ollama pull llama3.2`):
```bash
tome ask "Why does RRF use k=60 instead of calibrating raw scores?" --top-k 5
tome ask "How does FTS5 handle Spanish diacritics?" --model qwen2.5:7b --no-rerank
tome ask "Summarize HybridClient" --format json
```

### 4. Interactive Warm REPL, Auto-Watcher & MCP Server
```bash
# Keep ONNX embedder and reranker warm in RAM for instant repeat queries
tome shell
# Inside shell: /mode bm25 | /k 5 | /type code | /path src/ | /tag ir | /scores | /ask <q> | /status

# Auto-index on file changes (uses optional `watchfiles` via `pip install -e ".[watch]"`,
# or falls back automatically to fast stat polling)
tome watch ~/notes --interval 1.0

# Start a zero-dependency local MCP (JSON-RPC 2.0) stdio server for AI coding agents
tome mcp
```

Example MCP client configuration (`tome_search`, `tome_status`, `tome_list_documents`, `tome_ask`):
```json
{
  "mcpServers": {
    "tome": {
      "command": "tome",
      "args": ["mcp"]
    }
  }
}
```

### 5. Index Management & Diagnostics
```bash
tome --version
tome list --type code --limit 20
tome list --format json
tome remove notes/old_draft.md
tome doctor
tome doctor --check-ollama
tome benchmark
```

### 6. Configuration (TOML + Environment Variables)
Configuration loads in precedence order:
`defaults < ~/.tome/config.toml < ./.tome.toml < TOME_* env vars < CLI flags`.

Example `.tome.toml`:
```toml
[tome]
rrf_k = 60
bm25_weight = 1.0
vector_weight = 1.0
enable_rerank = true
ollama_model = "llama3.2"
```

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `TOME_DB_PATH` | `~/.tome/index.db` | Path to the local SQLite index file |
| `TOME_EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Multilingual ONNX embedding model (384-dim) |
| `TOME_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3-int8` | Quantized multilingual ONNX cross-encoder |
| `TOME_RRF_K` | `60` | RRF smoothing constant |
| `TOME_BM25_WEIGHT` | `1.0` | RRF weight for lexical BM25 rankings |
| `TOME_VECTOR_WEIGHT` | `1.0` | RRF weight for dense vector rankings |
| `TOME_ENABLE_RERANK` | `true` | Toggle cross-encoder reranking |
| `TOME_OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL (`http`/`https` validated) |
| `TOME_OLLAMA_MODEL` | `llama3.2` | Default Ollama model for `tome ask` |

---

## Evaluation & Benchmark

The evaluation suite in [`src/tome/evaluation/benchmark.py`](src/tome/evaluation/benchmark.py) benchmarks all 4 retrieval modes (with ONNX warm-up prior to latency timing) over the reproducible mini-corpus in [`examples/sample_corpus/`](examples/sample_corpus) (Markdown, LaTeX, PDF, Python, TypeScript, C++, and SQL) and 22 labeled queries in [`examples/eval_queries.json`](examples/eval_queries.json).

Run the benchmark with real ONNX models to generate the Markdown summary table:
```bash
tome benchmark
# or: python -m tome.evaluation.benchmark
```

| Strategy | Recall@3 | Recall@5 | MRR | Latency p50 (ms) | Latency p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` | *run benchmark* | *-* | *-* | *-* | *-* |
| `vector` | *run benchmark* | *-* | *-* | *-* | *-* |
| `hybrid` | *run benchmark* | *-* | *-* | *-* | *-* |
| `hybrid_rerank` | *run benchmark* | *-* | *-* | *-* | *-* |

*(Metrics and latencies depend on your CPU and configured ONNX models; run the command above to populate exact numbers for your hardware.)*

---

## Design Decisions

1. **No heavy RAG frameworks:** Every stage (parsing, BM25, vector KNN, RRF, reranking, and prompt synthesis) is implemented explicitly in small, typed modules, enabling per-stage latency profiling via `time.perf_counter()` and isolated ablation testing.
2. **Structure-aware chunking:** Code files are split along AST boundaries with `tree-sitter` (preserving functions, classes, oversized class headers/attributes, top-level constants, and SQL/SQLite DDL); Markdown/LaTeX notes use a state machine that never breaks fenced code blocks or math environments; PDFs preserve exact page numbers while stripping repetitive headers and footers.
3. **Single-file atomic SQLite v3 storage:** `sources`, `documents`, `chunks`, `chunks_fts` (`unicode61 remove_diacritics 2`, weighted across content/symbol/section/path), and `chunks_vec` (`vec0` cosine distance with native `doc_type` pre-filtering) share one WAL-mode `.db` file with automatic `v1 → v2 → v3` migrations, model/dimension validation, and `0600` POSIX permissions.
4. **RRF + lazy CPU reranking:** Reciprocal Rank Fusion combines incompatible BM25 and cosine score scales with configurable weights, and the cross-encoder loads lazily to rescore only the top `N` candidates.
5. **Fast, offline-friendly test suite:** Unit and integration tests use `EmbedderProtocol`, `RerankerProtocol`, and `httpx.MockTransport` to validate the full pipeline in ~1–2 seconds without downloading model weights.

---

## Testing, Linting & Type Checking

```bash
pytest -v --cov=tome --cov-report=term-missing
ruff check src tests
mypy src tests
```
