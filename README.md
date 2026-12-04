# Tome

[![CI](https://github.com/jorge-gch/tome/actions/workflows/ci.yml/badge.svg)](https://github.com/jorge-gch/tome/actions/workflows/ci.yml)

A **100% local** hybrid search engine for technical notes (`.md`, `.tex`), PDFs, and source code (`.py`, `.js`, `.ts`, `.cpp`, `.sql`), built from scratch in Python without heavy RAG frameworks.

- **Explicit IR pipeline:** structure-aware parsing + `SQLite FTS5` (BM25) + `sqlite-vec` (dense vector search) + **Reciprocal Rank Fusion (RRF)** + **Cross-Encoder Reranking** on CPU via ONNX.
- **Single `.db` file:** relational metadata, inverted index, and vector embeddings live in one local SQLite file — no Docker, no GPU, and no API keys required.
- **Optional local RAG synthesis with Ollama:** streaming answers grounded strictly in retrieved chunks with exact citations (`[file.py:L12-L40]`, `[chapter3.pdf, p. 8]`).

---

## Architecture

```text
  Notes (.md, .tex)     PDFs (.pdf)    Code (.py, .js, .ts, .cpp, .sql)
          │                  │                         │
          ▼                  ▼                         ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  ingestion/  (SHA-256 DirectoryScanner + Format Parsers)        │
  │  · tree-sitter AST  · LaTeX/MD State Machine  · PyMuPDF         │
  └──────────────────────────────┬──────────────────────────────────┘
                                 │ Typed Chunks + Metadata
                                 ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  storage/  (Single SQLite DB + Batched FastEmbed ONNX on CPU)   │
  │  · documents / chunks (ON DELETE CASCADE)                       │
  │  · chunks_fts (FTS5 unicode61)   · chunks_vec (sqlite-vec vec0) │
  └──────────────────────────────┬──────────────────────────────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
        BM25Retriever                        VectorRetriever
      (Sanitized FTS5)                      (vec0 Cosine KNN)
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
     index · search · status            ask (strict citations)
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

### 1. Incremental Indexing
Skips unchanged files via `SHA-256`, atomically reindexes modified files, and cleans up deleted ones across all tables:
```bash
tome index ~/notes
tome status
```

### 2. Hybrid Terminal Search
```bash
# Default mode: hybrid (BM25 + Vector + RRF) + Cross-Encoder reranking
tome search "BM25 term frequency saturation k1 and length normalization b" --show-scores

# Exact identifier search filtered by document type and path prefix
tome search "compute_bm25_idf(doc_freq)" --mode bm25 --type code --path code/

# Compare retrieval strategies: bm25 | vector | hybrid | hybrid_rerank
tome search "bi-encoder vs cross-encoder trade-offs on CPU" --mode hybrid --top-k 5
```

### 3. Local RAG Synthesis with Ollama (Optional)
Requires a running local Ollama server (`ollama serve`) and any downloaded model (e.g., `ollama pull llama3.2`):
```bash
tome ask "Why does RRF use k=60 instead of calibrating raw scores?" --top-k 5
tome ask "How does FTS5 handle Spanish diacritics?" --model qwen2.5:7b
```

### 4. Environment Variables
| Variable | Default | Description |
| :--- | :--- | :--- |
| `TOME_DB_PATH` | `~/.tome/index.db` | Path to the local SQLite index file |
| `TOME_EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Multilingual ONNX embedding model (384-dim) |
| `TOME_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3-int8` | Quantized multilingual ONNX cross-encoder |
| `TOME_RRF_K` | `60` | RRF smoothing constant |
| `TOME_OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL |
| `TOME_OLLAMA_MODEL` | `llama3.2` | Default Ollama model for `tome ask` |

---

## Evaluation & Benchmark

The evaluation suite in [`src/tome/evaluation/benchmark.py`](src/tome/evaluation/benchmark.py) benchmarks all 4 retrieval modes over the reproducible mini-corpus in [`examples/sample_corpus/`](examples/sample_corpus) and 20 labeled queries in [`examples/eval_queries.json`](examples/eval_queries.json) (mixing conceptual queries, LaTeX formulas, and exact code identifiers).

Run the benchmark with real ONNX models to generate the Markdown summary table:
```bash
python -m tome.evaluation.benchmark
```

Output table format produced automatically by `benchmark.py`:

| Strategy | Recall@3 | Recall@5 | MRR | Latency p50 (ms) | Latency p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` | *run benchmark* | *-* | *-* | *-* | *-* |
| `vector` | *run benchmark* | *-* | *-* | *-* | *-* |
| `hybrid` | *run benchmark* | *-* | *-* | *-* | *-* |
| `hybrid_rerank` | *run benchmark* | *-* | *-* | *-* | *-* |

*(Metrics and latencies depend on your CPU and configured ONNX models; run the command above to populate exact numbers for your hardware).*

---

## Design Decisions

1. **No heavy RAG frameworks:** Every stage (parsing, BM25, vector KNN, RRF, reranking, and prompt synthesis) is implemented explicitly in small, typed modules, enabling per-stage latency profiling via `time.perf_counter()` and isolated ablation testing.
2. **Structure-aware chunking:** Code files are split along AST boundaries with `tree-sitter` (keeping functions and classes intact); Markdown/LaTeX notes use a state machine that never breaks fenced code blocks (```` ``` ````) or math environments (`$$...$$`, `\begin{equation}...\end{equation}`); PDFs preserve exact page numbers while stripping repetitive headers and footers.
3. **Single-file atomic SQLite storage:** `documents`, `chunks`, `chunks_fts` (`unicode61 remove_diacritics 2`), and `chunks_vec` (`vec0` cosine distance) share one WAL-mode `.db` file with atomic transactions and `ON DELETE CASCADE`.
4. **RRF + lazy CPU reranking:** Reciprocal Rank Fusion combines incompatible BM25 and cosine score scales without brittle tuning, and the cross-encoder loads lazily to rescore only the top `N` candidates.
5. **Fast, offline-friendly test suite:** Unit and integration tests use `EmbedderProtocol`, `RerankerProtocol`, and `httpx.MockTransport` to validate the full pipeline in ~1 second without downloading model weights.

---

## Testing & Linting

```bash
pytest -v
ruff check .
```
