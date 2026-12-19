"""Typer + Rich command-line interface for Tome."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import replace
from enum import StrEnum
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from tome.config import TomeConfig, is_local_url
from tome.formats import EXTENSION_TO_LEXER
from tome.generation.synthesizer import (
    INSUFFICIENT_EVIDENCE_MSG,
    OllamaError,
    OllamaSynthesizer,
    format_citation,
)
from tome.models import Chunk, DocType, SearchMetrics, SearchResult
from tome.retrieval.engine import HybridSearchEngine, SearchMode
from tome.retrieval.reranker import CrossEncoderReranker, RerankerProtocol
from tome.storage.database import HybridDatabase
from tome.storage.embedder import EmbedderProtocol, FastEmbedder
from tome.storage.indexer import IncrementalIndexer


class OutputFormat(StrEnum):
    """Output rendering format for CLI commands."""

    RICH = "rich"
    JSON = "json"
    PLAIN = "plain"


_DOC_TYPE_BORDER: dict[DocType, str] = {
    DocType.CODE: "cyan",
    DocType.MARKDOWN: "blue",
    DocType.LATEX: "magenta",
    DocType.PDF: "green",
}

_QUERY_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

app = typer.Typer(
    name="tome",
    help="Local-first hybrid search engine (BM25 + Vector + RRF + Rerank) for notes, PDFs & code.",
    no_args_is_help=True,
)
console = Console()


def _get_version() -> str:
    try:
        return pkg_version("tome")
    except PackageNotFoundError:
        return "0.1.0"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"tome {_get_version()}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show Tome version and exit.",
        ),
    ] = None,
) -> None:
    """Tome local-first hybrid search engine CLI."""


def build_embedder(config: TomeConfig) -> EmbedderProtocol:
    """Factory for the dense embedder (overridable in tests)."""
    return FastEmbedder(
        model_name=config.embedding_model,
        dimension=config.embedding_dim,
        batch_size=config.embedding_batch_size,
    )


def build_reranker(config: TomeConfig) -> RerankerProtocol:
    """Factory for the cross-encoder reranker (overridable in tests)."""
    return CrossEncoderReranker(
        model_name=config.reranker_model,
        enabled=config.enable_rerank,
    )


def build_synthesizer(config: TomeConfig, model: str | None = None) -> OllamaSynthesizer:
    """Factory for the local Ollama synthesizer (overridable in tests)."""
    return OllamaSynthesizer(
        base_url=config.ollama_base_url,
        model=model or config.ollama_model,
        timeout_s=config.ollama_timeout_s,
    )


def _resolve_config(db: Path | None) -> TomeConfig:
    try:
        config = TomeConfig.load()
    except ValueError as exc:
        console.print(f"[red]Configuration error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    if db is not None:
        config = replace(config, db_path=db.expanduser())
    return config


def _require_db(config: TomeConfig) -> None:
    if not config.db_path.exists():
        console.print(
            f"[red]Error:[/red] Index not found at {escape(str(config.db_path))}. "
            "Run `tome index <path>` first."
        )
        raise typer.Exit(code=1)


def _format_location(chunk: Chunk) -> str:
    meta = chunk.metadata
    parts: list[str] = [chunk.doc_path]
    if meta.page is not None:
        parts.append(f"p.{meta.page}")
    elif meta.start_line is not None and meta.end_line is not None:
        parts.append(f"L{meta.start_line}-{meta.end_line}")
    elif meta.start_line is not None:
        parts.append(f"L{meta.start_line}")

    if meta.symbol_name:
        parts.append(f"[{meta.symbol_name}]")
    elif meta.section_path:
        parts.append(" > ".join(meta.section_path))

    return " · ".join(parts)


def _format_title_link(chunk: Chunk) -> str:
    location = escape(_format_location(chunk))
    source_root = chunk.metadata.extra.get("source_root")
    if isinstance(source_root, str) and source_root:
        try:
            uri = (Path(source_root) / chunk.doc_path).resolve().as_uri()
            return f"[link={escape(uri)}]{location}[/link]"
        except ValueError:
            pass
    return location


def _format_scores(result: SearchResult) -> str:
    entries: list[str] = []
    if result.bm25_score is not None:
        entries.append(f"BM25={result.bm25_score:.3f}")
    if result.vector_score is not None:
        entries.append(f"Vec={result.vector_score:.3f}")
    if result.rrf_score is not None:
        entries.append(f"RRF={result.rrf_score:.4f}")
    if result.rerank_score is not None:
        entries.append(f"Rerank={result.rerank_score:.4f}")
    return " | ".join(entries)


def _primary_score(result: SearchResult) -> float:
    for score in (result.rerank_score, result.rrf_score, result.vector_score, result.bm25_score):
        if score is not None:
            return score
    return 0.0


def _select_snippet_window(
    lines: list[str],
    query: str,
    max_lines: int,
    full: bool,
) -> tuple[list[str], int, int]:
    """Return ``(visible_lines, start_offset, omitted_count)`` centered on first query hit."""
    total = len(lines)
    if full or total <= max_lines:
        return lines, 0, 0

    tokens = [t.lower() for t in _QUERY_TOKEN_RE.findall(query) if len(t) >= 2]
    hit_idx = 0
    if tokens:
        for idx, line in enumerate(lines):
            lowered = line.lower()
            if any(tok in lowered for tok in tokens):
                hit_idx = idx
                break

    half = max_lines // 2
    start = max(0, hit_idx - half)
    end = start + max_lines
    if end > total:
        end = total
        start = max(0, end - max_lines)

    return lines[start:end], start, total - (end - start)


def _highlight_text(text: str, query: str) -> Text:
    rich_text = Text(text)
    tokens = sorted(
        {t for t in _QUERY_TOKEN_RE.findall(query) if len(t) >= 2},
        key=len,
        reverse=True,
    )
    if not tokens:
        return rich_text
    pattern = re.compile("|".join(re.escape(tok) for tok in tokens), re.IGNORECASE)
    for match in pattern.finditer(text):
        rich_text.stylize("bold yellow", match.start(), match.end())
    return rich_text


def _render_chunk_body(
    chunk: Chunk,
    query: str = "",
    max_lines: int = 20,
    full: bool = False,
) -> Syntax | Text | Group:
    lines = chunk.content.splitlines()
    visible, offset, omitted = _select_snippet_window(
        lines=lines, query=query, max_lines=max_lines, full=full
    )
    snippet = "\n".join(visible)
    note = (
        Text(f"... ({omitted} more line(s); use --full to show all)", style="dim")
        if omitted > 0
        else None
    )

    if chunk.doc_type is DocType.CODE:
        lexer = chunk.metadata.language or EXTENSION_TO_LEXER.get(
            Path(chunk.doc_path).suffix.lower(), "text"
        )
        syntax = Syntax(
            snippet,
            lexer,
            line_numbers=True,
            start_line=(chunk.metadata.start_line or 1) + offset,
            word_wrap=True,
        )
        return Group(syntax, note) if note is not None else syntax

    body = _highlight_text(snippet, query)
    return Group(body, note) if note is not None else body


def _render_latency_footer(
    metrics: SearchMetrics,
    mode: SearchMode,
    count: int,
    rerank_note: str = "",
) -> None:
    note_part = f" ({rerank_note})" if rerank_note else ""
    console.print(
        f"[dim]{count} result(s) · mode={mode.value}{note_part} · "
        f"total={metrics.total_ms:.1f}ms "
        f"(bm25={metrics.bm25_ms:.1f}ms, vector={metrics.vector_ms:.1f}ms, "
        f"rrf={metrics.rrf_ms:.1f}ms, rerank={metrics.rerank_ms:.1f}ms)[/dim]"
    )


def _emit_json(payload: object) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


@app.command("index")
def index_command(
    path: Annotated[Path, typer.Argument(help="Root directory to index.")],
    verify_hashes: Annotated[
        bool,
        typer.Option(
            "--verify-hashes",
            help="Force SHA-256 re-hashing even when mtime and size are unchanged.",
        ),
    ] = False,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Custom SQLite index file path."),
    ] = None,
) -> None:
    """Incrementally index a directory of notes, PDFs, and source code."""
    target = path.expanduser()
    if not target.is_dir():
        console.print(f"[red]Error:[/red] Path is not a valid directory: {escape(str(target))}")
        raise typer.Exit(code=1)

    config = _resolve_config(db)
    embedder = build_embedder(config)

    try:
        with HybridDatabase(
            db_path=config.db_path,
            embedding_dim=embedder.dimension,
            embedding_model=config.embedding_model,
        ) as database:
            indexer = IncrementalIndexer(db=database, embedder=embedder, config=config)

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task_id = progress.add_task("Scanning and indexing files...", total=None)

                def on_progress(completed: int, total: int, current_file: str) -> None:
                    progress.update(
                        task_id,
                        total=total,
                        completed=completed,
                        description=f"Indexing {escape(current_file)}",
                    )

                stats = indexer.index_directory(
                    target,
                    on_progress=on_progress,
                    verify_hashes=verify_hashes,
                )
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    summary = Table(
        title=f"Indexing summary ({escape(str(config.db_path))})",
        show_header=True,
    )
    summary.add_column("Metric", style="bold cyan")
    summary.add_column("Count", justify="right")
    summary.add_row("New indexed", str(stats.indexed_new))
    summary.add_row("Modified reindexed", str(stats.reindexed_modified))
    summary.add_row("Skipped (unchanged)", str(stats.skipped_unchanged))
    summary.add_row("Deleted", str(stats.deleted))
    summary.add_row("Chunks written", str(stats.chunks_written))
    summary.add_row("Errors", str(len(stats.failed_files)))
    console.print(summary)

    for rel_path, error_msg in stats.failed_files:
        console.print(f"[yellow]Warning:[/yellow] {escape(rel_path)}: {escape(error_msg)}")


@app.command("search")
def search_command(
    query: Annotated[str, typer.Argument(help="Search query.")],
    mode: Annotated[
        SearchMode,
        typer.Option("--mode", "-m", help="Mode: bm25, vector, hybrid, or hybrid_rerank."),
    ] = SearchMode.HYBRID_RERANK,
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, help="Maximum number of results."),
    ] = 10,
    doc_type: Annotated[
        DocType | None,
        typer.Option("--type", "-t", help="Filter by type: code, markdown, latex, or pdf."),
    ] = None,
    path_prefix: Annotated[
        str | None,
        typer.Option("--path", "-p", help="Filter by document path prefix."),
    ] = None,
    tag: Annotated[
        str | None,
        typer.Option("--tag", help="Filter by Markdown frontmatter tag."),
    ] = None,
    show_scores: Annotated[
        bool,
        typer.Option("--show-scores", help="Show per-stage scores on each result panel."),
    ] = False,
    no_rerank: Annotated[
        bool,
        typer.Option("--no-rerank", help="Skip cross-encoder reranking for faster queries."),
    ] = False,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", "-f", help="Output format: rich, json, or plain."),
    ] = OutputFormat.RICH,
    max_lines: Annotated[
        int,
        typer.Option("--max-lines", min=1, help="Maximum lines displayed per result snippet."),
    ] = 20,
    full: Annotated[
        bool,
        typer.Option("--full", help="Show complete chunk contents without truncation."),
    ] = False,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Custom SQLite index file path."),
    ] = None,
) -> None:
    """Search the local hybrid index and display ranked results with stage latencies."""
    config = _resolve_config(db)
    _require_db(config)

    effective_mode = (
        SearchMode.HYBRID if (no_rerank and mode is SearchMode.HYBRID_RERANK) else mode
    )
    rerank_note = (
        "rerank disabled"
        if (effective_mode is SearchMode.HYBRID_RERANK and not config.enable_rerank)
        else ""
    )

    embedder = build_embedder(config)
    reranker = build_reranker(config)

    try:
        with HybridDatabase(
            db_path=config.db_path,
            embedding_dim=embedder.dimension,
            embedding_model=config.embedding_model,
        ) as database:
            engine = HybridSearchEngine(
                db=database,
                embedder=embedder,
                config=config,
                reranker=reranker,
            )
            results, metrics = engine.search(
                query=query,
                mode=effective_mode,
                top_k=top_k,
                doc_type=doc_type,
                path_prefix=path_prefix,
                tag=tag,
            )
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if output_format is OutputFormat.JSON:
        _emit_json(
            {
                "query": query,
                "mode": effective_mode.value,
                "metrics": metrics.to_dict(),
                "results": [r.to_dict() for r in results],
            }
        )
        return

    if output_format is OutputFormat.PLAIN:
        for result in results:
            first_line = (result.chunk.content.splitlines() or [""])[0].strip()
            score = _primary_score(result)
            sys.stdout.write(f"{_format_location(result.chunk)}\t{score:.4f}\t{first_line}\n")
        return

    if not results:
        console.print(f"[yellow]No results for:[/yellow] {escape(repr(query))}")
        _render_latency_footer(metrics, effective_mode, 0, rerank_note=rerank_note)
        return

    for result in results:
        title = f"[bold]#{result.final_rank}[/bold] {_format_title_link(result.chunk)}"
        subtitle = _format_scores(result) if show_scores else result.chunk.doc_type.value
        panel = Panel(
            _render_chunk_body(result.chunk, query=query, max_lines=max_lines, full=full),
            title=title,
            title_align="left",
            subtitle=subtitle,
            subtitle_align="right",
            border_style=_DOC_TYPE_BORDER.get(result.chunk.doc_type, "blue"),
        )
        console.print(panel)

    _render_latency_footer(metrics, effective_mode, len(results), rerank_note=rerank_note)


@app.command("status")
def status_command(
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", "-f", help="Output format: rich or json."),
    ] = OutputFormat.RICH,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Custom SQLite index file path."),
    ] = None,
) -> None:
    """Display local index statistics (documents by type, chunks, vectors, size, and model)."""
    config = _resolve_config(db)
    _require_db(config)

    with HybridDatabase(
        db_path=config.db_path,
        embedding_dim=None,
        embedding_model=None,
    ) as database:
        st = database.get_status()

    if output_format is OutputFormat.JSON:
        _emit_json(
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
        return

    size_mb = st.db_size_bytes / (1024 * 1024)
    table = Table(title="Tome Index Status", show_header=True)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value", justify="right")

    table.add_row("Database", escape(str(st.db_path)))
    table.add_row("Size (incl. WAL/SHM)", f"{size_mb:.2f} MB")
    table.add_row("Embedding model", escape(st.embedding_model or "unknown"))
    table.add_row("Embedding dim", str(st.embedding_dim) if st.embedding_dim is not None else "N/A")
    table.add_row("Registered sources", str(st.sources_count))
    table.add_row("Last updated", st.last_updated_at or "N/A")
    table.add_row("Total documents", str(st.total_documents))
    for doc_type in DocType:
        table.add_row(f"  · {doc_type.value}", str(st.documents_by_type.get(doc_type.value, 0)))
    table.add_row("Total chunks", str(st.total_chunks))
    table.add_row("Total vectors", str(st.total_vectors))

    console.print(table)


@app.command("list")
def list_command(
    doc_type: Annotated[
        DocType | None,
        typer.Option("--type", "-t", help="Filter by type: code, markdown, latex, or pdf."),
    ] = None,
    path_prefix: Annotated[
        str | None,
        typer.Option("--path", "-p", help="Filter by document path prefix."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", "-n", min=1, help="Maximum number of documents to list."),
    ] = None,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", "-f", help="Output format: rich or json."),
    ] = OutputFormat.RICH,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Custom SQLite index file path."),
    ] = None,
) -> None:
    """List documents currently stored in the local index."""
    config = _resolve_config(db)
    _require_db(config)

    with HybridDatabase(
        db_path=config.db_path,
        embedding_dim=None,
        embedding_model=None,
    ) as database:
        docs = database.list_documents(doc_type=doc_type, path_prefix=path_prefix, limit=limit)

    if output_format is OutputFormat.JSON:
        _emit_json({"documents": docs, "count": len(docs)})
        return

    if not docs:
        console.print("[yellow]No matching documents in index.[/yellow]")
        return

    table = Table(title=f"Indexed documents ({len(docs)})", show_header=True)
    table.add_column("Path", style="bold")
    table.add_column("Type", style="cyan")
    table.add_column("Chunks", justify="right")
    table.add_column("Updated", style="dim")

    for doc in docs:
        table.add_row(
            escape(str(doc["path"])),
            str(doc["doc_type"]),
            str(doc["chunk_count"]),
            str(doc["updated_at"])[:19],
        )
    console.print(table)


@app.command("remove")
def remove_command(
    doc_path: Annotated[str, typer.Argument(help="Relative document path to remove from index.")],
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Custom SQLite index file path."),
    ] = None,
) -> None:
    """Remove a document and all of its chunks, FTS entries, and vectors from the index."""
    config = _resolve_config(db)
    _require_db(config)

    with HybridDatabase(
        db_path=config.db_path,
        embedding_dim=None,
        embedding_model=None,
    ) as database:
        removed = database.delete_document(doc_path)

    if not removed:
        console.print(f"[yellow]Document not found in index:[/yellow] {escape(doc_path)}")
        raise typer.Exit(code=1)

    console.print(f"[green]Removed document:[/green] {escape(doc_path)}")


@app.command("doctor")
def doctor_command(
    check_ollama: Annotated[
        bool,
        typer.Option("--check-ollama", help="Verify connectivity to the configured Ollama URL."),
    ] = False,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Custom SQLite index file path."),
    ] = None,
) -> None:
    """Run health and integrity diagnostics on the local Tome index."""
    config = _resolve_config(db)
    checks: list[tuple[str, str, str]] = []
    has_failure = False

    if not config.db_path.exists():
        checks.append(("Database file", "FAIL", f"Not found at {config.db_path}"))
        has_failure = True
    else:
        checks.append(("Database file", "OK", str(config.db_path)))
        if os.name == "posix":
            mode = config.db_path.stat().st_mode & 0o777
            if mode & 0o077:
                checks.append(
                    ("File permissions", "WARN", f"Mode {oct(mode)} is readable by group/others")
                )
            else:
                checks.append(("File permissions", "OK", oct(mode)))

        try:
            with HybridDatabase(
                db_path=config.db_path,
                embedding_dim=None,
                embedding_model=None,
            ) as database:
                issues = database.check_integrity()
                st = database.get_status()
            if issues:
                has_failure = True
                for issue in issues:
                    checks.append(("Index integrity", "FAIL", issue))
            else:
                checks.append(
                    (
                        "Index integrity",
                        "OK",
                        f"{st.total_documents} docs, {st.total_chunks} chunks, "
                        f"{st.total_vectors} vectors",
                    )
                )
        except Exception as exc:
            has_failure = True
            checks.append(("Index integrity", "FAIL", str(exc)))

    if not is_local_url(config.ollama_base_url):
        checks.append(
            (
                "Ollama URL",
                "WARN",
                f"Non-local endpoint configured: {config.ollama_base_url}",
            )
        )
    elif check_ollama:
        try:
            with httpx.Client(base_url=config.ollama_base_url, timeout=5.0) as client:
                resp = client.get("/api/tags")
            if resp.status_code == 200:
                checks.append(("Ollama server", "OK", config.ollama_base_url))
            else:
                has_failure = True
                checks.append(("Ollama server", "FAIL", f"HTTP {resp.status_code}"))
        except httpx.HTTPError as exc:
            has_failure = True
            checks.append(("Ollama server", "FAIL", str(exc)))

    table = Table(title="Tome Doctor", show_header=True)
    table.add_column("Check", style="bold cyan")
    table.add_column("Status")
    table.add_column("Detail")
    for name, status, detail in checks:
        color = {"OK": "green", "WARN": "yellow", "FAIL": "red"}.get(status, "white")
        table.add_row(name, f"[{color}]{status}[/{color}]", escape(detail))
    console.print(table)

    if has_failure:
        raise typer.Exit(code=1)


@app.command("benchmark")
def benchmark_command(
    corpus: Annotated[
        Path,
        typer.Option("--corpus", help="Path to the evaluation corpus directory."),
    ] = Path("examples/sample_corpus"),
    queries: Annotated[
        Path,
        typer.Option("--queries", help="Path to the labeled JSON queries file."),
    ] = Path("examples/eval_queries.json"),
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=5, help="Results evaluated per query (>= 5)."),
    ] = 5,
) -> None:
    """Run the reproducible IR benchmark across BM25, Vector, Hybrid, and Hybrid+Rerank."""
    from tome.evaluation.benchmark import main as benchmark_main

    benchmark_main(["--corpus", str(corpus), "--queries", str(queries), "--top-k", str(top_k)])


@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument(help="Technical question about your notes or code.")],
    mode: Annotated[
        SearchMode,
        typer.Option("--mode", "-m", help="Mode: bm25, vector, hybrid, or hybrid_rerank."),
    ] = SearchMode.HYBRID_RERANK,
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, help="Number of fragments sent as context."),
    ] = 5,
    doc_type: Annotated[
        DocType | None,
        typer.Option("--type", "-t", help="Filter by type: code, markdown, latex, or pdf."),
    ] = None,
    path_prefix: Annotated[
        str | None,
        typer.Option("--path", "-p", help="Filter by document path prefix."),
    ] = None,
    tag: Annotated[
        str | None,
        typer.Option("--tag", help="Filter by Markdown frontmatter tag."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Ollama model override."),
    ] = None,
    show_sources: Annotated[
        bool,
        typer.Option("--show-sources/--no-show-sources", help="List retrieved source citations."),
    ] = True,
    no_rerank: Annotated[
        bool,
        typer.Option("--no-rerank", help="Skip cross-encoder reranking."),
    ] = False,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", "-f", help="Output format: rich or json."),
    ] = OutputFormat.RICH,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Custom SQLite index file path."),
    ] = None,
) -> None:
    """Synthesize a strictly cited answer using local Ollama streaming."""
    config = _resolve_config(db)
    _require_db(config)

    effective_mode = (
        SearchMode.HYBRID if (no_rerank and mode is SearchMode.HYBRID_RERANK) else mode
    )

    if output_format is OutputFormat.RICH and not is_local_url(config.ollama_base_url):
        console.print(
            f"[yellow]Warning:[/yellow] Sending retrieved context to non-local URL: "
            f"{escape(config.ollama_base_url)}"
        )

    embedder = build_embedder(config)
    reranker = build_reranker(config)
    synthesizer = build_synthesizer(config, model=model)

    try:
        with HybridDatabase(
            db_path=config.db_path,
            embedding_dim=embedder.dimension,
            embedding_model=config.embedding_model,
        ) as database:
            engine = HybridSearchEngine(
                db=database,
                embedder=embedder,
                config=config,
                reranker=reranker,
            )
            results, metrics = engine.search(
                query=question,
                mode=effective_mode,
                top_k=top_k,
                doc_type=doc_type,
                path_prefix=path_prefix,
                tag=tag,
            )
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if not results:
        if output_format is OutputFormat.JSON:
            _emit_json(
                {
                    "question": question,
                    "model": synthesizer.model,
                    "answer": INSUFFICIENT_EVIDENCE_MSG,
                    "sources": [],
                    "metrics": metrics.to_dict(),
                }
            )
            return
        console.print("[yellow]No matching context found in index.[/yellow]")
        console.print(INSUFFICIENT_EVIDENCE_MSG, markup=False)
        _render_latency_footer(metrics, effective_mode, 0)
        return

    if output_format is OutputFormat.JSON:
        try:
            answer = synthesizer.synthesize(question=question, results=results)
        except OllamaError as exc:
            console.print(f"[red]Ollama error:[/red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc
        _emit_json(
            {
                "question": question,
                "model": synthesizer.model,
                "answer": answer,
                "sources": [format_citation(r.chunk) for r in results],
                "metrics": metrics.to_dict(),
            }
        )
        return

    console.print(f"[bold cyan]Answer ({escape(synthesizer.model)}):[/bold cyan]")
    try:
        token_iter = synthesizer.stream_answer(question=question, results=results)
        with console.status(f"Querying {escape(synthesizer.model)}...", spinner="dots"):
            first_token = next(token_iter, None)

        if first_token is not None:
            if console.is_terminal:
                accumulated = first_token
                with Live(Markdown(accumulated), console=console, refresh_per_second=12) as live:
                    for token in token_iter:
                        accumulated += token
                        live.update(Markdown(accumulated))
            else:
                console.print(first_token, end="", markup=False, highlight=False, soft_wrap=True)
                for token in token_iter:
                    console.print(token, end="", markup=False, highlight=False, soft_wrap=True)
                console.print()
    except OllamaError as exc:
        console.print(f"\n[red]Ollama error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if show_sources:
        console.print("\n[bold]Retrieved sources:[/bold]")
        for idx, result in enumerate(results, start=1):
            console.print(f"  {idx}. {format_citation(result.chunk)}", markup=False)

    _render_latency_footer(metrics, effective_mode, len(results))


@app.command("shell")
def shell_command(
    mode: Annotated[
        SearchMode,
        typer.Option("--mode", "-m", help="Initial search mode."),
    ] = SearchMode.HYBRID_RERANK,
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, help="Initial maximum number of results."),
    ] = 5,
    doc_type: Annotated[
        DocType | None,
        typer.Option("--type", "-t", help="Initial type filter."),
    ] = None,
    path_prefix: Annotated[
        str | None,
        typer.Option("--path", "-p", help="Initial path prefix filter."),
    ] = None,
    tag: Annotated[
        str | None,
        typer.Option("--tag", help="Initial Markdown frontmatter tag filter."),
    ] = None,
    show_scores: Annotated[
        bool,
        typer.Option("--show-scores", help="Show per-stage scores on results."),
    ] = False,
    no_rerank: Annotated[
        bool,
        typer.Option("--no-rerank", help="Start with hybrid mode instead of reranking."),
    ] = False,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Custom SQLite index file path."),
    ] = None,
) -> None:
    """Start an interactive search REPL keeping ONNX models warm in memory."""
    from tome.cli.shell import TomeShell

    config = _resolve_config(db)
    _require_db(config)

    effective_mode = (
        SearchMode.HYBRID if (no_rerank and mode is SearchMode.HYBRID_RERANK) else mode
    )
    embedder = build_embedder(config)
    reranker = build_reranker(config)
    synthesizer = build_synthesizer(config)

    try:
        with HybridDatabase(
            db_path=config.db_path,
            embedding_dim=embedder.dimension,
            embedding_model=config.embedding_model,
        ) as database:
            engine = HybridSearchEngine(
                db=database,
                embedder=embedder,
                config=config,
                reranker=reranker,
            )
            shell = TomeShell(
                db=database,
                engine=engine,
                synthesizer=synthesizer,
                config=config,
                console=console,
                mode=effective_mode,
                top_k=top_k,
                doc_type=doc_type,
                path_prefix=path_prefix,
                tag=tag,
                show_scores=show_scores,
            )
            shell.run()
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


@app.command("watch")
def watch_command(
    path: Annotated[Path, typer.Argument(help="Root directory to watch for changes.")],
    interval: Annotated[
        float,
        typer.Option("--interval", min=0.1, help="Debounce / polling interval in seconds."),
    ] = 1.0,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Custom SQLite index file path."),
    ] = None,
) -> None:
    """Watch a directory and incrementally re-index files as they change."""
    from datetime import datetime

    from tome.storage.indexer import IndexStats
    from tome.watch import DirectoryWatcher

    target = path.expanduser()
    if not target.is_dir():
        console.print(f"[red]Error:[/red] Path is not a valid directory: {escape(str(target))}")
        raise typer.Exit(code=1)

    config = _resolve_config(db)
    embedder = build_embedder(config)

    def on_indexed(stats: IndexStats) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        console.print(
            f"[dim][{ts}][/dim] "
            f"+{stats.indexed_new} new · ~{stats.reindexed_modified} mod · "
            f"-{stats.deleted} del · {stats.chunks_written} chunks · "
            f"{len(stats.failed_files)} err"
        )
        for rel_path, err_msg in stats.failed_files:
            console.print(f"[yellow]Warning:[/yellow] {escape(rel_path)}: {escape(err_msg)}")

    console.print(
        f"[bold cyan]Watching[/bold cyan] {escape(str(target.resolve()))} "
        f"(interval={interval:.1f}s). Press Ctrl-C to stop."
    )
    try:
        with HybridDatabase(
            db_path=config.db_path,
            embedding_dim=embedder.dimension,
            embedding_model=config.embedding_model,
        ) as database:
            indexer = IncrementalIndexer(db=database, embedder=embedder, config=config)
            watcher = DirectoryWatcher(
                root=target,
                indexer=indexer,
                interval_s=interval,
                on_indexed=on_indexed,
            )
            watcher.run()
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    console.print("Stopped watching.")


@app.command("mcp")
def mcp_command(
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Custom SQLite index file path."),
    ] = None,
) -> None:
    """Start a local MCP (Model Context Protocol) JSON-RPC 2.0 server over stdio."""
    from tome.mcp.server import TomeMcpServer

    config = _resolve_config(db)
    _require_db(config)

    embedder = build_embedder(config)
    reranker = build_reranker(config)
    synthesizer = build_synthesizer(config)

    try:
        with HybridDatabase(
            db_path=config.db_path,
            embedding_dim=embedder.dimension,
            embedding_model=config.embedding_model,
        ) as database:
            engine = HybridSearchEngine(
                db=database,
                embedder=embedder,
                config=config,
                reranker=reranker,
            )
            server = TomeMcpServer(db=database, engine=engine, synthesizer=synthesizer)
            server.serve()
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
