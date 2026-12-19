"""Typer + Rich command-line interface for Tome."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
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

from tome.config import TomeConfig
from tome.generation.synthesizer import (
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

app = typer.Typer(
    name="tome",
    help="Buscador híbrido 100 % local (BM25 + Vector + RRF + Rerank) para apuntes, PDFs y código.",
    no_args_is_help=True,
)
console = Console()

_EXT_TO_LEXER: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".cpp": "cpp",
    ".sql": "sql",
}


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
        config = TomeConfig.from_env()
    except ValueError as exc:
        console.print(f"[red]Error de configuración:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    if db is not None:
        config = replace(config, db_path=db.expanduser())
    return config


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


def _render_chunk_body(chunk: Chunk) -> Syntax | Text:
    if chunk.doc_type is DocType.CODE:
        lexer = chunk.metadata.language or _EXT_TO_LEXER.get(
            Path(chunk.doc_path).suffix.lower(), "text"
        )
        return Syntax(
            chunk.content,
            lexer,
            line_numbers=True,
            start_line=chunk.metadata.start_line or 1,
            word_wrap=True,
        )
    return Text(chunk.content)


def _render_latency_footer(metrics: SearchMetrics, mode: SearchMode, count: int) -> None:
    console.print(
        f"[dim]{count} resultado(s) · modo={mode.value} · "
        f"total={metrics.total_ms:.1f}ms "
        f"(bm25={metrics.bm25_ms:.1f}ms, vector={metrics.vector_ms:.1f}ms, "
        f"rrf={metrics.rrf_ms:.1f}ms, rerank={metrics.rerank_ms:.1f}ms)[/dim]"
    )


@app.command("index")
def index_command(
    path: Annotated[Path, typer.Argument(help="Directorio raíz a indexar.")],
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Ruta personalizada del archivo SQLite del índice."),
    ] = None,
) -> None:
    """Indexa incrementalmente un directorio de apuntes, PDFs y código fuente."""
    target = path.expanduser()
    if not target.is_dir():
        console.print(f"[red]Error:[/red] La ruta no es un directorio válido: {target}")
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
                task_id = progress.add_task("Indexando archivos...", total=None)

                def on_progress(completed: int, total: int, current_file: str) -> None:
                    progress.update(
                        task_id,
                        total=total,
                        completed=completed,
                        description=f"Indexando {current_file}",
                    )

                stats = indexer.index_directory(target, on_progress=on_progress)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    summary = Table(title=f"Resumen de indexación ({config.db_path})", show_header=True)
    summary.add_column("Métrica", style="bold cyan")
    summary.add_column("Cantidad", justify="right")
    summary.add_row("Nuevos indexados", str(stats.indexed_new))
    summary.add_row("Modificados reindexados", str(stats.reindexed_modified))
    summary.add_row("Omitidos (sin cambios)", str(stats.skipped_unchanged))
    summary.add_row("Eliminados", str(stats.deleted))
    summary.add_row("Chunks escritos", str(stats.chunks_written))
    summary.add_row("Errores", str(len(stats.failed_files)))
    console.print(summary)

    for rel_path, error_msg in stats.failed_files:
        console.print(f"[yellow]Aviso:[/yellow] {rel_path}: {error_msg}")


@app.command("search")
def search_command(
    query: Annotated[str, typer.Argument(help="Consulta de búsqueda.")],
    mode: Annotated[
        SearchMode,
        typer.Option("--mode", "-m", help="Modo: bm25, vector, hybrid o hybrid_rerank."),
    ] = SearchMode.HYBRID_RERANK,
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, help="Cantidad máxima de resultados."),
    ] = 10,
    doc_type: Annotated[
        DocType | None,
        typer.Option("--type", "-t", help="Filtrar por tipo: code, markdown, latex o pdf."),
    ] = None,
    path_prefix: Annotated[
        str | None,
        typer.Option("--path", "-p", help="Filtrar por prefijo de ruta del documento."),
    ] = None,
    show_scores: Annotated[
        bool,
        typer.Option("--show-scores", help="Mostrar puntuaciones por etapa en cada panel."),
    ] = False,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Ruta personalizada del archivo SQLite del índice."),
    ] = None,
) -> None:
    """Busca en el índice híbrido local y muestra resultados con contexto y latencias."""
    config = _resolve_config(db)
    if not config.db_path.exists():
        console.print(
            f"[red]Error:[/red] No existe el índice en {config.db_path}. "
            "Ejecuta primero `tome index <ruta>`."
        )
        raise typer.Exit(code=1)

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
                mode=mode,
                top_k=top_k,
                doc_type=doc_type,
                path_prefix=path_prefix,
            )
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if not results:
        console.print(f"[yellow]Sin resultados para:[/yellow] {query!r}")
        _render_latency_footer(metrics, mode, 0)
        return

    for result in results:
        title = f"[bold]#{result.final_rank}[/bold] {escape(_format_location(result.chunk))}"
        subtitle = _format_scores(result) if show_scores else result.chunk.doc_type.value
        panel = Panel(
            _render_chunk_body(result.chunk),
            title=title,
            title_align="left",
            subtitle=subtitle,
            subtitle_align="right",
            border_style="cyan" if result.chunk.doc_type is DocType.CODE else "blue",
        )
        console.print(panel)

    _render_latency_footer(metrics, mode, len(results))


@app.command("status")
def status_command(
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Ruta personalizada del archivo SQLite del índice."),
    ] = None,
) -> None:
    """Muestra estadísticas del índice local (documentos por tipo, chunks, tamaño y fecha)."""
    config = _resolve_config(db)
    if not config.db_path.exists():
        console.print(
            f"[red]Error:[/red] No existe el índice en {config.db_path}. "
            "Ejecuta primero `tome index <ruta>`."
        )
        raise typer.Exit(code=1)

    with HybridDatabase(
        db_path=config.db_path,
        embedding_dim=None,
        embedding_model=None,
    ) as database:
        st = database.get_status()

    size_mb = st.db_size_bytes / (1024 * 1024)
    table = Table(title="Estado del índice Tome", show_header=True)
    table.add_column("Concepto", style="bold cyan")
    table.add_column("Valor", justify="right")

    table.add_row("Base de datos", str(st.db_path))
    table.add_row("Tamaño", f"{size_mb:.2f} MB")
    table.add_row("Última indexación", st.last_updated_at or "N/A")
    table.add_row("Total documentos", str(st.total_documents))
    for doc_type in DocType:
        table.add_row(f"  · {doc_type.value}", str(st.documents_by_type.get(doc_type.value, 0)))
    table.add_row("Total chunks", str(st.total_chunks))
    table.add_row("Total vectores", str(st.total_vectors))

    console.print(table)


@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument(help="Pregunta técnica sobre tus apuntes o código.")],
    mode: Annotated[
        SearchMode,
        typer.Option("--mode", "-m", help="Modo: bm25, vector, hybrid o hybrid_rerank."),
    ] = SearchMode.HYBRID_RERANK,
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, help="Cantidad de fragmentos enviados como contexto."),
    ] = 5,
    doc_type: Annotated[
        DocType | None,
        typer.Option("--type", "-t", help="Filtrar por tipo: code, markdown, latex o pdf."),
    ] = None,
    path_prefix: Annotated[
        str | None,
        typer.Option("--path", "-p", help="Filtrar por prefijo de ruta del documento."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Modelo de Ollama a utilizar (sobrescribe configuración)."),
    ] = None,
    show_sources: Annotated[
        bool,
        typer.Option("--show-sources/--no-show-sources", help="Listar fuentes recuperadas."),
    ] = True,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Ruta personalizada del archivo SQLite del índice."),
    ] = None,
) -> None:
    """Sintetiza una respuesta con citas estrictas usando Ollama local en modo streaming."""
    config = _resolve_config(db)
    if not config.db_path.exists():
        console.print(
            f"[red]Error:[/red] No existe el índice en {config.db_path}. "
            "Ejecuta primero `tome index <ruta>`."
        )
        raise typer.Exit(code=1)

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
                mode=mode,
                top_k=top_k,
                doc_type=doc_type,
                path_prefix=path_prefix,
            )
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    console.print(f"[bold cyan]Respuesta ({escape(synthesizer.model)}):[/bold cyan]")
    try:
        for token in synthesizer.stream_answer(question=question, results=results):
            console.print(token, end="", markup=False, highlight=False, soft_wrap=True)
        console.print()
    except OllamaError as exc:
        console.print(f"\n[red]Error de Ollama:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if show_sources and results:
        console.print("\n[bold]Fuentes recuperadas:[/bold]")
        for idx, result in enumerate(results, start=1):
            console.print(f"  {idx}. {format_citation(result.chunk)}", markup=False)

    _render_latency_footer(metrics, mode, len(results))


if __name__ == "__main__":
    app()
