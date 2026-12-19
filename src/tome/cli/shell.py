"""Interactive REPL keeping ONNX embedder and reranker warm in RAM."""

from __future__ import annotations

import os
from collections.abc import Callable

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from tome.config import TomeConfig
from tome.generation.synthesizer import (
    INSUFFICIENT_EVIDENCE_MSG,
    OllamaError,
    OllamaSynthesizer,
    format_citation,
)
from tome.models import DocType
from tome.retrieval.engine import HybridSearchEngine, SearchMode
from tome.storage.database import HybridDatabase


def _try_enable_readline() -> None:
    if os.name == "posix":
        try:
            import readline  # noqa: F401
        except ImportError:
            pass


class TomeShell:
    """Interactive terminal search session reusing warm HybridSearchEngine instances."""

    def __init__(
        self,
        db: HybridDatabase,
        engine: HybridSearchEngine,
        synthesizer: OllamaSynthesizer,
        config: TomeConfig,
        console: Console,
        mode: SearchMode = SearchMode.HYBRID_RERANK,
        top_k: int = 5,
        doc_type: DocType | None = None,
        path_prefix: str | None = None,
        tag: str | None = None,
        show_scores: bool = False,
    ) -> None:
        self.db = db
        self.engine = engine
        self.synthesizer = synthesizer
        self.config = config
        self.console = console
        self.mode = mode
        self.top_k = top_k
        self.doc_type = doc_type
        self.path_prefix = path_prefix
        self.tag = tag
        self.show_scores = show_scores

    def handle_line(self, raw_line: str) -> bool:
        """Process one input line. Returns False when the shell should exit."""
        line = raw_line.strip()
        if not line:
            return True

        if not line.startswith("/"):
            self._run_search(line)
            return True

        parts = line.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"/quit", "/exit"}:
            return False
        if cmd == "/help":
            self._print_help()
        elif cmd == "/mode":
            self._cmd_mode(arg)
        elif cmd in {"/k", "/top-k"}:
            self._cmd_top_k(arg)
        elif cmd == "/type":
            self._cmd_type(arg)
        elif cmd == "/path":
            self._cmd_path(arg)
        elif cmd == "/tag":
            self._cmd_tag(arg)
        elif cmd == "/scores":
            self._cmd_scores(arg)
        elif cmd == "/filters":
            self._print_filters()
        elif cmd == "/status":
            self._print_status()
        elif cmd == "/ask":
            self._cmd_ask(arg)
        else:
            self.console.print(
                f"[yellow]Unknown command:[/yellow] {escape(cmd)}. Type /help for commands."
            )
        return True

    def run(self, input_fn: Callable[[str], str] | None = None) -> None:
        """Start the interactive REPL loop until /exit, /quit, EOF, or Ctrl-C."""
        if input_fn is None:
            _try_enable_readline()
        reader = input if input_fn is None else input_fn

        self.console.print(
            "[bold cyan]Tome interactive shell[/bold cyan] "
            f"(mode={self.mode.value}, k={self.top_k}). "
            "Type a query or [bold]/help[/bold]. Use [bold]/exit[/bold] to quit."
        )
        while True:
            try:
                raw = reader("tome> ")
            except (EOFError, KeyboardInterrupt):
                self.console.print("\nBye.")
                break
            if not self.handle_line(raw):
                self.console.print("Bye.")
                break

    def _print_help(self) -> None:
        table = Table(title="Shell commands", show_header=True)
        table.add_column("Command", style="bold cyan")
        table.add_column("Description")
        table.add_row("<query>", "Search index using active mode and filters")
        table.add_row("/ask <question>", "Synthesize a strictly cited answer via Ollama")
        table.add_row("/mode <mode>", "Set mode: bm25, vector, hybrid, or hybrid_rerank")
        table.add_row("/k <N>", "Set top-k result limit")
        table.add_row("/type <type|clear>", "Filter by code, markdown, latex, pdf, or clear")
        table.add_row("/path <prefix|clear>", "Filter by document path prefix or clear")
        table.add_row("/tag <tag|clear>", "Filter by Markdown frontmatter tag or clear")
        table.add_row("/scores [on|off]", "Toggle or set per-stage score display")
        table.add_row("/filters", "Show active mode and filters")
        table.add_row("/status", "Show index statistics")
        table.add_row("/help", "Show this help table")
        table.add_row("/exit, /quit", "Exit the shell")
        self.console.print(table)

    def _cmd_mode(self, arg: str) -> None:
        if not arg:
            self.console.print(f"Active mode: [bold]{self.mode.value}[/bold]")
            return
        try:
            self.mode = SearchMode(arg.lower())
            self.console.print(f"Mode set to [bold cyan]{self.mode.value}[/bold cyan]")
        except ValueError:
            choices = ", ".join(m.value for m in SearchMode)
            self.console.print(f"[red]Invalid mode:[/red] {escape(arg)}. Valid: {choices}")

    def _cmd_top_k(self, arg: str) -> None:
        if not arg:
            self.console.print(f"Active top-k: [bold]{self.top_k}[/bold]")
            return
        try:
            value = int(arg)
            if value < 1:
                raise ValueError("must be >= 1")
            self.top_k = value
            self.console.print(f"top-k set to [bold cyan]{self.top_k}[/bold cyan]")
        except ValueError:
            self.console.print(f"[red]Invalid top-k:[/red] {escape(arg)} (expected integer >= 1)")

    def _cmd_type(self, arg: str) -> None:
        lowered = arg.lower()
        if not arg:
            val = self.doc_type.value if self.doc_type else "all"
            self.console.print(f"Active type filter: [bold]{val}[/bold]")
            return
        if lowered in {"all", "clear", "none"}:
            self.doc_type = None
            self.console.print("Type filter cleared.")
            return
        try:
            self.doc_type = DocType(lowered)
            self.console.print(f"Type filter set to [bold cyan]{self.doc_type.value}[/bold cyan]")
        except ValueError:
            choices = ", ".join(t.value for t in DocType)
            self.console.print(
                f"[red]Invalid type:[/red] {escape(arg)}. Valid: {choices}, all, clear"
            )

    def _cmd_path(self, arg: str) -> None:
        if not arg:
            self.console.print(
                f"Active path filter: [bold]{escape(self.path_prefix or '*')}[/bold]"
            )
            return
        if arg.lower() in {"clear", "none", "*"}:
            self.path_prefix = None
            self.console.print("Path filter cleared.")
        else:
            self.path_prefix = arg
            self.console.print(f"Path filter set to [bold cyan]{escape(arg)}[/bold cyan]")

    def _cmd_tag(self, arg: str) -> None:
        if not arg:
            self.console.print(f"Active tag filter: [bold]{escape(self.tag or '*')}[/bold]")
            return
        if arg.lower() in {"clear", "none", "*"}:
            self.tag = None
            self.console.print("Tag filter cleared.")
        else:
            self.tag = arg.lstrip("#")
            self.console.print(f"Tag filter set to [bold cyan]{escape(self.tag)}[/bold cyan]")

    def _cmd_scores(self, arg: str) -> None:
        lowered = arg.lower()
        if not lowered:
            self.show_scores = not self.show_scores
        elif lowered in {"on", "true", "1", "yes"}:
            self.show_scores = True
        elif lowered in {"off", "false", "0", "no"}:
            self.show_scores = False
        else:
            self.console.print("[red]Usage:[/red] /scores [on|off]")
            return
        state = "on" if self.show_scores else "off"
        self.console.print(f"Score display: [bold cyan]{state}[/bold cyan]")

    def _print_filters(self) -> None:
        self.console.print(
            f"mode=[bold]{self.mode.value}[/bold] · "
            f"top_k=[bold]{self.top_k}[/bold] · "
            f"type=[bold]{self.doc_type.value if self.doc_type else 'all'}[/bold] · "
            f"path=[bold]{escape(self.path_prefix or '*')}[/bold] · "
            f"tag=[bold]{escape(self.tag or '*')}[/bold] · "
            f"scores=[bold]{'on' if self.show_scores else 'off'}[/bold]"
        )

    def _print_status(self) -> None:
        st = self.db.get_status()
        size_mb = st.db_size_bytes / (1024 * 1024)
        self.console.print(
            f"DB={escape(str(st.db_path))} · {size_mb:.2f} MB · "
            f"{st.total_documents} docs · {st.total_chunks} chunks · "
            f"{st.total_vectors} vectors · model={escape(st.embedding_model or 'unknown')}"
        )

    def _run_search(self, query: str) -> None:
        from tome.cli.main import (
            _DOC_TYPE_BORDER,
            _format_scores,
            _format_title_link,
            _render_chunk_body,
            _render_latency_footer,
        )

        results, metrics = self.engine.search(
            query=query,
            mode=self.mode,
            top_k=self.top_k,
            doc_type=self.doc_type,
            path_prefix=self.path_prefix,
            tag=self.tag,
        )
        if not results:
            self.console.print(f"[yellow]No results for:[/yellow] {escape(repr(query))}")
            _render_latency_footer(metrics, self.mode, 0)
            return

        for result in results:
            title = f"[bold]#{result.final_rank}[/bold] {_format_title_link(result.chunk)}"
            subtitle = _format_scores(result) if self.show_scores else result.chunk.doc_type.value
            panel = Panel(
                _render_chunk_body(result.chunk, query=query, max_lines=12, full=False),
                title=title,
                title_align="left",
                subtitle=subtitle,
                subtitle_align="right",
                border_style=_DOC_TYPE_BORDER.get(result.chunk.doc_type, "blue"),
            )
            self.console.print(panel)
        _render_latency_footer(metrics, self.mode, len(results))

    def _cmd_ask(self, question: str) -> None:
        from tome.cli.main import _render_latency_footer

        if not question:
            self.console.print("[yellow]Usage:[/yellow] /ask <question>")
            return

        results, metrics = self.engine.search(
            query=question,
            mode=self.mode,
            top_k=self.top_k,
            doc_type=self.doc_type,
            path_prefix=self.path_prefix,
            tag=self.tag,
        )
        if not results:
            self.console.print("[yellow]No matching context found in index.[/yellow]")
            self.console.print(INSUFFICIENT_EVIDENCE_MSG, markup=False)
            _render_latency_footer(metrics, self.mode, 0)
            return

        self.console.print(f"[bold cyan]Answer ({escape(self.synthesizer.model)}):[/bold cyan]")
        try:
            for token in self.synthesizer.stream_answer(question=question, results=results):
                self.console.print(token, end="", markup=False, highlight=False, soft_wrap=True)
            self.console.print()
        except OllamaError as exc:
            self.console.print(f"\n[red]Ollama error:[/red] {escape(str(exc))}")
            return

        self.console.print("[bold]Retrieved sources:[/bold]")
        for idx, result in enumerate(results, start=1):
            self.console.print(f"  {idx}. {format_citation(result.chunk)}", markup=False)
        _render_latency_footer(metrics, self.mode, len(results))
