"""Reproducible IR benchmark evaluating BM25, Vector, Hybrid (RRF), and Hybrid+Rerank."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tome.config import TomeConfig
from tome.models import SearchResult
from tome.retrieval.engine import HybridSearchEngine, SearchMode
from tome.retrieval.reranker import CrossEncoderReranker
from tome.storage.database import HybridDatabase
from tome.storage.embedder import FastEmbedder
from tome.storage.indexer import IncrementalIndexer

DEFAULT_MODES: tuple[SearchMode, ...] = (
    SearchMode.BM25,
    SearchMode.VECTOR,
    SearchMode.HYBRID,
    SearchMode.HYBRID_RERANK,
)


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """Labeled evaluation query with expected source document and optional section/symbol."""

    query: str
    expected_doc: str
    expected_section: str | None = None
    category: str = "general"


@dataclass(frozen=True, slots=True)
class ModeBenchmarkResult:
    """Aggregated retrieval quality and latency metrics for one search mode."""

    mode: SearchMode
    num_queries: int
    recall_at_3: float
    recall_at_5: float
    mrr: float
    latency_p50_ms: float
    latency_p95_ms: float


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolated percentile ``p`` in [0, 100] without external dependencies."""
    if not values:
        return 0.0
    if not (0.0 <= p <= 100.0):
        raise ValueError("p must be within [0.0, 100.0]")

    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])

    rank = (p / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def is_relevant_hit(result: SearchResult, expected: EvalQuery) -> bool:
    """Return True if ``result`` matches the expected document and optional section/symbol."""
    if result.chunk.doc_path != expected.expected_doc:
        return False

    if not expected.expected_section:
        return True

    target = expected.expected_section.lower()
    meta = result.chunk.metadata

    if meta.symbol_name and target in meta.symbol_name.lower():
        return True
    if any(target in heading.lower() for heading in meta.section_path):
        return True
    return target in result.chunk.content.lower()


def compute_query_metrics(
    results: Sequence[SearchResult],
    expected: EvalQuery,
) -> tuple[bool, bool, float]:
    """Compute ``(hit_at_3, hit_at_5, reciprocal_rank)`` for a single query's ranked results."""
    first_rank: int | None = None
    for rank, result in enumerate(results, start=1):
        if is_relevant_hit(result, expected):
            first_rank = rank
            break

    if first_rank is None:
        return False, False, 0.0
    return first_rank <= 3, first_rank <= 5, 1.0 / first_rank


def load_eval_queries(path: Path) -> list[EvalQuery]:
    """Load labeled evaluation queries from a JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Evaluation queries JSON must contain a top-level list.")

    return [
        EvalQuery(
            query=str(item["query"]),
            expected_doc=str(item["expected_doc"]),
            expected_section=item.get("expected_section"),
            category=str(item.get("category", "general")),
        )
        for item in raw
    ]


def run_benchmark(
    engine: HybridSearchEngine,
    queries: Sequence[EvalQuery],
    modes: Sequence[SearchMode] = DEFAULT_MODES,
    top_k: int = 5,
    warmup: bool = True,
) -> list[ModeBenchmarkResult]:
    """Evaluate all requested retrieval modes over ``queries`` and aggregate IR metrics."""
    if top_k < 5:
        raise ValueError("top_k must be >= 5 to compute Recall@5")

    reports: list[ModeBenchmarkResult] = []
    n = len(queries)

    for mode in modes:
        if warmup and queries and mode is not SearchMode.BM25:
            # Prime lazy ONNX embedder/reranker before measuring latencies.
            engine.search(query=queries[0].query, mode=mode, top_k=top_k)

        hits_3 = 0
        hits_5 = 0
        rr_sum = 0.0
        latencies: list[float] = []

        for item in queries:
            results, metrics = engine.search(query=item.query, mode=mode, top_k=top_k)
            h3, h5, rr = compute_query_metrics(results=results, expected=item)
            hits_3 += int(h3)
            hits_5 += int(h5)
            rr_sum += rr
            latencies.append(metrics.total_ms)

        denom = max(n, 1)
        reports.append(
            ModeBenchmarkResult(
                mode=mode,
                num_queries=n,
                recall_at_3=hits_3 / denom,
                recall_at_5=hits_5 / denom,
                mrr=rr_sum / denom,
                latency_p50_ms=percentile(latencies, 50.0),
                latency_p95_ms=percentile(latencies, 95.0),
            )
        )

    return reports


def format_markdown_table(results: Sequence[ModeBenchmarkResult]) -> str:
    """Format benchmark results as a GitHub-flavored Markdown table ready for README.md."""
    lines = [
        "| Strategy | Recall@3 | Recall@5 | MRR | Latency p50 (ms) | Latency p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in results:
        lines.append(
            f"| `{row.mode.value}` "
            f"| {row.recall_at_3:.3f} "
            f"| {row.recall_at_5:.3f} "
            f"| {row.mrr:.3f} "
            f"| {row.latency_p50_ms:.1f} "
            f"| {row.latency_p95_ms:.1f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the end-to-end benchmark on a corpus directory and print a Markdown summary table."""
    parser = argparse.ArgumentParser(
        description="Run the Tome IR benchmark across all 4 retrieval modes."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("examples/sample_corpus"),
        help="Path to the evaluation corpus directory.",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("examples/eval_queries.json"),
        help="Path to the labeled JSON queries file.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results evaluated per query (>= 5).",
    )
    args = parser.parse_args(argv)

    queries = load_eval_queries(args.queries)
    config = TomeConfig.load()
    embedder = FastEmbedder(
        model_name=config.embedding_model,
        dimension=config.embedding_dim,
        batch_size=config.embedding_batch_size,
    )
    reranker = CrossEncoderReranker(
        model_name=config.reranker_model,
        enabled=True,
    )

    with tempfile.TemporaryDirectory(prefix="tome_bench_") as tmp_dir:
        db_path = Path(tmp_dir) / "bench.db"
        with HybridDatabase(db_path=db_path, embedding_dim=embedder.dimension) as db:
            indexer = IncrementalIndexer(db=db, embedder=embedder, config=config)
            indexer.index_directory(args.corpus)

            engine = HybridSearchEngine(
                db=db,
                embedder=embedder,
                config=config,
                reranker=reranker,
            )
            results = run_benchmark(engine=engine, queries=queries, top_k=args.top_k)

    print(format_markdown_table(results))


if __name__ == "__main__":
    main()
