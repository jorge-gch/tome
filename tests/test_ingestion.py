"""Unit tests for structure-aware ingestion parsers and incremental directory scanner."""

from __future__ import annotations

from pathlib import Path

import pytest

from tome.ingestion.code_parser import CodeParser
from tome.ingestion.notes_parser import NotesParser
from tome.ingestion.pdf_parser import PdfParser, strip_repetitive_headers_footers
from tome.ingestion.scanner import DirectoryScanner
from tome.models import DocType

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_code_parser_keeps_functions_and_classes_intact() -> None:
    parser = CodeParser(max_chunk_chars=1500, chunk_overlap_chars=100)
    chunks = parser.parse(FIXTURES_DIR / "sample.py")

    assert len(chunks) == 3

    mod_chunk, fn_chunk, cls_chunk = chunks
    assert mod_chunk.doc_type is DocType.CODE
    assert mod_chunk.metadata.symbol_name is None
    assert mod_chunk.metadata.start_line == 1
    assert mod_chunk.metadata.end_line == 3
    assert mod_chunk.metadata.extra["kind"] == "module"
    assert "from __future__ import annotations" in mod_chunk.content

    assert fn_chunk.doc_type is DocType.CODE
    assert fn_chunk.metadata.symbol_name == "bm25_idf"
    assert fn_chunk.metadata.language == "python"
    assert fn_chunk.metadata.start_line == 6
    assert fn_chunk.metadata.end_line == 10
    assert "def bm25_idf(" in fn_chunk.content
    assert "return math.log(" in fn_chunk.content

    assert cls_chunk.metadata.symbol_name == "HybridRanker"
    assert cls_chunk.metadata.start_line == 13
    assert cls_chunk.metadata.end_line == 20
    assert "def __init__(" in cls_chunk.content
    assert "def score_rank(" in cls_chunk.content


def test_code_parser_splits_oversized_class_into_methods_and_oversized_function_by_lines() -> None:
    # Tight limit forces HybridRanker to split into methods, and a huge function to line-split.
    parser = CodeParser(max_chunk_chars=120, chunk_overlap_chars=20)
    chunks = parser.parse(FIXTURES_DIR / "sample.py")

    symbols = [chunk.metadata.symbol_name for chunk in chunks]
    assert "HybridRanker.__init__" in symbols
    assert "HybridRanker.score_rank" in symbols

    long_fn_lines = (
        ["def long_pipeline(x: int) -> int:"]
        + [f"    x += {i}  # step {i}" for i in range(1, 25)]
        + ["    return x"]
    )
    long_source = "\n".join(long_fn_lines)

    fallback_chunks = parser.parse_source(long_source, doc_path="long.py", language="python")
    assert len(fallback_chunks) > 1
    for chunk in fallback_chunks:
        assert chunk.metadata.symbol_name == "long_pipeline"
        assert chunk.metadata.start_line is not None
        assert chunk.metadata.end_line is not None
        assert chunk.metadata.start_line <= chunk.metadata.end_line
        # Every line inside each chunk must be a complete original line (never cut mid-line).
        for line in chunk.content.splitlines():
            assert line in long_fn_lines


def test_notes_parser_markdown_preserves_math_code_and_section_path() -> None:
    # Use a deliberately small max_chunk_chars so the parser must pack carefully
    # while NEVER splitting $$...$$, \begin{align}...\end{align}, or ```python...```.
    parser = NotesParser(max_chunk_chars=120, chunk_overlap_chars=20)
    chunks = parser.parse(FIXTURES_DIR / "notes_with_latex.md")

    assert chunks
    assert all(chunk.doc_type is DocType.MARKDOWN for chunk in chunks)

    # Verify $$...$$ block is completely intact in a single chunk
    dollar_chunks = [c for c in chunks if r"\text{BM25}(D, Q)" in c.content]
    assert len(dollar_chunks) == 1
    assert dollar_chunks[0].content.count("$$") == 2
    assert dollar_chunks[0].metadata.section_path == ("Recuperación de Información", "Modelo BM25")

    # Verify fenced code block is intact and its `#` comment did NOT create a bogus heading
    code_chunks = [c for c in chunks if "def rrf(" in c.content]
    assert len(code_chunks) == 1
    assert code_chunks[0].content.count("```") == 2
    assert code_chunks[0].metadata.section_path == (
        "Recuperación de Información",
        "Modelo BM25",
        "Ejemplo en Python",
    )

    # Verify \begin{align}...\end{align} is intact in a single chunk
    align_chunks = [c for c in chunks if r"\begin{align}" in c.content]
    assert len(align_chunks) == 1
    assert r"\end{align}" in align_chunks[0].content
    assert align_chunks[0].metadata.section_path == ("Recuperación de Información", "Fusión RRF")


def test_notes_parser_latex_preserves_equations_and_hierarchy() -> None:
    parser = NotesParser(max_chunk_chars=120, chunk_overlap_chars=20)
    chunks = parser.parse(FIXTURES_DIR / "paper.tex")

    assert chunks
    assert all(chunk.doc_type is DocType.LATEX for chunk in chunks)

    eq_chunks = [c for c in chunks if r"\begin{equation}" in c.content]
    assert len(eq_chunks) == 1
    assert r"\end{equation}" in eq_chunks[0].content
    assert eq_chunks[0].metadata.section_path == ("Búsqueda Híbrida", "Similitud Coseno")

    align_chunks = [c for c in chunks if r"\begin{align*}" in c.content]
    assert len(align_chunks) == 1
    assert r"\end{align*}" in align_chunks[0].content
    assert align_chunks[0].metadata.section_path == ("Búsqueda Híbrida", "Fusión de Rankings")


def test_pdf_parser_strips_repetitive_headers_footers_and_preserves_page_numbers(
    tmp_path: Path,
) -> None:
    raw_pages = [
        "Revista Técnica de IR\nCapítulo 1: Índice Invertido y BM25.\nPágina 1 de 4",
        "Revista Técnica de IR\nCapítulo 2: Embeddings densos en ONNX.\nPágina 2 de 4",
        "Revista Técnica de IR\nCapítulo 3: Reciprocal Rank Fusion.\nPágina 3 de 4",
        "Revista Técnica de IR\nCapítulo 4: Reranking cross-encoder.\nPágina 4 de 4",
    ]
    cleaned = strip_repetitive_headers_footers(raw_pages)
    assert cleaned == [
        "Capítulo 1: Índice Invertido y BM25.",
        "Capítulo 2: Embeddings densos en ONNX.",
        "Capítulo 3: Reciprocal Rank Fusion.",
        "Capítulo 4: Reranking cross-encoder.",
    ]

    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "manual.pdf"
    doc = pymupdf.open()
    for page_text in raw_pages:
        page = doc.new_page()
        page.insert_text((72, 72), page_text)
    doc.save(pdf_path)
    doc.close()

    parser = PdfParser(max_chunk_chars=1500, chunk_overlap_chars=100)
    chunks = parser.parse(pdf_path)

    assert len(chunks) == 4
    for expected_page, chunk in enumerate(chunks, start=1):
        assert chunk.doc_type is DocType.PDF
        assert chunk.metadata.page == expected_page
        assert "Revista Técnica de IR" not in chunk.content
        assert f"Página {expected_page} de 4" not in chunk.content
        assert f"Capítulo {expected_page}:" in chunk.content


def test_directory_scanner_ignores_excluded_dirs_and_detects_changes(tmp_path: Path) -> None:
    # Supported files
    (tmp_path / "notes.md").write_text("# Apuntes\nContenido inicial\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("def hello():\n    return 'hi'\n", encoding="utf-8")

    # Ignored directories and unsupported files
    for ignored in (".git", "node_modules", ".venv", "__pycache__"):
        ignored_dir = tmp_path / ignored
        ignored_dir.mkdir()
        (ignored_dir / "ignored.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n")

    scanner = DirectoryScanner()

    # Initial scan: all supported files are new
    first = scanner.scan(tmp_path)
    assert [f.relative_path for f in first.new_files] == ["notes.md", "src/main.py"]
    assert first.modified_files == ()
    assert first.deleted_paths == ()
    assert first.unchanged_paths == ()

    known_hashes = {f.relative_path: f.sha256 for f in first.new_files}

    # Modify one file, delete another, add a new .tex file
    (tmp_path / "notes.md").write_text("# Apuntes\nContenido actualizado\n", encoding="utf-8")
    (tmp_path / "src" / "main.py").unlink()
    (tmp_path / "formulas.tex").write_text(r"\section{Intro} Texto", encoding="utf-8")

    second = scanner.scan(tmp_path, known_hashes=known_hashes)
    assert [f.relative_path for f in second.new_files] == ["formulas.tex"]
    assert [f.relative_path for f in second.modified_files] == ["notes.md"]
    assert second.deleted_paths == ("src/main.py",)
    assert second.unchanged_paths == ()


def test_code_parser_preserves_top_level_constants_and_oversized_class_headers() -> None:
    config_path = Path(__file__).resolve().parents[1] / "src" / "tome" / "config.py"
    parser = CodeParser(max_chunk_chars=1500, chunk_overlap_chars=200)
    chunks = parser.parse(config_path)

    all_text = "\n".join(c.content for c in chunks)
    assert "DEFAULT_EMBEDDING_MODEL" in all_text
    assert "DEFAULT_RERANKER_MODEL" in all_text
    assert "class TomeConfig:" in all_text
    assert "rrf_k: int = 60" in all_text

    header_chunks = [
        c
        for c in chunks
        if c.metadata.symbol_name == "TomeConfig" and c.metadata.extra.get("kind") == "class_header"
    ]
    assert len(header_chunks) >= 1
    assert "rrf_k: int = 60" in "\n".join(c.content for c in header_chunks)

    symbols = [c.metadata.symbol_name for c in chunks]
    assert "TomeConfig.__post_init__" in symbols
    assert "TomeConfig.from_env" in symbols
    assert "TomeConfig.to_dict" in symbols

    # Ensure every non-blank line in config.py is covered by at least one chunk.
    covered_lines: set[int] = set()
    for c in chunks:
        assert c.metadata.start_line is not None and c.metadata.end_line is not None
        covered_lines.update(range(c.metadata.start_line, c.metadata.end_line + 1))
    for line_no, line in enumerate(config_path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            assert line_no in covered_lines, f"Line {line_no} lost: {line!r}"


def test_code_parser_multilanguage_js_ts_cpp_sql() -> None:
    parser = CodeParser(max_chunk_chars=1500, chunk_overlap_chars=100)

    # JavaScript
    js_src = (
        "const VERSION = 1;\n\n"
        "export const add = (a, b) => a + b;\n\n"
        "function helper(x) {\n  return x * 2;\n}\n\n"
        "export class Store {\n  get(k) {\n    return k;\n  }\n}\n"
    )
    js_chunks = parser.parse_source(js_src, doc_path="app.js", language="javascript")
    js_symbols = {c.metadata.symbol_name for c in js_chunks}
    assert {"add", "helper", "Store"}.issubset(js_symbols)
    assert any("const VERSION = 1;" in c.content for c in js_chunks)

    # TypeScript
    ts_src = (
        "export interface Hit {\n  id: string;\n  score: number;\n}\n\n"
        "export namespace Search {\n"
        "  export const normalize = (v: number): number => v;\n"
        "  export class Engine {\n"
        "    run(): Hit[] { return []; }\n"
        "  }\n"
        "}\n"
    )
    ts_chunks = parser.parse_source(ts_src, doc_path="search.ts", language="typescript")
    ts_symbols = {c.metadata.symbol_name for c in ts_chunks}
    assert "Hit" in ts_symbols
    assert "Search.normalize" in ts_symbols
    assert "Search.Engine" in ts_symbols

    # C++
    cpp_src = (
        "#include <vector>\n\n"
        "namespace math {\n"
        "struct Vec {\n  float x;\n};\n\n"
        "float dot(const float* a, const float* b, int n) {\n"
        "  float s = 0;\n  for (int i = 0; i < n; ++i) s += a[i] * b[i];\n  return s;\n"
        "}\n"
        "}\n"
    )
    cpp_chunks = parser.parse_source(cpp_src, doc_path="vec.cpp", language="cpp")
    cpp_symbols = {c.metadata.symbol_name for c in cpp_chunks}
    assert "math.Vec" in cpp_symbols
    assert "math.dot" in cpp_symbols
    assert any("#include <vector>" in c.content for c in cpp_chunks)

    # SQL (including SQLite CREATE VIRTUAL TABLE before CREATE VIEW and CREATE TRIGGER)
    sql_src = (
        "CREATE TABLE docs (\n  id INTEGER PRIMARY KEY,\n  body TEXT NOT NULL\n);\n\n"
        "CREATE VIRTUAL TABLE docs_fts USING fts5(body);\n\n"
        "CREATE VIEW active_docs AS SELECT id, body FROM docs;\n\n"
        "CREATE TRIGGER docs_ai AFTER INSERT ON docs BEGIN\n"
        "  INSERT INTO docs_fts(rowid, body) VALUES (new.id, new.body);\n"
        "END;\n"
    )
    sql_chunks = parser.parse_source(sql_src, doc_path="schema.sql", language="sql")
    sql_by_name = {c.metadata.symbol_name: c.metadata.extra.get("kind") for c in sql_chunks}
    assert sql_by_name.get("docs") == "table"
    assert sql_by_name.get("docs_fts") == "table"
    assert sql_by_name.get("active_docs") == "view"
    assert sql_by_name.get("docs_ai") == "trigger"


def test_scanner_mtime_size_fast_path_and_verify_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tome.ingestion import scanner as scanner_mod

    note = tmp_path / "cached.md"
    note.write_text("# Cached\n\nInitial content.\n", encoding="utf-8")

    hash_calls = 0
    real_hash = scanner_mod.compute_file_sha256

    def counting_hash(path: Path, buffer_size: int = 65_536) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return real_hash(path, buffer_size=buffer_size)

    monkeypatch.setattr(scanner_mod, "compute_file_sha256", counting_hash)

    scanner = DirectoryScanner()
    first = scanner.scan(tmp_path)
    assert hash_calls == 1
    assert len(first.new_files) == 1
    entry = first.new_files[0]
    assert entry.mtime_ns is not None
    assert entry.size_bytes is not None

    known_stats = {entry.relative_path: (entry.sha256, entry.mtime_ns, entry.size_bytes)}

    # Unchanged mtime_ns and size_bytes skip SHA-256 computation completely.
    hash_calls = 0
    second = scanner.scan(tmp_path, known_stats=known_stats, verify_hashes=False)
    assert hash_calls == 0
    assert second.unchanged_paths == ("cached.md",)

    # verify_hashes=True forces full SHA-256 re-hashing even when stat matches.
    hash_calls = 0
    third = scanner.scan(tmp_path, known_stats=known_stats, verify_hashes=True)
    assert hash_calls == 1
    assert third.unchanged_paths == ("cached.md",)


def test_scanner_respects_gitignore_tomeignore_negation_and_expanded_dirs(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text(
        "*.generated.py\ndrafts/\n!drafts/keep.md\nsecret.md\n!secret.md\n",
        encoding="utf-8",
    )
    (tmp_path / ".tomeignore").write_text("private/\n", encoding="utf-8")

    (tmp_path / "good.md").write_text("# Good\n", encoding="utf-8")
    (tmp_path / "secret.md").write_text("# Kept via negation\n", encoding="utf-8")
    (tmp_path / "schema.generated.py").write_text("x = 1\n", encoding="utf-8")

    # Ignored directory rules
    drafts = tmp_path / "drafts"
    drafts.mkdir()
    (drafts / "wip.md").write_text("# WIP\n", encoding="utf-8")
    private = tmp_path / "private"
    private.mkdir()
    (private / "diary.md").write_text("# Private\n", encoding="utf-8")

    # Nested .gitignore
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / ".gitignore").write_text("local_ignore.py\n", encoding="utf-8")
    (sub / "local_ignore.py").write_text("x = 2\n", encoding="utf-8")
    (sub / "included.py").write_text("def ok(): pass\n", encoding="utf-8")

    # Expanded default ignored directories
    for ignored_dir in ("venv", "build", "dist", ".next", "target", ".mypy_cache", ".tome"):
        d = tmp_path / ignored_dir
        d.mkdir()
        (d / "skip.py").write_text("x = 3\n", encoding="utf-8")

    scanner = DirectoryScanner(respect_gitignore=True)
    result = scanner.scan(tmp_path)
    discovered = [f.relative_path for f in result.new_files]
    assert discovered == ["good.md", "secret.md", "sub/included.py"]


def test_notes_parser_yaml_frontmatter_tags_and_line_numbers() -> None:
    parser = NotesParser(max_chunk_chars=1500, chunk_overlap_chars=100)

    inline_md = (
        "---\n"
        "title: BM25 Notes\n"
        "tags: [IR, #bm25, 'Retrieval', ir]\n"
        "---\n"
        "# Heading\n"
        "Body text about ranking.\n"
    )
    chunks = parser.parse_text(inline_md, doc_path="fm_inline.md", doc_type=DocType.MARKDOWN)
    assert len(chunks) == 1
    c = chunks[0]
    assert "---" not in c.content
    assert c.metadata.start_line == 5
    assert c.metadata.end_line == 6
    assert c.metadata.extra["tags"] == ["ir", "bm25", "retrieval"]
    assert c.metadata.extra["title"] == "BM25 Notes"

    bullet_md = (
        "---\n"
        "tags:\n"
        "  - Python\n"
        "  - '#SQLite'\n"
        "---\n"
        "First body line.\n"
    )
    bullet_chunks = parser.parse_text(
        bullet_md, doc_path="fm_bullet.md", doc_type=DocType.MARKDOWN
    )
    assert len(bullet_chunks) == 1
    assert bullet_chunks[0].metadata.start_line == 6
    assert bullet_chunks[0].metadata.extra["tags"] == ["python", "sqlite"]
