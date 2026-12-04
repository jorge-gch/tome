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

    assert len(chunks) == 2

    fn_chunk, cls_chunk = chunks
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
