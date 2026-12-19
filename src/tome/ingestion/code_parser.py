"""AST-aware source code parser powered by tree-sitter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from tome.ingestion.base import BaseParser, is_binary_file, make_chunk_id, split_lines_with_overlap
from tome.models import Chunk, ChunkMetadata, DocType

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".cpp": "cpp",
    ".sql": "sql",
}

CLASS_NODE_TYPES: dict[str, frozenset[str]] = {
    "python": frozenset({"class_definition"}),
    "javascript": frozenset({"class_declaration"}),
    "typescript": frozenset({"class_declaration", "interface_declaration"}),
    "cpp": frozenset({"class_specifier", "struct_specifier"}),
    "sql": frozenset(),
}

FUNCTION_NODE_TYPES: dict[str, frozenset[str]] = {
    "python": frozenset({"function_definition"}),
    "javascript": frozenset({"function_declaration", "method_definition"}),
    "typescript": frozenset({"function_declaration", "method_definition"}),
    "cpp": frozenset({"function_definition"}),
    "sql": frozenset(
        {"statement", "create_table", "create_view", "create_function", "create_trigger"}
    ),
}

WRAPPER_NODE_TYPES: dict[str, frozenset[str]] = {
    "python": frozenset({"decorated_definition"}),
    "javascript": frozenset({"export_statement"}),
    "typescript": frozenset({"export_statement"}),
    "cpp": frozenset({"template_declaration"}),
    "sql": frozenset(),
}

CONTAINER_NODE_TYPES: dict[str, frozenset[str]] = {
    "python": frozenset(),
    "javascript": frozenset(),
    "typescript": frozenset({"namespace_declaration", "internal_module"}),
    "cpp": frozenset({"namespace_definition"}),
    "sql": frozenset(),
}


@dataclass(frozen=True, slots=True)
class _CodeUnit:
    symbol_name: str | None
    start_line: int
    end_line: int
    kind: str


def _node_text(node: Any, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_symbol_name(node: Any, source_bytes: bytes, language: str) -> str | None:
    """Extract a human-readable symbol name from a tree-sitter AST node."""
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(name_node, source_bytes).strip()

    if language == "cpp":
        declarator = node.child_by_field_name("declarator")
        while declarator is not None:
            if declarator.type in {
                "identifier",
                "field_identifier",
                "qualified_identifier",
                "destructor_name",
                "operator_name",
            }:
                return _node_text(declarator, source_bytes).strip()
            inner = declarator.child_by_field_name("declarator")
            if inner is None:
                for child in declarator.children:
                    if child.type in {
                        "identifier",
                        "field_identifier",
                        "qualified_identifier",
                        "destructor_name",
                    }:
                        return _node_text(child, source_bytes).strip()
                break
            declarator = inner

    if language == "sql":
        for child in _iter_descendants(node):
            if child.type in {"object_reference", "identifier"}:
                text = _node_text(child, source_bytes).strip()
                if text:
                    return text

    for child in node.children:
        if child.type in {"identifier", "type_identifier", "property_identifier"}:
            return _node_text(child, source_bytes).strip()

    return None


def _iter_descendants(node: Any) -> list[Any]:
    stack = list(reversed(node.children))
    visited: list[Any] = []
    while stack:
        current = stack.pop()
        visited.append(current)
        if current.children:
            stack.extend(reversed(current.children))
    return visited


_SQL_TABLE_RE = re.compile(r"^\s*CREATE\s+(?:(?:TEMP|TEMPORARY|VIRTUAL)\s+)?TABLE\b", re.IGNORECASE)
_SQL_VIEW_RE = re.compile(r"^\s*CREATE\s+(?:(?:TEMP|TEMPORARY)\s+)?VIEW\b", re.IGNORECASE)
_SQL_TRIGGER_RE = re.compile(r"^\s*CREATE\s+(?:(?:TEMP|TEMPORARY)\s+)?TRIGGER\b", re.IGNORECASE)
_SQL_FUNC_RE = re.compile(r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?FUNCTION\b", re.IGNORECASE)


_SQL_CREATE_RE = re.compile(
    r"^(?:--[^\n]*\n|/\*.*?\*/|\s)*"
    r"CREATE\s+"
    r"(?:OR\s+REPLACE\s+)?"
    r"(?:(?:TEMP|TEMPORARY|VIRTUAL|UNIQUE)\s+)*"
    r"(TABLE|VIEW|TRIGGER|FUNCTION|INDEX)\s+"
    r"(?:IF\s+NOT\s+EXISTS\s+)?"
    r"(?:[\w\"`]+\.)?[\"`']?([a-zA-Z_]\w*)[\"`']?",
    re.IGNORECASE | re.DOTALL,
)


def _collect_sql_units(source: str) -> list[_CodeUnit]:
    """Split SQL/SQLite DDL into top-level statements preserving BEGIN...END blocks."""
    units: list[_CodeUnit] = []
    lines = source.splitlines()
    n = len(source)
    i = 0
    stmt_start = 0
    begin_depth = 0
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False

    def flush(end_pos: int) -> None:
        raw = source[stmt_start:end_pos]
        if not raw.strip():
            return
        start_line = source.count("\n", 0, stmt_start) + 1
        end_line = source.count("\n", 0, max(stmt_start, end_pos - 1)) + 1
        while start_line <= end_line and not lines[start_line - 1].strip():
            start_line += 1
        while end_line >= start_line and not lines[end_line - 1].strip():
            end_line -= 1
        if start_line > end_line:
            return
        match = _SQL_CREATE_RE.match(raw)
        if match:
            units.append(
                _CodeUnit(
                    symbol_name=match.group(2),
                    start_line=start_line,
                    end_line=end_line,
                    kind=match.group(1).lower(),
                )
            )
        else:
            units.append(
                _CodeUnit(
                    symbol_name=None,
                    start_line=start_line,
                    end_line=end_line,
                    kind="statement",
                )
            )

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_single:
            if ch == "'" and nxt == "'":
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == '"' and nxt == '"':
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue

        if ch.isalpha() or ch == "_":
            w_end = i + 1
            while w_end < n and (source[w_end].isalnum() or source[w_end] == "_"):
                w_end += 1
            word = source[i:w_end].upper()
            if word == "BEGIN":
                begin_depth += 1
            elif word == "END" and begin_depth > 0:
                begin_depth -= 1
            i = w_end
            continue

        if ch == ";" and begin_depth == 0:
            flush(i + 1)
            stmt_start = i + 1
        i += 1

    flush(n)
    return units


def _classify_sql_kind(node: Any, source_bytes: bytes) -> str:
    """Classify a SQL AST statement node into a semantic kind."""
    if node.type == "create_table":
        return "table"
    if node.type == "create_view":
        return "view"
    if node.type == "create_trigger":
        return "trigger"
    if node.type == "create_function":
        return "function"

    snippet = _node_text(node, source_bytes)[:120]
    if _SQL_TABLE_RE.match(snippet):
        return "table"
    if _SQL_VIEW_RE.match(snippet):
        return "view"
    if _SQL_TRIGGER_RE.match(snippet):
        return "trigger"
    if _SQL_FUNC_RE.match(snippet):
        return "function"
    return "statement"


def _find_uncovered_spans(
    lines: list[str],
    start_line: int,
    end_line: int,
    covered_units: list[_CodeUnit],
) -> list[tuple[int, int]]:
    """Return non-blank contiguous 1-based line ranges in [start_line, end_line] not covered."""
    if start_line > end_line:
        return []

    intervals = sorted(
        (max(u.start_line, start_line), min(u.end_line, end_line))
        for u in covered_units
        if u.end_line >= start_line and u.start_line <= end_line
    )
    merged: list[tuple[int, int]] = []
    for s, e in intervals:
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    gaps: list[tuple[int, int]] = []
    cursor = start_line
    for s, e in merged:
        if cursor < s:
            gaps.append((cursor, s - 1))
        cursor = e + 1
    if cursor <= end_line:
        gaps.append((cursor, end_line))

    trimmed: list[tuple[int, int]] = []
    for gs, ge in gaps:
        while gs <= ge and not lines[gs - 1].strip():
            gs += 1
        while ge >= gs and not lines[ge - 1].strip():
            ge -= 1
        if gs <= ge:
            trimmed.append((gs, ge))
    return trimmed


def _is_js_ts_function_var(node: Any) -> tuple[bool, str | None]:
    """Detect `const foo = (...) => {}` or `const foo = function() {}`."""
    if node.type not in {"lexical_declaration", "variable_declaration"}:
        return False, None
    for child in node.children:
        if child.type == "variable_declarator":
            value = child.child_by_field_name("value")
            if value is not None and value.type in {"arrow_function", "function_expression"}:
                name_node = child.child_by_field_name("name")
                return True, (
                    name_node.text.decode("utf-8", errors="replace") if name_node else None
                )
    return False, None


class CodeParser(BaseParser):
    """Parse source code into AST-aligned chunks by function, method, and class."""

    supported_extensions: ClassVar[frozenset[str]] = frozenset(EXTENSION_TO_LANGUAGE.keys())

    def parse(self, path: Path) -> list[Chunk]:
        """Parse a source file on disk into structured code chunks."""
        suffix = path.suffix.lower()
        language = EXTENSION_TO_LANGUAGE.get(suffix)
        if language is None:
            raise ValueError(f"Unsupported code extension: {suffix!r}")

        if is_binary_file(path):
            return []

        source = path.read_text(encoding="utf-8", errors="replace")
        return self.parse_source(source=source, doc_path=path.as_posix(), language=language)

    def parse_source(self, source: str, doc_path: str, language: str) -> list[Chunk]:
        """Parse source text directly for a given language."""
        if not source.strip():
            return []

        parser = self._get_ts_parser(language)
        source_bytes = source.encode("utf-8")
        tree = parser.parse(source_bytes)
        lines = source.splitlines()

        units: list[_CodeUnit] = []
        if language == "sql" and tree.root_node.has_error:
            units = _collect_sql_units(source)
        else:
            self._collect_units(
                parent=tree.root_node,
                lines=lines,
                source_bytes=source_bytes,
                language=language,
                scope_prefix=None,
                units=units,
            )

        # Preserve top-level code (imports, docstrings, constants, __main__) between AST units.
        if not units:
            units.append(
                _CodeUnit(
                    symbol_name=None,
                    start_line=1,
                    end_line=len(lines),
                    kind="module",
                )
            )
        else:
            gap_units = [
                _CodeUnit(symbol_name=None, start_line=gs, end_line=ge, kind="module")
                for gs, ge in _find_uncovered_spans(lines, 1, len(lines), units)
            ]
            if gap_units:
                units.extend(gap_units)
            units.sort(key=lambda u: (u.start_line, u.end_line))

        return self._materialize_chunks(
            units=units, lines=lines, doc_path=doc_path, language=language
        )

    @staticmethod
    def _get_ts_parser(language: str) -> Any:
        try:
            from tree_sitter_language_pack import get_parser
        except ImportError as exc:
            raise RuntimeError(
                "tree-sitter-language-pack is required for CodeParser. "
                "Install project dependencies with `pip install -e .`."
            ) from exc
        return get_parser(language)

    def _collect_units(
        self,
        parent: Any,
        lines: list[str],
        source_bytes: bytes,
        language: str,
        scope_prefix: str | None,
        units: list[_CodeUnit],
    ) -> None:
        class_types = CLASS_NODE_TYPES.get(language, frozenset())
        func_types = FUNCTION_NODE_TYPES.get(language, frozenset())
        wrapper_types = WRAPPER_NODE_TYPES.get(language, frozenset())
        container_types = CONTAINER_NODE_TYPES.get(language, frozenset())

        for child in parent.children:
            node = child
            outer_start = child.start_point[0] + 1
            outer_end = child.end_point[0] + 1

            if child.type in wrapper_types:
                unwrapped = self._unwrap_node(child, class_types | func_types | container_types)
                if unwrapped is not None:
                    node = unwrapped

            if node.type in container_types:
                ns_name = _extract_symbol_name(node, source_bytes, language)
                next_prefix = (
                    f"{scope_prefix}.{ns_name}"
                    if (scope_prefix and ns_name)
                    else (ns_name or scope_prefix)
                )
                body = node.child_by_field_name("body") or node
                self._collect_units(body, lines, source_bytes, language, next_prefix, units)
                continue

            if node.type in class_types:
                class_name = _extract_symbol_name(node, source_bytes, language)
                full_name = (
                    f"{scope_prefix}.{class_name}" if (scope_prefix and class_name) else class_name
                )
                class_text = "\n".join(lines[outer_start - 1 : outer_end])

                if len(class_text) <= self.max_chunk_chars:
                    units.append(
                        _CodeUnit(
                            symbol_name=full_name,
                            start_line=outer_start,
                            end_line=outer_end,
                            kind="class",
                        )
                    )
                else:
                    body = node.child_by_field_name("body")
                    member_units: list[_CodeUnit] = []
                    if body is not None:
                        self._collect_units(
                            body, lines, source_bytes, language, full_name, member_units
                        )
                    if member_units:
                        header_units = [
                            _CodeUnit(
                                symbol_name=full_name,
                                start_line=gs,
                                end_line=ge,
                                kind="class_header",
                            )
                            for gs, ge in _find_uncovered_spans(
                                lines, outer_start, outer_end, member_units
                            )
                        ]
                        combined = member_units + header_units
                        combined.sort(key=lambda u: (u.start_line, u.end_line))
                        units.extend(combined)
                    else:
                        # If the oversized class had no extractable methods, keep for line fallback.
                        units.append(
                            _CodeUnit(
                                symbol_name=full_name,
                                start_line=outer_start,
                                end_line=outer_end,
                                kind="class",
                            )
                        )
                continue

            if node.type in func_types:
                sym_name = _extract_symbol_name(node, source_bytes, language)
                full_name = (
                    f"{scope_prefix}.{sym_name}" if (scope_prefix and sym_name) else sym_name
                )
                unit_kind = (
                    _classify_sql_kind(node, source_bytes)
                    if language == "sql"
                    else ("method" if scope_prefix else "function")
                )
                units.append(
                    _CodeUnit(
                        symbol_name=full_name,
                        start_line=outer_start,
                        end_line=outer_end,
                        kind=unit_kind,
                    )
                )
                continue

            if language in {"javascript", "typescript"}:
                is_fn_var, var_name = _is_js_ts_function_var(node)
                if is_fn_var:
                    full_name = (
                        f"{scope_prefix}.{var_name}" if (scope_prefix and var_name) else var_name
                    )
                    units.append(
                        _CodeUnit(
                            symbol_name=full_name,
                            start_line=outer_start,
                            end_line=outer_end,
                            kind="function",
                        )
                    )

    @staticmethod
    def _unwrap_node(wrapper: Any, target_types: frozenset[str]) -> Any | None:
        for child in wrapper.children:
            if child.type in target_types:
                return child
            if child.type in {"lexical_declaration", "variable_declaration"}:
                return child
        return None

    def _materialize_chunks(
        self,
        units: list[_CodeUnit],
        lines: list[str],
        doc_path: str,
        language: str,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        chunk_idx = 0

        for unit in units:
            unit_lines = lines[unit.start_line - 1 : unit.end_line]
            full_text = "\n".join(unit_lines).strip("\r\n")
            if not full_text.strip():
                continue

            if len(full_text) <= self.max_chunk_chars:
                chunks.append(
                    Chunk(
                        chunk_id=make_chunk_id(doc_path, chunk_idx),
                        doc_path=doc_path,
                        doc_type=DocType.CODE,
                        content=full_text,
                        metadata=ChunkMetadata(
                            start_line=unit.start_line,
                            end_line=unit.end_line,
                            symbol_name=unit.symbol_name,
                            language=language,
                            extra={"kind": unit.kind},
                        ),
                    )
                )
                chunk_idx += 1
            else:
                parts = split_lines_with_overlap(
                    lines=unit_lines,
                    start_line=unit.start_line,
                    max_chars=self.max_chunk_chars,
                    overlap_chars=self.chunk_overlap_chars,
                )
                for part_idx, (part_text, s_line, e_line) in enumerate(parts):
                    chunks.append(
                        Chunk(
                            chunk_id=make_chunk_id(doc_path, chunk_idx),
                            doc_path=doc_path,
                            doc_type=DocType.CODE,
                            content=part_text,
                            metadata=ChunkMetadata(
                                start_line=s_line,
                                end_line=e_line,
                                symbol_name=unit.symbol_name,
                                language=language,
                                extra={"kind": unit.kind, "part": part_idx},
                            ),
                        )
                    )
                    chunk_idx += 1

        return chunks
