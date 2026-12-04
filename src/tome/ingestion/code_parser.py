"""AST-aware source code parser powered by tree-sitter."""

from __future__ import annotations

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
    "sql": frozenset({"statement", "create_table", "create_view", "create_function"}),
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
    "typescript": frozenset({"namespace_declaration"}),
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
        self._collect_units(
            parent=tree.root_node,
            lines=lines,
            source_bytes=source_bytes,
            language=language,
            scope_prefix=None,
            units=units,
        )

        # Fallback to line-based chunking if no AST symbols were extracted (e.g., script/config).
        if not units:
            units.append(
                _CodeUnit(
                    symbol_name=None,
                    start_line=1,
                    end_line=len(lines),
                    kind="module",
                )
            )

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
                    before_count = len(units)
                    if body is not None:
                        self._collect_units(body, lines, source_bytes, language, full_name, units)
                    # If the oversized class had no extractable methods, keep it for line fallback.
                    if len(units) == before_count:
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
                units.append(
                    _CodeUnit(
                        symbol_name=full_name,
                        start_line=outer_start,
                        end_line=outer_end,
                        kind="method" if scope_prefix else "function",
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
