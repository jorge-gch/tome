"""Structure-aware parser for Markdown (.md) and LaTeX (.tex) technical notes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from tome.ingestion.base import BaseParser, is_binary_file, make_chunk_id, split_lines_with_overlap
from tome.models import Chunk, ChunkMetadata, DocType

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")

_TEX_HEADING_RE = re.compile(
    r"^\s*\\(part|chapter|section|subsection|subsubsection|paragraph)\*?"
    r"(?:\[[^\]]*\])?\{([^}]*)\}"
)
_TEX_HEADING_LEVELS: dict[str, int] = {
    "part": 0,
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
    "paragraph": 5,
}

_PROTECTED_ENVS: frozenset[str] = frozenset(
    {
        "equation",
        "equation*",
        "align",
        "align*",
        "gather",
        "gather*",
        "multline",
        "multline*",
        "eqnarray",
        "eqnarray*",
        "flalign",
        "flalign*",
        "alignat",
        "alignat*",
        "verbatim",
        "lstlisting",
        "minted",
    }
)
_BEGIN_ENV_RE = re.compile(r"\\begin\{([a-zA-Z]+\*?)\}")
_END_ENV_RE = re.compile(r"\\end\{([a-zA-Z]+\*?)\}")


@dataclass(frozen=True, slots=True)
class _Block:
    lines: tuple[str, ...]
    start_line: int
    end_line: int
    atomic: bool

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass(slots=True)
class _Section:
    section_path: tuple[str, ...]
    blocks: list[_Block]


class NotesParser(BaseParser):
    """Parse Markdown and LaTeX notes by heading hierarchy while preserving math and code blocks."""

    supported_extensions: ClassVar[frozenset[str]] = frozenset({".md", ".tex"})

    def parse(self, path: Path) -> list[Chunk]:
        """Parse a Markdown or LaTeX file on disk into structured chunks."""
        suffix = path.suffix.lower()
        if suffix not in self.supported_extensions:
            raise ValueError(f"Unsupported notes extension: {suffix!r}")

        if is_binary_file(path):
            return []

        doc_type = DocType.MARKDOWN if suffix == ".md" else DocType.LATEX
        text = path.read_text(encoding="utf-8", errors="replace")
        return self.parse_text(text=text, doc_path=path.as_posix(), doc_type=doc_type)

    def parse_text(self, text: str, doc_path: str, doc_type: DocType) -> list[Chunk]:
        """Parse raw Markdown or LaTeX text directly."""
        if not text.strip():
            return []

        lines = text.splitlines()
        sections = self._extract_sections(lines=lines, doc_type=doc_type)
        return self._pack_sections(sections=sections, doc_path=doc_path, doc_type=doc_type)

    def _extract_sections(self, lines: list[str], doc_type: DocType) -> list[_Section]:
        sections: list[_Section] = []
        heading_stack: list[tuple[int, str]] = []
        current_section = _Section(section_path=(), blocks=[])

        para_lines: list[str] = []
        para_start = 1

        # State machine variables for atomic blocks
        state: str = "normal"  # normal | fence | math_dollar | math_bracket | latex_env
        fence_close_re: re.Pattern[str] | None = None
        env_name: str = ""
        env_depth: int = 0
        atomic_lines: list[str] = []
        atomic_start = 1

        def flush_paragraph(end_line: int) -> None:
            nonlocal para_lines
            if para_lines:
                if any(line.strip() for line in para_lines):
                    current_section.blocks.append(
                        _Block(
                            lines=tuple(para_lines),
                            start_line=para_start,
                            end_line=end_line,
                            atomic=False,
                        )
                    )
                para_lines = []

        def flush_atomic(end_line: int) -> None:
            nonlocal atomic_lines
            if atomic_lines:
                current_section.blocks.append(
                    _Block(
                        lines=tuple(atomic_lines),
                        start_line=atomic_start,
                        end_line=end_line,
                        atomic=True,
                    )
                )
                atomic_lines = []

        for line_no, line in enumerate(lines, start=1):
            stripped = line.strip()

            if state == "fence":
                atomic_lines.append(line)
                if fence_close_re is not None and fence_close_re.match(line):
                    flush_atomic(line_no)
                    fence_close_re = None
                    state = "normal"
                continue

            if state == "math_dollar":
                atomic_lines.append(line)
                if "$$" in line:
                    flush_atomic(line_no)
                    state = "normal"
                continue

            if state == "math_bracket":
                atomic_lines.append(line)
                if r"\]" in line:
                    flush_atomic(line_no)
                    state = "normal"
                continue

            if state == "latex_env":
                atomic_lines.append(line)
                for match in _BEGIN_ENV_RE.finditer(line):
                    if match.group(1) == env_name:
                        env_depth += 1
                for match in _END_ENV_RE.finditer(line):
                    if match.group(1) == env_name:
                        env_depth -= 1
                if env_depth <= 0:
                    flush_atomic(line_no)
                    state = "normal"
                continue

            # --- NORMAL STATE ---

            # 1. Check Markdown fenced code block
            if doc_type is DocType.MARKDOWN:
                fence_match = _MD_FENCE_OPEN_RE.match(line)
                if fence_match:
                    flush_paragraph(line_no - 1)
                    marker = fence_match.group(1)
                    fence_char = marker[0]
                    fence_len = len(marker)
                    fence_close_re = re.compile(
                        rf"^[ ]{{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$"
                    )
                    atomic_lines = [line]
                    atomic_start = line_no
                    state = "fence"
                    continue

            # 2. Check display math $$...$$
            if stripped.startswith("$$"):
                flush_paragraph(line_no - 1)
                if stripped.count("$$") >= 2 and len(stripped) > 2:
                    current_section.blocks.append(
                        _Block(lines=(line,), start_line=line_no, end_line=line_no, atomic=True)
                    )
                else:
                    atomic_lines = [line]
                    atomic_start = line_no
                    state = "math_dollar"
                continue

            # 3. Check display math \[...\]
            if r"\[" in line:
                flush_paragraph(line_no - 1)
                if r"\]" in line and line.index(r"\]") > line.index(r"\["):
                    current_section.blocks.append(
                        _Block(lines=(line,), start_line=line_no, end_line=line_no, atomic=True)
                    )
                else:
                    atomic_lines = [line]
                    atomic_start = line_no
                    state = "math_bracket"
                continue

            # 4. Check protected LaTeX environments (\begin{equation}, \begin{align}, ...)
            begin_match = _BEGIN_ENV_RE.search(line)
            if begin_match and begin_match.group(1) in _PROTECTED_ENVS:
                flush_paragraph(line_no - 1)
                target_env = begin_match.group(1)
                begins = sum(1 for m in _BEGIN_ENV_RE.finditer(line) if m.group(1) == target_env)
                ends = sum(1 for m in _END_ENV_RE.finditer(line) if m.group(1) == target_env)
                if begins <= ends:
                    current_section.blocks.append(
                        _Block(lines=(line,), start_line=line_no, end_line=line_no, atomic=True)
                    )
                else:
                    env_name = target_env
                    env_depth = begins - ends
                    atomic_lines = [line]
                    atomic_start = line_no
                    state = "latex_env"
                continue

            # 5. Check headings
            heading = self._parse_heading(line=line, doc_type=doc_type)
            if heading is not None:
                flush_paragraph(line_no - 1)
                if current_section.blocks:
                    sections.append(current_section)

                level, title = heading
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))

                current_section = _Section(
                    section_path=tuple(item[1] for item in heading_stack),
                    blocks=[
                        _Block(lines=(line,), start_line=line_no, end_line=line_no, atomic=False)
                    ],
                )
                continue

            # 6. Blank line separates paragraphs
            if not stripped:
                flush_paragraph(line_no - 1)
                continue

            # 7. Regular paragraph line
            if not para_lines:
                para_start = line_no
            para_lines.append(line)

        # Flush any trailing state
        total_lines = len(lines)
        if state != "normal":
            flush_atomic(total_lines)
        else:
            flush_paragraph(total_lines)

        if current_section.blocks:
            sections.append(current_section)

        return sections

    @staticmethod
    def _parse_heading(line: str, doc_type: DocType) -> tuple[int, str] | None:
        if doc_type is DocType.MARKDOWN:
            match = _MD_HEADING_RE.match(line)
            if match:
                return len(match.group(1)), match.group(2).strip()
            return None

        match = _TEX_HEADING_RE.match(line)
        if match:
            cmd = match.group(1)
            title = match.group(2).strip()
            return _TEX_HEADING_LEVELS[cmd], title
        return None

    def _pack_sections(
        self,
        sections: list[_Section],
        doc_path: str,
        doc_type: DocType,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        chunk_idx = 0

        def emit(
            content: str, start_line: int, end_line: int, section_path: tuple[str, ...]
        ) -> None:
            nonlocal chunk_idx
            cleaned = content.strip()
            if not cleaned:
                return
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(doc_path, chunk_idx),
                    doc_path=doc_path,
                    doc_type=doc_type,
                    content=cleaned,
                    metadata=ChunkMetadata(
                        start_line=start_line,
                        end_line=end_line,
                        section_path=section_path,
                    ),
                )
            )
            chunk_idx += 1

        for section in sections:
            buf_blocks: list[_Block] = []
            buf_len = 0

            def flush_buffer(section_path: tuple[str, ...] = section.section_path) -> None:
                nonlocal buf_blocks, buf_len
                if not buf_blocks:
                    return
                text = "\n\n".join(block.text for block in buf_blocks)
                emit(text, buf_blocks[0].start_line, buf_blocks[-1].end_line, section_path)
                buf_blocks = []
                buf_len = 0

            for block in section.blocks:
                block_text = block.text
                block_len = len(block_text)
                sep_len = 2 if buf_blocks else 0

                if buf_blocks and buf_len + sep_len + block_len > self.max_chunk_chars:
                    flush_buffer()

                if block_len <= self.max_chunk_chars or block.atomic:
                    # Atomic blocks (code fences, math environments) are never split.
                    if block.atomic and block_len > self.max_chunk_chars:
                        flush_buffer()
                        emit(block_text, block.start_line, block.end_line, section.section_path)
                    else:
                        buf_blocks.append(block)
                        buf_len += (2 if len(buf_blocks) > 1 else 0) + block_len
                else:
                    flush_buffer()
                    parts = split_lines_with_overlap(
                        lines=list(block.lines),
                        start_line=block.start_line,
                        max_chars=self.max_chunk_chars,
                        overlap_chars=self.chunk_overlap_chars,
                    )
                    for part_text, s_line, e_line in parts:
                        emit(part_text, s_line, e_line, section.section_path)

            flush_buffer()

        return chunks
