"""Single source of truth for supported document formats, languages, and syntax lexers."""

from __future__ import annotations

from tome.models import DocType

CODE_EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".cpp": "cpp",
    ".sql": "sql",
}

EXTENSION_TO_DOCTYPE: dict[str, DocType] = {
    **{ext: DocType.CODE for ext in CODE_EXTENSION_TO_LANGUAGE},
    ".md": DocType.MARKDOWN,
    ".tex": DocType.LATEX,
    ".pdf": DocType.PDF,
}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(EXTENSION_TO_DOCTYPE.keys())

EXTENSION_TO_LEXER: dict[str, str] = dict(CODE_EXTENSION_TO_LANGUAGE)
