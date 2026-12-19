"""Stdlib-only .gitignore / .tomeignore matcher for DirectoryScanner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

IGNORE_FILENAMES: tuple[str, ...] = (".gitignore", ".tomeignore")


def _glob_to_regex(pattern: str) -> str:
    """Convert a gitignore glob pattern (supporting *, ?, [...], and **) into a regex."""
    out: list[str] = []
    i = 0
    n = len(pattern)

    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                    continue
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pattern[j] in {"!", "^"}:
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(r"\[")
                i += 1
            else:
                content = pattern[i + 1 : j].replace("\\", "\\\\")
                if content.startswith("!"):
                    content = "^" + content[1:]
                out.append(f"[{content}]")
                i = j + 1
        else:
            out.append(re.escape(ch))
            i += 1

    return "".join(out)


@dataclass(frozen=True, slots=True)
class _IgnoreRule:
    base_rel: str
    regex: re.Pattern[str]
    negated: bool
    dir_only: bool
    match_basename: bool

    def matches(self, rel_posix: str, is_dir: bool) -> bool:
        if self.base_rel:
            prefix = f"{self.base_rel}/"
            if not rel_posix.startswith(prefix):
                return False
            sub_path = rel_posix[len(prefix) :]
        else:
            sub_path = rel_posix

        if not sub_path:
            return False
        if self.dir_only and not is_dir:
            return False

        target = sub_path.rsplit("/", 1)[-1] if self.match_basename else sub_path
        return bool(self.regex.match(target))


def _compile_rule(raw_line: str, base_rel: str) -> _IgnoreRule | None:
    line = raw_line.rstrip("\r\n")
    # Strip trailing unescaped spaces
    while line.endswith(" ") and not line.endswith(r"\ "):
        line = line[:-1]
    if not line:
        return None
    if line.startswith("#"):
        return None

    negated = False
    if line.startswith("!"):
        negated = True
        line = line[1:]
    elif line.startswith(r"\#") or line.startswith(r"\!"):
        line = line[1:]

    if not line:
        return None

    dir_only = line.endswith("/")
    if dir_only:
        line = line.rstrip("/")
    if not line:
        return None

    anchored = line.startswith("/")
    if anchored:
        line = line.lstrip("/")

    match_basename = not anchored and "/" not in line
    regex_body = _glob_to_regex(line)
    if match_basename:
        compiled = re.compile(rf"^{regex_body}$")
    else:
        compiled = re.compile(rf"^{regex_body}(?:/.*)?$")

    return _IgnoreRule(
        base_rel=base_rel.strip("/"),
        regex=compiled,
        negated=negated,
        dir_only=dir_only,
        match_basename=match_basename,
    )


class IgnoreMatcher:
    """Evaluate ordered ``.gitignore`` and ``.tomeignore`` rules relative to a scan root."""

    def __init__(self) -> None:
        self._rules: list[_IgnoreRule] = []

    @classmethod
    def from_directory(cls, root: Path) -> IgnoreMatcher:
        """Create a matcher preloaded with ignore files located directly in ``root``."""
        matcher = cls()
        for filename in IGNORE_FILENAMES:
            candidate = root / filename
            if candidate.is_file():
                matcher.add_file(candidate, base_rel="")
        return matcher

    def add_file(self, ignore_file: Path, base_rel: str = "") -> None:
        """Load rules from an ignore file scoped to ``base_rel`` (POSIX path from scan root)."""
        try:
            content = ignore_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        for line in content.splitlines():
            rule = _compile_rule(line, base_rel=base_rel)
            if rule is not None:
                self._rules.append(rule)

    def is_ignored(self, rel_posix: str, is_dir: bool = False) -> bool:
        """Return True if ``rel_posix`` (relative to scan root) is ignored by loaded rules."""
        normalized = rel_posix.strip("/")
        if not normalized:
            return False

        ignored = False
        for rule in self._rules:
            if rule.matches(normalized, is_dir=is_dir):
                ignored = not rule.negated
        return ignored
