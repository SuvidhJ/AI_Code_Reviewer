"""Read-only investigation tools for agentic review (ADR-0008).

Agents never get a shell or write access — just four bounded, sandboxed reads
over the repository snapshot. Every result is a model-facing string (errors
included), truncated to caps so a single tool call can never blow the prompt
budget or a free-tier token quota.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from ..languages import LANGUAGES, Language
from ..rag.indexer import iter_source_files
from ..schemas.common import ToolName
from ..schemas.findings import ToolRequest

log = logging.getLogger(__name__)

MAX_READ_LINES = 200
MAX_GREP_MATCHES = 40
MAX_FILES_LISTED = 100
MAX_RESULT_CHARS = 6000
MAX_GREP_FILES = 500


class ReviewToolbox:
    """Executes ToolRequests against one repository root."""

    def __init__(
        self,
        repo_root: Path | str,
        max_file_kb: int = 400,
        retriever=None,
        retrieval_top_k: int = 5,
        languages: tuple[Language, ...] = LANGUAGES,
    ) -> None:
        self.root = Path(repo_root).resolve()
        self.max_file_kb = max_file_kb
        self.retriever = retriever
        self.retrieval_top_k = retrieval_top_k
        self.languages = languages
        self._files: list[Path] | None = None  # lazy; grep/list only

    # -- dispatch ----------------------------------------------------------------
    def run(self, req: ToolRequest) -> str:
        try:
            if req.tool is ToolName.READ_FILE:
                body = self._read_file(req.path, req.start_line, req.end_line)
            elif req.tool is ToolName.GREP:
                body = self._grep(req.pattern)
            elif req.tool is ToolName.SEARCH_CODE:
                body = self._search_code(req.query)
            elif req.tool is ToolName.LIST_FILES:
                body = self._list_files(req.path)
            else:  # pragma: no cover — enum is closed
                body = f"error: unknown tool {req.tool!r}"
        except Exception as exc:  # tool errors inform the model, never crash the run
            log.warning("Toolbox %s failed: %s", req.tool, exc)
            body = f"error: {type(exc).__name__}: {exc}"
        return body[:MAX_RESULT_CHARS]

    def run_all(self, requests: list[ToolRequest]) -> str:
        blocks = []
        for req in requests:
            label = req.path or req.pattern or req.query or ""
            blocks.append(f'<result tool="{req.tool.value}" arg="{label}">\n{self.run(req)}\n</result>')
        return "\n\n".join(blocks)

    # -- tools -------------------------------------------------------------------
    def _safe_path(self, raw: str) -> Path | None:
        if not raw:
            return None
        p = (self.root / raw).resolve()
        return p if p.is_relative_to(self.root) else None

    def _read_file(self, raw: str, start: int, end: int) -> str:
        p = self._safe_path(raw)
        if p is None:
            return "error: path is empty or escapes the repository root"
        if not p.is_file():
            return f"error: no such file {raw!r} (use list_files to see what exists)"
        if p.stat().st_size > self.max_file_kb * 1024:
            return f"error: {raw!r} is larger than {self.max_file_kb} KB"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        first = max(1, start or 1)
        last = min(len(lines), end or (first + MAX_READ_LINES - 1), first + MAX_READ_LINES - 1)
        numbered = "\n".join(f"{i}| {lines[i - 1]}" for i in range(first, last + 1))
        suffix = f"\n… ({len(lines) - last} more lines)" if last < len(lines) else ""
        return numbered + suffix

    def _grep(self, pattern: str) -> str:
        if not pattern:
            return "error: empty grep pattern"
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return f"error: invalid regex: {exc}"
        matches: list[str] = []
        for p in self._source_files()[:MAX_GREP_FILES]:
            rel = p.relative_to(self.root)
            try:
                for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if rx.search(line):
                        matches.append(f"{rel}:{lineno}: {line.strip()[:200]}")
                        if len(matches) >= MAX_GREP_MATCHES:
                            return "\n".join(matches) + "\n… (more matches truncated)"
            except OSError:
                continue
        return "\n".join(matches) if matches else "no matches"

    def _search_code(self, query: str) -> str:
        if not query:
            return "error: empty query"
        if self.retriever is None:
            return "no code index available for this run — use grep or read_file instead"
        chunks = self.retriever.retrieve(query, self.retrieval_top_k)
        if not chunks:
            return "no results"
        parts = []
        for c in chunks:
            label = f"{c.file}::{c.symbol}" if c.symbol else c.file
            parts.append(f"--- {label} ---\n{c.text}")
        return "\n".join(parts)

    def _list_files(self, raw: str) -> str:
        base = self._safe_path(raw) if raw else self.root
        if base is None:
            return "error: path escapes the repository root"
        prefix = base if base.is_dir() else self.root
        files = [
            str(p.relative_to(self.root))
            for p in self._source_files()
            if p.is_relative_to(prefix)
        ]
        if not files:
            return "no reviewable files here"
        shown = files[:MAX_FILES_LISTED]
        suffix = f"\n… ({len(files) - len(shown)} more)" if len(files) > len(shown) else ""
        return "\n".join(shown) + suffix

    def _source_files(self) -> list[Path]:
        if self._files is None:
            self._files = iter_source_files(self.root, self.max_file_kb, self.languages)
        return self._files
