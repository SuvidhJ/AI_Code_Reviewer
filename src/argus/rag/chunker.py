"""Symbol-aware chunking (ADR-0003).

For Python: one chunk per top-level function/class, each prefixed with a
synthesized header (module path + relevant imports) so a retrieved chunk is
self-describing. Code outside any top-level symbol falls back to line windows.
Oversized symbols are split into overlapping windows.

For every other language: overlapping line windows with a file header. Less
precise, but retrieval only has to surface the right neighbourhood — the agent
reading the chunk supplies the understanding.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from ..languages import detect_language


@dataclass
class Chunk:
    chunk_id: str
    file: str
    symbol: str | None
    start_line: int
    end_line: int
    text: str
    header: str = ""
    metadata: dict[str, str] = field(default_factory=dict)

    def embed_text(self) -> str:
        return f"{self.header}\n{self.text}" if self.header else self.text


def _module_header(file: str, tree: ast.Module) -> str:
    imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    parts = [f"# file: {file}"]
    if imports:
        parts.append("# imports: " + ", ".join(sorted(set(imports))[:12]))
    return "\n".join(parts)


def chunk_source(file: str, source: str, max_lines: int = 120, overlap: int = 15) -> list[Chunk]:
    """Chunk any reviewable file, using the best strategy for its language."""
    language = detect_language(file)
    if language is not None and language.id == "python":
        return chunk_python(file, source, max_lines, overlap)
    return _window_chunks(file, source, f"# file: {file}", max_lines, overlap)


def chunk_python(file: str, source: str, max_lines: int = 120, overlap: int = 15) -> list[Chunk]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _window_chunks(file, source, "", max_lines, overlap)

    lines = source.splitlines()
    header = _module_header(file, tree)
    chunks: list[Chunk] = []
    covered: set[int] = set()
    counter = {"n": 0}

    def cid() -> str:
        counter["n"] += 1
        return f"{file}::chunk{counter['n']}"

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start, end = node.lineno, node.end_lineno or node.lineno
            covered.update(range(start, end + 1))
            body = "\n".join(lines[start - 1 : end])
            span = end - start + 1
            if span <= max_lines:
                chunks.append(
                    Chunk(cid(), file, node.name, start, end, body, header, {"symbol": node.name})
                )
            else:  # split large symbols into overlapping windows
                for w_start in range(start, end + 1, max_lines - overlap):
                    w_end = min(w_start + max_lines - 1, end)
                    chunks.append(
                        Chunk(
                            cid(), file, node.name, w_start, w_end,
                            "\n".join(lines[w_start - 1 : w_end]), header,
                            {"symbol": node.name, "partial": "true"},
                        )
                    )
                    if w_end >= end:
                        break

    # Module-level code not inside any top-level symbol → windowed remainder.
    remainder = [i for i in range(1, len(lines) + 1) if i not in covered and lines[i - 1].strip()]
    if remainder:
        blocks = _contiguous(remainder)
        for b_start, b_end in blocks:
            text = "\n".join(lines[b_start - 1 : b_end])
            if not text.strip():
                continue
            chunks.append(Chunk(cid(), file, None, b_start, b_end, text, header, {"symbol": ""}))

    return chunks or _window_chunks(file, source, header, max_lines, overlap)


def _contiguous(nums: list[int]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append((start, prev))
            start = prev = n
    ranges.append((start, prev))
    return ranges


def _window_chunks(file: str, source: str, header: str, max_lines: int, overlap: int) -> list[Chunk]:
    lines = source.splitlines()
    if not any(line.strip() for line in lines):
        return []
    chunks: list[Chunk] = []
    n = 0
    for start in range(1, len(lines) + 1, max(1, max_lines - overlap)):
        end = min(start + max_lines - 1, len(lines))
        text = "\n".join(lines[start - 1 : end])
        if text.strip():
            n += 1
            chunks.append(Chunk(f"{file}::win{n}", file, None, start, end, text, header))
        if end >= len(lines):
            break
    return chunks
