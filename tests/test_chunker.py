"""Symbol-aware chunking invariants."""

from argus.rag.chunker import chunk_python

SOURCE = '''"""Module docstring."""
import os

CONFIG = {"a": 1}


def first(x):
    return x + 1


class Thing:
    def method(self):
        return 2


def second(y):
    return y * 2
'''


def test_one_chunk_per_top_level_symbol():
    chunks = chunk_python("m.py", SOURCE)
    symbols = {c.symbol for c in chunks if c.symbol}
    assert symbols == {"first", "Thing", "second"}


def test_chunk_spans_match_source():
    lines = SOURCE.splitlines()
    for chunk in chunk_python("m.py", SOURCE):
        expected = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
        assert chunk.text == expected


def test_module_remainder_is_chunked():
    chunks = chunk_python("m.py", SOURCE)
    module_chunks = [c for c in chunks if c.symbol is None]
    joined = "\n".join(c.text for c in module_chunks)
    assert "CONFIG" in joined
    assert "import os" in joined


def test_header_includes_file_and_imports():
    chunks = chunk_python("pkg/m.py", SOURCE)
    sym = next(c for c in chunks if c.symbol == "first")
    assert "# file: pkg/m.py" in sym.header
    assert "os" in sym.header


def test_oversized_symbol_splits_with_overlap():
    body = "\n".join(f"    x{i} = {i}" for i in range(300))
    source = f"def huge():\n{body}\n"
    chunks = chunk_python("m.py", source, max_lines=100, overlap=10)
    huge_chunks = [c for c in chunks if c.symbol == "huge"]
    assert len(huge_chunks) >= 3
    assert all(c.end_line - c.start_line + 1 <= 100 for c in huge_chunks)
    assert all(c.metadata.get("partial") == "true" for c in huge_chunks)


def test_syntax_error_falls_back_to_windows():
    chunks = chunk_python("bad.py", "def broken(:\n    pass\n" * 5)
    assert chunks, "windowed fallback should still produce chunks"
    assert all(c.symbol is None for c in chunks)


def test_empty_file_yields_no_chunks():
    assert chunk_python("empty.py", "") == []
