"""ReviewToolbox: sandboxed read-only tools for agentic investigation."""

from __future__ import annotations

from pathlib import Path

import pytest

from argus.agents.toolbox import MAX_GREP_MATCHES, MAX_READ_LINES, ReviewToolbox
from argus.schemas.common import ToolName
from argus.schemas.findings import ToolRequest


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def helper():\n    return 42\n")
    (tmp_path / "main.py").write_text("\n".join(f"line{i} = {i}" for i in range(1, 401)) + "\n")
    (tmp_path / "secrets.txt").write_text("not python\n")
    return tmp_path


@pytest.fixture
def box(repo: Path) -> ReviewToolbox:
    return ReviewToolbox(repo)


def test_read_file_numbers_lines_and_windows(box: ReviewToolbox):
    out = box.run(ToolRequest(tool=ToolName.READ_FILE, path="pkg/mod.py"))
    assert "1| def helper():" in out and "2|     return 42" in out
    windowed = box.run(ToolRequest(tool=ToolName.READ_FILE, path="main.py", start_line=5, end_line=6))
    assert windowed.startswith("5| line5 = 5")
    assert "7|" not in windowed
    assert "more lines" in windowed  # truncation notice


def test_read_file_caps_at_max_lines(box: ReviewToolbox):
    out = box.run(ToolRequest(tool=ToolName.READ_FILE, path="main.py"))
    assert f"{MAX_READ_LINES}|" in out
    assert f"{MAX_READ_LINES + 1}|" not in out


def test_read_file_blocks_path_traversal(box: ReviewToolbox):
    out = box.run(ToolRequest(tool=ToolName.READ_FILE, path="../../etc/passwd"))
    assert "error" in out and "escapes" in out
    out = box.run(ToolRequest(tool=ToolName.READ_FILE, path="/etc/passwd"))
    assert "error" in out


def test_read_file_missing_file_is_a_message_not_a_crash(box: ReviewToolbox):
    out = box.run(ToolRequest(tool=ToolName.READ_FILE, path="nope.py"))
    assert "no such file" in out


def test_grep_finds_matches_with_locations(box: ReviewToolbox):
    out = box.run(ToolRequest(tool=ToolName.GREP, pattern=r"def helper"))
    assert "pkg/mod.py:1" in out


def test_grep_caps_matches(box: ReviewToolbox):
    out = box.run(ToolRequest(tool=ToolName.GREP, pattern=r"line\d+"))
    assert out.count("\n") <= MAX_GREP_MATCHES
    assert "truncated" in out


def test_grep_rejects_bad_regex_gracefully(box: ReviewToolbox):
    out = box.run(ToolRequest(tool=ToolName.GREP, pattern="("))
    assert "invalid regex" in out


def test_list_files_is_python_only_and_relative(box: ReviewToolbox):
    out = box.run(ToolRequest(tool=ToolName.LIST_FILES))
    assert "pkg/mod.py" in out and "main.py" in out
    assert "secrets.txt" not in out
    scoped = box.run(ToolRequest(tool=ToolName.LIST_FILES, path="pkg"))
    assert "pkg/mod.py" in scoped and "main.py" not in scoped


def test_search_code_without_index_degrades_with_guidance(box: ReviewToolbox):
    out = box.run(ToolRequest(tool=ToolName.SEARCH_CODE, query="helper function"))
    assert "no code index" in out and "grep" in out


def test_run_all_wraps_results_per_request(box: ReviewToolbox):
    combined = box.run_all(
        [
            ToolRequest(tool=ToolName.READ_FILE, path="pkg/mod.py"),
            ToolRequest(tool=ToolName.GREP, pattern="helper"),
        ]
    )
    assert '<result tool="read_file" arg="pkg/mod.py">' in combined
    assert '<result tool="grep" arg="helper">' in combined
