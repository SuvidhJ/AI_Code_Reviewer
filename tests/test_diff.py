"""Git-diff scoping: changed_source_lines against a real temporary repository."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from argus.diff import DiffError, changed_source_lines


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        env={
            "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(repo), "PATH": "/usr/bin:/bin",
        },
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "a.py").write_text("line1 = 1\nline2 = 2\nline3 = 3\n")
    (repo / "doomed.py").write_text("gone = True\n")
    (repo / "notes.txt").write_text("not python\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    return repo


def test_changed_lines_cover_edits_new_files_and_skip_deletions(repo: Path):
    base = "main"
    git(repo, "checkout", "-qb", "feature")
    # Edit line 2, add a trailing line, add a whole new file, delete one, touch a non-.py file.
    (repo / "a.py").write_text("line1 = 1\nline2 = 99\nline3 = 3\nline4 = 4\n")
    (repo / "new.py").write_text("fresh = 1\nfresher = 2\n")
    (repo / "doomed.py").unlink()
    (repo / "notes.txt").write_text("still not python\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "feature work")

    changed = changed_source_lines(repo, base)
    assert changed["a.py"] == {2, 4}
    assert changed["new.py"] == {1, 2}
    assert "doomed.py" not in changed  # deleted files have nothing to review
    assert "notes.txt" not in changed  # non-Python never appears


def test_uncommitted_worktree_changes_are_included(repo: Path):
    (repo / "a.py").write_text("line1 = 1\nline2 = 2\nline3 = 30\n")
    changed = changed_source_lines(repo, "main")
    assert changed == {"a.py": {3}}


def test_no_changes_returns_empty(repo: Path):
    assert changed_source_lines(repo, "main") == {}


def test_subdirectory_paths_are_relative_to_the_subdirectory(repo: Path):
    """Reviewing a subdir of a worktree must not leak worktree-root-relative paths."""
    sub = repo / "pkg"
    sub.mkdir()
    (sub / "mod.py").write_text("inner = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "add pkg")
    (sub / "mod.py").write_text("inner = 2\n")
    (repo / "a.py").write_text("line1 = 0\nline2 = 2\nline3 = 3\n")  # outside the subtree

    changed = changed_source_lines(sub, "HEAD")
    assert changed == {"mod.py": {1}}  # subdir-relative, outside changes excluded


def test_bad_ref_raises_diff_error(repo: Path):
    with pytest.raises(DiffError):
        changed_source_lines(repo, "no-such-ref")


def test_not_a_repo_raises_diff_error(tmp_path: Path):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(DiffError):
        changed_source_lines(plain, "main")
