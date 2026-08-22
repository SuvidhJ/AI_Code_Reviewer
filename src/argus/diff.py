"""Git-diff scoping: review only what changed.

Real review happens on diffs, not whole repositories. Given a base ref, this
module maps each changed reviewable file to the set of added/modified line
numbers (new side), comparing the *worktree* against ``merge-base(base, HEAD)``
— the same "what did this branch change" semantics as a pull request, but
including uncommitted work.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .languages import LANGUAGES, Language, extensions_for, filenames_for, matches


class DiffError(RuntimeError):
    """The diff base could not be resolved (bad ref, not a git repo, ...)."""


_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _git(repo_path: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_path), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise DiffError(f"git {args[0]} failed: {detail}")
    return proc.stdout


def changed_source_lines(
    repo_path: Path, base: str, languages: tuple[Language, ...] = LANGUAGES
) -> dict[str, set[int]]:
    """Repo-relative path -> changed line numbers on the new side.

    Only files in the selected languages are returned. Deleted files never
    appear (there is nothing to review); pure deletions inside a surviving file
    contribute no lines.
    """
    try:
        anchor = _git(repo_path, "merge-base", base, "HEAD").strip()
    except DiffError:
        anchor = base  # shallow clone / detached HEAD: diff against the ref itself
    # repo_path may be a subdirectory of the git worktree; diff output paths are
    # always worktree-root-relative, so strip the prefix to stay repo_path-relative
    # (and drop changes outside the reviewed subtree entirely).
    prefix = _git(repo_path, "rev-parse", "--show-prefix").strip()
    # Git pathspecs like "*.py" match at any depth (unlike shell globs). Narrowing
    # here keeps the diff small on big changesets; `matches` below is what
    # actually enforces the language selection.
    pathspecs = [f"*{ext}" for ext in extensions_for(languages)]
    pathspecs += list(filenames_for(languages))
    out = _git(repo_path, "diff", "--unified=0", "--no-color", anchor, "--", *pathspecs)

    changed: dict[str, set[int]] = {}
    current: str | None = None
    for line in out.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                current = None
            else:
                current = target[2:] if target.startswith("b/") else target
                if prefix:
                    current = current[len(prefix):] if current.startswith(prefix) else None
                if current is not None and not matches(current, languages):
                    current = None
        elif line.startswith("@@") and current is not None:
            m = _HUNK.match(line)
            if not m:
                continue
            start, count = int(m.group(1)), int(m.group(2) or "1")
            if count:
                changed.setdefault(current, set()).update(range(start, start + count))
    return changed
