"""The evaluation corpus: cases, and how they are loaded.

A case is a small, self-contained repository plus a statement of what a good
reviewer must say about it. Two kinds of claim, because they measure different
failures:

* ``expect`` — issues that must be found. Missing one is a **miss** (recall).
* ``must_not_flag`` — code that looks dangerous but is fine (already guarded,
  a test fixture, a deliberate example). Flagging one is a **false positive**
  (precision), and false positives are what make teams stop reading a reviewer.

Anything else reported is recorded as an *extra*, not scored: a good reviewer
legitimately finds real issues nobody wrote down, so counting those against it
would reward silence. Extras are printed for a human to triage — and promoting
one into ``expect`` or ``must_not_flag`` is how the corpus grows.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

from ..schemas.common import Category, Severity


class LineSpan(BaseModel):
    """An inclusive line range in a file."""

    start: int
    end: int

    @classmethod
    def parse(cls, value: int | list[int] | dict) -> LineSpan:
        if isinstance(value, int):
            return cls(start=value, end=value)
        if isinstance(value, list):
            if len(value) == 1:
                return cls(start=value[0], end=value[0])
            if len(value) == 2:
                return cls(start=value[0], end=value[1])
            raise ValueError(f"lines must be a number or [start, end], got {value!r}")
        return cls(**value)

    def overlaps(self, start: int, end: int) -> bool:
        return start <= self.end and end >= self.start


class ExpectedFinding(BaseModel):
    """An issue a competent reviewer must report."""

    file: str
    lines: LineSpan
    category: Category | None = None
    min_severity: Severity | None = None
    note: str = ""

    @field_validator("lines", mode="before")
    @classmethod
    def _coerce(cls, v):
        return LineSpan.parse(v) if not isinstance(v, LineSpan) else v


class ForbiddenFinding(BaseModel):
    """Code that must NOT be flagged — a planted false-positive trap."""

    file: str
    lines: LineSpan
    note: str = ""

    @field_validator("lines", mode="before")
    @classmethod
    def _coerce(cls, v):
        return LineSpan.parse(v) if not isinstance(v, LineSpan) else v


class EvalCase(BaseModel):
    id: str
    description: str = ""
    files: dict[str, str] = Field(default_factory=dict)
    expect: list[ExpectedFinding] = Field(default_factory=list)
    must_not_flag: list[ForbiddenFinding] = Field(default_factory=list)
    agents: list[str] | None = None  # restrict which reviewers run
    source: str = ""  # provenance: a URL, CVE, or commit this was distilled from

    @field_validator("files")
    @classmethod
    def _non_empty(cls, v):
        if not v:
            raise ValueError("a case must define at least one file")
        return v

    def materialize(self, root: Path) -> Path:
        """Write the case's files into ``root`` and return it."""
        for rel, content in self.files.items():
            path = root / rel
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"case {self.id}: file path escapes the case root: {rel!r}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        return root


class CorpusError(ValueError):
    """A corpus file could not be loaded."""


def load_case(path: Path) -> EvalCase:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CorpusError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise CorpusError(f"{path}: expected a mapping at the top level")
    raw.setdefault("id", path.stem)
    try:
        return EvalCase.model_validate(raw)
    except Exception as exc:
        raise CorpusError(f"{path}: {exc}") from exc


def load_corpus(path: Path, only: list[str] | None = None) -> list[EvalCase]:
    """Load every ``*.yaml`` case under ``path`` (or a single case file)."""
    path = Path(path)
    if path.is_file():
        files = [path]
    else:
        files = sorted(p for p in path.rglob("*.y*ml") if p.is_file())
    if not files:
        raise CorpusError(f"no case files found under {path}")
    cases = [load_case(f) for f in files]

    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise CorpusError(f"duplicate case id: {case.id}")
        seen.add(case.id)

    if only:
        wanted = set(only)
        cases = [c for c in cases if c.id in wanted]
        missing = wanted - {c.id for c in cases}
        if missing:
            raise CorpusError(f"unknown case id(s): {', '.join(sorted(missing))}")
    return cases
