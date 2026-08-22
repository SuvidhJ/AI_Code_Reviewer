"""The analyzer contract.

ADR-0002 named a ``LanguageAnalyzer`` protocol; this is it. An analyzer turns
one file's source into deterministic :class:`CodeFact`s (grounding for agent
prompts and RAG chunking) and :class:`Finding`s that stand alone in the report.

Deterministic analysis is a *bonus*, not a prerequisite: a language with no
analyzer is still discovered, diffed, chunked, retrieved and reviewed — the
reviewer agents read source, not syntax trees. Registering an analyzer only
adds free, zero-latency findings and richer prompt grounding on top.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ..schemas.findings import CodeFact, Finding


@dataclass
class FileAnalysis:
    file: str
    facts: list[CodeFact] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    syntax_error: str | None = None


@runtime_checkable
class LanguageAnalyzer(Protocol):
    """Deterministic per-file analysis for one language."""

    #: Registry id from :mod:`argus.languages` (e.g. ``"python"``).
    language: str

    def analyze(self, file: str, source: str) -> FileAnalysis:
        """Analyze one file. Must never raise: return a FileAnalysis either way."""
        ...
