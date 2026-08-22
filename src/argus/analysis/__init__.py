"""Deterministic analysis and the analyzer registry.

``analyzer_for`` is the only way the pipeline should reach an analyzer: it maps
a file to the analyzer for its language, or None when Argus has no
deterministic support for that language yet. None is an ordinary outcome — the
file is still reviewed by the LLM agents.
"""

from __future__ import annotations

from pathlib import Path

from ..languages import detect_language
from .base import FileAnalysis, LanguageAnalyzer
from .engine import ASTAnalyzer
from .facts import extract_facts

_ANALYZERS: dict[str, LanguageAnalyzer] = {}


def register_analyzer(analyzer: LanguageAnalyzer) -> LanguageAnalyzer:
    _ANALYZERS[analyzer.language] = analyzer
    return analyzer


def analyzer_for(path: str | Path) -> LanguageAnalyzer | None:
    """The deterministic analyzer for this file, or None if there isn't one."""
    language = detect_language(path)
    return _ANALYZERS.get(language.id) if language else None


def analyzed_languages() -> tuple[str, ...]:
    """Language ids that have deterministic analysis (the rest are LLM-only)."""
    return tuple(sorted(_ANALYZERS))


register_analyzer(ASTAnalyzer())

__all__ = [
    "ASTAnalyzer",
    "FileAnalysis",
    "LanguageAnalyzer",
    "analyzed_languages",
    "analyzer_for",
    "extract_facts",
    "register_analyzer",
]
