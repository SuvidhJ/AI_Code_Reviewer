"""Which files Argus reviews, and what it knows about each language.

One registry, consulted by every stage that used to hardcode ``*.py``: file
discovery, diff scoping, chunking, the investigation toolbox, and the analyzer
lookup. Adding a language is an entry here plus (optionally) a deterministic
:class:`~argus.analysis.base.LanguageAnalyzer`; review itself needs neither,
because the reviewer agents read source, not syntax trees.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Language:
    id: str
    name: str
    extensions: tuple[str, ...]
    #: Files with no extension that are still this language (e.g. ``Dockerfile``).
    filenames: tuple[str, ...] = ()


LANGUAGES: tuple[Language, ...] = (
    Language("python", "Python", (".py", ".pyi")),
    Language("javascript", "JavaScript", (".js", ".jsx", ".mjs", ".cjs")),
    Language("typescript", "TypeScript", (".ts", ".tsx", ".mts", ".cts")),
    Language("go", "Go", (".go",)),
    Language("java", "Java", (".java",)),
    Language("kotlin", "Kotlin", (".kt", ".kts")),
    Language("rust", "Rust", (".rs",)),
    Language("ruby", "Ruby", (".rb",), ("Rakefile", "Gemfile")),
    Language("php", "PHP", (".php",)),
    Language("csharp", "C#", (".cs",)),
    Language("c", "C", (".c", ".h")),
    Language("cpp", "C++", (".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx")),
    Language("swift", "Swift", (".swift",)),
    Language("scala", "Scala", (".scala",)),
    Language("shell", "Shell", (".sh", ".bash", ".zsh")),
    Language("sql", "SQL", (".sql",)),
    # Infrastructure-as-code and config are reviewed too: misconfiguration is a
    # top source of real production incidents, and reviewers read them as text.
    Language("terraform", "Terraform", (".tf", ".tfvars")),
    Language("docker", "Docker", (".dockerfile",), ("Dockerfile", "Containerfile")),
    Language("yaml", "YAML", (".yaml", ".yml")),
)

_BY_ID = {lang.id: lang for lang in LANGUAGES}
_BY_EXTENSION = {ext: lang for lang in LANGUAGES for ext in lang.extensions}
_BY_FILENAME = {name: lang for lang in LANGUAGES for name in lang.filenames}


class UnknownLanguageError(ValueError):
    """A configured language id has no entry in the registry."""


def detect_language(path: str | Path) -> Language | None:
    """The language of a file, or None if Argus does not review that type."""
    p = Path(path)
    by_name = _BY_FILENAME.get(p.name)
    if by_name is not None:
        return by_name
    return _BY_EXTENSION.get(p.suffix.lower())


def language_ids() -> tuple[str, ...]:
    return tuple(_BY_ID)


def resolve_languages(ids: list[str] | None) -> tuple[Language, ...]:
    """Registry entries for the configured ids; empty/None means every language.

    Unknown ids raise rather than being skipped — silently reviewing nothing
    because of a typo in ``ARGUS_LANGUAGES`` is the worst possible failure.
    """
    if not ids:
        return LANGUAGES
    unknown = sorted({i for i in ids if i not in _BY_ID})
    if unknown:
        raise UnknownLanguageError(
            f"Unknown language(s): {', '.join(unknown)}. Known: {', '.join(sorted(_BY_ID))}"
        )
    return tuple(_BY_ID[i] for i in ids)


def extensions_for(languages: tuple[Language, ...]) -> tuple[str, ...]:
    return tuple(sorted({ext for lang in languages for ext in lang.extensions}))


def filenames_for(languages: tuple[Language, ...]) -> tuple[str, ...]:
    return tuple(sorted({name for lang in languages for name in lang.filenames}))


def matches(path: str | Path, languages: tuple[Language, ...]) -> bool:
    """Is this file reviewable under the given language selection?"""
    lang = detect_language(path)
    return lang is not None and lang in languages
