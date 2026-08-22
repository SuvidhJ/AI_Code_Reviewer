"""Cross-file impact: who depends on the code under review.

The highest-value review question is rarely "is this function internally
correct" — it is "does changing it break somebody else". A reviewer looking at
a single file cannot answer that, and neither can an LLM that was handed only
that file. This module finds the call sites and feeds them into the prompt.

Symbol *definitions* come from the deterministic analyzers where one exists
(precise, with real symbol names); *references* are found textually, by
scanning the rest of the repository for ``name(``. Textual matching is the
deliberate choice: it works in every language on day one, it costs one pass
over the source, and the consumer is a model reading concrete evidence lines —
not a compiler that needs a sound graph. Over-reporting a same-named call in
an unrelated namespace is cheap; missing the one caller that breaks is not.

Everything is bounded (symbols, sites per symbol, total sites, files scanned)
because this text lands in a prompt that costs tokens on every review.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from ..languages import LANGUAGES, Language
from ..schemas.findings import CodeFact
from ..schemas.review import CallSite, SymbolImpact

log = logging.getLogger(__name__)

# Nearest enclosing definition above a match. One pattern for every language:
# it only has to name the neighbourhood for a human-readable label.
_DEFINITION = re.compile(
    r"^\s*(?:(?:export|public|private|protected|static|async|final)\s+)*"
    r"(?:def|class|func|function|fn|sub|interface|struct|impl|type|trait|module)\s+"
    r"([A-Za-z_][\w]*)",
)

DEFAULT_MAX_SYMBOLS = 25
DEFAULT_MAX_SITES_PER_SYMBOL = 5
DEFAULT_MAX_TOTAL_SITES = 40
#: Source held in memory across batches. Bounded so a huge monorepo degrades to
#: re-reading rather than exhausting memory.
DEFAULT_CONTENT_CACHE_CHARS = 32 * 1024 * 1024


def callable_name(symbol: str) -> str:
    """The name a caller actually writes: ``Order.submit`` is called as ``submit``."""
    return symbol.rsplit(".", 1)[-1]


class ImpactAnalyzer:
    """Finds references to reviewed symbols in the rest of the repository.

    Reuse one instance for a whole review. Each batch needs a different scan
    (it excludes its own files), but the repository listing and its contents
    are identical every time — building a fresh analyzer per batch means
    re-walking and re-reading the entire repo once per batch.
    """

    def __init__(
        self,
        repo_root: Path | str,
        languages: tuple[Language, ...] = LANGUAGES,
        max_file_kb: int = 400,
        max_symbols: int = DEFAULT_MAX_SYMBOLS,
        max_sites_per_symbol: int = DEFAULT_MAX_SITES_PER_SYMBOL,
        max_total_sites: int = DEFAULT_MAX_TOTAL_SITES,
        content_cache_chars: int = DEFAULT_CONTENT_CACHE_CHARS,
    ) -> None:
        self.root = Path(repo_root).resolve()
        self.languages = languages
        self.max_file_kb = max_file_kb
        self.max_symbols = max_symbols
        self.max_sites_per_symbol = max_sites_per_symbol
        self.max_total_sites = max_total_sites
        self.content_cache_chars = content_cache_chars
        self._files: list[Path] | None = None
        self._lines: dict[str, list[str]] = {}
        self._cached_chars = 0

    def analyze(
        self, reviewed_files: list[str], facts: list[CodeFact]
    ) -> list[SymbolImpact]:
        """Impact of the symbols defined in ``reviewed_files``.

        Files under review are excluded from the scan: their own content is
        already in the prompt, so internal calls would just be duplication.
        """
        targets = self._targets(reviewed_files, facts)
        if not targets:
            return []

        pattern = re.compile(
            r"\b(" + "|".join(re.escape(n) for n in sorted(targets)) + r")\s*\(",
        )
        excluded = set(reviewed_files)
        found: dict[str, list[CallSite]] = {name: [] for name in targets}
        totals: dict[str, int] = dict.fromkeys(targets, 0)

        for path in self._scan_files():
            rel = str(path.relative_to(self.root))
            if rel in excluded:
                continue
            lines = self._read_lines(path, rel)
            if lines is None:
                continue
            for lineno, line in enumerate(lines, start=1):
                if len(line) > 400:  # minified/generated; never useful evidence
                    continue
                for match in pattern.finditer(line):
                    name = match.group(1)
                    totals[name] += 1
                    if len(found[name]) < self.max_sites_per_symbol:
                        found[name].append(
                            CallSite(
                                file=rel,
                                line=lineno,
                                caller=self._enclosing(lines, lineno),
                                text=line.strip()[:200],
                            )
                        )

        return self._rank(targets, found, totals)

    # -- internals ---------------------------------------------------------------
    def _targets(self, reviewed_files: list[str], facts: list[CodeFact]) -> dict[str, tuple[str, str]]:
        """Callable name -> (full symbol, defining file), for reviewed files only."""
        reviewed = set(reviewed_files)
        targets: dict[str, tuple[str, str]] = {}
        for fact in facts:
            if fact.file not in reviewed or not fact.symbol or fact.kind == "module":
                continue
            name = callable_name(fact.symbol)
            # Dunder and single-character names produce noise, not signal.
            if len(name) < 3 or name.startswith("__"):
                continue
            targets.setdefault(name, (fact.symbol, fact.file))
        if len(targets) > self.max_symbols:
            # Longer names are more distinctive, so their matches are more
            # likely to be real; prefer them when we have to cut.
            keep = sorted(targets, key=lambda n: (-len(n), n))[: self.max_symbols]
            log.debug("Impact analysis capped at %d of %d symbols", len(keep), len(targets))
            targets = {n: targets[n] for n in keep}
        return targets

    def _scan_files(self) -> list[Path]:
        if self._files is None:
            from ..rag.indexer import iter_source_files

            self._files = iter_source_files(self.root, self.max_file_kb, self.languages)
        return self._files

    def _read_lines(self, path: Path, rel: str) -> list[str] | None:
        """File lines, memoized within the content budget. None if unreadable."""
        cached = self._lines.get(rel)
        if cached is not None:
            return cached
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        lines = text.splitlines()
        if self._cached_chars + len(text) <= self.content_cache_chars:
            self._lines[rel] = lines
            self._cached_chars += len(text)
        return lines

    @staticmethod
    def _enclosing(lines: list[str], lineno: int) -> str | None:
        for i in range(lineno - 1, max(-1, lineno - 200), -1):
            m = _DEFINITION.match(lines[i])
            if m:
                return m.group(1)
        return None

    def _rank(
        self,
        targets: dict[str, tuple[str, str]],
        found: dict[str, list[CallSite]],
        totals: dict[str, int],
    ) -> list[SymbolImpact]:
        impacts = [
            SymbolImpact(
                symbol=targets[name][0],
                file=targets[name][1],
                call_sites=sites,
                total_sites=totals[name],
            )
            for name, sites in found.items()
            if sites
        ]
        # Most-depended-upon first: those are the ones a change is riskiest for.
        impacts.sort(key=lambda i: (-i.total_sites, i.symbol))

        budget = self.max_total_sites
        kept: list[SymbolImpact] = []
        for impact in impacts:
            if budget <= 0:
                break
            impact.call_sites = impact.call_sites[:budget]
            budget -= len(impact.call_sites)
            kept.append(impact)
        return kept
