"""AST rule framework and registry.

A rule is a small object that inspects a parsed module plus its extracted facts
and yields :class:`RuleHit`s. The engine turns hits into Findings. Rules are
registered by importing the modules below; ``all_rules()`` returns instances.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from ...schemas.common import Category, Severity
from ...schemas.findings import CodeFact


@dataclass
class RuleContext:
    file: str
    source: str
    tree: ast.Module
    facts: list[CodeFact]
    lines: list[str] = field(default_factory=list)

    def snippet(self, start: int, end: int | None = None) -> str:
        end = end or start
        return "\n".join(self.lines[start - 1 : end])


@dataclass
class RuleHit:
    rule_id: str
    category: Category
    severity: Severity
    title: str
    message: str
    start_line: int
    end_line: int
    symbol: str | None = None
    suggestion: str | None = None


class Rule:
    id: str = ""
    category: Category = Category.MAINTAINABILITY
    severity: Severity = Severity.MEDIUM
    title: str = ""

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:  # pragma: no cover - interface
        raise NotImplementedError


_REGISTRY: list[type[Rule]] = []


def register(cls: type[Rule]) -> type[Rule]:
    _REGISTRY.append(cls)
    return cls


def all_rules() -> list[Rule]:
    # Import rule modules for their side-effect registration.
    from . import metrics_rules, pattern_rules  # noqa: F401

    return [cls() for cls in _REGISTRY]


def enclosing_symbol(ctx: RuleContext, lineno: int) -> str | None:
    """Best-effort qualname of the function/method/class containing a line."""
    best: str | None = None
    best_span = 10**9
    for fact in ctx.facts:
        if fact.symbol and fact.start_line <= lineno <= fact.end_line:
            span = fact.end_line - fact.start_line
            if span < best_span:
                best_span, best = span, fact.symbol
    return best


def iter_nodes(ctx: RuleContext) -> Iterator[ast.AST]:
    yield from ast.walk(ctx.tree)
