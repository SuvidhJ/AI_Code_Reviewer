"""Metric-threshold rules driven by extracted CodeFacts."""

from __future__ import annotations

from collections.abc import Iterable

from ...schemas.common import Category, Severity
from . import Rule, RuleContext, RuleHit, register


@register
class HighComplexityRule(Rule):
    id = "ARG-CX-001"
    category = Category.MAINTAINABILITY
    severity = Severity.MEDIUM
    title = "High cyclomatic complexity"
    threshold = 10

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for fact in ctx.facts:
            cx = fact.metrics.get("complexity")
            if cx is not None and cx > self.threshold:
                sev = Severity.HIGH if cx > 20 else Severity.MEDIUM
                yield RuleHit(
                    self.id, self.category, sev, self.title,
                    f"`{fact.symbol}` has cyclomatic complexity {int(cx)} (> {self.threshold}); hard to test and maintain.",
                    fact.start_line, fact.end_line, fact.symbol,
                    "Extract helper functions or simplify the control flow.",
                )


@register
class LongFunctionRule(Rule):
    id = "ARG-CX-002"
    category = Category.MAINTAINABILITY
    severity = Severity.LOW
    title = "Long function"
    threshold = 60

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for fact in ctx.facts:
            if fact.kind in {"function", "method"}:
                loc = fact.metrics.get("loc", 0)
                if loc > self.threshold:
                    yield RuleHit(
                        self.id, self.category, self.severity, self.title,
                        f"`{fact.symbol}` spans {int(loc)} lines (> {self.threshold}).",
                        fact.start_line, fact.end_line, fact.symbol,
                        "Break it into smaller, single-purpose functions.",
                    )


@register
class TooManyArgumentsRule(Rule):
    id = "ARG-CX-003"
    category = Category.MAINTAINABILITY
    severity = Severity.LOW
    title = "Too many arguments"
    threshold = 6

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for fact in ctx.facts:
            args = fact.metrics.get("args", 0)
            if fact.kind in {"function", "method"} and args > self.threshold:
                yield RuleHit(
                    self.id, self.category, self.severity, self.title,
                    f"`{fact.symbol}` takes {int(args)} arguments (> {self.threshold}).",
                    fact.start_line, fact.end_line, fact.symbol,
                    "Group related parameters into a dataclass or config object.",
                )


@register
class DeepNestingRule(Rule):
    id = "ARG-CX-004"
    category = Category.MAINTAINABILITY
    severity = Severity.LOW
    title = "Deeply nested code"
    threshold = 4

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for fact in ctx.facts:
            depth = fact.metrics.get("max_depth", 0)
            if fact.kind in {"function", "method"} and depth > self.threshold:
                yield RuleHit(
                    self.id, self.category, self.severity, self.title,
                    f"`{fact.symbol}` nests control flow {int(depth)} levels deep (> {self.threshold}).",
                    fact.start_line, fact.end_line, fact.symbol,
                    "Use early returns/guard clauses to flatten the logic.",
                )


@register
class GodClassRule(Rule):
    id = "ARG-CX-005"
    category = Category.MAINTAINABILITY
    severity = Severity.LOW
    title = "Large class"
    threshold = 15

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for fact in ctx.facts:
            methods = fact.metrics.get("methods", 0)
            if fact.kind == "class" and methods > self.threshold:
                yield RuleHit(
                    self.id, self.category, self.severity, self.title,
                    f"`{fact.symbol}` has {int(methods)} methods (> {self.threshold}); likely doing too much.",
                    fact.start_line, fact.end_line, fact.symbol,
                    "Split responsibilities into collaborating classes.",
                )
