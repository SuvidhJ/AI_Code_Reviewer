"""The AST analysis engine: parse → facts → rule findings.

Deterministic and dependency-light. Produces both ``CodeFact``s (grounding for
LLM agents and RAG chunking) and ``Finding``s (source=ast) that stand alone in
the report.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass

from ..schemas.common import Category, Severity
from ..schemas.findings import CodeFact, Finding, FindingSource, compute_fingerprint
from .facts import extract_facts
from .rules import RuleContext, all_rules

log = logging.getLogger(__name__)


@dataclass
class FileAnalysis:
    file: str
    facts: list[CodeFact]
    findings: list[Finding]
    syntax_error: str | None = None


class ASTAnalyzer:
    """Language analyzer for Python (implements the LanguageAnalyzer contract)."""

    language = "python"

    def __init__(self) -> None:
        self._rules = all_rules()

    def analyze(self, file: str, source: str) -> FileAnalysis:
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            log.warning("Syntax error in %s: %s", file, exc)
            finding = Finding(
                fingerprint=compute_fingerprint(
                    FindingSource.AST, Category.CORRECTNESS, "ARG-SYN-001", file, None, str(exc.msg),
                ),
                source=FindingSource.AST,
                agent_role="static_analysis",
                rule_id="ARG-SYN-001",
                category=Category.CORRECTNESS,
                severity=Severity.HIGH,
                title="Syntax error",
                message=f"Could not parse file: {exc.msg} (line {exc.lineno}).",
                file=file,
                start_line=exc.lineno or 1,
                end_line=exc.lineno or 1,
            )
            return FileAnalysis(file=file, facts=[], findings=[finding], syntax_error=str(exc.msg))

        facts = extract_facts(tree, file)
        lines = source.splitlines()
        ctx = RuleContext(file=file, source=source, tree=tree, facts=facts, lines=lines)

        findings: list[Finding] = []
        for rule in self._rules:
            try:
                for hit in rule.check(ctx):
                    snippet = ctx.snippet(hit.start_line, hit.end_line)
                    findings.append(
                        Finding(
                            fingerprint=compute_fingerprint(
                                FindingSource.AST, hit.category, hit.rule_id, file, hit.symbol, snippet
                            ),
                            source=FindingSource.AST,
                            agent_role="static_analysis",
                            rule_id=hit.rule_id,
                            category=hit.category,
                            severity=hit.severity,
                            confidence=1.0,
                            title=hit.title,
                            message=hit.message,
                            file=file,
                            start_line=hit.start_line,
                            end_line=hit.end_line,
                            symbol=hit.symbol,
                            snippet=snippet,
                            suggestion=hit.suggestion,
                            evidence=[f.fact_id for f in facts if f.symbol == hit.symbol][:1],
                        )
                    )
            except Exception:
                log.exception("Rule %s crashed on %s", rule.id, file)
        return FileAnalysis(file=file, facts=facts, findings=findings)
