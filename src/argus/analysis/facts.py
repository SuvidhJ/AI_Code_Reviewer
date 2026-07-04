"""Extract structured CodeFacts (symbols, metrics, imports, calls) from a module.

Facts are the deterministic backbone: they stand alone as report data, ground
the LLM agents' prompts, and drive symbol-aware RAG chunking.
"""

from __future__ import annotations

import ast

from ..schemas.findings import CodeFact
from .metrics import (
    count_arguments,
    cyclomatic_complexity,
    logical_lines,
    max_nesting_depth,
)


def _qualname(stack: list[str], name: str) -> str:
    return ".".join([*stack, name]) if stack else name


def _called_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                names.append(func.id)
            elif isinstance(func, ast.Attribute):
                names.append(func.attr)
    return sorted(set(names))


def extract_facts(tree: ast.Module, file: str) -> list[CodeFact]:
    facts: list[CodeFact] = []
    counter = {"n": 0}

    def next_id() -> str:
        counter["n"] += 1
        return f"{file}#{counter['n']}"

    # Module-level fact: imports + module span.
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    module_end = max((getattr(n, "end_lineno", 1) or 1 for n in tree.body), default=1)
    facts.append(
        CodeFact(
            fact_id=next_id(),
            file=file,
            symbol=None,
            kind="module",
            start_line=1,
            end_line=module_end,
            metrics={"imports": float(len(imports))},
            imports=sorted(set(imports)),
        )
    )

    def visit(nodes: list[ast.stmt], stack: list[str]) -> None:
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = _qualname(stack, node.name)
                kind = "method" if stack else "function"
                facts.append(
                    CodeFact(
                        fact_id=next_id(),
                        file=file,
                        symbol=qual,
                        kind=kind,
                        start_line=node.lineno,
                        end_line=node.end_lineno or node.lineno,
                        metrics={
                            "complexity": float(cyclomatic_complexity(node)),
                            "loc": float(logical_lines(node)),
                            "args": float(count_arguments(node)),
                            "max_depth": float(max_nesting_depth(node)),
                        },
                        calls=_called_names(node),
                    )
                )
                visit(node.body, [*stack, node.name])
            elif isinstance(node, ast.ClassDef):
                qual = _qualname(stack, node.name)
                methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                facts.append(
                    CodeFact(
                        fact_id=next_id(),
                        file=file,
                        symbol=qual,
                        kind="class",
                        start_line=node.lineno,
                        end_line=node.end_lineno or node.lineno,
                        metrics={"methods": float(len(methods)), "loc": float(logical_lines(node))},
                    )
                )
                visit(node.body, [*stack, node.name])

    visit(tree.body, [])
    return facts
