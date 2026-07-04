"""Deterministic code metrics computed from the AST.

Cyclomatic complexity uses an in-house visitor (McCabe): start at 1 and add a
branch for each decision point. Kept dependency-free and auditable (ADR-0002).
"""

from __future__ import annotations

import ast

_DECISION_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
    ast.With,
    ast.AsyncWith,
    ast.Assert,
)


class _ComplexityVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.score = 1

    def visit(self, node: ast.AST) -> None:
        if isinstance(node, _DECISION_NODES):
            self.score += 1
        elif isinstance(node, ast.BoolOp):
            self.score += len(node.values) - 1
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self.score += sum(len(gen.ifs) + 1 for gen in node.generators)
        elif isinstance(node, (ast.IfExp, ast.match_case)):
            self.score += 1
        self.generic_visit(node)


def cyclomatic_complexity(node: ast.AST) -> int:
    """McCabe complexity of a function/method body."""
    visitor = _ComplexityVisitor()
    for child in ast.iter_child_nodes(node):
        visitor.visit(child)
    return visitor.score


def max_nesting_depth(node: ast.AST) -> int:
    """Deepest nesting of control-flow blocks within a function."""
    nesting = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)

    def walk(n: ast.AST, depth: int) -> int:
        best = depth
        for child in ast.iter_child_nodes(n):
            child_depth = depth + 1 if isinstance(child, nesting) else depth
            best = max(best, walk(child, child_depth))
        return best

    return walk(node, 0)


def count_arguments(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    a = node.args
    return len(a.posonlyargs) + len(a.args) + len(a.kwonlyargs) + (1 if a.vararg else 0) + (1 if a.kwarg else 0)


def logical_lines(node: ast.AST) -> int:
    """Approximate source lines spanned by a node."""
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", None)
    if start is None or end is None:
        return 0
    return end - start + 1
