"""Hand-computed metric checks (auditable numbers, ADR-0002)."""

import ast

from argus.analysis.metrics import (
    count_arguments,
    cyclomatic_complexity,
    max_nesting_depth,
)


def _fn(source: str) -> ast.FunctionDef:
    return ast.parse(source).body[0]  # type: ignore[return-value]


def test_straight_line_complexity_is_one():
    assert cyclomatic_complexity(_fn("def f():\n    return 1\n")) == 1


def test_if_elif_and_boolop():
    source = (
        "def f(x):\n"
        "    if x > 0 and x < 10:\n"  # +1 if, +1 and
        "        return 1\n"
        "    elif x > 10:\n"  # +1 (elif = nested If)
        "        return 2\n"
        "    return 0\n"
    )
    assert cyclomatic_complexity(_fn(source)) == 4


def test_loops_and_excepts_count():
    source = (
        "def f(items):\n"
        "    total = 0\n"
        "    for i in items:\n"  # +1
        "        while i > 0:\n"  # +1
        "            try:\n"
        "                total += i\n"
        "            except ValueError:\n"  # +1
        "                break\n"
        "            i -= 1\n"
        "    return total\n"
    )
    assert cyclomatic_complexity(_fn(source)) == 4


def test_comprehension_counts_generators_and_ifs():
    source = "def f(xs):\n    return [x for x in xs if x > 0]\n"  # +1 gen, +1 if
    assert cyclomatic_complexity(_fn(source)) == 3


def test_max_nesting_depth():
    source = (
        "def f():\n"
        "    for a in x:\n"
        "        if b:\n"
        "            with open('f') as fh:\n"
        "                return fh\n"
    )
    assert max_nesting_depth(_fn(source)) == 3
    assert max_nesting_depth(_fn("def f():\n    return 1\n")) == 0


def test_count_arguments_includes_varargs():
    fn = _fn("def f(a, b, *args, c=1, **kwargs):\n    return a\n")
    assert count_arguments(fn) == 5
