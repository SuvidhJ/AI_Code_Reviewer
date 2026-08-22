"""Prompt batching: files pack greedily under the task character budget."""

from __future__ import annotations

from argus.agents.orchestrator import plan_batches
from argus.schemas.review import FilePayload


def fp(name: str, size: int) -> FilePayload:
    return FilePayload(path=name, content="x" * size)


def test_everything_fits_in_one_batch():
    batches = plan_batches([fp("a", 10), fp("b", 20)], char_budget=100)
    assert [[f.path for f in b] for b in batches] == [["a", "b"]]


def test_budget_splits_batches_greedily():
    batches = plan_batches([fp("a", 60), fp("b", 60), fp("c", 30), fp("d", 30)], char_budget=100)
    assert [[f.path for f in b] for b in batches] == [["a"], ["b", "c"], ["d"]]


def test_oversized_single_file_still_gets_a_batch():
    batches = plan_batches([fp("huge", 500), fp("small", 10)], char_budget=100)
    assert [[f.path for f in b] for b in batches] == [["huge"], ["small"]]


def test_empty_input_yields_no_batches():
    assert plan_batches([], char_budget=100) == []


def test_order_is_preserved_across_batches():
    files = [fp(str(i), 40) for i in range(6)]
    batches = plan_batches(files, char_budget=100)
    flattened = [f.path for b in batches for f in b]
    assert flattened == [str(i) for i in range(6)]
