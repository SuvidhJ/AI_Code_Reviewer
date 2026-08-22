"""Measuring review quality.

Without this, every claim about Argus getting better is an assertion. The
corpus states what a competent reviewer must find and what it must not flag;
the runner puts each case through the real pipeline; the scorer turns the
result into recall, precision and a pass/fail per case.

Run it against a real provider — the deterministic fake exists to make the test
suite reproducible, not to answer questions about quality.
"""

from .corpus import CorpusError, EvalCase, ExpectedFinding, ForbiddenFinding, load_corpus
from .runner import run_case, run_corpus
from .score import CaseResult, EvalSummary, score_case

__all__ = [
    "CaseResult",
    "CorpusError",
    "EvalCase",
    "EvalSummary",
    "ExpectedFinding",
    "ForbiddenFinding",
    "load_corpus",
    "run_case",
    "run_corpus",
    "score_case",
]
