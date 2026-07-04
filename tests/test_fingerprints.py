"""Fingerprint stability: the identity that feedback attaches to."""

from argus.analysis import ASTAnalyzer
from argus.schemas import Category, FindingSource, compute_fingerprint

SOURCE = """
def handler(data):
    return eval(data)
"""


def _fingerprints(source: str) -> dict[str, str]:
    analyzer = ASTAnalyzer()
    result = analyzer.analyze("mod.py", source)
    return {f.rule_id: f.fingerprint for f in result.findings}


def test_whitespace_insensitive():
    a = compute_fingerprint(FindingSource.AST, Category.SECURITY, "R1", "a.py", "f", "eval( x )")
    b = compute_fingerprint(FindingSource.AST, Category.SECURITY, "R1", "a.py", "f", "eval(x)")
    # collapsed internal whitespace differs -> both normalize runs of whitespace
    c = compute_fingerprint(FindingSource.AST, Category.SECURITY, "R1", "a.py", "f", "eval(  x )")
    assert a == c
    assert len(a) == 16
    assert a != b  # removing whitespace entirely changes the token stream


def test_line_shift_preserves_fingerprint():
    """Moving code down the file (new imports above) must not orphan feedback."""
    original = _fingerprints(SOURCE)
    shifted = _fingerprints("import os\nimport sys\n\n" + SOURCE)
    assert original["ARG-SEC-001"] == shifted["ARG-SEC-001"]


def test_code_change_changes_fingerprint():
    changed = SOURCE.replace("eval(data)", "eval(data + suffix)")
    assert _fingerprints(SOURCE)["ARG-SEC-001"] != _fingerprints(changed)["ARG-SEC-001"]


def test_different_files_differ():
    a = compute_fingerprint(FindingSource.LLM, Category.SECURITY, None, "a.py", "f", "x")
    b = compute_fingerprint(FindingSource.LLM, Category.SECURITY, None, "b.py", "f", "x")
    assert a != b
