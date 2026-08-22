"""The evaluation harness.

The harness is the instrument every future quality claim rests on, so its own
behaviour has to be pinned: what counts as a hit, what counts as a false
positive, and — most importantly — what it refuses to count either way.
"""

from __future__ import annotations

import textwrap

import pytest

from argus.analysis import ASTAnalyzer
from argus.eval import CorpusError, EvalCase, load_corpus, run_case, score_case
from argus.eval.corpus import LineSpan, load_case
from argus.schemas.common import Category, FindingSource, Severity
from argus.schemas.findings import Finding
from tests.conftest import REPO_ROOT

CORPUS_DIR = REPO_ROOT / "evals" / "corpus"


def _finding(
    file: str = "a.py",
    start: int = 5,
    end: int = 5,
    category: Category = Category.SECURITY,
    severity: Severity = Severity.HIGH,
    title: str = "Something",
) -> Finding:
    return Finding(
        fingerprint=f"{file}{start}{title}",
        source=FindingSource.LLM,
        agent_role="security",
        category=category,
        severity=severity,
        title=title,
        message="m",
        file=file,
        start_line=start,
        end_line=end,
    )


def _case(**kwargs) -> EvalCase:
    base = {"id": "c", "files": {"a.py": "x = 1\n"}}
    return EvalCase.model_validate({**base, **kwargs})


# -- line spans ----------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [(7, (7, 7)), ([7], (7, 7)), ([3, 9], (3, 9)), ({"start": 2, "end": 4}, (2, 4))],
)
def test_line_span_accepts_every_shorthand(raw, expected):
    span = LineSpan.parse(raw)
    assert (span.start, span.end) == expected


def test_line_span_rejects_nonsense():
    with pytest.raises(ValueError, match="start, end"):
        LineSpan.parse([1, 2, 3])


def test_overlap_is_inclusive():
    span = LineSpan(start=5, end=7)
    assert span.overlaps(7, 9) and span.overlaps(3, 5) and span.overlaps(1, 99)
    assert not span.overlaps(8, 10) and not span.overlaps(1, 4)


# -- scoring: hits -------------------------------------------------------------
def test_an_overlapping_finding_satisfies_an_expectation():
    case = _case(expect=[{"file": "a.py", "lines": [4, 8], "note": "the bug"}])
    result = score_case(case, [_finding(start=6)])
    assert result.hits == 1 and result.passed


def test_the_wrong_file_is_not_a_hit():
    case = _case(expect=[{"file": "a.py", "lines": [4, 8]}])
    result = score_case(case, [_finding(file="b.py", start=6)])
    assert result.hits == 0


def test_the_wrong_lines_are_not_a_hit():
    case = _case(expect=[{"file": "a.py", "lines": [4, 8]}])
    assert score_case(case, [_finding(start=20)]).hits == 0


def test_category_must_match_when_stated():
    case = _case(expect=[{"file": "a.py", "lines": 5, "category": "security"}])
    assert score_case(case, [_finding(category=Category.SECURITY)]).hits == 1
    assert score_case(case, [_finding(category=Category.MAINTAINABILITY)]).hits == 0


def test_min_severity_is_a_floor_not_an_equality():
    case = _case(expect=[{"file": "a.py", "lines": 5, "min_severity": "high"}])
    assert score_case(case, [_finding(severity=Severity.CRITICAL)]).hits == 1
    assert score_case(case, [_finding(severity=Severity.HIGH)]).hits == 1
    assert score_case(case, [_finding(severity=Severity.LOW)]).hits == 0


def test_one_finding_cannot_satisfy_two_expectations():
    """Otherwise a single vague finding would score as full coverage."""
    case = _case(
        expect=[
            {"file": "a.py", "lines": [1, 100], "note": "first"},
            {"file": "a.py", "lines": [1, 100], "note": "second"},
        ]
    )
    result = score_case(case, [_finding(start=5)])
    assert result.hits == 1 and not result.passed


# -- scoring: false positives and extras ---------------------------------------
def test_flagging_a_trap_is_a_false_positive():
    case = _case(must_not_flag=[{"file": "a.py", "lines": [4, 8], "note": "already guarded"}])
    result = score_case(case, [_finding(start=6)])
    assert len(result.violations) == 1 and not result.passed


def test_an_unlisted_finding_is_an_extra_not_a_failure():
    """A good reviewer finds real issues the corpus never wrote down; counting
    those against it would reward saying nothing."""
    case = _case(expect=[{"file": "a.py", "lines": 5}])
    result = score_case(case, [_finding(start=5), _finding(start=90, title="Other")])
    assert result.hits == 1
    assert len(result.extras) == 1
    assert result.passed


def test_a_case_with_only_traps_passes_on_silence():
    case = _case(must_not_flag=[{"file": "a.py", "lines": 5}])
    assert score_case(case, []).passed


def test_an_errored_case_never_passes():
    assert not score_case(_case(), [], error="boom").passed


# -- aggregate metrics ---------------------------------------------------------
def test_metrics_combine_across_cases():
    from argus.eval.score import EvalSummary

    good = score_case(_case(expect=[{"file": "a.py", "lines": 5}]), [_finding(start=5)])
    bad = score_case(_case(expect=[{"file": "a.py", "lines": 5}]), [])
    tripped = score_case(_case(must_not_flag=[{"file": "a.py", "lines": 5}]), [_finding(start=5)])

    summary = EvalSummary(results=[good, bad, tripped])
    assert summary.hits == 1
    assert summary.expected_total == 2
    assert summary.recall == 0.5
    assert summary.false_positives == 1
    assert summary.precision == 0.5  # 1 hit / (1 hit + 1 trap)
    assert summary.cases_passed == 1


def test_an_empty_summary_is_not_a_division_by_zero():
    from argus.eval.score import EvalSummary

    summary = EvalSummary()
    assert summary.recall == 1.0 and summary.precision == 1.0


# -- corpus loading ------------------------------------------------------------
def test_the_shipped_corpus_loads(tmp_path):
    cases = load_corpus(CORPUS_DIR)
    assert len(cases) >= 5
    assert all(c.files for c in cases)
    assert all(c.expect or c.must_not_flag for c in cases), "a case must claim something"


def test_shipped_corpus_line_numbers_are_inside_their_files():
    """A stale line number silently turns an expectation into a permanent miss."""
    for case in load_corpus(CORPUS_DIR):
        for claim in [*case.expect, *case.must_not_flag]:
            assert claim.file in case.files, f"{case.id}: unknown file {claim.file}"
            n = len(case.files[claim.file].splitlines())
            assert 1 <= claim.lines.start <= n, f"{case.id}: {claim.file}:{claim.lines.start} > {n}"
            assert claim.lines.end <= n, f"{case.id}: {claim.file}:{claim.lines.end} > {n}"


def test_case_ids_are_unique(tmp_path):
    for name in ("a.yaml", "b.yaml"):
        (tmp_path / name).write_text("id: same\nfiles:\n  a.py: 'x = 1'\n")
    with pytest.raises(CorpusError, match="duplicate case id"):
        load_corpus(tmp_path)


def test_selecting_an_unknown_case_is_an_error():
    with pytest.raises(CorpusError, match="unknown case id"):
        load_corpus(CORPUS_DIR, only=["no-such-case"])


def test_selecting_a_known_case_narrows_the_run():
    cases = load_corpus(CORPUS_DIR, only=["python-ast-rules"])
    assert [c.id for c in cases] == ["python-ast-rules"]


def test_invalid_yaml_is_reported_with_its_path(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: x\n  files: [oops\n")
    with pytest.raises(CorpusError, match=r"bad\.yaml"):
        load_case(bad)


def test_a_case_must_define_files(tmp_path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("id: x\nfiles: {}\n")
    with pytest.raises(CorpusError, match="at least one file"):
        load_case(empty)


def test_an_empty_corpus_directory_is_an_error(tmp_path):
    with pytest.raises(CorpusError, match="no case files"):
        load_corpus(tmp_path)


# -- materialisation and isolation ---------------------------------------------
def test_materialize_writes_nested_files(tmp_path):
    case = _case(files={"pkg/sub/mod.py": "x = 1\n"})
    case.materialize(tmp_path)
    assert (tmp_path / "pkg" / "sub" / "mod.py").read_text() == "x = 1\n"


def test_materialize_refuses_to_escape_the_case_root(tmp_path):
    case = _case(files={"../escaped.py": "x = 1\n"})
    with pytest.raises(ValueError, match="escapes the case root"):
        case.materialize(tmp_path)


def test_running_a_case_uses_the_real_pipeline(offline_settings):
    """End to end: the AST rules alone must satisfy the deterministic case."""
    case = load_corpus(CORPUS_DIR, only=["python-ast-rules"])[0]
    result = run_case(offline_settings, case)
    assert result.error is None
    assert result.passed, [e.note for e in result.expectations if not e.found]


def test_cases_do_not_share_learned_state(offline_settings):
    """Each case gets its own data dir; otherwise one case's feedback would
    silently change another's score."""
    case = load_corpus(CORPUS_DIR, only=["python-ast-rules"])[0]
    first = run_case(offline_settings, case)
    second = run_case(offline_settings, case)
    assert first.hits == second.hits


# -- the false positive this harness caught ------------------------------------
def test_md5_marked_not_for_security_is_not_flagged():
    """Regression: the eval corpus caught ARG-SEC-003 firing on a checksum that
    explicitly opted out via usedforsecurity=False."""
    source = textwrap.dedent(
        """\
        import hashlib

        def cache_key(data):
            return hashlib.md5(data, usedforsecurity=False).hexdigest()

        def bad(data):
            return hashlib.md5(data).hexdigest()
        """
    )
    findings = ASTAnalyzer().analyze("h.py", source).findings
    weak = [f for f in findings if f.rule_id == "ARG-SEC-003"]
    assert len(weak) == 1, "only the unqualified md5 call should be flagged"
    assert weak[0].start_line == 7
