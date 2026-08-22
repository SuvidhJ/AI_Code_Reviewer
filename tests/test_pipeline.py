"""End-to-end pipeline (offline): index → review → report invariants."""

import pytest

from argus.schemas import FindingSource, ReviewRequest
from tests.conftest import SAMPLE_PROJECT

pytestmark = pytest.mark.integration


@pytest.fixture
def report(service):
    service.index(SAMPLE_PROJECT, repo_id="sample")
    return service.review(ReviewRequest(repo_path=str(SAMPLE_PROJECT), repo_id="sample"))


def test_review_finds_seeded_issues(report):
    titles = {f.title for f in report.findings}
    assert "Possible hardcoded secret" in titles  # AST
    assert "subprocess call with shell=True" in titles  # AST
    assert "Non-cryptographic randomness in a sensitive value" in titles  # fake-LLM security agent
    # The fake-LLM "Hardcoded credential" fires on the same line/category as the
    # AST secret rule — cross-source dedup keeps only the certain AST finding.
    assert "Hardcoded credential" not in titles
    assert report.stats.files_reviewed == 2
    assert report.stats.findings_total >= 10


def test_both_sources_and_all_agents_contribute(report):
    sources = {f.source for f in report.findings}
    assert sources == {FindingSource.AST, FindingSource.LLM}
    assert set(report.agent_summaries) == {"security", "correctness", "maintainability"}


def test_findings_are_ranked_and_unique(report):
    scores = [f.rank_score for f in report.findings]
    assert scores == sorted(scores, reverse=True)
    fingerprints = [f.fingerprint for f in report.findings]
    assert len(fingerprints) == len(set(fingerprints))


def test_every_finding_is_calibrated(report):
    assert all(f.acceptance_prob is not None for f in report.findings)
    assert all(0.0 <= f.acceptance_prob <= 1.0 for f in report.findings)


def test_report_persists_and_roundtrips(service, report):
    loaded = service.get_report(report.run_id)
    assert loaded is not None
    assert loaded.run_id == report.run_id
    assert len(loaded.findings) == len(report.findings)


def test_agents_receive_memory_and_context(service, report):
    """The fake client records requests — verify prompt assembly wiring."""
    from argus.schemas.findings import AgentFindingsOutput, VerificationOutput

    requests = service.llm_client.requests
    reviewer = [r for r in requests if r.response_model is AgentFindingsOutput]
    verifier = [r for r in requests if r.response_model is VerificationOutput]
    assert len(reviewer) == 3  # one per reviewer role
    assert verifier, "verification pass should have run on the LLM findings"
    user = reviewer[0].user
    assert "<file path=" in user
    assert "Code facts" in user
    assert "Already reported by static analysis" in user
    assert "<candidate ref=" in verifier[0].user  # full-file verification prompt


def test_target_files_limits_scope(service):
    service.index(SAMPLE_PROJECT, repo_id="scoped")
    report = service.review(
        ReviewRequest(repo_path=str(SAMPLE_PROJECT), repo_id="scoped", target_files=["auth.py"])
    )
    assert report.stats.files_reviewed == 1
    assert all(f.file == "auth.py" for f in report.findings)
