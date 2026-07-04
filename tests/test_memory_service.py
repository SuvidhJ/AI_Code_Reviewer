"""Memory service: feedback recording, exemplar retrieval, distillation, stats."""

from argus.schemas import (
    Category,
    FeedbackEvent,
    FindingSource,
    ReviewReport,
    Severity,
    Verdict,
)
from argus.schemas.findings import Finding, compute_fingerprint


def _finding(seed: str, category: Category = Category.SECURITY, rule_id: str | None = "ARG-SEC-006") -> Finding:
    fp = compute_fingerprint(FindingSource.AST, category, rule_id, "app.py", "login", seed)
    return Finding(
        fingerprint=fp,
        source=FindingSource.AST,
        agent_role="static_analysis",
        rule_id=rule_id,
        category=category,
        severity=Severity.HIGH,
        title=f"Issue {seed}",
        message="Something risky.",
        file="app.py",
        start_line=3,
        end_line=3,
        snippet=seed,
    )


def _persist(service, findings, run_id="run1"):
    service.memory.store.save_report(ReviewReport(run_id=run_id, repo_id="repo", findings=findings))


def test_feedback_updates_all_key_levels(service):
    f = _finding("password = 'x1'")
    _persist(service, [f])
    service.feedback("repo", FeedbackEvent(fingerprint=f.fingerprint, verdict=Verdict.ACCEPT))

    for level, key in [
        ("fingerprint", f.fingerprint),
        ("rule", "ARG-SEC-006"),
        ("category_agent", "security:static_analysis"),
        ("category", "security"),
    ]:
        counts, _streak = service.memory.store.get_counts("repo", level, key)
        assert counts.n == 1, level
        assert counts.accepts == 1.0, level


def test_edit_verdict_splits_weight(service):
    f = _finding("token = 'abc123zz'")
    _persist(service, [f])
    service.feedback("repo", FeedbackEvent(fingerprint=f.fingerprint, verdict=Verdict.EDIT, edit_text="use env var"))
    counts, _ = service.memory.store.get_counts("repo", "fingerprint", f.fingerprint)
    assert counts.accepts == 0.7
    assert counts.rejects == 0.3


def test_reject_streak_resets_on_accept(service):
    f = _finding("secret = 'q9k2m'")
    _persist(service, [f])
    service.feedback("repo", FeedbackEvent(fingerprint=f.fingerprint, verdict=Verdict.REJECT))
    _, streak = service.memory.store.get_counts("repo", "fingerprint", f.fingerprint)
    assert streak == 1
    service.feedback("repo", FeedbackEvent(fingerprint=f.fingerprint, verdict=Verdict.ACCEPT))
    _, streak = service.memory.store.get_counts("repo", "fingerprint", f.fingerprint)
    assert streak == 0


def test_exemplars_roundtrip_into_context(service):
    f = _finding("api_key = 'sk-12345abc'")
    _persist(service, [f])
    service.feedback("repo", FeedbackEvent(fingerprint=f.fingerprint, verdict=Verdict.REJECT, note="false positive"))
    context = service.memory.build_context("repo", "security", "hardcoded api key in app.py login")
    assert context.exemplars, "expected the recorded feedback to be retrievable"
    ex = context.exemplars[0]
    assert ex.verdict is Verdict.REJECT
    assert ex.title == f.title
    assert ex.note == "false positive"


def test_distillation_produces_versioned_guidelines(service):
    f = _finding("passwd = 'letmein99'")
    _persist(service, [f])
    service.feedback("repo", FeedbackEvent(fingerprint=f.fingerprint, verdict=Verdict.REJECT))
    version = service.distill("repo")
    assert version == 1
    context = service.memory.build_context("repo", "security", "anything")
    assert context.guidelines_version == 1
    assert context.guidelines.strip()
    # Distilling again bumps the version.
    assert service.distill("repo") == 2


def test_stats_shape(service):
    f = _finding("password = 'zz-top-9'")
    _persist(service, [f])
    service.feedback("repo", FeedbackEvent(fingerprint=f.fingerprint, verdict=Verdict.ACCEPT))
    stats = service.stats("repo")
    assert stats["feedback_events"] == 1
    assert stats["categories"][0]["category"] == "security"


def test_feedback_for_unknown_fingerprint_is_recorded(service):
    """Feedback must not crash when the finding cannot be resolved (stale fp)."""
    service.feedback("repo", FeedbackEvent(fingerprint="deadbeefdeadbeef", verdict=Verdict.REJECT))
    counts, _ = service.memory.store.get_counts("repo", "fingerprint", "deadbeefdeadbeef")
    assert counts.n == 1
