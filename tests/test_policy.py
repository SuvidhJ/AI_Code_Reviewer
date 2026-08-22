"""`.argus.yaml` — policy declared by the repository under review.

Environment config belongs to whoever runs Argus; this file belongs to the team
whose code is being reviewed. These tests pin what it can change and, just as
importantly, that a broken one fails loudly instead of quietly doing nothing.
"""

from __future__ import annotations

import pytest

from argus.agents.orchestrator import Orchestrator
from argus.policy import EMPTY_POLICY, PolicyError, RepoPolicy, load_policy
from argus.rag.embeddings import HashingEmbedder
from argus.rag.store import InMemoryVectorStore
from argus.schemas.common import Category, FindingSource, RunStatus, Severity
from argus.schemas.feedback import MemoryContext
from argus.schemas.findings import Finding
from argus.schemas.review import ReviewRequest
from argus.service import ArgusService


def _write(repo, body: str, name: str = ".argus.yaml"):
    (repo / name).write_text(body, encoding="utf-8")
    return repo


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "migrations").mkdir()
    (tmp_path / "app" / "main.py").write_text("import hashlib\nh = hashlib.md5(b'x')\n")
    (tmp_path / "app" / "util.ts").write_text("export const x = 1;\n")
    (tmp_path / "migrations" / "0001.py").write_text("import hashlib\nh = hashlib.md5(b'y')\n")
    return tmp_path


def _finding(rule_id: str, severity: Severity = Severity.MEDIUM) -> Finding:
    return Finding(
        fingerprint=rule_id, source=FindingSource.AST, agent_role="static_analysis",
        rule_id=rule_id, category=Category.SECURITY, severity=severity,
        title="t", message="m", file="app/main.py", start_line=1, end_line=1,
    )


# -- loading -------------------------------------------------------------------
def test_absent_policy_is_the_empty_policy(tmp_path):
    assert load_policy(tmp_path) is EMPTY_POLICY


def test_yml_extension_also_works(tmp_path):
    _write(tmp_path, "ignore: ['x/**']", name=".argus.yml")
    assert load_policy(tmp_path).ignore == ["x/**"]


def test_an_empty_file_is_not_an_error(tmp_path):
    _write(tmp_path, "")
    assert load_policy(tmp_path) == EMPTY_POLICY


def test_malformed_yaml_fails_loudly(tmp_path):
    """A policy that silently does nothing is worse than no policy: the team
    believes it is in effect."""
    _write(tmp_path, "ignore: [unclosed\n")
    with pytest.raises(PolicyError, match=r"\.argus\.yaml"):
        load_policy(tmp_path)


def test_a_non_mapping_document_fails_loudly(tmp_path):
    _write(tmp_path, "- just\n- a\n- list\n")
    with pytest.raises(PolicyError, match="mapping"):
        load_policy(tmp_path)


def test_an_unknown_language_fails_loudly(tmp_path):
    _write(tmp_path, "languages: [pyhton]\n")
    with pytest.raises(Exception, match="pyhton"):
        load_policy(tmp_path).resolved_languages(())


# -- rule shorthands -----------------------------------------------------------
@pytest.mark.parametrize("spec", ["off", "false", "no", "disabled", "OFF"])
def test_rules_accept_off_shorthands(spec):
    policy = RepoPolicy.model_validate({"rules": {"ARG-BUG-002": spec}})
    assert not policy.rule_enabled("ARG-BUG-002")


@pytest.mark.parametrize("spec", ["on", "true", "yes", True])
def test_rules_accept_on_shorthands(spec):
    policy = RepoPolicy.model_validate({"rules": {"ARG-BUG-002": spec}})
    assert policy.rule_enabled("ARG-BUG-002")


def test_a_bare_severity_string_is_a_severity_override():
    policy = RepoPolicy.model_validate({"rules": {"ARG-CX-001": "low"}})
    assert policy.rule_enabled("ARG-CX-001")
    assert policy.severity_for("ARG-CX-001", Severity.MEDIUM) is Severity.LOW


def test_the_full_object_form_works():
    policy = RepoPolicy.model_validate(
        {"rules": {"ARG-CX-001": {"enabled": True, "severity": "critical"}}}
    )
    assert policy.severity_for("ARG-CX-001", Severity.LOW) is Severity.CRITICAL


def test_unmentioned_rules_are_untouched():
    policy = RepoPolicy.model_validate({"rules": {"ARG-CX-001": "off"}})
    assert policy.rule_enabled("ARG-SEC-001")
    assert policy.severity_for("ARG-SEC-001", Severity.HIGH) is Severity.HIGH
    assert policy.severity_for(None, Severity.HIGH) is Severity.HIGH  # LLM findings


# -- ignore patterns -----------------------------------------------------------
@pytest.mark.parametrize(
    ("pattern", "path", "ignored"),
    [
        ("migrations/**", "migrations/0001.py", True),
        ("migrations", "migrations/0001.py", True),          # bare directory name
        ("migrations/", "migrations/0001.py", True),         # trailing slash
        ("migrations", "app/migrations/0002.py", True),      # at any depth
        ("migrations/**", "app/main.py", False),
        ("*.min.js", "static/app.min.js", True),
        ("*.min.js", "static/app.js", False),
        ("app/main.py", "app/main.py", True),
        ("vendor/*", "vendor/deep/nested/x.go", True),
    ],
)
def test_ignore_patterns(pattern: str, path: str, ignored: bool):
    assert RepoPolicy(ignore=[pattern]).is_ignored(path) is ignored


def test_windows_separators_are_normalised():
    assert RepoPolicy(ignore=["migrations/**"]).is_ignored("migrations\\0001.py")


def test_no_patterns_ignores_nothing():
    assert not RepoPolicy().is_ignored("anything/at/all.py")


# -- guideline merging ---------------------------------------------------------
def test_repository_guidelines_reach_the_prompt():
    merged = Orchestrator._merge_guidelines(
        MemoryContext(), RepoPolicy(guidelines="Always use the repository pattern.")
    )
    assert "Always use the repository pattern." in merged.guidelines


def test_stated_guidelines_come_before_learned_ones():
    """The team's own words are deliberate; distilled ones are inferred and may
    be stale."""
    merged = Orchestrator._merge_guidelines(
        MemoryContext(guidelines="Learned thing.", guidelines_version=3),
        RepoPolicy(guidelines="Stated thing."),
    )
    assert merged.guidelines.index("Stated thing.") < merged.guidelines.index("Learned thing.")
    assert merged.guidelines_version == 3


def test_blank_guidelines_change_nothing():
    original = MemoryContext(guidelines="Learned.")
    assert Orchestrator._merge_guidelines(original, RepoPolicy(guidelines="   ")) is original


# -- rule policy applied to findings -------------------------------------------
def test_disabled_rules_are_dropped():
    policy = RepoPolicy.model_validate({"rules": {"ARG-BUG-002": "off"}})
    kept = Orchestrator._apply_rule_policy([_finding("ARG-BUG-002"), _finding("ARG-SEC-001")], policy)
    assert [f.rule_id for f in kept] == ["ARG-SEC-001"]


def test_severity_overrides_are_applied():
    policy = RepoPolicy.model_validate({"rules": {"ARG-SEC-003": "critical"}})
    kept = Orchestrator._apply_rule_policy([_finding("ARG-SEC-003", Severity.MEDIUM)], policy)
    assert kept[0].severity is Severity.CRITICAL


# -- end to end ----------------------------------------------------------------
def _service(settings):
    return ArgusService(
        settings=settings, vector_store=InMemoryVectorStore(), embedder=HashingEmbedder()
    )


def test_ignored_paths_are_not_reviewed(offline_settings, repo):
    _write(repo, "ignore:\n  - migrations/**\n")
    report = _service(offline_settings).review(ReviewRequest(repo_path=str(repo), repo_id="p"))
    assert report.stats.files_reviewed == 2  # app/main.py + app/util.ts
    assert all("migrations" not in f.file for f in report.findings)


def test_ignored_paths_are_not_indexed(offline_settings, repo):
    """Otherwise an excluded file returns as retrieved 'related code'."""
    _write(repo, "ignore:\n  - migrations/**\n")
    assert _service(offline_settings).index(str(repo), "p").files == 2


def test_policy_can_narrow_languages(offline_settings, repo):
    _write(repo, "languages: [typescript]\n")
    report = _service(offline_settings).review(ReviewRequest(repo_path=str(repo), repo_id="p"))
    assert report.stats.files_reviewed == 1


def test_policy_can_disable_a_rule_end_to_end(offline_settings, repo):
    baseline = _service(offline_settings).review(ReviewRequest(repo_path=str(repo), repo_id="a"))
    assert any(f.rule_id == "ARG-SEC-003" for f in baseline.findings)

    _write(repo, "rules:\n  ARG-SEC-003: off\n")
    after = _service(offline_settings).review(ReviewRequest(repo_path=str(repo), repo_id="b"))
    assert not any(f.rule_id == "ARG-SEC-003" for f in after.findings)


def test_policy_can_restrict_agents(offline_settings, repo):
    _write(repo, "agents: [security]\n")
    report = _service(offline_settings).review(ReviewRequest(repo_path=str(repo), repo_id="p"))
    assert set(report.agent_summaries) == {"security"}


def test_an_explicit_agent_flag_overrides_the_policy(offline_settings, repo):
    """The operator is standing right there; their choice wins."""
    _write(repo, "agents: [security]\n")
    report = _service(offline_settings).review(
        ReviewRequest(repo_path=str(repo), repo_id="p", agents=["correctness"])
    )
    assert set(report.agent_summaries) == {"correctness"}


def test_a_broken_policy_fails_the_review_with_a_clear_message(offline_settings, repo):
    _write(repo, "rules: [not, a, mapping]\n")
    report = _service(offline_settings).review(ReviewRequest(repo_path=str(repo), repo_id="p"))
    assert report.status is RunStatus.FAILED
    assert ".argus.yaml" in (report.error or "")
