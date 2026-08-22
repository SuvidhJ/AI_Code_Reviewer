"""Cross-file impact analysis: who calls the code under review.

A reviewer looking at one file cannot tell whether a change breaks its callers,
and neither can a model that was handed only that file. These tests pin the
evidence Argus now puts in the prompt, and the budgets that keep it affordable.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

import argus.agents.base as base_module
from argus.agents.base import render_user_prompt
from argus.analysis import analyzer_for
from argus.analysis.impact import ImpactAnalyzer, callable_name
from argus.languages import resolve_languages
from argus.rag.indexer import iter_source_files
from argus.schemas.common import RunStatus
from argus.schemas.review import (
    AgentTask,
    CallSite,
    FilePayload,
    ReviewRequest,
    SymbolImpact,
)

REVIEWED = "core/auth.py"
REVIEWED_SOURCE = '''\
def authenticate(username, password):
    return _lookup(username, password)


def _lookup(u, p):
    return None


class TokenStore:
    def revoke(self, token):
        pass
'''

CALLERS = {
    "web/views.py": "from core.auth import authenticate\n\n"
                    "def login_view(request):\n"
                    "    return authenticate(request.user, request.password)\n",
    "web/api.py": "from core.auth import authenticate, TokenStore\n\n"
                  "def api_login(payload):\n"
                  '    return authenticate(payload["u"], payload["p"])\n\n'
                  "def api_logout(tok):\n"
                  "    TokenStore().revoke(tok)\n",
    "jobs/sweep.js": "function sweep(store) {\n  store.revoke(oldToken);\n}\n",
}


@pytest.fixture
def repo(tmp_path):
    for rel, content in {REVIEWED: REVIEWED_SOURCE, **CALLERS}.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    return tmp_path


def _facts(rel: str = REVIEWED, source: str = REVIEWED_SOURCE):
    return analyzer_for(rel).analyze(rel, source).facts


def _impacts(repo, **kwargs) -> dict[str, SymbolImpact]:
    analyzer = ImpactAnalyzer(repo, **kwargs)
    return {i.symbol: i for i in analyzer.analyze([REVIEWED], _facts())}


# -- finding call sites --------------------------------------------------------
def test_finds_callers_in_other_files(repo):
    impacts = _impacts(repo)
    assert "authenticate" in impacts
    located = {(s.file, s.line) for s in impacts["authenticate"].call_sites}
    assert located == {("web/views.py", 4), ("web/api.py", 4)}


def test_reports_the_enclosing_caller(repo):
    callers = {s.caller for s in _impacts(repo)["authenticate"].call_sites}
    assert callers == {"login_view", "api_login"}


def test_includes_the_evidence_line(repo):
    site = next(s for s in _impacts(repo)["authenticate"].call_sites if s.file == "web/views.py")
    assert "authenticate(request.user, request.password)" in site.text


def test_methods_are_traced_by_their_callable_name(repo):
    """`TokenStore.revoke` is written as `revoke(` at the call site."""
    assert "TokenStore.revoke" in _impacts(repo)


def test_reference_search_crosses_languages(repo):
    """A Python symbol called from JavaScript still shows up — the point is to
    surface evidence for the model, not to build a sound single-language graph."""
    files = {s.file for s in _impacts(repo)["TokenStore.revoke"].call_sites}
    assert "jobs/sweep.js" in files


def test_the_reviewed_file_is_never_its_own_caller(repo):
    """Its content is already in the prompt; internal calls would be duplication."""
    for impact in _impacts(repo).values():
        assert all(s.file != REVIEWED for s in impact.call_sites)


def test_symbols_with_no_callers_are_omitted(repo):
    assert "_lookup" not in _impacts(repo)


def test_most_depended_upon_symbols_come_first(repo):
    ordered = ImpactAnalyzer(repo).analyze([REVIEWED], _facts())
    assert [i.total_sites for i in ordered] == sorted(
        (i.total_sites for i in ordered), reverse=True
    )


def test_language_selection_narrows_the_scan(repo):
    impacts = _impacts(repo, languages=resolve_languages(["python"]))
    files = {s.file for s in impacts["TokenStore.revoke"].call_sites}
    assert files == {"web/api.py"}  # the .js caller is out of scope


# -- budgets -------------------------------------------------------------------
def test_sites_per_symbol_are_capped(repo):
    body = "".join(f"def c{i}():\n    return authenticate(1, 2)\n" for i in range(20))
    (repo / "web" / "many.py").write_text(body)
    impact = _impacts(repo, max_sites_per_symbol=3)["authenticate"]
    assert len(impact.call_sites) == 3
    assert impact.total_sites >= 20  # the true count is still reported


def test_total_sites_are_capped(repo):
    impacts = ImpactAnalyzer(repo, max_total_sites=1).analyze([REVIEWED], _facts())
    assert sum(len(i.call_sites) for i in impacts) == 1


def test_symbol_count_is_capped(repo):
    source = "".join(f"def handler_{i}(x):\n    return x\n\n" for i in range(30))
    (repo / "core" / "many.py").write_text(source)
    facts = _facts("core/many.py", source)
    caller = "".join(f"y = handler_{i}(1)\n" for i in range(30))
    (repo / "web" / "uses.py").write_text(caller)
    impacts = ImpactAnalyzer(repo, max_symbols=5, max_total_sites=999).analyze(
        ["core/many.py"], facts
    )
    assert len(impacts) <= 5


def test_short_and_dunder_names_are_skipped(repo):
    source = "def go():\n    pass\n\nclass A:\n    def __init__(self):\n        pass\n"
    (repo / "core" / "tiny.py").write_text(source)
    (repo / "web" / "t.py").write_text("go()\nA()\n")
    impacts = ImpactAnalyzer(repo).analyze(["core/tiny.py"], _facts("core/tiny.py", source))
    names = {i.symbol for i in impacts}
    assert "go" not in names  # too short to match reliably
    assert not any("__init__" in n for n in names)


def test_minified_lines_are_ignored(repo):
    (repo / "web" / "bundle.js").write_text("x" * 500 + "authenticate(1)\n")
    files = {s.file for s in _impacts(repo)["authenticate"].call_sites}
    assert "web/bundle.js" not in files


def test_missing_analyzer_means_no_targets(repo):
    """A language with no deterministic analyzer yields no facts, so there are
    no symbols to trace — and that must be an empty result, not a crash."""
    assert ImpactAnalyzer(repo).analyze(["jobs/sweep.js"], []) == []


def test_callable_name_strips_the_qualifier():
    assert callable_name("Order.submit") == "submit"
    assert callable_name("submit") == "submit"


# -- prompt rendering ----------------------------------------------------------
def _task_with(impact: list[SymbolImpact]) -> AgentTask:
    return AgentTask(
        run_id="r", agent_role="correctness", repo_id="x",
        files=[FilePayload(path=REVIEWED, content=REVIEWED_SOURCE)],
        impact=impact,
    )


def test_prompt_carries_the_call_sites(repo):
    prompt = render_user_prompt(_task_with(ImpactAnalyzer(repo).analyze([REVIEWED], _facts())))
    assert "## Callers of the code under review" in prompt
    assert "web/views.py:4" in prompt
    assert "in `login_view`" in prompt


def test_prompt_discloses_truncation():
    impact = SymbolImpact(
        symbol="authenticate", file=REVIEWED,
        call_sites=[CallSite(file="a.py", line=1, text="authenticate()")],
        total_sites=9,
    )
    assert "+8 more" in render_user_prompt(_task_with([impact]))


def test_prompt_omits_the_section_when_there_is_no_impact():
    assert "## Callers of the code under review" not in render_user_prompt(_task_with([]))


# -- cost ----------------------------------------------------------------------
def test_repository_is_walked_once_per_analyzer(repo):
    """Every batch needs its own scan, but the file listing never changes.
    Rebuilding the analyzer per batch re-walked the whole repo each time."""
    analyzer = ImpactAnalyzer(repo)
    with patch("argus.rag.indexer.iter_source_files", wraps=iter_source_files) as walk:
        for _ in range(5):
            analyzer.analyze([REVIEWED], _facts())
    assert walk.call_count == 1


def test_files_are_read_from_disk_once_per_analyzer(repo):
    analyzer = ImpactAnalyzer(repo)
    with patch.object(Path, "read_text", autospec=True, side_effect=Path.read_text) as read:
        analyzer.analyze([REVIEWED], _facts())
        first = read.call_count
        analyzer.analyze([REVIEWED], _facts())
    assert first > 0
    assert read.call_count == first, "second batch must reuse the cached contents"


def test_content_cache_respects_its_budget(repo):
    """A monorepo must degrade to re-reading, not exhaust memory."""
    analyzer = ImpactAnalyzer(repo, content_cache_chars=10)
    analyzer.analyze([REVIEWED], _facts())
    assert analyzer._cached_chars <= 10


def test_analysis_still_correct_when_nothing_is_cached(repo):
    """Results must not depend on whether the content cache was used."""
    cached = ImpactAnalyzer(repo).analyze([REVIEWED], _facts())
    uncached = ImpactAnalyzer(repo, content_cache_chars=0).analyze([REVIEWED], _facts())
    assert [i.model_dump() for i in cached] == [i.model_dump() for i in uncached]


# -- through a real review -----------------------------------------------------
def test_a_diff_review_shows_callers_of_the_changed_symbol(service, tmp_path, monkeypatch):
    """The production case: a PR changes a signature, and the agent is shown the
    call sites that were not updated."""
    repo = tmp_path / "gitrepo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    (repo / "core").mkdir()
    (repo / "web").mkdir()
    (repo / "core" / "auth.py").write_text("def authenticate(u, p):\n    return None\n")
    (repo / "web" / "views.py").write_text(
        "from core.auth import authenticate\n\ndef v(r):\n    return authenticate(r.u, r.p)\n"
    )
    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    git("add", "-A")
    git("commit", "-qm", "base")
    # The change under review: a new required parameter.
    (repo / "core" / "auth.py").write_text("def authenticate(u, p, mfa):\n    return None\n")

    seen: list[AgentTask] = []
    real = base_module.render_user_prompt

    def spy(task, *args, **kwargs):
        seen.append(task)
        return real(task, *args, **kwargs)

    monkeypatch.setattr(base_module, "render_user_prompt", spy)
    report = service.review(
        ReviewRequest(repo_path=str(repo), repo_id="impact-e2e", diff_base="main")
    )

    assert report.status is RunStatus.COMPLETED
    impacts = {i.symbol: i for i in seen[0].impact}
    assert "authenticate" in impacts, "the changed symbol's callers must reach the prompt"
    assert ("web/views.py", 4) in {(s.file, s.line) for s in impacts["authenticate"].call_sites}


def test_a_single_batch_whole_repo_review_has_no_external_callers(service, repo):
    """Not a bug: when every file is in the batch, the agent already sees them
    all, so there is nothing 'elsewhere' to report."""
    seen: list[AgentTask] = []
    real = base_module.render_user_prompt
    base_module.render_user_prompt = lambda t, *a, **k: (seen.append(t), real(t, *a, **k))[1]
    try:
        service.review(ReviewRequest(repo_path=str(repo), repo_id="whole"))
    finally:
        base_module.render_user_prompt = real
    assert seen[0].impact == []


def test_impact_can_be_disabled(offline_settings, repo):
    from argus.agents.orchestrator import Orchestrator

    off = offline_settings.model_copy(update={"impact_analysis": False})
    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.settings = off
    assert orchestrator._impact_analyzer(repo) is None


def test_a_failing_analyzer_never_breaks_the_review():
    from argus.agents.orchestrator import Orchestrator

    class Exploding:
        def analyze(self, *args):
            raise RuntimeError("boom")

    batch = [FilePayload(path=REVIEWED, content=REVIEWED_SOURCE)]
    assert Orchestrator._impact(Exploding(), batch, {REVIEWED: _facts()}) == []
