"""Agentic investigation loop (ADR-0008) + the free-tier rate limiter."""

from __future__ import annotations

import pytest

from argus.agents.agentic import run_investigation
from argus.agents.toolbox import ReviewToolbox
from argus.llm.base import BaseLLMClient, RateLimiter
from argus.schemas.findings import VerificationOutput
from argus.schemas.llm import LLMRequest
from argus.schemas.review import LLMUsage, ReviewRequest

VERIFY_CONFIRM = {
    "items": [{"finding_ref": "F1", "verdict": "confirm", "confidence": 0.9, "reason": "checked"}],
    "requests": [],
}
VERIFY_INVESTIGATE = {
    "items": [],
    "requests": [{"tool": "read_file", "path": "pkg/mod.py"}],
}


class ScriptedClient(BaseLLMClient):
    """Plays back a fixed sequence of structured outputs, recording prompts."""

    provider = "scripted"

    def __init__(self, outputs: list[dict]) -> None:
        super().__init__(retries=0)
        self.outputs = list(outputs)
        self.seen_users: list[str] = []

    def _complete_text(self, request: LLMRequest, user_override: str | None = None):
        self.seen_users.append(user_override or request.user)
        payload = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        return VerificationOutput.model_validate(payload).model_dump_json(), LLMUsage(calls=1)


def make_request(user: str = "verify this") -> LLMRequest:
    return LLMRequest(system="verifier", user=user, response_model=VerificationOutput)


@pytest.fixture
def toolbox(tmp_path) -> ReviewToolbox:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def helper():\n    return 42\n")
    return ReviewToolbox(tmp_path)


def test_loop_executes_requests_and_feeds_results_back(toolbox):
    client = ScriptedClient([VERIFY_INVESTIGATE, VERIFY_CONFIRM])
    response, usage = run_investigation(client, make_request(), toolbox, max_rounds=2)
    assert usage.calls == 2
    assert response.parsed.items[0].verdict == "confirm"
    round2 = client.seen_users[1]
    assert "## Investigation results (round 1)" in round2
    assert "def helper():" in round2  # the tool result reached the model


def test_loop_stops_at_max_rounds_even_if_model_keeps_asking(toolbox):
    client = ScriptedClient([VERIFY_INVESTIGATE])  # always asks for more
    response, usage = run_investigation(client, make_request(), toolbox, max_rounds=2)
    assert usage.calls == 3  # initial + 2 rounds, then hard stop
    assert response.parsed.items == []  # best-effort output is returned as-is


def test_no_requests_costs_exactly_one_call(toolbox):
    client = ScriptedClient([VERIFY_CONFIRM])
    _, usage = run_investigation(client, make_request(), toolbox, max_rounds=2)
    assert usage.calls == 1


def test_toolbox_none_ignores_requests():
    client = ScriptedClient([VERIFY_INVESTIGATE])
    response, usage = run_investigation(client, make_request(), None, max_rounds=2)
    assert usage.calls == 1  # agentic off -> single shot, requests ignored
    assert response.parsed.requests  # still visible on the parsed output


def test_requests_per_round_are_capped(toolbox):
    many = {
        "items": [],
        "requests": [{"tool": "read_file", "path": f"f{i}.py"} for i in range(10)],
    }
    client = ScriptedClient([many, VERIFY_CONFIRM])
    run_investigation(client, make_request(), toolbox, max_rounds=1, max_requests_per_round=2)
    round2 = client.seen_users[1]
    assert round2.count("<result ") == 2


# -- rate limiter ---------------------------------------------------------------
def test_rate_limiter_blocks_after_rpm_and_frees_after_window():
    clock = {"now": 0.0}
    sleeps: list[float] = []

    def fake_sleep(s: float) -> None:
        sleeps.append(s)
        clock["now"] += s

    limiter = RateLimiter(rpm=2, clock=lambda: clock["now"], sleep=fake_sleep)
    limiter.acquire()
    limiter.acquire()
    limiter.acquire()  # third must wait for the 60s window to free a slot
    assert sleeps and clock["now"] >= 60.0


def test_rate_limiter_disabled_never_sleeps():
    limiter = RateLimiter(rpm=0, sleep=lambda s: pytest.fail("must not sleep"))
    for _ in range(100):
        limiter.acquire()


# -- end to end through the pipeline (fake provider) -----------------------------
@pytest.mark.integration
def test_verifier_investigates_cross_file_context(service, tmp_path):
    """`# argus: investigate <path>` drives the fake through a real tool round."""
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "helpers.py").write_text("def helper():\n    return 42\n")
    (repo / "main.py").write_text(
        "def check(x):\n"
        "    if x == None:  # argus: investigate pkg/helpers.py\n"
        "        return 1\n"
        "    return 2\n"
    )
    report = service.review(ReviewRequest(repo_path=str(repo), repo_id="agentic-e2e"))

    assert any(f.title == "Equality comparison with None" for f in report.findings)
    verify_rounds = [
        r.user for r in service.llm_client.requests
        if r.response_model is VerificationOutput and "## Investigation results" in r.user
    ]
    assert verify_rounds, "the verifier should have run a second, evidence-fed round"
    assert "def helper():" in verify_rounds[0]  # cross-file content reached the verifier


@pytest.mark.integration
def test_reviewers_investigate_when_enabled(offline_settings, tmp_path):
    from argus.rag.embeddings import HashingEmbedder
    from argus.rag.store import InMemoryVectorStore
    from argus.schemas.findings import AgentFindingsOutput
    from argus.service import ArgusService

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "other.py").write_text("CONSTANT = 7\n")
    (repo / "main.py").write_text("import datetime\nwhen = datetime.datetime.now()  # argus: investigate other.py\n")

    settings = offline_settings.model_copy(update={"agentic_review": True})
    svc = ArgusService(settings=settings, vector_store=InMemoryVectorStore(), embedder=HashingEmbedder())
    svc.review(ReviewRequest(repo_path=str(repo), repo_id="agentic-review"))

    reviewer_rounds = [
        r.user for r in svc.llm_client.requests
        if r.response_model is AgentFindingsOutput and "## Investigation results" in r.user
    ]
    assert reviewer_rounds, "reviewers should investigate when agentic_review is on"
    assert "CONSTANT = 7" in reviewer_rounds[0]
