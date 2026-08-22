"""The provider-agnostic layer: JSON extraction, repair retry, rate-limit backoff."""

import pytest
from pydantic import BaseModel

from argus.llm.base import (
    BaseLLMClient,
    LLMError,
    LLMRateLimitError,
    LLMValidationError,
    extract_json,
)
from argus.schemas.llm import LLMRequest
from argus.schemas.review import LLMUsage


class Answer(BaseModel):
    value: int
    label: str


def _request() -> LLMRequest:
    return LLMRequest(system="sys", user="user", response_model=Answer)


class ScriptedClient(BaseLLMClient):
    """Returns queued responses; records whether the repair path was used."""

    provider = "scripted"

    def __init__(self, responses: list[str | Exception], retries: int = 0) -> None:
        super().__init__(retries=retries, backoff_base=0.0)
        self.responses = list(responses)
        self.calls: list[str | None] = []

    def _complete_text(self, request, user_override=None):
        self.calls.append(user_override)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item, LLMUsage(provider=self.provider, input_tokens=10, output_tokens=5, calls=1)


class _StubClient(BaseLLMClient):
    """Minimal client used to observe limiter wiring."""

    provider = "stub"

    def _complete_text(self, request, user_override=None):  # pragma: no cover - unused
        return "{}", LLMUsage()


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == '{"a": 1}'
    assert extract_json('Sure! Here you go:\n```json\n{"a": 1}\n```\nHope it helps') == '{"a": 1}'
    assert extract_json('prefix text {"a": {"b": 2}} suffix') == '{"a": {"b": 2}}'


def test_valid_first_attempt():
    client = ScriptedClient(['{"value": 7, "label": "ok"}'])
    response = client.complete_structured(_request())
    assert response.parsed == Answer(value=7, label="ok")
    assert not response.repaired
    assert client.calls == [None]


def test_repair_retry_feeds_back_validation_errors():
    client = ScriptedClient(['{"value": "not-an-int"}', '{"value": 3, "label": "fixed"}'])
    response = client.complete_structured(_request())
    assert response.parsed == Answer(value=3, label="fixed")
    assert response.repaired
    # The second call used an override containing the validation error report.
    assert client.calls[1] is not None
    assert "Validation errors" in client.calls[1]
    # Usage from both attempts is accumulated.
    assert response.usage.input_tokens == 20


def test_double_failure_raises_validation_error():
    client = ScriptedClient(["garbage", "still garbage"])
    with pytest.raises(LLMValidationError):
        client.complete_structured(_request())


def test_rate_limit_backoff_then_success(monkeypatch):
    monkeypatch.setattr("argus.llm.base.time.sleep", lambda _s: None)
    client = ScriptedClient(
        [LLMRateLimitError("429"), LLMRateLimitError("429"), '{"value": 1, "label": "ok"}'],
        retries=2,
    )
    response = client.complete_structured(_request())
    assert response.parsed.value == 1
    assert len(client.calls) == 3


def test_rate_limit_exhaustion_raises(monkeypatch):
    monkeypatch.setattr("argus.llm.base.time.sleep", lambda _s: None)
    client = ScriptedClient([LLMRateLimitError("429"), LLMRateLimitError("429")], retries=1)
    with pytest.raises(LLMError):
        client.complete_structured(_request())


# -- the rate limiter is process-wide, not per client --------------------------
def test_clients_with_the_same_rpm_share_one_window():
    """A rate limit protects a provider account, not an object. Two clients in
    one process draw on the same quota, so they must draw on the same window."""
    from argus.llm.base import reset_shared_limiters, shared_limiter

    reset_shared_limiters()
    try:
        assert shared_limiter(5) is shared_limiter(5)
        assert shared_limiter(5) is not shared_limiter(9)
    finally:
        reset_shared_limiters()


def test_a_new_client_does_not_reset_the_window():
    """The regression: building a service per unit of work (the eval harness
    builds one per case) gave every client a fresh, empty window to burst into."""
    from argus.llm.base import RateLimiter, reset_shared_limiters

    reset_shared_limiters()
    try:
        clock = {"now": 0.0}
        slept: list[float] = []

        def fake_sleep(seconds: float) -> None:
            # Must advance the clock: acquire() loops until the window drains.
            slept.append(seconds)
            clock["now"] += seconds

        # Install a deterministic limiter under the rpm the clients will request.
        import argus.llm.base as base_mod

        base_mod._SHARED_LIMITERS[2] = RateLimiter(
            rpm=2, clock=lambda: clock["now"], sleep=fake_sleep
        )

        first = _StubClient(rpm=2)
        first.limiter.acquire()
        first.limiter.acquire()  # window now full

        second = _StubClient(rpm=2)  # a brand-new client...
        second.limiter.acquire()  # ...must still wait, not burst
        assert slept, "a second client reset the shared window"
    finally:
        reset_shared_limiters()


def test_an_explicit_limiter_still_wins():
    from argus.llm.base import RateLimiter

    mine = RateLimiter(rpm=0)
    assert _StubClient(rpm=7, limiter=mine).limiter is mine
