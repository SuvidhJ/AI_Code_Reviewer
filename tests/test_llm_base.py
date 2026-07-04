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
