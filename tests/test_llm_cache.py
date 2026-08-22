"""The LLM response cache.

Every finding costs a model call and free tiers are budgeted in requests, so the
contract that matters is: an identical question is answered without touching the
provider, and anything that could change the answer misses the cache.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from argus.config import Settings
from argus.llm.base import BaseLLMClient
from argus.llm.cache import SqliteResponseCache, cache_key
from argus.llm.factory import build_response_cache
from argus.schemas.llm import LLMRequest
from argus.schemas.review import LLMUsage


class Answer(BaseModel):
    verdict: str


class OtherAnswer(BaseModel):
    verdict: str
    score: int = 0


class CountingClient(BaseLLMClient):
    """Records how many times the provider was actually asked."""

    provider = "counting"

    def __init__(self, payload: str = '{"verdict": "yes"}', **kwargs) -> None:
        super().__init__(retries=0, **kwargs)
        self.model = "test-model"
        self.payload = payload
        self.calls = 0

    def _complete_text(self, request, user_override=None):
        self.calls += 1
        return self.payload, LLMUsage(provider=self.provider, input_tokens=10, output_tokens=5, calls=1)


def _request(user: str = "review this", **kwargs) -> LLMRequest:
    return LLMRequest(system="sys", user=user, response_model=Answer, **kwargs)


@pytest.fixture
def cache(tmp_path: Path) -> SqliteResponseCache:
    return SqliteResponseCache(tmp_path / "llm_cache.db")


# -- hits and misses -----------------------------------------------------------
def test_identical_request_does_not_reach_the_provider(cache):
    client = CountingClient(cache=cache)
    first = client.complete_structured(_request())
    second = client.complete_structured(_request())

    assert client.calls == 1, "the second identical request must be served from cache"
    assert first.parsed.verdict == second.parsed.verdict == "yes"
    assert second.cached and not first.cached


def test_a_cache_hit_reports_no_token_spend(cache):
    client = CountingClient(cache=cache)
    client.complete_structured(_request())
    hit = client.complete_structured(_request())

    assert hit.usage.cached_calls == 1
    assert hit.usage.calls == 0
    assert hit.usage.input_tokens == 0 and hit.usage.output_tokens == 0


def test_without_a_cache_every_request_hits_the_provider():
    client = CountingClient()
    client.complete_structured(_request())
    client.complete_structured(_request())
    assert client.calls == 2


@pytest.mark.parametrize(
    "changed",
    [
        {"user": "review something else"},
        {"max_output_tokens": 999},
    ],
)
def test_changing_the_request_misses(cache, changed):
    client = CountingClient(cache=cache)
    client.complete_structured(_request())
    client.complete_structured(_request(**changed))
    assert client.calls == 2


def test_changing_the_system_prompt_misses(cache):
    """A prompt-version bump must not serve answers from the old prompt."""
    client = CountingClient(cache=cache)
    client.complete_structured(LLMRequest(system="v1", user="u", response_model=Answer))
    client.complete_structured(LLMRequest(system="v2", user="u", response_model=Answer))
    assert client.calls == 2


def test_changing_the_response_schema_misses(cache):
    client = CountingClient(cache=cache)
    client.complete_structured(LLMRequest(system="s", user="u", response_model=Answer))
    client.complete_structured(LLMRequest(system="s", user="u", response_model=OtherAnswer))
    assert client.calls == 2


def test_different_models_do_not_share_entries(cache):
    a, b = CountingClient(cache=cache), CountingClient(cache=cache)
    b.model = "another-model"
    a.complete_structured(_request())
    b.complete_structured(_request())
    assert a.calls == 1 and b.calls == 1


def test_cache_survives_a_new_client_and_process(tmp_path):
    """The point of persisting: a re-run tomorrow costs nothing."""
    path = tmp_path / "llm_cache.db"
    first = CountingClient(cache=SqliteResponseCache(path))
    first.complete_structured(_request())

    second = CountingClient(cache=SqliteResponseCache(path))
    response = second.complete_structured(_request())
    assert second.calls == 0 and response.cached


# -- correctness guards --------------------------------------------------------
def test_entry_that_no_longer_validates_is_refetched(cache):
    """A stale entry must degrade to a normal call, never to a crash."""
    client = CountingClient(cache=cache)
    cache.put(cache_key(client.provider, client.model_id, _request()), "not json at all")

    response = client.complete_structured(_request())
    assert client.calls == 1 and response.parsed.verdict == "yes"


def test_repaired_output_is_cached_under_the_original_request(cache):
    """The repair prompt is an implementation detail; the next identical ask
    should get the repaired answer for free."""
    client = CountingClient(cache=cache)
    client.payload = "chatty preamble {\"verdict\": \"yes\"} trailing"
    client.complete_structured(_request())
    calls_after_first = client.calls

    again = client.complete_structured(_request())
    assert client.calls == calls_after_first
    assert again.cached and again.parsed.verdict == "yes"


def test_a_broken_cache_never_fails_a_review(tmp_path):
    """Cache I/O errors must degrade to a plain provider call."""
    unwritable = tmp_path / "dir-where-a-file-should-be"
    unwritable.mkdir()
    broken = SqliteResponseCache.__new__(SqliteResponseCache)
    broken.path, broken.ttl_hours = unwritable, 0

    client = CountingClient(cache=broken)
    assert client.complete_structured(_request()).parsed.verdict == "yes"
    assert client.calls == 1


# -- expiry and maintenance ----------------------------------------------------
def test_entries_expire_when_a_ttl_is_set(tmp_path):
    store = SqliteResponseCache(tmp_path / "c.db", ttl_hours=1)
    store.put("k", "value")
    assert store.get("k") == "value"

    with store._connect() as conn:  # backdate beyond the TTL
        conn.execute("UPDATE responses SET created_at = '2000-01-01T00:00:00+00:00'")
    assert store.get("k") is None


def test_zero_ttl_means_entries_never_expire(tmp_path):
    store = SqliteResponseCache(tmp_path / "c.db", ttl_hours=0)
    store.put("k", "value")
    with store._connect() as conn:
        conn.execute("UPDATE responses SET created_at = '2000-01-01T00:00:00+00:00'")
    assert store.get("k") == "value"


def test_clear_and_stats(tmp_path):
    store = SqliteResponseCache(tmp_path / "c.db")
    store.put("a", "1")
    store.put("b", "2")
    assert store.stats()["entries"] == 2
    assert store.clear() == 2
    assert store.stats()["entries"] == 0


def test_missing_key_is_a_miss(cache):
    assert cache.get("never-stored") is None


# -- wiring --------------------------------------------------------------------
def test_cache_is_skipped_for_the_deterministic_fake(tmp_path):
    """The fake is already free and deterministic; caching it only adds I/O."""
    settings = Settings(llm_provider="fake", data_dir=tmp_path)
    assert build_response_cache(settings) is None


def test_cache_can_be_disabled(tmp_path):
    settings = Settings(llm_provider="gemini", llm_cache=False, data_dir=tmp_path)
    assert build_response_cache(settings) is None


def test_cache_is_built_for_real_providers(tmp_path):
    settings = Settings(llm_provider="gemini", data_dir=tmp_path)
    store = build_response_cache(settings)
    assert store is not None
    assert Path(store.stats()["path"]).parent == tmp_path
