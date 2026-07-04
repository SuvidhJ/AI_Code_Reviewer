"""Adapter construction and the OpenAI-compatible wire path (stubbed HTTP)."""

import httpx
import pytest

from argus.config import Settings
from argus.llm import LLMError, create_llm_client
from argus.llm.fake import FakeLLMClient
from argus.llm.openai_compat import OpenAICompatClient
from argus.schemas.findings import AgentFindingsOutput
from argus.schemas.llm import LLMRequest


def test_factory_builds_fake():
    client = create_llm_client(Settings(llm_provider="fake"))
    assert isinstance(client, FakeLLMClient)


def test_factory_rejects_unknown_provider():
    with pytest.raises(LLMError, match="Unknown ARGUS_LLM_PROVIDER"):
        create_llm_client(Settings(llm_provider="banana"))


def test_gemini_requires_key():
    with pytest.raises(LLMError, match="no API key"):
        create_llm_client(Settings(llm_provider="gemini", gemini_api_key=""))


def _openai_client(handler) -> OpenAICompatClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    return OpenAICompatClient(base_url="http://test/v1", model="test-model", retries=1, http_client=http)


def _chat_response(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "test-model",
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        },
    )


def test_openai_compat_happy_path():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return _chat_response('{"findings": [], "summary": "clean"}')

    client = _openai_client(handler)
    response = client.complete_structured(
        LLMRequest(system="s", user="u", response_model=AgentFindingsOutput)
    )
    assert response.parsed.summary == "clean"
    assert response.usage.input_tokens == 11
    assert response.usage.model_id == "test-model"


def test_openai_compat_retries_on_429(monkeypatch):
    monkeypatch.setattr("argus.llm.base.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text="slow down")
        return _chat_response('{"findings": [], "summary": "after retry"}')

    client = _openai_client(handler)
    response = client.complete_structured(
        LLMRequest(system="s", user="u", response_model=AgentFindingsOutput)
    )
    assert response.parsed.summary == "after retry"
    assert calls["n"] == 2


def test_openai_compat_drops_unsupported_response_format():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = request.read().decode()
        if "response_format" in body:
            return httpx.Response(400, text="response_format not supported")
        return _chat_response('{"findings": [], "summary": "no rf"}')

    client = _openai_client(handler)
    response = client.complete_structured(
        LLMRequest(system="s", user="u", response_model=AgentFindingsOutput)
    )
    assert response.parsed.summary == "no rf"
    assert calls["n"] == 2
