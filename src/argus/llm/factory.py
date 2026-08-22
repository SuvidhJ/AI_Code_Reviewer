"""LLM client construction from settings — the only place providers are named."""

from __future__ import annotations

from ..config import Settings
from .base import BaseLLMClient, LLMError
from .cache import ResponseCache, SqliteResponseCache

_PROVIDERS = ("fake", "gemini", "anthropic", "openai_compat")


def build_response_cache(settings: Settings) -> ResponseCache | None:
    """The shared response cache, or None when caching is off.

    Skipped for the ``fake`` provider: it is already deterministic and free, so
    a cache would add I/O to every test without saving anything.
    """
    if not settings.llm_cache or settings.llm_provider.lower().strip() == "fake":
        return None
    return SqliteResponseCache(settings.llm_cache_path(), settings.llm_cache_ttl_hours)


def create_llm_client(settings: Settings) -> BaseLLMClient:
    provider = settings.llm_provider.lower().strip()
    cache = build_response_cache(settings)
    if provider == "fake":
        from .fake import FakeLLMClient

        return FakeLLMClient()
    if provider == "gemini":
        from .gemini import GeminiClient

        return GeminiClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            retries=settings.llm_retries,
            thinking_budget=settings.gemini_thinking_budget,
            rpm=settings.llm_rpm,
            cache=cache,
        )
    if provider == "anthropic":
        from .anthropic_ import AnthropicClient

        return AnthropicClient(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            retries=settings.llm_retries,
            rpm=settings.llm_rpm,
            cache=cache,
        )
    if provider == "openai_compat":
        from .openai_compat import OpenAICompatClient

        return OpenAICompatClient(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            retries=settings.llm_retries,
            rpm=settings.llm_rpm,
            cache=cache,
        )
    raise LLMError(f"Unknown ARGUS_LLM_PROVIDER={provider!r}; expected one of {_PROVIDERS}")
