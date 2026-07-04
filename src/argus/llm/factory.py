"""LLM client construction from settings — the only place providers are named."""

from __future__ import annotations

from ..config import Settings
from .base import BaseLLMClient, LLMError

_PROVIDERS = ("fake", "gemini", "anthropic", "openai_compat")


def create_llm_client(settings: Settings) -> BaseLLMClient:
    provider = settings.llm_provider.lower().strip()
    if provider == "fake":
        from .fake import FakeLLMClient

        return FakeLLMClient()
    if provider == "gemini":
        from .gemini import GeminiClient

        return GeminiClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            retries=settings.llm_retries,
        )
    if provider == "anthropic":
        from .anthropic_ import AnthropicClient

        return AnthropicClient(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            retries=settings.llm_retries,
        )
    if provider == "openai_compat":
        from .openai_compat import OpenAICompatClient

        return OpenAICompatClient(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            retries=settings.llm_retries,
        )
    raise LLMError(f"Unknown ARGUS_LLM_PROVIDER={provider!r}; expected one of {_PROVIDERS}")
