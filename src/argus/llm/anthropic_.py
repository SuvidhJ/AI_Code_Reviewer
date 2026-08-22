"""Anthropic Claude adapter.

Uses ``client.messages.parse`` for native schema-validated structured output,
adaptive thinking, and prompt caching on the stable system prompt. No sampling
parameters are sent (removed on current Claude models).
"""

from __future__ import annotations

from ..schemas.llm import LLMRequest
from ..schemas.review import LLMUsage
from .base import BaseLLMClient, LLMError, LLMRateLimitError
from .cache import ResponseCache


class AnthropicClient(BaseLLMClient):
    provider = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-opus-4-8",
        retries: int = 3,
        rpm: int = 0,
        cache: ResponseCache | None = None,
    ) -> None:
        super().__init__(retries=retries, rpm=rpm, cache=cache)
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise LLMError("anthropic is not installed. Run: pip install 'argus-review[anthropic]'") from exc
        self._anthropic = anthropic
        self.model = model
        # No explicit key -> SDK resolves env/credential chain itself.
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def _complete_text(self, request: LLMRequest, user_override: str | None = None) -> tuple[str, LLMUsage]:
        anthropic = self._anthropic
        system: list[dict] = [{"type": "text", "text": request.system}]
        if request.cache_system:
            system[0]["cache_control"] = {"type": "ephemeral"}
        try:
            response = self.client.messages.parse(
                model=self.model,
                max_tokens=request.max_output_tokens,
                system=system,
                thinking={"type": "adaptive"},
                messages=[{"role": "user", "content": user_override or request.user}],
                output_format=request.response_model,
            )
        except anthropic.RateLimitError as exc:
            raise LLMRateLimitError(str(exc)) from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code >= 500 or getattr(exc, "type", "") == "overloaded_error":
                raise LLMRateLimitError(str(exc)) from exc  # retryable
            raise LLMError(f"anthropic: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            # Network failure before a response — transient; let backoff retry it.
            raise LLMRateLimitError(f"connection error: {exc}") from exc

        usage = LLMUsage(
            provider=self.provider,
            model_id=self.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            calls=1,
        )
        if response.parsed_output is not None:
            return response.parsed_output.model_dump_json(), usage
        text = next((b.text for b in response.content if b.type == "text"), "")
        return text, usage
