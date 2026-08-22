"""Google Gemini adapter (google-genai SDK).

Uses native structured output (``response_schema`` accepts the Pydantic model);
the base layer still re-validates and can repair, so schema drift in provider
behaviour never crashes the pipeline.

Free-tier notes baked in:

* 2.5 "flash" models think by default, and thinking spends ``max_output_tokens``
  — structured JSON gets truncated. We disable thinking on flash models unless
  configured otherwise (``ARGUS_GEMINI_THINKING_BUDGET=-1`` keeps the default).
* 5xx / "model overloaded" responses are frequent and transient — they map to
  the retryable error so the base layer's backoff handles them.
"""

from __future__ import annotations

from ..schemas.llm import LLMRequest
from ..schemas.review import LLMUsage
from .base import BaseLLMClient, LLMError, LLMRateLimitError
from .cache import ResponseCache

_RETRYABLE_CODES = {429, 500, 502, 503, 504}
_RETRYABLE_MARKERS = ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "OVERLOADED", "DEADLINE_EXCEEDED")


def is_retryable_error(code: int | None, message: str) -> bool:
    """Classify a Gemini API error as transient (retry with backoff) or not."""
    if code in _RETRYABLE_CODES:
        return True
    upper = message.upper()
    return any(marker in upper for marker in _RETRYABLE_MARKERS)


class GeminiClient(BaseLLMClient):
    provider = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        retries: int = 3,
        thinking_budget: int = 0,
        rpm: int = 0,
        cache: ResponseCache | None = None,
    ) -> None:
        super().__init__(retries=retries, rpm=rpm, cache=cache)
        if not api_key:
            raise LLMError(
                "Gemini selected but no API key found. Set GEMINI_API_KEY (or ARGUS_GEMINI_API_KEY)."
            )
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise LLMError("google-genai is not installed. Run: pip install 'argus-review[gemini]'") from exc
        self._genai = genai
        self.model = model
        self.thinking_budget = thinking_budget
        self.client = genai.Client(api_key=api_key)

    def _thinking_config(self, types):
        # Only flash models accept a zero budget; pro models require thinking.
        if self.thinking_budget >= 0 and "flash" in self.model:
            return types.ThinkingConfig(thinking_budget=self.thinking_budget)
        return None

    def _complete_text(self, request: LLMRequest, user_override: str | None = None) -> tuple[str, LLMUsage]:
        from google.genai import errors, types

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=user_override or request.user,
                config=types.GenerateContentConfig(
                    system_instruction=request.system,
                    response_mime_type="application/json",
                    response_schema=request.response_model,
                    max_output_tokens=request.max_output_tokens,
                    temperature=0.2,
                    thinking_config=self._thinking_config(types),
                ),
            )
        except errors.APIError as exc:
            if is_retryable_error(getattr(exc, "code", None), str(exc)):
                raise LLMRateLimitError(str(exc)) from exc
            raise LLMError(f"gemini: {exc}") from exc

        try:
            text = response.text or ""
        except ValueError:  # no candidates (safety block / empty response)
            text = ""
        meta = getattr(response, "usage_metadata", None)
        usage = LLMUsage(
            provider=self.provider,
            model_id=self.model,
            input_tokens=getattr(meta, "prompt_token_count", 0) or 0,
            output_tokens=getattr(meta, "candidates_token_count", 0) or 0,
            calls=1,
        )
        return text, usage
