"""Google Gemini adapter (google-genai SDK).

Uses native structured output (``response_schema`` accepts the Pydantic model);
the base layer still re-validates and can repair, so schema drift in provider
behaviour never crashes the pipeline.
"""

from __future__ import annotations

from ..schemas.llm import LLMRequest
from ..schemas.review import LLMUsage
from .base import BaseLLMClient, LLMError, LLMRateLimitError


class GeminiClient(BaseLLMClient):
    provider = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", retries: int = 3) -> None:
        super().__init__(retries=retries)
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
        self.client = genai.Client(api_key=api_key)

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
                ),
            )
        except errors.APIError as exc:
            if getattr(exc, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(exc):
                raise LLMRateLimitError(str(exc)) from exc
            raise LLMError(f"gemini: {exc}") from exc

        text = response.text or ""
        meta = getattr(response, "usage_metadata", None)
        usage = LLMUsage(
            provider=self.provider,
            model_id=self.model,
            input_tokens=getattr(meta, "prompt_token_count", 0) or 0,
            output_tokens=getattr(meta, "candidates_token_count", 0) or 0,
            calls=1,
        )
        return text, usage
