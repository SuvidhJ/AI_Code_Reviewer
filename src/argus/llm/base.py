"""Provider-agnostic LLM access (ADR-0005).

Every agent talks to a model exclusively through :class:`BaseLLMClient`, which
owns the concerns providers handle inconsistently:

* **Structured output** — adapters return best-effort JSON text; this layer
  extracts, parses, and validates it against the request's Pydantic model, and
  performs one bounded *repair retry* (feeding validation errors back) so weak
  providers degrade gracefully instead of breaking the pipeline.
* **Rate limits** — adapters translate provider throttling into
  :class:`LLMRateLimitError`; this layer retries with exponential backoff
  (free tiers are aggressive).
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from abc import ABC, abstractmethod

from pydantic import BaseModel, ValidationError

from ..schemas.llm import LLMRequest, LLMResponse
from ..schemas.review import LLMUsage

log = logging.getLogger(__name__)


class LLMError(Exception):
    """Base error for the LLM layer."""


class LLMRateLimitError(LLMError):
    """Provider throttled us; retryable."""


class LLMValidationError(LLMError):
    """Provider output never validated against the requested schema."""


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> str:
    """Pull the JSON object out of a possibly chatty completion."""
    match = _FENCE.search(text)
    if match:
        text = match.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text.strip()


def schema_instructions(model: type[BaseModel]) -> str:
    """Compact schema block for providers steered by prompt (not native schema)."""
    schema = model.model_json_schema()
    return (
        "Respond with ONLY a single JSON object (no prose, no markdown fences) "
        f"that validates against this JSON schema:\n{json.dumps(schema, indent=None)}"
    )


class BaseLLMClient(ABC):
    """Template for all providers: subclasses implement raw text completion."""

    provider: str = "base"

    def __init__(self, retries: int = 3, backoff_base: float = 2.0) -> None:
        self.retries = retries
        self.backoff_base = backoff_base

    # -- adapter surface -----------------------------------------------------
    @abstractmethod
    def _complete_text(self, request: LLMRequest, user_override: str | None = None) -> tuple[str, LLMUsage]:
        """One completion attempt. Returns (raw_text, usage).

        ``user_override`` replaces the user content (used by the repair retry);
        the system prompt is unchanged so provider-side prompt caches stay warm.
        Raise :class:`LLMRateLimitError` on provider throttling.
        """

    # -- public surface --------------------------------------------------------
    def complete_structured(self, request: LLMRequest) -> LLMResponse:
        text, usage = self._with_backoff(request)
        try:
            parsed = request.response_model.model_validate_json(extract_json(text))
            return LLMResponse(parsed=parsed, raw_text=text, usage=usage)
        except (ValidationError, json.JSONDecodeError) as exc:
            # `exc` is unbound after this block — keep what the repair prompt needs.
            first_error = str(exc)
            log.warning("%s output failed validation, attempting repair: %s", self.provider, first_error)

        repair_user = (
            f"{request.user}\n\n"
            f"--- Your previous response was invalid ---\n{text[:4000]}\n\n"
            f"--- Validation errors ---\n{first_error}\n\n"
            f"{schema_instructions(request.response_model)}"
        )
        text2, usage2 = self._with_backoff(request, user_override=repair_user)
        usage = usage.add(usage2)
        try:
            parsed = request.response_model.model_validate_json(extract_json(text2))
            return LLMResponse(parsed=parsed, raw_text=text2, usage=usage, repaired=True)
        except (ValidationError, json.JSONDecodeError) as second_error:
            raise LLMValidationError(
                f"{self.provider} output failed schema validation twice for "
                f"{request.response_model.__name__}: {second_error}"
            ) from second_error

    # -- internals -------------------------------------------------------------
    def _with_backoff(self, request: LLMRequest, user_override: str | None = None) -> tuple[str, LLMUsage]:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return self._complete_text(request, user_override=user_override)
            except LLMRateLimitError as exc:
                last = exc
                if attempt == self.retries:
                    break
                delay = self.backoff_base * (2**attempt) + random.uniform(0, 1)
                log.info("%s rate-limited; retry %d/%d in %.1fs", self.provider, attempt + 1, self.retries, delay)
                time.sleep(delay)
        raise LLMError(f"{self.provider}: rate limit persisted after {self.retries} retries") from last
