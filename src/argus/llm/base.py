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
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable

from pydantic import BaseModel, ValidationError

from ..schemas.llm import LLMRequest, LLMResponse
from ..schemas.review import LLMUsage
from .cache import ResponseCache, cache_key

log = logging.getLogger(__name__)


class RateLimiter:
    """Blocking sliding-window limiter for provider RPM caps.

    Free tiers are request-budgeted (Gemini free: ~10 RPM; GitHub Models:
    10-15 RPM), and Argus fans out concurrently — without a shared limiter a
    single review can trip the cap and burn retries. Thread-safe; ``rpm=0``
    disables. Clock/sleep are injectable for deterministic tests.
    """

    def __init__(
        self,
        rpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rpm = rpm
        self._clock = clock
        self._sleep = sleep
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        if self.rpm <= 0:
            return
        while True:
            with self._lock:
                now = self._clock()
                while self._stamps and now - self._stamps[0] >= 60.0:
                    self._stamps.popleft()
                if len(self._stamps) < self.rpm:
                    self._stamps.append(now)
                    return
                wait = 60.0 - (now - self._stamps[0])
            self._sleep(max(wait, 0.05))


_SHARED_LIMITERS: dict[int, RateLimiter] = {}
_LIMITER_LOCK = threading.Lock()


def shared_limiter(rpm: int) -> RateLimiter:
    """The process-wide limiter for an RPM setting.

    A rate limit protects a provider *account*, not an object. Giving each
    client its own limiter means every newly constructed client starts with an
    empty window and may immediately burst — which is exactly what happens when
    something builds a service per unit of work (the evaluation harness builds
    one per case). Clients with the same RPM therefore share one window.
    """
    with _LIMITER_LOCK:
        limiter = _SHARED_LIMITERS.get(rpm)
        if limiter is None:
            limiter = RateLimiter(rpm)
            _SHARED_LIMITERS[rpm] = limiter
        return limiter


def reset_shared_limiters() -> None:
    """Test helper: drop the process-wide limiters."""
    with _LIMITER_LOCK:
        _SHARED_LIMITERS.clear()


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

    def __init__(
        self,
        retries: int = 3,
        backoff_base: float = 2.0,
        rpm: int = 0,
        cache: ResponseCache | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.retries = retries
        self.backoff_base = backoff_base
        self.limiter = limiter or shared_limiter(rpm)
        self.cache = cache

    @property
    def model_id(self) -> str:
        """Identifies the model in usage records and cache keys."""
        return getattr(self, "model", "")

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
        key = self._cache_lookup_key(request)
        if key is not None:
            hit = self._from_cache(key, request)
            if hit is not None:
                return hit

        text, usage = self._with_backoff(request)
        try:
            parsed = request.response_model.model_validate_json(extract_json(text))
            self._store(key, text)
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
            # Cache under the *original* request: the repair prompt is an
            # implementation detail, and the repaired text is the right answer
            # to the question that was actually asked.
            self._store(key, text2)
            return LLMResponse(parsed=parsed, raw_text=text2, usage=usage, repaired=True)
        except (ValidationError, json.JSONDecodeError) as second_error:
            raise LLMValidationError(
                f"{self.provider} output failed schema validation twice for "
                f"{request.response_model.__name__}: {second_error}"
            ) from second_error

    # -- cache -----------------------------------------------------------------
    def _cache_lookup_key(self, request: LLMRequest) -> str | None:
        return None if self.cache is None else cache_key(self.provider, self.model_id, request)

    def _from_cache(self, key: str, request: LLMRequest) -> LLMResponse | None:
        text = self.cache.get(key)  # type: ignore[union-attr]
        if text is None:
            return None
        try:
            parsed = request.response_model.model_validate_json(extract_json(text))
        except (ValidationError, json.JSONDecodeError):
            # Schema drifted under a stale entry; ask the provider again.
            log.debug("Cached response no longer validates; refetching")
            return None
        log.debug("%s response served from cache", self.provider)
        return LLMResponse(
            parsed=parsed,
            raw_text=text,
            cached=True,
            usage=LLMUsage(provider=self.provider, model_id=self.model_id, cached_calls=1),
        )

    def _store(self, key: str | None, text: str) -> None:
        if key is not None and self.cache is not None:
            self.cache.put(key, text, self.provider, self.model_id)

    # -- internals -------------------------------------------------------------
    def _with_backoff(self, request: LLMRequest, user_override: str | None = None) -> tuple[str, LLMUsage]:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                self.limiter.acquire()
                return self._complete_text(request, user_override=user_override)
            except LLMRateLimitError as exc:
                last = exc
                if attempt == self.retries:
                    break
                delay = self.backoff_base * (2**attempt) + random.uniform(0, 1)
                log.info("%s rate-limited; retry %d/%d in %.1fs", self.provider, attempt + 1, self.retries, delay)
                time.sleep(delay)
        raise LLMError(f"{self.provider}: rate limit persisted after {self.retries} retries") from last
