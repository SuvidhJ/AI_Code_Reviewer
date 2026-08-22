"""In-process contracts for the LLM layer (never cross the wire)."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel

from .review import LLMUsage


@dataclass
class LLMRequest:
    """A structured-output completion request, provider-agnostic."""

    system: str
    user: str
    response_model: type[BaseModel]
    max_output_tokens: int = 4096
    # Optional stable-prefix hint: adapters that support prompt caching may mark
    # `system` as cacheable. Purely advisory.
    cache_system: bool = True


@dataclass
class LLMResponse:
    parsed: BaseModel
    raw_text: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    repaired: bool = False  # True if the repair retry was needed
    cached: bool = False  # served from the response cache; no request was made
