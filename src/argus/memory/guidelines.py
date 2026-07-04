"""Guideline distillation (ADR-0004, mechanism 3).

Compresses accumulated feedback into a short team-guidelines document via one
LLM pass. The document is versioned and injected into every reviewer prompt, so
sparse individual decisions become durable, cache-friendly prompt guidance.
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from ..llm.base import BaseLLMClient
from ..schemas.llm import LLMRequest
from .models import FeedbackRow

log = logging.getLogger(__name__)

_SYSTEM = (
    "You distill a code-review team's accept/reject/edit feedback into a short list "
    "of durable review guidelines. Focus on stable preferences, not one-offs. Output "
    "a concise markdown bullet list (max 10 bullets). Each bullet states a rule the "
    "reviewers should follow, phrased as guidance to a reviewer."
)


class GuidelinesOutput(BaseModel):
    guidelines_markdown: str = Field(description="A concise markdown bullet list of review guidelines")


def _format_feedback(rows: list[FeedbackRow]) -> str:
    lines: list[str] = []
    for r in rows:
        verdict = r.verdict.upper()
        detail = f" (edit: {r.edit_text})" if r.edit_text else ""
        note = f" note: {r.note}" if r.note else ""
        lines.append(f"- {verdict} [{r.category}] {r.title}: {r.message[:160]}{detail}{note}")
    return "\n".join(lines)


def distill_guidelines(client: BaseLLMClient, rows: list[FeedbackRow], max_output_tokens: int = 1024) -> str:
    if not rows:
        return ""
    user = (
        "Here are recent review decisions (verdict, category, finding, and any reviewer edit/note). "
        "Distill the team's stable preferences into guidelines.\n\n"
        f"{_format_feedback(rows)}"
    )
    request = LLMRequest(
        system=_SYSTEM,
        user=user,
        response_model=GuidelinesOutput,
        max_output_tokens=max_output_tokens,
    )
    try:
        response = client.complete_structured(request)
        return response.parsed.guidelines_markdown.strip()  # type: ignore[attr-defined]
    except Exception as exc:
        log.warning("Guideline distillation failed: %s", exc)
        return ""
