"""Feedback and memory contracts (ADR-0004)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from .common import Category, Verdict


class FeedbackEvent(BaseModel):
    """A reviewer's verdict on a finding, addressed by fingerprint."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    fingerprint: str
    verdict: Verdict
    author: str = "reviewer"
    edit_text: str | None = None  # for verdict=edit: the reviewer's corrected suggestion
    note: str | None = None  # optional free-text rationale
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Exemplar(BaseModel):
    """A past feedback decision retrieved as prompt context for reviewers."""

    verdict: Verdict
    category: Category
    title: str
    message: str
    file: str
    snippet: str | None = None
    edit_text: str | None = None
    note: str | None = None
    similarity: float = 0.0


class CategoryStat(BaseModel):
    """Posterior acceptance summary for one (category) or (category, agent) key."""

    category: Category
    agent_role: str | None = None
    acceptance_prob: float
    accepts: float
    rejects: float
    n: int  # direct observations


class MemoryContext(BaseModel):
    """Everything the memory subsystem contributes to an agent's prompt."""

    guidelines: str = ""
    guidelines_version: int = 0
    exemplars: list[Exemplar] = Field(default_factory=list)
    category_stats: list[CategoryStat] = Field(default_factory=list)


class CalibrationDecision(BaseModel):
    """The calibration outcome for one finding (also used for explainability)."""

    fingerprint: str
    key_level: str  # fingerprint | rule | category_agent | category | global
    acceptance_prob: float
    upper_bound: float
    n_direct: int
    suppressed: bool = False
    suppress_reason: str | None = None
