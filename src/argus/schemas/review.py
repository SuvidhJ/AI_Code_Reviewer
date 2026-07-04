"""Review pipeline contracts: requests, tasks, reports, and the A2A envelope."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Generic, TypeVar

from pydantic import BaseModel, Field

from .common import SCHEMA_VERSION, RunStatus
from .feedback import MemoryContext
from .findings import CodeFact, Finding

T = TypeVar("T", bound=BaseModel)


def new_id() -> str:
    return uuid.uuid4().hex


class Envelope(BaseModel, Generic[T]):
    """Versioned wrapper for every message that crosses an agent boundary."""

    message_id: str = Field(default_factory=new_id)
    run_id: str
    sender: str
    recipient: str
    schema_version: int = SCHEMA_VERSION
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    payload: T


class ReviewRequest(BaseModel):
    run_id: str = Field(default_factory=new_id)
    repo_path: str
    repo_id: str | None = None  # index namespace; defaults to directory name
    target_files: list[str] | None = None  # repo-relative; None = all indexed python files
    agents: list[str] | None = None  # override enabled reviewer roles


class FilePayload(BaseModel):
    path: str  # repo-relative
    content: str


class ContextChunk(BaseModel):
    chunk_id: str
    file: str
    symbol: str | None = None
    text: str
    score: float = 0.0


class AgentTask(BaseModel):
    """Unit of work dispatched to one reviewer agent."""

    task_id: str = Field(default_factory=new_id)
    run_id: str
    agent_role: str
    repo_id: str
    files: list[FilePayload]
    facts: list[CodeFact] = Field(default_factory=list)
    ast_findings: list[Finding] = Field(default_factory=list)  # already-flagged, don't duplicate
    context_chunks: list[ContextChunk] = Field(default_factory=list)
    memory: MemoryContext = Field(default_factory=MemoryContext)
    prompt_version: str = "v1"


class LLMUsage(BaseModel):
    provider: str = ""
    model_id: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def add(self, other: LLMUsage) -> LLMUsage:
        return LLMUsage(
            provider=other.provider or self.provider,
            model_id=other.model_id or self.model_id,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            calls=self.calls + other.calls,
        )


class AgentReport(BaseModel):
    """A reviewer agent's reply for one task."""

    task_id: str
    run_id: str
    agent_role: str
    findings: list[Finding] = Field(default_factory=list)
    summary: str = ""
    usage: LLMUsage | None = None
    prompt_version: str = ""
    error: str | None = None


class ReportStats(BaseModel):
    files_reviewed: int = 0
    findings_total: int = 0
    findings_suppressed: int = 0
    by_severity: dict[str, int] = Field(default_factory=dict)
    by_category: dict[str, int] = Field(default_factory=dict)
    by_agent: dict[str, int] = Field(default_factory=dict)
    usage: LLMUsage = Field(default_factory=LLMUsage)
    duration_seconds: float = 0.0


class ReviewReport(BaseModel):
    run_id: str
    repo_id: str
    status: RunStatus = RunStatus.COMPLETED
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    findings: list[Finding] = Field(default_factory=list)  # ranked, visible
    suppressed: list[Finding] = Field(default_factory=list)  # appendix, never dropped
    agent_summaries: dict[str, str] = Field(default_factory=dict)
    stats: ReportStats = Field(default_factory=ReportStats)
    error: str | None = None
