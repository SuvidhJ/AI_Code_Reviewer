"""Findings, code facts, and fingerprinting.

The fingerprint is the stable identity of a finding across review runs: feedback
attaches to fingerprints, and calibration/suppression are keyed off them. Line
numbers are deliberately excluded so that reformatting or moving unrelated code
does not orphan feedback; changing the flagged code itself does.
"""

from __future__ import annotations

import hashlib
import re
import uuid

from pydantic import BaseModel, Field

from .common import Category, FindingSource, Severity, ToolName, VerifyVerdict

_WS = re.compile(r"\s+")


def normalize_snippet(snippet: str) -> str:
    """Whitespace-insensitive normal form of a code snippet."""
    return _WS.sub(" ", snippet).strip()


def compute_fingerprint(
    source: FindingSource,
    category: Category,
    rule_id: str | None,
    file: str,
    symbol: str | None,
    snippet: str,
) -> str:
    material = "|".join(
        [
            source.value,
            category.value,
            rule_id or "-",
            file,
            symbol or "-",
            normalize_snippet(snippet),
        ]
    )
    return hashlib.sha256(material.encode()).hexdigest()[:16]


class CodeFact(BaseModel):
    """A deterministic, per-symbol fact produced by the AST engine."""

    fact_id: str
    file: str
    symbol: str | None = None  # dotted qualname, e.g. "mod.Class.method"
    kind: str  # module | class | function | method
    start_line: int
    end_line: int
    metrics: dict[str, float] = Field(default_factory=dict)  # complexity, loc, args, depth...
    imports: list[str] = Field(default_factory=list)  # module-level facts only
    calls: list[str] = Field(default_factory=list)  # names called within the symbol


class Finding(BaseModel):
    """A single review finding — the atom of the whole system."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    fingerprint: str
    source: FindingSource
    agent_role: str
    rule_id: str | None = None  # set for AST findings
    category: Category
    severity: Severity
    confidence: float = 1.0  # AST findings are certain; LLM findings self-report
    title: str
    message: str
    file: str
    start_line: int
    end_line: int
    symbol: str | None = None
    snippet: str | None = None
    suggestion: str | None = None  # proposed fix (free text or diff)
    evidence: list[str] = Field(default_factory=list)  # fact_ids / chunk_ids used

    # Set by the orchestrator during aggregation:
    acceptance_prob: float | None = None
    rank_score: float = 0.0
    suppressed: bool = False
    suppress_reason: str | None = None
    # Set by the verification pass (LLM findings only; AST findings are certain):
    verified: bool = False
    verify_reason: str | None = None


class LLMFindingDraft(BaseModel):
    """What a reviewer LLM must return per finding.

    Deliberately flat with primitive/enum fields only, for maximum structured-
    output compatibility across providers (Gemini, Claude, OpenAI-compatible,
    local models). The agent converts drafts into full ``Finding`` objects.
    """

    category: Category
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0, description="How confident you are this is a real, actionable issue")
    title: str = Field(description="One-line summary of the issue")
    message: str = Field(description="Explanation: why this is a problem and its impact")
    file: str = Field(description="Repository-relative path of the affected file")
    start_line: int = Field(ge=1, description="First affected line number")
    end_line: int = Field(ge=1, description="Last affected line number")
    suggestion: str | None = Field(default=None, description="Concrete fix suggestion, if you have one")


class ToolRequest(BaseModel):
    """One read-only investigation request (ADR-0008).

    Flat primitive fields shared across tools for cross-provider structured-
    output compatibility; irrelevant fields stay at their defaults.
    """

    tool: ToolName
    path: str = Field(default="", description="read_file / list_files: repo-relative path")
    pattern: str = Field(default="", description="grep: Python regex to search for")
    query: str = Field(default="", description="search_code: natural-language or code query")
    start_line: int = Field(default=0, description="read_file: first line (0 = start)")
    end_line: int = Field(default=0, description="read_file: last line (0 = default window)")


_REQUESTS_DESC = (
    "Investigation tools to run before you finalize (leave EMPTY when you have "
    "enough context). Results are appended and you answer again next round."
)


class AgentFindingsOutput(BaseModel):
    """Structured-output envelope a reviewer LLM must produce."""

    findings: list[LLMFindingDraft] = Field(default_factory=list)
    summary: str = Field(default="", description="2-3 sentence overall assessment of the reviewed code")
    requests: list[ToolRequest] = Field(default_factory=list, description=_REQUESTS_DESC)


class VerificationItem(BaseModel):
    """The verifier's judgment on one candidate finding.

    Flat primitive/enum fields only — same cross-provider structured-output
    constraint as :class:`LLMFindingDraft`.
    """

    finding_ref: str = Field(description="The ref shown for this finding in the prompt, e.g. 'F1'")
    verdict: VerifyVerdict = Field(description="confirm if the issue is real; reject if it is a false positive")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Calibrated probability that the finding is a real, actionable issue",
    )
    reason: str = Field(description="One sentence citing the evidence for the verdict")


class VerificationOutput(BaseModel):
    """Structured-output envelope the verification pass must produce."""

    items: list[VerificationItem] = Field(default_factory=list)
    requests: list[ToolRequest] = Field(default_factory=list, description=_REQUESTS_DESC)
