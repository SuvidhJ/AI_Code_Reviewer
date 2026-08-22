"""Shared enums and constants used across all A2A contracts."""

from __future__ import annotations

from enum import StrEnum


class Category(StrEnum):
    SECURITY = "security"
    CORRECTNESS = "correctness"
    MAINTAINABILITY = "maintainability"
    PERFORMANCE = "performance"
    STYLE = "style"
    DOCS = "docs"


class Severity(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


SEVERITY_WEIGHTS: dict[Severity, float] = {
    Severity.CRITICAL: 5.0,
    Severity.HIGH: 3.0,
    Severity.MEDIUM: 2.0,
    Severity.LOW: 1.0,
    Severity.INFO: 0.5,
}


class Verdict(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"
    EDIT = "edit"


class FindingSource(StrEnum):
    AST = "ast"
    LLM = "llm"


class VerifyVerdict(StrEnum):
    CONFIRM = "confirm"
    REJECT = "reject"


class ToolName(StrEnum):
    """Read-only investigation tools an agent may request (ADR-0008)."""

    READ_FILE = "read_file"
    GREP = "grep"
    SEARCH_CODE = "search_code"
    LIST_FILES = "list_files"


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# Agent roles are open strings (new specialists can be added without touching
# schemas); the built-ins are named here for reference and queue naming.
ROLE_STATIC_ANALYSIS = "static_analysis"
ROLE_SECURITY = "security"
ROLE_CORRECTNESS = "correctness"
ROLE_MAINTAINABILITY = "maintainability"
ROLE_ORCHESTRATOR = "orchestrator"

REVIEWER_ROLES = (ROLE_SECURITY, ROLE_CORRECTNESS, ROLE_MAINTAINABILITY)

SCHEMA_VERSION = 1
