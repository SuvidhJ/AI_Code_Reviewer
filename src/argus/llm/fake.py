"""Deterministic fake LLM (tests, CI, offline demo).

Content-sensitive but fully deterministic: it scans the code blocks in the
rendered prompt for role-specific trigger substrings and emits findings for
them. Same prompt → same output, which is what lets the integration tests
assert exact learning-loop behaviour (suppression, rank moves) end to end.
"""

from __future__ import annotations

import re
from enum import Enum
from types import UnionType
from typing import Union, get_args, get_origin

from pydantic import BaseModel

from ..schemas.common import Category, Severity, ToolName, VerifyVerdict
from ..schemas.findings import (
    AgentFindingsOutput,
    LLMFindingDraft,
    ToolRequest,
    VerificationItem,
    VerificationOutput,
)
from ..schemas.llm import LLMRequest
from ..schemas.review import LLMUsage
from .base import BaseLLMClient

_FILE_BLOCK = re.compile(r'<file path="([^"]+)">\n(.*?)</file>', re.DOTALL)
_NUMBERED = re.compile(r"^\s*(\d+)\| (.*)$")
_CANDIDATE = re.compile(r'<candidate ref="(F\d+)"[^>]*confidence=([0-9.]+)[^>]*>(.*?)</candidate>', re.DOTALL)
# Deterministic test hook: the fake verifier rejects any candidate whose flagged
# code carries this marker; everything else is confirmed at its own confidence
# so pipeline numbers are identical with and without the verification pass.
_FAKE_REJECT_MARKER = "argus: fp"
# Deterministic agentic hook (ADR-0008): `# argus: investigate <path>` in the
# reviewed code makes the fake request read_file(<path>) on its first round,
# exercising the full investigation loop offline.
_INVESTIGATE = re.compile(r"argus: investigate ([\w./-]+)")
_RESULTS_SECTION = "## Investigation results"


def _investigation_requests(user: str) -> list[ToolRequest]:
    if _RESULTS_SECTION in user:  # results delivered — finish this round
        return []
    return [
        ToolRequest(tool=ToolName.READ_FILE, path=path)
        for path in dict.fromkeys(_INVESTIGATE.findall(user))
    ]

# (trigger substring, category, severity, title, message, suggestion)
_TRIGGERS: dict[str, list[tuple[str, Category, Severity, str, str, str | None]]] = {
    "security": [
        (
            "password =",
            Category.SECURITY,
            Severity.HIGH,
            "Hardcoded credential",
            "A credential appears to be hardcoded in source. Secrets in code leak via VCS history and builds.",
            "Load the secret from the environment or a secrets manager.",
        ),
        (
            "verify=false",
            Category.SECURITY,
            Severity.HIGH,
            "TLS certificate verification disabled",
            "Disabling certificate verification exposes the connection to man-in-the-middle attacks.",
            "Remove verify=False; pin an internal CA bundle if needed.",
        ),
        (
            "execute(f",
            Category.SECURITY,
            Severity.CRITICAL,
            "SQL built from an f-string",
            "Interpolating values into SQL enables injection.",
            "Use parameterized queries (placeholders) instead of string formatting.",
        ),
        (
            "random.",
            Category.SECURITY,
            Severity.MEDIUM,
            "Non-cryptographic randomness in a sensitive value",
            "The random module is predictable; unsuitable for tokens or secrets.",
            "Use the secrets module.",
        ),
    ],
    "correctness": [
        (
            "== none",
            Category.CORRECTNESS,
            Severity.LOW,
            "Equality comparison with None",
            "Comparing to None with == invokes __eq__ and can behave unexpectedly.",
            "Use `is None` / `is not None`.",
        ),
        (
            "datetime.now(",
            Category.CORRECTNESS,
            Severity.MEDIUM,
            "Naive datetime",
            "datetime.now() without a timezone yields naive timestamps that break across zones/DST.",
            "Use datetime.now(timezone.utc).",
        ),
        (
            "range(len(",
            Category.CORRECTNESS,
            Severity.LOW,
            "Index-based iteration",
            "Iterating via range(len(...)) is error-prone (off-by-one, stale index).",
            "Iterate directly or use enumerate().",
        ),
    ],
    "maintainability": [
        (
            "global ",
            Category.MAINTAINABILITY,
            Severity.MEDIUM,
            "Mutable global state",
            "Functions mutating globals are hard to test and reason about.",
            "Pass state explicitly or encapsulate it in a class.",
        ),
        (
            "print(",
            Category.MAINTAINABILITY,
            Severity.LOW,
            "print() used for diagnostics",
            "Library code should use logging so callers control verbosity and sinks.",
            "Replace with the logging module.",
        ),
        (
            "# todo",
            Category.MAINTAINABILITY,
            Severity.INFO,
            "Stale TODO",
            "TODO markers without tickets rot; track them or resolve them.",
            None,
        ),
    ],
}

_CONFIDENCE = {
    Severity.CRITICAL: 0.95,
    Severity.HIGH: 0.9,
    Severity.MEDIUM: 0.75,
    Severity.LOW: 0.6,
    Severity.INFO: 0.5,
}


class FakeLLMClient(BaseLLMClient):
    provider = "fake"

    def __init__(self) -> None:
        super().__init__(retries=0)
        self.requests: list[LLMRequest] = []  # test/demo introspection

    def _complete_text(self, request: LLMRequest, user_override: str | None = None) -> tuple[str, LLMUsage]:
        self.requests.append(request)
        user = user_override or request.user
        usage = LLMUsage(
            provider=self.provider,
            model_id="fake-1",
            input_tokens=(len(request.system) + len(user)) // 4,
            output_tokens=128,
            calls=1,
        )
        if request.response_model is AgentFindingsOutput:
            return self._review(request.system, user).model_dump_json(), usage
        if request.response_model is VerificationOutput:
            return self._verify(user).model_dump_json(), usage
        return self._generic(request.response_model, user).model_dump_json(), usage

    # -- verifier behaviour ------------------------------------------------------
    @staticmethod
    def _verify(user: str) -> VerificationOutput:
        requests = _investigation_requests(user)
        if requests:
            return VerificationOutput(items=[], requests=requests)
        items = []
        for ref, confidence, body in _CANDIDATE.findall(user):
            if _FAKE_REJECT_MARKER in body:
                items.append(
                    VerificationItem(
                        finding_ref=ref,
                        verdict=VerifyVerdict.REJECT,
                        confidence=0.1,
                        reason=f"flagged code is marked {_FAKE_REJECT_MARKER!r}",
                    )
                )
            else:
                items.append(
                    VerificationItem(
                        finding_ref=ref,
                        verdict=VerifyVerdict.CONFIRM,
                        confidence=float(confidence),
                        reason="confirmed by fake verifier",
                    )
                )
        return VerificationOutput(items=items)

    # -- reviewer behaviour ----------------------------------------------------
    def _review(self, system: str, user: str) -> AgentFindingsOutput:
        role = self._role_from(system)
        triggers = _TRIGGERS.get(role, [])
        drafts: list[LLMFindingDraft] = []
        for path, body in _FILE_BLOCK.findall(user):
            seen: set[str] = set()
            for raw in body.splitlines():
                m = _NUMBERED.match(raw)
                if not m:
                    continue
                lineno, code = int(m.group(1)), m.group(2).lower()
                for trigger, category, severity, title, message, suggestion in triggers:
                    if trigger in code and trigger not in seen:
                        seen.add(trigger)
                        drafts.append(
                            LLMFindingDraft(
                                category=category,
                                severity=severity,
                                confidence=_CONFIDENCE[severity],
                                title=title,
                                message=message,
                                file=path,
                                start_line=lineno,
                                end_line=lineno,
                                suggestion=suggestion,
                            )
                        )
        summary = f"{role} review: {len(drafts)} issue(s) flagged." if drafts else f"{role} review: no issues found."
        return AgentFindingsOutput(
            findings=drafts, summary=summary, requests=_investigation_requests(user)
        )

    @staticmethod
    def _role_from(system: str) -> str:
        first = system.splitlines()[0].lower() if system else ""
        for role in _TRIGGERS:
            if role in first:
                return role
        return "correctness"

    # -- generic structured output (distillation etc.) --------------------------
    def _generic(self, model: type[BaseModel], user: str) -> BaseModel:
        kwargs = {}
        for name, field in model.model_fields.items():
            if not field.is_required():
                continue
            kwargs[name] = self._default_for(field.annotation, name, user)
        return model.model_validate(kwargs)

    def _default_for(self, annotation, name: str, user: str):
        origin = get_origin(annotation)
        if origin in (Union, UnionType):
            annotation = get_args(annotation)[0]
            origin = get_origin(annotation)
        if annotation is str:
            if "guideline" in name.lower():
                return self._distill(user)
            return f"fake {name}"
        if annotation in (int, float):
            return 1
        if annotation is bool:
            return False
        if origin is list:
            return []
        if origin is dict:
            return {}
        if isinstance(annotation, type) and issubclass(annotation, Enum):
            return next(iter(annotation))
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return self._generic(annotation, user)
        return None

    @staticmethod
    def _distill(user: str) -> str:
        lines = [ln.strip() for ln in user.splitlines() if "REJECTED" in ln or "ACCEPTED" in ln]
        if not lines:
            return "- No stable feedback patterns yet."
        bullets = []
        for ln in lines[:8]:
            polarity = "avoid flagging" if "REJECTED" in ln else "keep flagging"
            bullets.append(f"- Team preference: {polarity} — {ln[:160]}")
        return "\n".join(bullets)
