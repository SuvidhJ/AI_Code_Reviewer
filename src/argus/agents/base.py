"""Agent protocol and prompt rendering for LLM reviewer agents.

An ``Agent`` consumes an ``Envelope[AgentTask]`` and returns an
``Envelope[AgentReport]``. This uniform contract is what the transport layer
dispatches — the same agents run in-process or as queue workers unchanged.
"""

from __future__ import annotations

import logging
from typing import Protocol

from ..llm.base import BaseLLMClient, LLMError
from ..schemas.common import FindingSource
from ..schemas.findings import (
    AgentFindingsOutput,
    Finding,
    LLMFindingDraft,
    compute_fingerprint,
)
from ..schemas.llm import LLMRequest
from ..schemas.review import AgentReport, AgentTask, Envelope
from .agentic import render_tools_section, run_investigation
from .toolbox import ReviewToolbox

log = logging.getLogger(__name__)


class Agent(Protocol):
    role: str

    def handle(self, envelope: Envelope[AgentTask]) -> Envelope[AgentReport]: ...


def render_user_prompt(task: AgentTask, max_rounds: int = 2, max_requests: int = 4) -> str:
    """Assemble the user message: code, facts, prior findings, and memory context.

    Files are line-numbered so the model can cite exact locations (and the fake
    client can key on them). Volatile per-task content goes here; the stable
    system prompt stays cacheable.
    """
    sections: list[str] = []

    # 1. Files under review (line-numbered).
    file_blocks = []
    for f in task.files:
        numbered = "\n".join(f"{i}| {line}" for i, line in enumerate(f.content.splitlines(), start=1))
        file_blocks.append(f'<file path="{f.path}">\n{numbered}\n</file>')
    sections.append("## Code under review\n" + "\n\n".join(file_blocks))

    # 2. Static-analysis facts (metrics ground the LLM).
    if task.facts:
        fact_lines = []
        for fact in task.facts:
            if fact.symbol and fact.metrics:
                metrics = ", ".join(f"{k}={int(v) if v == int(v) else v}" for k, v in fact.metrics.items())
                fact_lines.append(f"- {fact.kind} `{fact.symbol}` (L{fact.start_line}-{fact.end_line}): {metrics}")
        if fact_lines:
            sections.append("## Code facts (from static analysis)\n" + "\n".join(fact_lines))

    # 3. Already-reported issues (avoid duplicates).
    if task.ast_findings:
        lines = [f"- [{f.rule_id}] {f.file}:{f.start_line} {f.title}" for f in task.ast_findings]
        sections.append("## Already reported by static analysis (do not duplicate)\n" + "\n".join(lines))

    # 4. Retrieved cross-file context.
    if task.context_chunks:
        chunks = []
        for c in task.context_chunks:
            label = f"{c.file}::{c.symbol}" if c.symbol else c.file
            chunks.append(f"<context from=\"{label}\">\n{c.text}\n</context>")
        sections.append("## Related code (retrieved for context)\n" + "\n\n".join(chunks))

    # 5. Cross-file impact — who breaks if this code changes.
    if task.impact:
        blocks = []
        for imp in task.impact:
            hidden = imp.total_sites - len(imp.call_sites)
            more = f" (+{hidden} more)" if hidden > 0 else ""
            sites = "\n".join(
                f"  - {s.file}:{s.line}" + (f" in `{s.caller}`" if s.caller else "") + f": {s.text}"
                for s in imp.call_sites
            )
            blocks.append(
                f"`{imp.symbol}` ({imp.file}) — {imp.total_sites} reference(s) elsewhere{more}:\n{sites}"
            )
        sections.append(
            "## Callers of the code under review\n"
            "These are textual references found elsewhere in the repository, so a few may be "
            "unrelated same-named calls — check before relying on one. Use them to judge "
            "whether this code is safe for the callers that depend on it: changed signatures, "
            "new failure modes, altered return values or contracts.\n\n"
            + "\n\n".join(blocks)
        )

    # 6. Memory: guidelines + prior team decisions (the learning signal in prompts).
    mem = task.memory
    if mem.guidelines:
        sections.append(f"## Team review guidelines (v{mem.guidelines_version})\n{mem.guidelines}")
    if mem.exemplars:
        ex_lines = []
        for ex in mem.exemplars:
            verdict = ex.verdict.value.upper()
            edit = f" Reviewer's correction: {ex.edit_text}" if ex.edit_text else ""
            ex_lines.append(f"- [{verdict}] ({ex.category.value}) {ex.title}: {ex.message[:200]}{edit}")
        sections.append(
            "## Prior team decisions on similar findings\n"
            "Use these to calibrate: prefer to raise findings like ACCEPTED ones, and "
            "hold a higher bar for findings like REJECTED ones.\n" + "\n".join(ex_lines)
        )

    # 7. Agentic investigation (ADR-0008) — offered only when the task allows it.
    if task.agentic:
        sections.append(render_tools_section(max_rounds, max_requests))

    sections.append(
        "## Task\nReview the code above for issues in your specialty only. "
        "Return findings as structured output."
    )
    return "\n\n".join(sections)


class LLMReviewAgent:
    """A specialist reviewer backed by an LLM and a versioned prompt."""

    def __init__(
        self,
        role: str,
        system_prompt: str,
        client: BaseLLMClient,
        max_output_tokens: int = 4096,
        max_rounds: int = 2,
        max_requests_per_round: int = 4,
        max_file_kb: int = 400,
    ) -> None:
        self.role = role
        self.system_prompt = system_prompt
        self.client = client
        self.max_output_tokens = max_output_tokens
        self.max_rounds = max_rounds
        self.max_requests_per_round = max_requests_per_round
        self.max_file_kb = max_file_kb

    def handle(self, envelope: Envelope[AgentTask]) -> Envelope[AgentReport]:
        task = envelope.payload
        report = self._review(task)
        return Envelope[AgentReport](
            run_id=envelope.run_id,
            sender=self.role,
            recipient="orchestrator",
            payload=report,
        )

    def _review(self, task: AgentTask) -> AgentReport:
        request = LLMRequest(
            system=self.system_prompt,
            user=render_user_prompt(task, self.max_rounds, self.max_requests_per_round),
            response_model=AgentFindingsOutput,
            max_output_tokens=self.max_output_tokens,
        )
        toolbox = None
        if task.agentic and task.repo_root:
            # Built per task so queue workers investigate their own checkout.
            toolbox = ReviewToolbox(task.repo_root, max_file_kb=self.max_file_kb)
        try:
            response, usage = run_investigation(
                self.client, request, toolbox,
                max_rounds=self.max_rounds if toolbox else 0,
                max_requests_per_round=self.max_requests_per_round,
            )
        except LLMError as exc:
            log.error("Agent %s LLM error: %s", self.role, exc)
            return AgentReport(
                task_id=task.task_id, run_id=task.run_id, agent_role=self.role,
                error=str(exc), prompt_version=task.prompt_version,
            )

        output: AgentFindingsOutput = response.parsed  # type: ignore[assignment]
        known_files = {f.path for f in task.files}
        findings = []
        for draft in output.findings:
            if draft.file not in known_files:
                log.warning(
                    "Agent %s cited a file not under review (%r); dropping finding %r",
                    self.role, draft.file, draft.title,
                )
                continue
            findings.append(self._to_finding(task, draft))
        return AgentReport(
            task_id=task.task_id,
            run_id=task.run_id,
            agent_role=self.role,
            findings=findings,
            summary=output.summary,
            usage=usage,
            prompt_version=task.prompt_version,
        )

    def _to_finding(self, task: AgentTask, draft: LLMFindingDraft) -> Finding:
        file_source = {f.path: f.content for f in task.files}
        source_text = file_source.get(draft.file, "")
        # Clamp cited lines to the file — models occasionally overshoot.
        n_lines = max(1, len(source_text.splitlines()))
        start = min(max(1, draft.start_line), n_lines)
        end = min(max(start, draft.end_line), n_lines)
        snippet = self._snippet(source_text, start, end)
        symbol = self._symbol_for(task, draft.file, start)
        fingerprint = compute_fingerprint(
            FindingSource.LLM, draft.category, None, draft.file, symbol, snippet or draft.title
        )
        return Finding(
            fingerprint=fingerprint,
            source=FindingSource.LLM,
            agent_role=self.role,
            rule_id=None,
            category=draft.category,
            severity=draft.severity,
            confidence=draft.confidence,
            title=draft.title,
            message=draft.message,
            file=draft.file,
            start_line=start,
            end_line=end,
            symbol=symbol,
            snippet=snippet,
            suggestion=draft.suggestion,
        )

    @staticmethod
    def _snippet(source: str, start: int, end: int) -> str | None:
        if not source:
            return None
        lines = source.splitlines()
        return "\n".join(lines[max(0, start - 1) : max(start, end)]) or None

    @staticmethod
    def _symbol_for(task: AgentTask, file: str, line: int) -> str | None:
        best, best_span = None, 10**9
        for fact in task.facts:
            if fact.file == file and fact.symbol and fact.start_line <= line <= fact.end_line:
                span = fact.end_line - fact.start_line
                if span < best_span:
                    best, best_span = fact.symbol, span
        return best
