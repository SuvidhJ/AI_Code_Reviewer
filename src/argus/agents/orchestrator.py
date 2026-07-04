"""The orchestrator: plan → static pass → dispatch → aggregate → calibrate → rank.

This is where AST findings and LLM findings become one ranked, deduplicated,
calibrated report. It is transport-agnostic (dispatch goes through a
``TaskDispatcher``) and provider-agnostic (agents wrap an ``LLMClient``).
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from pathlib import Path

from ..analysis import ASTAnalyzer
from ..config import Settings
from ..memory import MemoryService
from ..rag import Indexer
from ..rag.retriever import HybridRetriever
from ..schemas.common import SEVERITY_WEIGHTS, RunStatus
from ..schemas.findings import Finding
from ..schemas.review import (
    AgentReport,
    AgentTask,
    Envelope,
    FilePayload,
    LLMUsage,
    ReportStats,
    ReviewReport,
    ReviewRequest,
)
from ..transport.base import TaskDispatcher

log = logging.getLogger(__name__)


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        dispatcher: TaskDispatcher,
        memory: MemoryService,
        indexer: Indexer | None = None,
    ) -> None:
        self.settings = settings
        self.dispatcher = dispatcher
        self.memory = memory
        self.analyzer = ASTAnalyzer()
        self.indexer = indexer or Indexer(settings)

    def review(self, request: ReviewRequest) -> ReviewReport:
        started = time.time()
        repo_path = Path(request.repo_path).resolve()
        repo_id = request.repo_id or repo_path.name
        roles = request.agents or self.settings.enabled_agents

        files = self._collect_files(repo_path, request.target_files)
        if not files:
            return ReviewReport(
                run_id=request.run_id, repo_id=repo_id, status=RunStatus.COMPLETED,
                error="No Python files found to review.",
            )

        # 1. Static pass — facts + AST findings.
        ast_findings: list[Finding] = []
        facts_by_file = {}
        for fp in files:
            analysis = self.analyzer.analyze(fp.path, fp.content)
            ast_findings.extend(analysis.findings)
            facts_by_file[fp.path] = analysis.facts

        # 2. Build retriever if an index exists (best-effort; review still works without).
        retriever = self._maybe_retriever(repo_id)

        # 3. Assemble one AgentTask per (role) covering all files.
        all_facts = [f for facts in facts_by_file.values() for f in facts]
        envelopes: list[Envelope[AgentTask]] = []
        for role in roles:
            task = self._build_task(request, repo_id, role, files, all_facts, ast_findings, retriever)
            envelopes.append(
                Envelope[AgentTask](run_id=request.run_id, sender="orchestrator", recipient=role, payload=task)
            )

        # 4. Fan out to reviewer agents.
        reports = self.dispatcher.dispatch(envelopes)

        # 5. Aggregate everything into one report.
        return self._aggregate(request, repo_id, ast_findings, reports, len(files), started)

    # -- steps -----------------------------------------------------------------
    def _collect_files(self, repo_path: Path, target_files: list[str] | None) -> list[FilePayload]:
        from ..rag.indexer import iter_python_files

        if target_files:
            paths = [repo_path / t for t in target_files]
        else:
            paths = iter_python_files(repo_path)
        payloads: list[FilePayload] = []
        for p in paths:
            if p.exists() and p.suffix == ".py":
                rel = str(p.relative_to(repo_path)) if p.is_relative_to(repo_path) else p.name
                payloads.append(FilePayload(path=rel, content=p.read_text(encoding="utf-8", errors="replace")))
        return payloads

    def _maybe_retriever(self, repo_id: str) -> HybridRetriever | None:
        try:
            retriever = self.indexer.build_retriever(repo_id)
            return retriever if retriever.bm25.docs else None
        except Exception as exc:
            log.info("No retriever for %s (%s); reviewing without cross-file context", repo_id, exc)
            return None

    def _build_task(
        self, request, repo_id, role, files, all_facts, ast_findings, retriever,
    ) -> AgentTask:
        context_chunks = []
        if retriever is not None:
            query = self._retrieval_query(role, files)
            reviewed = {f.path for f in files}
            context_chunks = retriever.retrieve(query, self.settings.retrieval_top_k, exclude_files=reviewed)
            context_chunks = self._trim_context(context_chunks)

        query_text = " ".join(f.path for f in files)
        memory = self.memory.build_context(repo_id, role, query_text)
        return AgentTask(
            run_id=request.run_id,
            agent_role=role,
            repo_id=repo_id,
            files=files,
            facts=all_facts,
            ast_findings=ast_findings,
            context_chunks=context_chunks,
            memory=memory,
            prompt_version=self.settings.prompt_version_for(role),
        )

    def _retrieval_query(self, role: str, files: list[FilePayload]) -> str:
        head = "\n".join(f.content[:600] for f in files[:3])
        return f"{role} review of:\n{head}"

    def _trim_context(self, chunks):
        budget = self.settings.context_char_budget
        kept, used = [], 0
        for c in chunks:
            if used + len(c.text) > budget:
                break
            kept.append(c)
            used += len(c.text)
        return kept

    def _aggregate(
        self, request, repo_id, ast_findings, reports, files_reviewed, started,
    ) -> ReviewReport:
        llm_findings: list[Finding] = []
        summaries: dict[str, str] = {}
        usage = LLMUsage()
        errors: list[str] = []
        for env in reports:
            report: AgentReport = env.payload
            if report.error:
                errors.append(f"{report.agent_role}: {report.error}")
            llm_findings.extend(report.findings)
            if report.summary:
                summaries[report.agent_role] = report.summary
            if report.usage:
                usage = usage.add(report.usage)

        # Dedup by fingerprint: AST findings win over LLM duplicates (they're certain).
        merged = self._dedup(ast_findings + llm_findings)

        # Calibrate + rank each finding.
        visible: list[Finding] = []
        suppressed: list[Finding] = []
        for finding in merged:
            decision = self.memory.calibrate(repo_id, finding)
            finding.acceptance_prob = decision.acceptance_prob
            weight = SEVERITY_WEIGHTS[finding.severity]
            finding.rank_score = weight * decision.acceptance_prob * finding.confidence
            if decision.suppressed:
                finding.suppressed = True
                finding.suppress_reason = decision.suppress_reason
                suppressed.append(finding)
            else:
                visible.append(finding)

        visible.sort(key=lambda f: f.rank_score, reverse=True)
        suppressed.sort(key=lambda f: f.rank_score, reverse=True)

        stats = self._stats(visible, suppressed, files_reviewed, usage, time.time() - started)
        report = ReviewReport(
            run_id=request.run_id,
            repo_id=repo_id,
            status=RunStatus.COMPLETED,
            findings=visible,
            suppressed=suppressed,
            agent_summaries=summaries,
            stats=stats,
            error="; ".join(errors) or None,
        )
        self.memory.store.save_report(report)
        return report

    @staticmethod
    def _dedup(findings: list[Finding]) -> list[Finding]:
        by_fp: dict[str, Finding] = {}
        for f in findings:
            existing = by_fp.get(f.fingerprint)
            if existing is None:
                by_fp[f.fingerprint] = f
            elif f.source.value == "ast" and existing.source.value != "ast":
                by_fp[f.fingerprint] = f  # prefer the certain AST finding
        return list(by_fp.values())

    @staticmethod
    def _stats(visible, suppressed, files_reviewed, usage, duration) -> ReportStats:
        by_sev: dict[str, int] = defaultdict(int)
        by_cat: dict[str, int] = defaultdict(int)
        by_agent: dict[str, int] = defaultdict(int)
        for f in visible:
            by_sev[f.severity.value] += 1
            by_cat[f.category.value] += 1
            by_agent[f.agent_role] += 1
        return ReportStats(
            files_reviewed=files_reviewed,
            findings_total=len(visible),
            findings_suppressed=len(suppressed),
            by_severity=dict(by_sev),
            by_category=dict(by_cat),
            by_agent=dict(by_agent),
            usage=usage,
            duration_seconds=round(duration, 3),
        )
