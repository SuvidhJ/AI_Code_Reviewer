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

from ..analysis import analyzer_for
from ..analysis.impact import ImpactAnalyzer
from ..config import Settings
from ..diff import DiffError, changed_source_lines
from ..ids import normalize_repo_id
from ..languages import Language, matches
from ..memory import MemoryService
from ..policy import EMPTY_POLICY, PolicyError, RepoPolicy, load_policy
from ..rag import Indexer
from ..rag.retriever import HybridRetriever
from ..schemas.common import SEVERITY_WEIGHTS, FindingSource, RunStatus
from ..schemas.feedback import MemoryContext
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
from .toolbox import ReviewToolbox
from .verifier import FindingVerifier

log = logging.getLogger(__name__)


def plan_batches(files: list[FilePayload], char_budget: int) -> list[list[FilePayload]]:
    """Greedily pack files into batches whose total content fits the budget.

    Every batch holds at least one file (an oversized single file still gets
    reviewed — size limits belong to file collection, not batching).
    """
    batches: list[list[FilePayload]] = []
    current: list[FilePayload] = []
    used = 0
    for f in files:
        size = len(f.content)
        if current and used + size > char_budget:
            batches.append(current)
            current, used = [], 0
        current.append(f)
        used += size
    if current:
        batches.append(current)
    return batches


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        dispatcher: TaskDispatcher,
        memory: MemoryService,
        indexer: Indexer | None = None,
        verifier: FindingVerifier | None = None,
    ) -> None:
        self.settings = settings
        self.dispatcher = dispatcher
        self.memory = memory
        self.indexer = indexer or Indexer(settings)
        self.verifier = verifier
        self.languages = settings.review_languages()

    def review(self, request: ReviewRequest) -> ReviewReport:
        started = time.time()
        repo_path = Path(request.repo_path).resolve()
        repo_id = normalize_repo_id(request.repo_id or repo_path.name)

        # The repository's own .argus.yaml, if it has one. An explicit --agent on
        # the command line still wins: the operator is standing right there.
        try:
            policy = load_policy(repo_path)
        except PolicyError as exc:
            return self._terminal(request, repo_id, RunStatus.FAILED, str(exc))
        languages = policy.resolved_languages(self.languages)
        roles = request.agents or policy.resolved_agents(self.settings.enabled_agents)

        # 0. Diff mode: scope the review to files/lines changed vs the base ref.
        changed_lines: dict[str, set[int]] | None = None
        target_files = request.target_files
        if request.diff_base:
            try:
                changed_lines = changed_source_lines(repo_path, request.diff_base, languages)
            except DiffError as exc:
                return self._terminal(request, repo_id, RunStatus.FAILED, str(exc))
            if not changed_lines:
                return self._terminal(
                    request, repo_id, RunStatus.COMPLETED,
                    f"No reviewable changes vs {request.diff_base!r}.",
                )
            target_files = sorted(changed_lines)

        files = self._collect_files(repo_path, target_files, languages, policy)
        if not files:
            return self._terminal(
                request, repo_id, RunStatus.COMPLETED, "No reviewable files found."
            )

        # 1. Static pass — facts + findings from whichever files have a
        # deterministic analyzer. Languages without one contribute neither, and
        # are reviewed by the LLM agents alone.
        findings_by_file: dict[str, list[Finding]] = {}
        facts_by_file: dict[str, list] = {}
        for fp in files:
            analyzer = analyzer_for(fp.path)
            if analyzer is None:
                findings_by_file[fp.path] = []
                facts_by_file[fp.path] = []
                continue
            analysis = analyzer.analyze(fp.path, fp.content)
            findings_by_file[fp.path] = self._apply_rule_policy(analysis.findings, policy)
            facts_by_file[fp.path] = analysis.facts
        ast_findings = [f for fs in findings_by_file.values() for f in fs]

        # 2. Build retriever if an index exists (best-effort; review still works without).
        retriever = self._maybe_retriever(repo_id)

        # 3. Batch files under the prompt budget; one AgentTask per (role, batch).
        batches = plan_batches(files, self.settings.task_char_budget)
        # One analyzer for the whole review: each batch needs its own scan, but
        # the repository listing and contents are the same every time.
        impact_analyzer = self._impact_analyzer(repo_path, languages)
        impact_by_batch = [
            self._impact(impact_analyzer, batch, facts_by_file) for batch in batches
        ]
        envelopes: list[Envelope[AgentTask]] = []
        for role in roles:
            query_text = " ".join(f.path for f in files)
            memory = self.memory.build_context(repo_id, role, query_text)
            memory = self._merge_guidelines(memory, policy)
            for batch, impact in zip(batches, impact_by_batch, strict=True):
                batch_facts = [f for fp in batch for f in facts_by_file[fp.path]]
                batch_ast = [f for fp in batch for f in findings_by_file[fp.path]]
                task = self._build_task(
                    request, repo_id, role, batch, batch_facts, batch_ast, retriever, memory,
                    impact,
                )
                envelopes.append(
                    Envelope[AgentTask](run_id=request.run_id, sender="orchestrator", recipient=role, payload=task)
                )

        # 4. Fan out to reviewer agents.
        reports = self.dispatcher.dispatch(envelopes)

        # 5. Aggregate everything into one report. The verifier's toolbox gets
        # the retriever so its search_code tool works when an index exists.
        toolbox = None
        if self.verifier is not None and self.settings.agentic_verify:
            toolbox = ReviewToolbox(
                repo_path,
                max_file_kb=self.settings.max_file_kb,
                retriever=retriever,
                languages=languages,
            )
        return self._aggregate(
            request, repo_id, ast_findings, reports, files, started, changed_lines, toolbox
        )

    # -- steps -----------------------------------------------------------------
    def _terminal(self, request, repo_id: str, status: RunStatus, error: str) -> ReviewReport:
        """Persist and return a review that ends before any analysis runs.

        Stored like any other outcome so a caller polling the run (the API) sees
        a terminal state instead of one stuck at 'running'.
        """
        report = ReviewReport(
            run_id=request.run_id, repo_id=repo_id, status=status, error=error
        )
        self.memory.store.save_report(report)
        return report

    def _collect_files(
        self,
        repo_path: Path,
        target_files: list[str] | None,
        languages: tuple[Language, ...],
        policy: RepoPolicy = EMPTY_POLICY,
    ) -> list[FilePayload]:
        from ..rag.indexer import iter_source_files

        if target_files:
            paths = []
            for t in target_files:
                p = (repo_path / t).resolve()
                if not p.is_relative_to(repo_path):
                    log.warning("Skipping %s: outside the repository root", t)
                    continue
                paths.append(p)
        else:
            paths = iter_source_files(repo_path, self.settings.max_file_kb, languages)
        payloads: list[FilePayload] = []
        for p in paths:
            if not (p.is_file() and matches(p, languages)):
                continue
            rel = str(p.relative_to(repo_path))
            if policy.is_ignored(rel):
                log.debug("Skipping %s: ignored by .argus.yaml", rel)
                continue
            payloads.append(
                FilePayload(path=rel, content=p.read_text(encoding="utf-8", errors="replace"))
            )
        return payloads

    @staticmethod
    def _apply_rule_policy(findings: list[Finding], policy: RepoPolicy) -> list[Finding]:
        """Drop findings from disabled rules; re-severity the rest."""
        kept: list[Finding] = []
        for finding in findings:
            if not policy.rule_enabled(finding.rule_id):
                continue
            finding.severity = policy.severity_for(finding.rule_id, finding.severity)
            kept.append(finding)
        return kept

    @staticmethod
    def _merge_guidelines(memory: MemoryContext, policy: RepoPolicy) -> MemoryContext:
        """Prepend the repository's stated conventions to the learned ones.

        The team's own words come first: they are deliberate, whereas distilled
        guidelines are inferred from feedback and can be stale.
        """
        if not policy.guidelines.strip():
            return memory
        parts = [f"From the repository's .argus.yaml:\n{policy.guidelines.strip()}"]
        if memory.guidelines:
            parts.append(f"Learned from past review feedback:\n{memory.guidelines}")
        return memory.model_copy(update={"guidelines": "\n\n".join(parts)})

    def _maybe_retriever(self, repo_id: str) -> HybridRetriever | None:
        try:
            retriever = self.indexer.build_retriever(repo_id)
            return retriever if retriever.bm25.docs else None
        except Exception as exc:
            log.info("No retriever for %s (%s); reviewing without cross-file context", repo_id, exc)
            return None

    def _impact_analyzer(
        self, repo_path: Path, languages: tuple[Language, ...] | None = None
    ) -> ImpactAnalyzer | None:
        if not self.settings.impact_analysis:
            return None
        return ImpactAnalyzer(
            repo_path,
            languages=languages or self.languages,
            max_file_kb=self.settings.max_file_kb,
            max_symbols=self.settings.impact_max_symbols,
            max_sites_per_symbol=self.settings.impact_max_sites_per_symbol,
            max_total_sites=self.settings.impact_max_total_sites,
        )

    @staticmethod
    def _impact(analyzer: ImpactAnalyzer | None, batch, facts_by_file) -> list:
        """Call sites of this batch's symbols elsewhere in the repo (best-effort)."""
        if analyzer is None:
            return []
        facts = [f for fp in batch for f in facts_by_file[fp.path]]
        if not facts:
            return []  # no analyzer for these files -> no symbols to trace
        try:
            return analyzer.analyze([fp.path for fp in batch], facts)
        except Exception:
            # Context enrichment must never fail a review.
            log.exception("Impact analysis failed; reviewing without call-site context")
            return []

    def _build_task(
        self, request, repo_id, role, files, all_facts, ast_findings, retriever, memory,
        impact,
    ) -> AgentTask:
        context_chunks = []
        if retriever is not None:
            query = self._retrieval_query(role, files)
            reviewed = {f.path for f in files}
            context_chunks = retriever.retrieve(query, self.settings.retrieval_top_k, exclude_files=reviewed)
            context_chunks = self._trim_context(context_chunks)

        return AgentTask(
            run_id=request.run_id,
            agent_role=role,
            repo_id=repo_id,
            files=files,
            facts=all_facts,
            ast_findings=ast_findings,
            context_chunks=context_chunks,
            impact=impact,
            memory=memory,
            prompt_version=self.settings.prompt_version_for(role),
            repo_root=str(Path(request.repo_path).resolve()),
            agentic=self.settings.agentic_review,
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
        self, request, repo_id, ast_findings, reports, files: list[FilePayload], started,
        changed_lines: dict[str, set[int]] | None = None,
        toolbox: ReviewToolbox | None = None,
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
                summaries.setdefault(report.agent_role, report.summary)
            if report.usage:
                usage = usage.add(report.usage)

        merged = self._dedup(ast_findings + llm_findings)

        # Diff mode: only findings touching changed lines are in scope.
        out_of_scope = 0
        if changed_lines is not None:
            in_scope = []
            for f in merged:
                lines = changed_lines.get(f.file, set())
                if any(f.start_line <= line <= f.end_line for line in lines):
                    in_scope.append(f)
                else:
                    out_of_scope += 1
            merged = in_scope

        # Verification pass (ADR-0007): re-examine every LLM finding against the
        # full file it cites; rejected / low-confidence findings move to the
        # suppressed appendix with the verifier's reason. AST findings skip this
        # — they are deterministic.
        verify_rejected: list[Finding] = []
        if self.verifier is not None:
            candidates = [f for f in merged if f.source is FindingSource.LLM]
            if candidates:
                contents = {fp.path: fp.content for fp in files}
                vres = self.verifier.verify(candidates, contents, toolbox=toolbox)
                usage = usage.add(vres.usage)
                dropped = {id(f) for f in vres.rejected}
                merged = [f for f in merged if id(f) not in dropped]
                for f in vres.rejected:
                    f.suppressed = True
                verify_rejected = vres.rejected

        # Calibrate + rank each finding.
        visible: list[Finding] = []
        suppressed: list[Finding] = list(verify_rejected)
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

        rank_key = lambda f: (-f.rank_score, f.file, f.start_line, f.fingerprint)  # noqa: E731
        visible.sort(key=rank_key)
        suppressed.sort(key=rank_key)

        stats = self._stats(visible, suppressed, len(files), usage, time.time() - started)
        stats.findings_out_of_scope = out_of_scope
        stats.findings_verify_rejected = len(verify_rejected)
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
        # Pass 1 — identical fingerprints (e.g. the same LLM finding from two runs
        # of the same batch) collapse to one.
        by_fp: dict[str, Finding] = {}
        for f in findings:
            by_fp.setdefault(f.fingerprint, f)
        merged = list(by_fp.values())

        # Pass 2 — cross-source: fingerprints embed the source, so an LLM finding
        # can never fingerprint-collide with an AST finding. When both flag the
        # same (file, category, start line), keep the AST one — it is certain,
        # and agents were told not to repeat static findings.
        ast_at = {
            (f.file, f.category, f.start_line) for f in merged if f.source is FindingSource.AST
        }
        deduped = []
        for f in merged:
            if f.source is not FindingSource.AST and (f.file, f.category, f.start_line) in ast_at:
                log.debug("Dropping LLM duplicate of AST finding: %s:%s %s", f.file, f.start_line, f.title)
                continue
            deduped.append(f)
        return deduped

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
