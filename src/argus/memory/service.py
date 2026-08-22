"""MemoryService — the single interface the rest of Argus uses for learning.

Wraps the relational store, calibration math, exemplar vector store, and
guideline distillation into three operations:

* ``build_context`` — assemble the MemoryContext injected into agent prompts.
* ``calibrate`` — turn a finding into an acceptance probability + suppression
  decision (used by the orchestrator to rank and filter).
* ``record_feedback`` — apply a reviewer verdict across all learning mechanisms.
"""

from __future__ import annotations

import logging

from sqlalchemy.exc import IntegrityError

from ..config import Settings
from ..llm.base import BaseLLMClient
from ..rag.embeddings import Embedder, build_embedder
from ..rag.store import VectorStore, build_vector_store
from ..schemas.common import Category
from ..schemas.feedback import (
    CalibrationDecision,
    CategoryStat,
    FeedbackEvent,
    MemoryContext,
)
from ..schemas.findings import Finding
from .calibration import Counts, HierarchyInput, calibrate
from .exemplars import ExemplarStore
from .guidelines import distill_guidelines
from .store import MemoryStore

log = logging.getLogger(__name__)


class MemoryService:
    def __init__(
        self,
        settings: Settings,
        store: MemoryStore | None = None,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or MemoryStore(settings.sqlalchemy_url())
        embedder = embedder or build_embedder(settings.embedder)
        vector_store = vector_store or build_vector_store(
            persist_dir=settings.data_dir / "chroma", url=settings.chroma_url
        )
        self.exemplars = ExemplarStore(vector_store, embedder)

    # -- prompt context --------------------------------------------------------
    def build_context(self, repo_id: str, agent_role: str, query_text: str) -> MemoryContext:
        guideline = self.store.latest_guideline(repo_id)
        exemplars = self.exemplars.similar(repo_id, query_text, self.settings.exemplar_top_k)
        stats: list[CategoryStat] = []
        for row in self.store.category_summaries(repo_id):
            try:
                category = Category(row.key)
            except ValueError:
                continue
            prior_a, prior_b = self.settings.category_priors.get(row.key, (1.0, 1.0))
            alpha = prior_a + row.alpha
            beta = prior_b + row.beta
            stats.append(
                CategoryStat(
                    category=category,
                    acceptance_prob=alpha / (alpha + beta),
                    accepts=row.alpha,
                    rejects=row.beta,
                    n=row.n,
                )
            )
        return MemoryContext(
            guidelines=guideline.content if guideline else "",
            guidelines_version=guideline.version if guideline else 0,
            exemplars=exemplars,
            category_stats=stats,
        )

    # -- calibration -----------------------------------------------------------
    def calibrate(self, repo_id: str, finding: Finding) -> CalibrationDecision:
        prior_a, prior_b = self.settings.category_priors.get(finding.category.value, (1.0, 1.0))
        fp_counts, reject_streak = self.store.get_counts(repo_id, "fingerprint", finding.fingerprint)
        rule_counts = Counts()
        if finding.rule_id:
            rule_counts, _ = self.store.get_counts(repo_id, "rule", finding.rule_id)
        ca_counts, _ = self.store.get_counts(
            repo_id, "category_agent", f"{finding.category.value}:{finding.agent_role}"
        )
        cat_counts, _ = self.store.get_counts(repo_id, "category", finding.category.value)

        result = calibrate(
            HierarchyInput(
                fingerprint=fp_counts,
                rule=rule_counts,
                category_agent=ca_counts,
                category=cat_counts,
                prior_alpha=prior_a,
                prior_beta=prior_b,
                fingerprint_reject_streak=reject_streak,
            ),
            tau=self.settings.backoff_tau,
            suppression_min_n=self.settings.suppression_min_n,
            suppression_bound=self.settings.suppression_bound,
            fingerprint_reject_threshold=self.settings.fingerprint_reject_threshold,
        )
        return CalibrationDecision(
            fingerprint=finding.fingerprint,
            key_level=result.level,
            acceptance_prob=result.acceptance_prob,
            upper_bound=result.upper_bound,
            n_direct=result.n_direct,
            suppressed=result.suppressed,
            suppress_reason=result.suppress_reason,
        )

    # -- feedback --------------------------------------------------------------
    def record_feedback(self, repo_id: str, event: FeedbackEvent, client: BaseLLMClient | None = None) -> bool:
        """Apply a verdict across all learning mechanisms.

        Returns True if the fingerprint matched a known finding. Unknown
        fingerprints are still recorded (fingerprint-level only) so feedback is
        never lost, but callers should surface a warning.
        """
        finding = self.store.find_finding_by_fingerprint(repo_id, event.fingerprint)
        try:
            self.store.record_feedback(repo_id, event, finding)
        except IntegrityError:
            # Two concurrent events raced to create the same calibration row; the
            # loser's transaction rolled back — replay it against the winner's row.
            log.info("Calibration insert race for %s; retrying", event.fingerprint)
            self.store.record_feedback(repo_id, event, finding)
        if finding is not None:
            try:
                self.exemplars.add(repo_id, event, finding)
            except Exception:
                log.exception("Failed to store exemplar for %s", event.fingerprint)
        self._maybe_distill(repo_id, client)
        return finding is not None

    def _maybe_distill(self, repo_id: str, client: BaseLLMClient | None) -> None:
        if client is None:
            return
        every = self.settings.distill_every_n_events
        if every <= 0:
            return
        total = self.store.feedback_count(repo_id)
        if total > 0 and total % every == 0:
            self.distill(repo_id, client)

    def distill(self, repo_id: str, client: BaseLLMClient) -> int:
        rows = self.store.recent_feedback(repo_id, limit=200)
        content = distill_guidelines(client, rows, self.settings.llm_max_output_tokens)
        if content:
            version = self.store.save_guideline(repo_id, content)
            log.info("Distilled guidelines v%d for %s", version, repo_id)
            return version
        return 0

    def reset(self, repo_id: str) -> None:
        """Erase everything learned for a repo (relational rows + exemplars)."""
        self.store.reset_repo(repo_id)
        try:
            self.exemplars.reset(repo_id)
        except Exception:
            log.exception("Failed to reset exemplars for %s", repo_id)

    def stats(self, repo_id: str) -> dict:
        context = self.build_context(repo_id, "orchestrator", "")
        return {
            "repo_id": repo_id,
            "feedback_events": self.store.feedback_count(repo_id),
            "guidelines_version": context.guidelines_version,
            "categories": [s.model_dump(mode="json") for s in context.category_stats],
        }
