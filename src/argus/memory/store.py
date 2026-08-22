"""Relational persistence and calibration-count access."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from ..schemas.common import Verdict
from ..schemas.feedback import FeedbackEvent
from ..schemas.findings import Finding
from ..schemas.review import ReviewReport
from .calibration import Counts
from .models import (
    Base,
    CalibrationRow,
    FeedbackRow,
    FindingRow,
    GuidelineRow,
    ReviewRow,
)

# Accept adds a full success; edit is a partial success (the finding was useful
# but imperfect), split across accept/reject weight.
_EDIT_ACCEPT_WEIGHT = 0.7
_EDIT_REJECT_WEIGHT = 0.3


class MemoryStore:
    def __init__(self, url: str) -> None:
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False, future=True)

    @contextmanager
    def session(self) -> Iterator[Session]:
        s = self._session()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    # -- runs ------------------------------------------------------------------
    # Run status lives in the database, not in process memory: the API may be
    # served by several workers and may restart mid-review, and a status only
    # one process can see is worse than no status at all.
    def create_run(self, run_id: str, repo_id: str, status: str) -> None:
        """Register an accepted run before it starts. Never clobbers a finished one."""
        with self.session() as s:
            if s.get(ReviewRow, run_id) is None:
                s.add(ReviewRow(run_id=run_id, repo_id=repo_id, status=status, report_json={}))

    def set_run_status(self, run_id: str, status: str) -> None:
        """Update a run's status, leaving any report already stored for it intact."""
        with self.session() as s:
            row = s.get(ReviewRow, run_id)
            if row is not None:
                row.status = status

    def get_run_status(self, run_id: str) -> str | None:
        with self.session() as s:
            row = s.get(ReviewRow, run_id)
            return row.status if row else None

    # -- reviews & findings ----------------------------------------------------
    def save_report(self, report: ReviewReport) -> None:
        with self.session() as s:
            s.merge(
                ReviewRow(
                    run_id=report.run_id,
                    repo_id=report.repo_id,
                    status=report.status.value,
                    report_json=report.model_dump(mode="json"),
                )
            )
            for finding in [*report.findings, *report.suppressed]:
                s.merge(
                    FindingRow(
                        id=finding.id,
                        run_id=report.run_id,
                        repo_id=report.repo_id,
                        fingerprint=finding.fingerprint,
                        category=finding.category.value,
                        agent_role=finding.agent_role,
                        rule_id=finding.rule_id,
                        finding_json=finding.model_dump(mode="json"),
                    )
                )

    def get_report(self, run_id: str) -> ReviewReport | None:
        """The stored report, or None if the run is only registered (still pending)."""
        with self.session() as s:
            row = s.get(ReviewRow, run_id)
            if row is None or not row.report_json:
                return None
            return ReviewReport.model_validate(row.report_json)

    def find_finding_by_fingerprint(self, repo_id: str, fingerprint: str) -> Finding | None:
        with self.session() as s:
            row = s.scalars(
                select(FindingRow)
                .where(FindingRow.repo_id == repo_id, FindingRow.fingerprint == fingerprint)
                .order_by(FindingRow.created_at.desc())
            ).first()
            return Finding.model_validate(row.finding_json) if row else None

    # -- feedback --------------------------------------------------------------
    def record_feedback(self, repo_id: str, event: FeedbackEvent, finding: Finding | None) -> None:
        """Persist the event and update calibration counts atomically.

        Without a matching finding, only the fingerprint level is updated: the
        category/rule are unknown, and guessing one would corrupt learning for
        genuine findings in that category.
        """
        category = finding.category.value if finding else "unknown"
        agent_role = finding.agent_role if finding else "unknown"
        rule_id = finding.rule_id if finding else None

        with self.session() as s:
            s.add(
                FeedbackRow(
                    id=event.id,
                    repo_id=repo_id,
                    fingerprint=event.fingerprint,
                    verdict=event.verdict.value,
                    category=category,
                    agent_role=agent_role,
                    rule_id=rule_id,
                    author=event.author,
                    edit_text=event.edit_text,
                    note=event.note,
                    title=finding.title if finding else "",
                    message=finding.message if finding else "",
                    file=finding.file if finding else "",
                    snippet=finding.snippet if finding else None,
                )
            )
            d_alpha, d_beta = self._verdict_delta(event.verdict)
            self._bump(s, repo_id, "fingerprint", event.fingerprint, d_alpha, d_beta, event.verdict)
            if finding is None:
                return
            if rule_id:
                self._bump(s, repo_id, "rule", rule_id, d_alpha, d_beta, event.verdict)
            self._bump(s, repo_id, "category_agent", f"{category}:{agent_role}", d_alpha, d_beta, event.verdict)
            self._bump(s, repo_id, "category", category, d_alpha, d_beta, event.verdict)

    @staticmethod
    def _verdict_delta(verdict: Verdict) -> tuple[float, float]:
        if verdict is Verdict.ACCEPT:
            return 1.0, 0.0
        if verdict is Verdict.REJECT:
            return 0.0, 1.0
        return _EDIT_ACCEPT_WEIGHT, _EDIT_REJECT_WEIGHT  # edit

    def _bump(self, s: Session, repo_id: str, level: str, key: str, d_alpha: float, d_beta: float, verdict: Verdict) -> None:
        # FOR UPDATE prevents lost updates under concurrent feedback on real
        # databases (SQLite ignores it; its writes serialize anyway).
        row = s.scalars(
            select(CalibrationRow)
            .where(
                CalibrationRow.repo_id == repo_id, CalibrationRow.level == level, CalibrationRow.key == key
            )
            .with_for_update()
        ).first()
        if row is None:
            row = CalibrationRow(repo_id=repo_id, level=level, key=key, alpha=0.0, beta=0.0, n=0, reject_streak=0)
            s.add(row)
        row.alpha += d_alpha
        row.beta += d_beta
        row.n += 1
        if level == "fingerprint":
            row.reject_streak = row.reject_streak + 1 if verdict is Verdict.REJECT else 0

    # -- calibration counts ----------------------------------------------------
    def get_counts(self, repo_id: str, level: str, key: str) -> tuple[Counts, int]:
        with self.session() as s:
            row = s.scalars(
                select(CalibrationRow).where(
                    CalibrationRow.repo_id == repo_id, CalibrationRow.level == level, CalibrationRow.key == key
                )
            ).first()
            if row is None:
                return Counts(), 0
            return Counts(accepts=row.alpha, rejects=row.beta, n=row.n), row.reject_streak

    def feedback_count(self, repo_id: str, category: str | None = None) -> int:
        with self.session() as s:
            stmt = select(func.count()).select_from(FeedbackRow).where(FeedbackRow.repo_id == repo_id)
            if category:
                stmt = stmt.where(FeedbackRow.category == category)
            return int(s.scalar(stmt) or 0)

    def recent_feedback(self, repo_id: str, limit: int = 200) -> list[FeedbackRow]:
        with self.session() as s:
            return list(
                s.scalars(
                    select(FeedbackRow)
                    .where(FeedbackRow.repo_id == repo_id)
                    .order_by(FeedbackRow.created_at.desc())
                    .limit(limit)
                ).all()
            )

    def category_summaries(self, repo_id: str) -> list[CalibrationRow]:
        with self.session() as s:
            return list(
                s.scalars(
                    select(CalibrationRow).where(
                        CalibrationRow.repo_id == repo_id, CalibrationRow.level == "category"
                    )
                ).all()
            )

    # -- guidelines ------------------------------------------------------------
    def latest_guideline(self, repo_id: str) -> GuidelineRow | None:
        with self.session() as s:
            return s.scalars(
                select(GuidelineRow)
                .where(GuidelineRow.repo_id == repo_id)
                .order_by(GuidelineRow.version.desc())
            ).first()

    def save_guideline(self, repo_id: str, content: str) -> int:
        with self.session() as s:
            latest = s.scalars(
                select(GuidelineRow)
                .where(GuidelineRow.repo_id == repo_id)
                .order_by(GuidelineRow.version.desc())
            ).first()
            version = (latest.version + 1) if latest else 1
            s.add(GuidelineRow(repo_id=repo_id, version=version, content=content))
            return version

    def reset_repo(self, repo_id: str) -> None:
        with self.session() as s:
            for model in (FeedbackRow, CalibrationRow, GuidelineRow, FindingRow, ReviewRow):
                s.execute(delete(model).where(model.repo_id == repo_id))
