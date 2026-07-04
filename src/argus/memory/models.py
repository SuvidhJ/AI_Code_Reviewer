"""SQLAlchemy models for persistence (reviews, findings, feedback, calibration)."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(UTC)


class ReviewRow(Base):
    __tablename__ = "reviews"
    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    repo_id: Mapped[str] = mapped_column(String(128), index=True)
    status: Mapped[str] = mapped_column(String(16), default="completed")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    report_json: Mapped[dict] = mapped_column(JSON, default=dict)


class FindingRow(Base):
    __tablename__ = "findings"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    repo_id: Mapped[str] = mapped_column(String(128), index=True)
    fingerprint: Mapped[str] = mapped_column(String(32), index=True)
    category: Mapped[str] = mapped_column(String(32))
    agent_role: Mapped[str] = mapped_column(String(32))
    rule_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    finding_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class FeedbackRow(Base):
    __tablename__ = "feedback"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    repo_id: Mapped[str] = mapped_column(String(128), index=True)
    fingerprint: Mapped[str] = mapped_column(String(32), index=True)
    verdict: Mapped[str] = mapped_column(String(16))
    category: Mapped[str] = mapped_column(String(32), index=True)
    agent_role: Mapped[str] = mapped_column(String(32))
    rule_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    author: Mapped[str] = mapped_column(String(64), default="reviewer")
    edit_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    title: Mapped[str] = mapped_column(Text, default="")
    message: Mapped[str] = mapped_column(Text, default="")
    file: Mapped[str] = mapped_column(String(512), default="")
    snippet: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class CalibrationRow(Base):
    """Beta-Bernoulli sufficient statistics per (repo, level, key)."""

    __tablename__ = "calibration"
    __table_args__ = (UniqueConstraint("repo_id", "level", "key", name="uq_calibration_key"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    repo_id: Mapped[str] = mapped_column(String(128), index=True)
    level: Mapped[str] = mapped_column(String(24))  # fingerprint | rule | category_agent | category
    key: Mapped[str] = mapped_column(String(128))
    alpha: Mapped[float] = mapped_column(Float, default=0.0)  # accrued accepts (excludes prior)
    beta: Mapped[float] = mapped_column(Float, default=0.0)  # accrued rejects (excludes prior)
    n: Mapped[int] = mapped_column(Integer, default=0)  # direct observations
    reject_streak: Mapped[int] = mapped_column(Integer, default=0)  # for fingerprint level
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)


class GuidelineRow(Base):
    __tablename__ = "guidelines"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    repo_id: Mapped[str] = mapped_column(String(128), index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    content: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
