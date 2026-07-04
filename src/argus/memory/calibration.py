"""Beta-Bernoulli acceptance calibration (ADR-0004).

Pure functions — no I/O — so the learning math is exhaustively unit-testable
against closed-form values. The store layer supplies observed counts; this
module turns them into acceptance probabilities, credible bounds, and
suppression decisions with hierarchical backoff and shrinkage.

Key hierarchy (most to least specific):
    fingerprint -> rule -> category_agent -> category

Each level's raw counts are shrunk toward its parent level's mean using a
pseudo-count ``tau`` (Krichevsky-Trofimov-style smoothing toward a prior),
which combats feedback sparsity: a brand-new fingerprint inherits its rule's
reputation until it has enough direct evidence of its own.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Counts:
    """Accrued accept/reject evidence for one key (excludes any prior)."""

    accepts: float = 0.0
    rejects: float = 0.0
    n: int = 0  # number of direct feedback observations

    @property
    def total(self) -> float:
        return self.accepts + self.rejects


@dataclass(frozen=True)
class Posterior:
    acceptance_prob: float
    upper_bound: float  # ~90% upper credible bound (normal approximation)
    lower_bound: float
    n_direct: int
    level: str


# z for a one-sided ~90% credible bound under the normal approximation.
_Z90 = 1.2816


def _beta_mean(alpha: float, beta: float) -> float:
    return alpha / (alpha + beta)


def _beta_sd(alpha: float, beta: float) -> float:
    s = alpha + beta
    return math.sqrt((alpha * beta) / (s * s * (s + 1.0)))


def posterior_for_level(
    counts: Counts,
    prior_alpha: float,
    prior_beta: float,
    parent_mean: float | None,
    tau: float,
    level: str,
) -> Posterior:
    """Shrink a level's counts toward its parent mean, then form the posterior.

    ``prior_alpha``/``prior_beta`` are the cold-start prior (used at the top of
    the hierarchy, e.g. category priors). ``parent_mean`` shifts the effective
    counts toward the parent's reputation with weight ``tau``.
    """
    if parent_mean is None:
        alpha = prior_alpha + counts.accepts
        beta = prior_beta + counts.rejects
    else:
        alpha = counts.accepts + tau * parent_mean
        beta = counts.rejects + tau * (1.0 - parent_mean)
    mean = _beta_mean(alpha, beta)
    sd = _beta_sd(alpha, beta)
    return Posterior(
        acceptance_prob=mean,
        upper_bound=min(1.0, mean + _Z90 * sd),
        lower_bound=max(0.0, mean - _Z90 * sd),
        n_direct=counts.n,
        level=level,
    )


@dataclass(frozen=True)
class HierarchyInput:
    """Observed counts at each level (any may be empty) plus the cold-start prior."""

    fingerprint: Counts
    rule: Counts
    category_agent: Counts
    category: Counts
    prior_alpha: float
    prior_beta: float
    fingerprint_reject_streak: int = 0


@dataclass(frozen=True)
class CalibrationResult:
    acceptance_prob: float
    upper_bound: float
    n_direct: int
    level: str
    suppressed: bool
    suppress_reason: str | None


def calibrate(
    h: HierarchyInput,
    tau: float,
    suppression_min_n: int,
    suppression_bound: float,
    fingerprint_reject_threshold: int,
) -> CalibrationResult:
    """Resolve the deepest observed key, computing shrunk posteriors top-down."""
    # Top-down chain so each level shrinks toward the one above it.
    cat = posterior_for_level(h.category, h.prior_alpha, h.prior_beta, None, tau, "category")
    cat_agent = posterior_for_level(h.category_agent, h.prior_alpha, h.prior_beta, cat.acceptance_prob, tau, "category_agent")
    rule = posterior_for_level(h.rule, h.prior_alpha, h.prior_beta, cat_agent.acceptance_prob, tau, "rule")
    fp = posterior_for_level(h.fingerprint, h.prior_alpha, h.prior_beta, rule.acceptance_prob, tau, "fingerprint")

    # Choose the deepest level with any direct observation.
    chosen = cat
    for level in (cat_agent, rule, fp):
        if level.n_direct > 0:
            chosen = level

    # Suppression: exact fingerprint rejected repeatedly, or a well-observed key
    # whose optimistic (upper-bound) acceptance is still low.
    suppressed = False
    reason: str | None = None
    if h.fingerprint_reject_streak >= fingerprint_reject_threshold:
        suppressed = True
        reason = f"fingerprint rejected {h.fingerprint_reject_streak}x"
    elif chosen.n_direct >= suppression_min_n and chosen.upper_bound < suppression_bound:
        suppressed = True
        reason = (
            f"acceptance upper bound {chosen.upper_bound:.2f} < {suppression_bound:.2f} "
            f"after {chosen.n_direct} observations at {chosen.level} level"
        )

    return CalibrationResult(
        acceptance_prob=chosen.acceptance_prob,
        upper_bound=chosen.upper_bound,
        n_direct=chosen.n_direct,
        level=chosen.level,
        suppressed=suppressed,
        suppress_reason=reason,
    )
