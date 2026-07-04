"""Closed-form checks of the Beta-Bernoulli calibration math (ADR-0004)."""

import math

import pytest

from argus.memory.calibration import (
    Counts,
    HierarchyInput,
    calibrate,
    posterior_for_level,
)

TAU = 5.0


def test_prior_only_posterior():
    p = posterior_for_level(Counts(), prior_alpha=6, prior_beta=2, parent_mean=None, tau=TAU, level="category")
    assert p.acceptance_prob == pytest.approx(6 / 8)
    assert p.n_direct == 0


def test_posterior_updates_with_evidence():
    p = posterior_for_level(
        Counts(accepts=3, rejects=1, n=4), prior_alpha=6, prior_beta=2, parent_mean=None, tau=TAU, level="category"
    )
    assert p.acceptance_prob == pytest.approx(9 / 12)  # (6+3)/(6+3+2+1)


def test_shrinkage_toward_parent():
    p = posterior_for_level(
        Counts(accepts=2, rejects=0, n=2), prior_alpha=1, prior_beta=1, parent_mean=0.5, tau=TAU, level="rule"
    )
    # alpha = 2 + 5*0.5 = 4.5 ; beta = 0 + 5*0.5 = 2.5
    assert p.acceptance_prob == pytest.approx(4.5 / 7.0)


def test_upper_bound_normal_approximation():
    p = posterior_for_level(Counts(), prior_alpha=2, prior_beta=4, parent_mean=None, tau=TAU, level="category")
    mean = 2 / 6
    var = (2 * 4) / (36 * 7)
    assert p.upper_bound == pytest.approx(min(1.0, mean + 1.2816 * math.sqrt(var)))


def _hierarchy(**kwargs) -> HierarchyInput:
    defaults = dict(
        fingerprint=Counts(),
        rule=Counts(),
        category_agent=Counts(),
        category=Counts(),
        prior_alpha=2.0,
        prior_beta=4.0,
        fingerprint_reject_streak=0,
    )
    defaults.update(kwargs)
    return HierarchyInput(**defaults)


def _calibrate(h: HierarchyInput):
    return calibrate(h, tau=TAU, suppression_min_n=5, suppression_bound=0.30, fingerprint_reject_threshold=2)


def test_backoff_selects_deepest_observed_level():
    assert _calibrate(_hierarchy()).level == "category"
    assert _calibrate(_hierarchy(category=Counts(1, 0, 1))).level == "category"
    assert _calibrate(_hierarchy(category_agent=Counts(1, 0, 1))).level == "category_agent"
    assert _calibrate(_hierarchy(rule=Counts(1, 0, 1))).level == "rule"
    assert _calibrate(_hierarchy(fingerprint=Counts(1, 0, 1))).level == "fingerprint"


def test_cold_start_never_suppresses():
    result = _calibrate(_hierarchy())
    assert not result.suppressed
    assert result.acceptance_prob == pytest.approx(1 / 3)


def test_fingerprint_reject_streak_suppresses():
    result = _calibrate(_hierarchy(fingerprint=Counts(0, 2, 2), fingerprint_reject_streak=2))
    assert result.suppressed
    assert "rejected 2x" in result.suppress_reason


def test_bound_suppression_after_enough_rejections():
    """6 rejections (no streak — e.g. interleaved with other reviewers) still suppress via the bound."""
    result = _calibrate(_hierarchy(fingerprint=Counts(0, 6, 6), fingerprint_reject_streak=0))
    # alpha_eff = 5*(1/3) = 5/3 ; beta_eff = 6 + 5*(2/3) = 28/3 ; mean = 5/33
    assert result.acceptance_prob == pytest.approx(5 / 33)
    assert result.suppressed
    assert "upper bound" in result.suppress_reason


def test_below_min_n_not_bound_suppressed():
    result = _calibrate(_hierarchy(fingerprint=Counts(0, 4, 4), fingerprint_reject_streak=0))
    assert not result.suppressed  # n=4 < min_n=5


def test_accepts_raise_acceptance_monotonically():
    probs = []
    for k in range(0, 6):
        r = _calibrate(_hierarchy(fingerprint=Counts(k, 0, k)))
        probs.append(r.acceptance_prob)
    assert probs == sorted(probs)
    assert probs[-1] > probs[0]
