"""Synthetic checks of the frozen opposite-strict-sign reversal rule."""

from __future__ import annotations

from credit_risk.portfolio_decisioning.m41_contract import ENDPOINT_ZERO_ATOL
from credit_risk.portfolio_decisioning.m41_metrics import classify_interval


def robust_reversal(left_class: str, right_class: str) -> bool:
    """A robust reversal requires opposite strict signs on the two intervals."""
    return {left_class, right_class} == {"strictly_positive", "strictly_negative"}


def resolved_only_flip(left_resolved: float, right_resolved: float, left_class: str, right_class: str) -> bool:
    left_sign = 0 if abs(left_resolved) <= ENDPOINT_ZERO_ATOL else (1 if left_resolved > 0 else -1)
    right_sign = 0 if abs(right_resolved) <= ENDPOINT_ZERO_ATOL else (1 if right_resolved > 0 else -1)
    return left_sign != 0 and right_sign != 0 and left_sign != right_sign and not robust_reversal(left_class, right_class)


def test_classify_interval_uses_frozen_tolerance() -> None:
    atol = ENDPOINT_ZERO_ATOL
    assert classify_interval(atol + 1e-15, 1.0) == "strictly_positive"
    assert classify_interval(-1.0, -(atol + 1e-15)) == "strictly_negative"
    assert classify_interval(-atol, atol) == "collapsed_zero"
    assert classify_interval(0.0, 1.0) == "touching_zero"
    assert classify_interval(-1.0, 0.0) == "touching_zero"
    assert classify_interval(-1.0, 1.0) == "straddling_zero"


def test_robust_reversal_requires_opposite_strict_signs() -> None:
    assert robust_reversal("strictly_positive", "strictly_negative")
    assert robust_reversal("strictly_negative", "strictly_positive")
    assert not robust_reversal("strictly_positive", "strictly_positive")
    assert not robust_reversal("strictly_negative", "strictly_negative")
    assert not robust_reversal("touching_zero", "strictly_negative")
    assert not robust_reversal("strictly_positive", "touching_zero")
    assert not robust_reversal("straddling_zero", "strictly_negative")
    assert not robust_reversal("strictly_positive", "straddling_zero")
    assert not robust_reversal("collapsed_zero", "strictly_positive")


def test_resolved_only_flips_are_not_robust_reversals() -> None:
    assert resolved_only_flip(1.0, -1.0, "straddling_zero", "strictly_negative")
    assert resolved_only_flip(1.0, -1.0, "strictly_positive", "straddling_zero")
    assert resolved_only_flip(1.0, -1.0, "touching_zero", "strictly_negative")
    assert not resolved_only_flip(1.0, -1.0, "strictly_positive", "strictly_negative")
    assert not resolved_only_flip(1.0, 1.0, "strictly_positive", "strictly_positive")
