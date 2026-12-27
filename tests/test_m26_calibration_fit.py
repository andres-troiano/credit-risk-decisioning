"""Independent synthetic tests for the M2.6 calibration solver.

These tests use public fixtures only. The reference solver is a separate
bisection implementation and does not call the versioned mapping routine.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from credit_risk.predictive_benchmark.m24_calibration import (
    FAILURE_COMPLETE_SEPARATION,
    FAILURE_CONSTANT_SCORE,
    FAILURE_NONCONVERGENCE,
    FAILURE_NONPOSITIVE_SLOPE,
    FAILURE_ONE_CLASS,
    FAILURE_QUASI_SEPARATION,
    FAILURE_SINGULAR_INFORMATION,
    CalibrationFitError,
    CalibrationRequestError,
)
from credit_risk.predictive_benchmark.m24_calibration_fit import (
    fit_intercept_only as legacy_intercept_only,
    fit_primary_logistic as legacy_primary_logistic,
)
from credit_risk.predictive_benchmark.m26_calibration import MAPPING_SETTINGS_VERSION
from credit_risk.predictive_benchmark.m26_calibration_fit import (
    MappingSolveError,
    fit_intercept_only,
    fit_primary_logistic,
)

GROUPED_SCORES = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
GROUPED_TRIALS = np.array([5.0, 3.0, 2.0], dtype=np.float64)
GROUPED_EVENTS = np.array([1.0, 1.0, 1.0], dtype=np.float64)


def _expit(linear: np.ndarray | float) -> np.ndarray:
    values = np.asarray(linear, dtype=np.float64)
    out = np.empty(values.shape, dtype=np.float64)
    positive = values >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_neg = np.exp(values[~positive])
    out[~positive] = exp_neg / (1.0 + exp_neg)
    return out


def _expand_bracket(fn, start_low: float = -2.0, start_high: float = 2.0) -> tuple[float, float]:
    low = float(start_low)
    high = float(start_high)
    f_low = float(fn(low))
    f_high = float(fn(high))
    for _ in range(80):
        if f_low == 0.0:
            return low, low
        if f_high == 0.0:
            return high, high
        if f_low * f_high < 0.0:
            return (low, high) if low < high else (high, low)
        if abs(f_low) <= abs(f_high):
            low = low * 2.0 if low < 0.0 else low - max(1.0, abs(low) + 1.0)
            f_low = float(fn(low))
        else:
            high = high * 2.0 if high > 0.0 else high + max(1.0, abs(high) + 1.0)
            f_high = float(fn(high))
    raise AssertionError("independent reference failed to bracket a root")


def independent_offset(
    scores: np.ndarray,
    events: np.ndarray,
    trials: np.ndarray,
    slope: float = 1.0,
) -> float:
    def residual(intercept: float) -> float:
        return float(np.sum(trials * _expit(intercept + slope * scores) - events))

    low, high = _expand_bracket(residual)
    if low == high:
        return low
    for _ in range(200):
        mid = 0.5 * (low + high)
        value = residual(mid)
        if abs(high - low) <= 1e-14 or value == 0.0:
            return mid
        if residual(low) * value < 0.0:
            high = mid
        else:
            low = mid
    return 0.5 * (low + high)


def independent_primary(
    scores: np.ndarray,
    events: np.ndarray,
    trials: np.ndarray,
) -> tuple[float, float]:
    def profile(slope: float) -> float:
        intercept = independent_offset(scores, events, trials, slope=slope)
        residual = trials * _expit(intercept + slope * scores) - events
        return float(np.sum(scores * residual))

    low, high = _expand_bracket(profile, start_low=-1.0, start_high=1.0)
    if low == high:
        slope = low
    else:
        for _ in range(200):
            mid = 0.5 * (low + high)
            value = profile(mid)
            if abs(high - low) <= 1e-14 or value == 0.0:
                slope = mid
                break
            if profile(low) * value < 0.0:
                high = mid
            else:
                low = mid
        else:
            slope = 0.5 * (low + high)
    intercept = independent_offset(scores, events, trials, slope=slope)
    return intercept, slope


def _mean_residuals(
    scores: np.ndarray,
    events: np.ndarray,
    trials: np.ndarray,
    intercept: float,
    slope: float,
) -> tuple[float, float, float]:
    residual = trials * _expit(intercept + slope * scores) - events
    total = float(np.sum(trials))
    center = float(np.average(scores, weights=trials))
    scale = math.sqrt(float(np.average((scores - center) ** 2, weights=trials)))
    scaled = scores - center if scale <= 0.0 else (scores - center) / scale
    return (
        float(np.sum(residual) / total),
        float(np.sum(scores * residual) / total),
        float(np.sum(scaled * residual) / total),
    )


def _information_uncertainty(
    scores: np.ndarray,
    trials: np.ndarray,
    intercept: float,
    slope: float,
    *,
    free_slope: bool,
) -> dict[str, float]:
    probabilities = _expit(intercept + slope * scores)
    weights = trials * probabilities * (1.0 - probabilities)
    if not free_slope:
        info = float(np.sum(weights))
        return {"intercept_se": math.sqrt(1.0 / info), "slope_se": 0.0}
    hessian = np.array(
        [
            [float(np.sum(weights)), float(np.sum(weights * scores))],
            [float(np.sum(weights * scores)), float(np.sum(weights * scores * scores))],
        ],
        dtype=np.float64,
    )
    covariance = np.linalg.inv(hessian)
    return {
        "intercept_se": math.sqrt(float(covariance[0, 0])),
        "slope_se": math.sqrt(float(covariance[1, 1])),
    }


def _rare_event_problem(seed: int, *, n: int = 50000, spread: float = 1.5):
    rng = np.random.default_rng(seed)
    scores = rng.normal(-6.0, spread, size=n)
    linear = 0.35 + 1.05 * scores
    labels = (rng.random(n) < _expit(linear)).astype(np.float64)
    return scores, labels


def test_grouped_known_offset_and_primary_identities() -> None:
    scores, events, trials = GROUPED_SCORES, GROUPED_EVENTS, GROUPED_TRIALS
    offset = fit_intercept_only(scores, events, trials=trials)
    independent = independent_offset(scores, events, trials)
    assert offset.slope == 1.0
    assert offset.slope_fixed is True
    assert offset.intercept == pytest.approx(independent, abs=1e-10)
    mean_residual, _, _ = _mean_residuals(scores, events, trials, offset.intercept, 1.0)
    assert abs(mean_residual) <= 1e-12
    expected_u = _information_uncertainty(scores, trials, offset.intercept, 1.0, free_slope=False)
    assert offset.uncertainty["defined"] is True
    assert offset.uncertainty["status"] == "defined"
    assert offset.uncertainty["intercept_se"] == pytest.approx(expected_u["intercept_se"], abs=1e-12)
    assert offset.uncertainty["slope_se"] == 0.0

    primary = fit_primary_logistic(scores, events, trials=trials)
    ref_intercept, ref_slope = independent_primary(scores, events, trials)
    assert primary.slope == pytest.approx(math.log(2.0), abs=1e-10)
    assert primary.intercept == pytest.approx(-math.log(2.0), abs=1e-10)
    assert primary.intercept == pytest.approx(ref_intercept, abs=1e-10)
    assert primary.slope == pytest.approx(ref_slope, abs=1e-10)
    fitted_p = _expit(primary.intercept + primary.slope * scores)
    assert fitted_p[0] == pytest.approx(0.2, abs=1e-12)
    assert fitted_p[1] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert fitted_p[2] == pytest.approx(0.5, abs=1e-12)
    mean_i, _, mean_scaled = _mean_residuals(
        scores, events, trials, primary.intercept, primary.slope
    )
    assert abs(mean_i) <= 1e-12
    assert abs(mean_scaled) <= 1e-12
    expected_p = _information_uncertainty(
        scores, trials, primary.intercept, primary.slope, free_slope=True
    )
    assert primary.uncertainty["intercept_se"] == pytest.approx(expected_p["intercept_se"], abs=1e-12)
    assert primary.uncertainty["slope_se"] == pytest.approx(expected_p["slope_se"], abs=1e-12)
    assert primary.diagnostics["settings_version"] == MAPPING_SETTINGS_VERSION
    assert primary.diagnostics["solver"]["n_evaluations"] > 0
    assert primary.diagnostics["residuals"]["units"]["intercept_score_mean"]


def test_row_replication_and_permutation_preserve_supported_fits() -> None:
    scores = np.array([-2.0, -1.0, -0.3, 0.0, 0.4, 1.0, 2.0], dtype=np.float64)
    labels = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    base = fit_primary_logistic(scores, labels)
    order = np.array([6, 0, 4, 2, 1, 5, 3])
    permuted = fit_primary_logistic(scores[order], labels[order])
    replicated = fit_primary_logistic(np.repeat(scores, 3), np.repeat(labels, 3))
    assert permuted.intercept == pytest.approx(base.intercept, abs=1e-10)
    assert permuted.slope == pytest.approx(base.slope, abs=1e-10)
    assert replicated.intercept == pytest.approx(base.intercept, abs=1e-10)
    assert replicated.slope == pytest.approx(base.slope, abs=1e-10)
    offset = fit_intercept_only(scores, labels)
    offset_perm = fit_intercept_only(scores[order], labels[order])
    offset_rep = fit_intercept_only(np.repeat(scores, 4), np.repeat(labels, 4))
    assert offset_perm.intercept == pytest.approx(offset.intercept, abs=1e-10)
    assert offset_rep.intercept == pytest.approx(offset.intercept, abs=1e-10)


def test_affine_score_reparameterization_maps_free_slope() -> None:
    scores = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, -0.5], dtype=np.float64)
    labels = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    base = fit_primary_logistic(scores, labels)
    shift = 3.0
    scale = 2.0
    transformed = fit_primary_logistic(shift + scale * scores, labels)
    mapped_slope = transformed.slope * scale
    mapped_intercept = transformed.intercept + transformed.slope * shift
    assert mapped_slope == pytest.approx(base.slope, abs=1e-8)
    assert mapped_intercept == pytest.approx(base.intercept, abs=1e-8)
    base_p = _expit(base.intercept + base.slope * scores)
    transformed_p = _expit(transformed.intercept + transformed.slope * (shift + scale * scores))
    assert np.max(np.abs(base_p - transformed_p)) <= 1e-10


def test_rare_event_and_legacy_false_rejection_against_independent_reference() -> None:
    scores, labels = _rare_event_problem(26)
    trials = np.ones(scores.shape[0], dtype=np.float64)
    assert scores.shape[0] == 50000
    assert abs(float(np.mean(scores)) + 6.0) < 0.05
    primary = fit_primary_logistic(scores, labels)
    offset = fit_intercept_only(scores, labels)
    ref_intercept, ref_slope = independent_primary(scores, labels, trials)
    ref_offset = independent_offset(scores, labels, trials)
    assert primary.slope > 0.0
    assert primary.intercept == pytest.approx(ref_intercept, abs=1e-8)
    assert primary.slope == pytest.approx(ref_slope, abs=1e-8)
    assert offset.intercept == pytest.approx(ref_offset, abs=1e-8)
    fitted = _expit(primary.intercept + primary.slope * scores)
    reference = _expit(ref_intercept + ref_slope * scores)
    assert float(np.max(np.abs(fitted - reference))) <= 1e-10
    mean_i, _, mean_scaled = _mean_residuals(
        scores, labels, trials, primary.intercept, primary.slope
    )
    assert abs(mean_i) <= 1e-12
    assert abs(mean_scaled) <= 1e-12
    offset_mean, _, _ = _mean_residuals(scores, labels, trials, offset.intercept, 1.0)
    assert abs(offset_mean) <= 1e-12

    stagnation_scores, stagnation_labels = _rare_event_problem(61)
    recovered_offset = fit_intercept_only(stagnation_scores, stagnation_labels)
    independent_stagnation = independent_offset(
        stagnation_scores,
        stagnation_labels,
        np.ones(stagnation_scores.shape[0], dtype=np.float64),
    )
    assert recovered_offset.intercept == pytest.approx(independent_stagnation, abs=1e-8)
    try:
        legacy_offset = legacy_intercept_only(stagnation_scores, stagnation_labels)
    except CalibrationFitError as exc:
        assert exc.reason == FAILURE_NONCONVERGENCE
    else:
        assert legacy_offset.intercept == pytest.approx(recovered_offset.intercept, abs=1e-8)

    rejected_scores, rejected_labels = _rare_event_problem(58)
    recovered_primary = fit_primary_logistic(rejected_scores, rejected_labels)
    ref_a, ref_b = independent_primary(
        rejected_scores,
        rejected_labels,
        np.ones(rejected_scores.shape[0], dtype=np.float64),
    )
    assert recovered_primary.slope > 0.0
    assert recovered_primary.intercept == pytest.approx(ref_a, abs=1e-8)
    assert recovered_primary.slope == pytest.approx(ref_b, abs=1e-8)
    try:
        legacy_fit = legacy_primary_logistic(rejected_scores, rejected_labels)
    except CalibrationFitError as exc:
        assert exc.reason == FAILURE_NONCONVERGENCE
    else:
        assert legacy_fit.slope == pytest.approx(recovered_primary.slope, abs=1e-8)


def test_extreme_margins_near_constant_and_constant_offset() -> None:
    extreme_scores = [-40.0, -5.0, -1.0, 0.0, 1.0, 5.0, 40.0]
    extreme_labels = [0, 0, 1, 0, 1, 1, 0]
    extreme = fit_primary_logistic(extreme_scores, extreme_labels)
    ref_a, ref_b = independent_primary(
        np.asarray(extreme_scores, dtype=np.float64),
        np.asarray(extreme_labels, dtype=np.float64),
        np.ones(7, dtype=np.float64),
    )
    assert extreme.slope > 0.0
    assert extreme.intercept == pytest.approx(ref_a, abs=1e-8)
    assert extreme.slope == pytest.approx(ref_b, abs=1e-8)

    near_scores = 1.0 + 1e-4 * np.array([-1.0, 0.0, 1.0, 2.0, -2.0, 0.5])
    near_labels = [0, 1, 0, 1, 0, 1]
    recovered = fit_primary_logistic(near_scores, near_labels)
    assert recovered.slope > 0.0
    mean_i, _, mean_scaled = _mean_residuals(
        np.asarray(near_scores, dtype=np.float64),
        np.asarray(near_labels, dtype=np.float64),
        np.ones(6, dtype=np.float64),
        recovered.intercept,
        recovered.slope,
    )
    assert abs(mean_i) <= 1e-12
    assert abs(mean_scaled) <= 1e-12

    unsupported_scores = 1.0 + 1e-8 * np.array([-1.0, 0.0, 1.0, 2.0, -2.0, 0.5])
    with pytest.raises(CalibrationFitError) as unsupported:
        fit_primary_logistic(unsupported_scores, near_labels)
    assert unsupported.value.reason == FAILURE_SINGULAR_INFORMATION
    assert unsupported.value.diagnostics["success"] is False

    constant_offset = fit_intercept_only([0.4, 0.4, 0.4, 0.4], [0, 1, 0, 1])
    assert constant_offset.slope == 1.0
    assert constant_offset.intercept == pytest.approx(-0.4, abs=1e-12)
    with pytest.raises(CalibrationFitError) as constant_primary:
        fit_primary_logistic([0.4, 0.4, 0.4, 0.4], [0, 1, 0, 1])
    assert constant_primary.value.reason == FAILURE_CONSTANT_SCORE


def test_unsupported_fits_invalid_inputs_and_forced_exhaustion() -> None:
    with pytest.raises(CalibrationFitError) as one_class:
        fit_primary_logistic([0.1, 0.2, 0.3], [0, 0, 0])
    assert one_class.value.reason == FAILURE_ONE_CLASS
    with pytest.raises(CalibrationFitError) as complete:
        fit_primary_logistic([-1.0, -0.5, 0.5, 1.0], [0, 0, 1, 1])
    assert complete.value.reason == FAILURE_COMPLETE_SEPARATION
    with pytest.raises(CalibrationFitError) as quasi:
        fit_primary_logistic([-1.0, 0.0, 0.0, 1.0], [0, 0, 1, 1])
    assert quasi.value.reason == FAILURE_QUASI_SEPARATION
    with pytest.raises(CalibrationFitError) as negative:
        fit_primary_logistic([-2.0, -1.0, -0.2, 0.0, 0.4, 1.0, 2.0], [1, 1, 0, 1, 0, 0, 0])
    assert negative.value.reason == FAILURE_NONPOSITIVE_SLOPE
    intercept = fit_intercept_only([-2.0, -1.0, -0.2, 0.0, 0.4, 1.0, 2.0], [1, 1, 0, 1, 0, 0, 0])
    assert math.isfinite(intercept.intercept)

    zero_scores = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0]
    zero_labels = [0, 1, 0, 1, 0, 1]
    with pytest.raises(CalibrationFitError) as zero_slope:
        fit_primary_logistic(zero_scores, zero_labels)
    assert zero_slope.value.reason == FAILURE_NONPOSITIVE_SLOPE

    scores = [-2.0, -1.0, -0.3, 0.0, 0.4, 1.0, 2.0]
    labels = [0, 0, 1, 0, 1, 1, 1]
    with pytest.raises(CalibrationFitError) as exhausted:
        fit_primary_logistic(scores, labels, max_iter=1)
    assert exhausted.value.reason == FAILURE_NONCONVERGENCE
    assert exhausted.value.diagnostics["success"] is False
    with pytest.raises(CalibrationRequestError, match="aligned"):
        fit_primary_logistic(scores, labels[:-1])
    with pytest.raises(CalibrationRequestError, match="non-finite"):
        fit_primary_logistic([0.1, math.nan, 0.3, 0.4], [0, 1, 0, 1])
    with pytest.raises(CalibrationRequestError, match="binary"):
        fit_primary_logistic([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 2])
    with pytest.raises(CalibrationRequestError, match="positive integer"):
        fit_primary_logistic(scores, labels, max_iter=0)
    recovered = fit_primary_logistic(scores, labels)
    assert recovered.slope > 0.0
    assert isinstance(exhausted.value, MappingSolveError)


def test_legacy_comparison_on_well_conditioned_synthetic_cases() -> None:
    cases = [
        (
            np.array([-2.0, -1.0, 0.0, 0.0, 1.0, 2.0], dtype=np.float64),
            np.array([40.0, 80.0, 50.0, 50.0, 80.0, 40.0], dtype=np.float64)
            * _expit(-0.35 + 1.25 * np.array([-2.0, -1.0, 0.0, 0.0, 1.0, 2.0])),
            np.array([40.0, 80.0, 50.0, 50.0, 80.0, 40.0], dtype=np.float64),
            True,
        ),
        (
            np.array([-1.5, -0.2, 0.0, 0.4, 1.25, -0.8, 0.9], dtype=np.float64),
            np.array([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64),
            np.ones(7, dtype=np.float64),
            False,
        ),
    ]
    max_primary = 0.0
    max_offset = 0.0
    compared = 0
    for scores, events, trials, grouped in cases:
        kwargs = {"trials": trials} if grouped else {}
        labels_or_events = events
        current_primary = fit_primary_logistic(scores, labels_or_events, **kwargs)
        current_offset = fit_intercept_only(scores, labels_or_events, **kwargs)
        try:
            legacy_primary = legacy_primary_logistic(scores, labels_or_events, **kwargs)
            legacy_offset = legacy_intercept_only(scores, labels_or_events, **kwargs)
        except CalibrationFitError:
            continue
        compared += 1
        max_primary = max(
            max_primary,
            abs(current_primary.intercept - legacy_primary.intercept),
            abs(current_primary.slope - legacy_primary.slope),
        )
        max_offset = max(max_offset, abs(current_offset.intercept - legacy_offset.intercept))
        current_p = _expit(current_primary.intercept + current_primary.slope * scores)
        legacy_p = _expit(legacy_primary.intercept + legacy_primary.slope * scores)
        assert float(np.max(np.abs(current_p - legacy_p))) <= 1e-10
    assert compared == 2
    assert max_primary <= 1e-8
    assert max_offset <= 1e-8
    print(
        "legacy well-conditioned max abs coefficient differences: "
        f"primary={max_primary:.3e} offset={max_offset:.3e}"
    )
