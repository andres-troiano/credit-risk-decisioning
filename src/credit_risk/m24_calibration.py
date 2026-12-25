"""M2.4 calibration settings, safeguard and public numerical helpers.

Provisional float64 probability safeguard for this synthetic phase:
``eps = 1e-12`` with closed bounds ``[eps, 1 - eps]``. The setting is
versioned as ``m2.4-probability-safeguard-v1`` and remains subject to review
before the M2.5 manifest freeze. Mapping and metric algorithm versions stay
separate from this safeguard identifier.
M2.1 contracts continue to accept probabilities in ``[0, 1]``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

MAPPING_SETTINGS_VERSION = "m2.4-calibration-mapping-v0"
SAFEGUARD_VERSION = "m2.4-probability-safeguard-v1"
DTYPE = np.float64
SAFEGUARD_EPS = 1e-12
SAFEGUARD_LOWER = SAFEGUARD_EPS
SAFEGUARD_UPPER = 1.0 - SAFEGUARD_EPS

SOLVER_NAME = "newton_irls"
MAX_ITER = 100
GRADIENT_TOL = 1e-10
PARAMETER_TOL = 1e-12
HESSIAN_RCOND = 1e-12
SCORE_TIE_TOL = 0.0
DISPERSION_MIN_UNIQUE = 2
SLOPE_STRICTLY_POSITIVE = 0.0
NLL_IMPROVEMENT_TOL = 1e-14

UNCERTAINTY_METHOD = "observed_information_inverse"
CONSTANT_SCORE_NOTE = (
    "A constant calibration score identifies an intercept-only offset and "
    "does not identify a free calibration slope. The primary two-parameter "
    "mapping fails under its exact scope. The intercept-only diagnostic may "
    "still succeed when both classes are present."
)

FAILURE_ONE_CLASS = "one_class"
FAILURE_CONSTANT_SCORE = "constant_score"
FAILURE_COMPLETE_SEPARATION = "complete_separation"
FAILURE_QUASI_SEPARATION = "quasi_complete_separation"
FAILURE_NONPOSITIVE_SLOPE = "nonpositive_slope"
FAILURE_NONCONVERGENCE = "nonconvergence"
FAILURE_NONFINITE_COEFFICIENTS = "nonfinite_coefficients"
FAILURE_SINGULAR_INFORMATION = "singular_information"
FAILURE_DISPERSION = "score_dispersion"


class CalibrationError(Exception):
    """Base M2.4 calibration failure. Messages never include row contents."""


class CalibrationRequestError(CalibrationError):
    """Malformed mapping request or out-of-domain numerical input."""


class CalibrationIntegrityError(CalibrationError):
    """Lineage, window, key, fit-reference or batch-role integrity failure."""


class CalibrationFitError(CalibrationError):
    """Estimated mapping is unsupported. Distinct from a malformed request."""

    def __init__(self, reason: str, message: str | None = None) -> None:
        self.reason = str(reason)
        super().__init__(f"{self.reason}: {message or 'mapping fit failed'}")


def mapping_settings() -> dict[str, Any]:
    return {
        "settings_version": MAPPING_SETTINGS_VERSION,
        "safeguard_version": SAFEGUARD_VERSION,
        "dtype": "float64",
        "safeguard_eps": SAFEGUARD_EPS,
        "safeguard_bounds": [SAFEGUARD_LOWER, SAFEGUARD_UPPER],
        "solver": SOLVER_NAME,
        "max_iter": MAX_ITER,
        "gradient_tol": GRADIENT_TOL,
        "parameter_tol": PARAMETER_TOL,
        "hessian_rcond": HESSIAN_RCOND,
        "score_tie_tol": SCORE_TIE_TOL,
        "dispersion_min_unique": DISPERSION_MIN_UNIQUE,
        "slope_rule": "strictly_positive_unconstrained_mle",
        "penalty": None,
        "class_weighting": None,
        "event_count_gate": None,
        "uncertainty_method": UNCERTAINTY_METHOD,
        "constant_score_note": CONSTANT_SCORE_NOTE,
        "review_before_m25_freeze": True,
    }


def _as_float(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CalibrationRequestError(f"{label} is not numeric") from exc
    return number


def require_finite_margin(value: Any) -> float:
    margin = _as_float(value, "margin")
    if not math.isfinite(margin):
        raise CalibrationRequestError("margin is not finite")
    return margin


def require_open_unit_interval(value: Any, label: str = "probability") -> float:
    probability = _as_float(value, label)
    if not math.isfinite(probability) or probability <= 0.0 or probability >= 1.0:
        raise CalibrationRequestError(f"{label} is outside (0, 1)")
    return probability


def require_m24_probability(value: Any) -> float:
    """Reject unsafeguarded endpoints. M2.4 metrics must consume these values."""
    probability = _as_float(value, "probability")
    if not math.isfinite(probability):
        raise CalibrationRequestError("probability is not finite")
    if probability <= 0.0 or probability >= 1.0:
        raise CalibrationRequestError("M2.4 probability is unsafeguarded")
    if probability < SAFEGUARD_LOWER or probability > SAFEGUARD_UPPER:
        raise CalibrationRequestError("probability is outside the safeguarded assessment domain")
    return probability


def sigmoid(margin: Any) -> float:
    value = require_finite_margin(margin)
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def sigmoid_array(margins: np.ndarray) -> np.ndarray:
    values = np.asarray(margins, dtype=DTYPE)
    if values.size and not np.isfinite(values).all():
        raise CalibrationRequestError("linear predictor is not finite")
    probabilities = np.empty_like(values, dtype=DTYPE)
    positive = values >= 0.0
    probabilities[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_neg = np.exp(values[~positive])
    probabilities[~positive] = exp_neg / (1.0 + exp_neg)
    return probabilities


@dataclass(frozen=True)
class SafeguardedProbability:
    raw_margin: float
    linear_predictor: float
    unsafeguarded_probability: float
    predicted_probability: float
    saturated: bool
    clipped: bool


def safeguard_probability(
    *,
    raw_margin: Any,
    linear_predictor: Any,
) -> SafeguardedProbability:
    margin = require_finite_margin(raw_margin)
    linear = require_finite_margin(linear_predictor)
    unsafeguarded = float(sigmoid(linear))
    if not math.isfinite(unsafeguarded):
        raise CalibrationRequestError("probability is not finite")
    saturated = unsafeguarded <= 0.0 or unsafeguarded >= 1.0
    clipped_value = min(max(unsafeguarded, SAFEGUARD_LOWER), SAFEGUARD_UPPER)
    clipped = clipped_value != unsafeguarded or saturated
    safeguarded = require_m24_probability(clipped_value)
    return SafeguardedProbability(
        raw_margin=margin,
        linear_predictor=linear,
        unsafeguarded_probability=unsafeguarded,
        predicted_probability=safeguarded,
        saturated=saturated,
        clipped=clipped,
    )


def apply_raw_mapping(raw_margin: Any) -> SafeguardedProbability:
    margin = require_finite_margin(raw_margin)
    return safeguard_probability(raw_margin=margin, linear_predictor=margin)


def apply_intercept_only(raw_margin: Any, intercept: Any) -> SafeguardedProbability:
    margin = require_finite_margin(raw_margin)
    offset = require_finite_margin(intercept)
    return safeguard_probability(raw_margin=margin, linear_predictor=offset + margin)


def apply_primary_mapping(raw_margin: Any, intercept: Any, slope: Any) -> SafeguardedProbability:
    margin = require_finite_margin(raw_margin)
    offset = require_finite_margin(intercept)
    scale = require_finite_margin(slope)
    if scale <= SLOPE_STRICTLY_POSITIVE:
        raise CalibrationRequestError("primary mapping slope is not strictly positive")
    return safeguard_probability(raw_margin=margin, linear_predictor=offset + scale * margin)


def logit(probability: Any) -> float:
    value = require_open_unit_interval(probability)
    return math.log(value) - math.log1p(-value)


def as_float64_vector(values: Sequence[Any] | np.ndarray, label: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=DTYPE)
    except (TypeError, ValueError) as exc:
        raise CalibrationRequestError(f"{label} is not numeric") from exc
    if array.ndim != 1:
        raise CalibrationRequestError(f"{label} must be one-dimensional")
    if array.size < 1:
        raise CalibrationRequestError(f"{label} is empty")
    if not np.isfinite(array).all():
        raise CalibrationRequestError(f"{label} contains non-finite values")
    return np.array(array, dtype=DTYPE, copy=True)


def as_binary_labels(values: Sequence[Any] | np.ndarray, n_expected: int) -> np.ndarray:
    labels = as_float64_vector(values, "labels")
    if labels.shape[0] != n_expected:
        raise CalibrationRequestError("labels are not aligned with scores")
    if not np.isin(labels, (0.0, 1.0)).all():
        raise CalibrationRequestError("labels must be binary")
    return labels


def as_trial_weights(
    trials: Sequence[Any] | np.ndarray | None,
    n_expected: int,
) -> np.ndarray:
    if trials is None:
        return np.ones(n_expected, dtype=DTYPE)
    weights = as_float64_vector(trials, "trial counts")
    if weights.shape[0] != n_expected:
        raise CalibrationRequestError("trial counts are not aligned with scores")
    if np.any(weights <= 0.0):
        raise CalibrationRequestError("trial counts must be positive")
    return weights


def as_event_counts(
    events: Sequence[Any] | np.ndarray,
    trials: np.ndarray,
) -> np.ndarray:
    counts = as_float64_vector(events, "event counts")
    if counts.shape[0] != trials.shape[0]:
        raise CalibrationRequestError("event counts are not aligned with scores")
    if np.any(counts < 0.0) or np.any(counts > trials):
        raise CalibrationRequestError("event counts are outside the trial totals")
    return counts
