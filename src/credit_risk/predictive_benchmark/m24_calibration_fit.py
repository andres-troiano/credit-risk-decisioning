"""Unpenalized binary MLE for intercept-only and primary logistic mappings."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from credit_risk.predictive_benchmark.m24_calibration import (
    CONSTANT_SCORE_NOTE,
    DISPERSION_MIN_UNIQUE,
    DTYPE,
    FAILURE_COMPLETE_SEPARATION,
    FAILURE_CONSTANT_SCORE,
    FAILURE_DISPERSION,
    FAILURE_NONCONVERGENCE,
    FAILURE_NONFINITE_COEFFICIENTS,
    FAILURE_NONPOSITIVE_SLOPE,
    FAILURE_ONE_CLASS,
    FAILURE_QUASI_SEPARATION,
    FAILURE_SINGULAR_INFORMATION,
    GRADIENT_TOL,
    HESSIAN_RCOND,
    MAPPING_SETTINGS_VERSION,
    MAX_ITER,
    NLL_IMPROVEMENT_TOL,
    PARAMETER_TOL,
    SAFEGUARD_VERSION,
    SLOPE_STRICTLY_POSITIVE,
    SOLVER_NAME,
    UNCERTAINTY_METHOD,
    CalibrationFitError,
    CalibrationRequestError,
    as_binary_labels,
    as_event_counts,
    as_float64_vector,
    as_trial_weights,
    logit,
    mapping_settings,
    sigmoid_array,
)


@dataclass(frozen=True)
class MappingFit:
    variant: str
    intercept: float
    slope: float
    slope_fixed: bool
    diagnostics: dict[str, Any]
    uncertainty: dict[str, Any]


def _grouped_inputs(
    scores: Sequence[Any] | np.ndarray,
    labels_or_events: Sequence[Any] | np.ndarray,
    trials: Sequence[Any] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    margins = as_float64_vector(scores, "scores")
    weights = as_trial_weights(trials, margins.shape[0])
    if trials is None:
        labels = as_binary_labels(labels_or_events, margins.shape[0])
        events = labels.copy()
    else:
        events = as_event_counts(labels_or_events, weights)
    return margins, events, weights


def _class_support(events: np.ndarray, trials: np.ndarray) -> tuple[float, float, float]:
    event_total = float(np.sum(events))
    trial_total = float(np.sum(trials))
    negative_total = trial_total - event_total
    return event_total, negative_total, trial_total


def _require_both_classes(events: np.ndarray, trials: np.ndarray) -> tuple[float, float, float]:
    event_total, negative_total, trial_total = _class_support(events, trials)
    if event_total <= 0.0 or negative_total <= 0.0:
        raise CalibrationFitError(FAILURE_ONE_CLASS, "calibration mapping requires both classes")
    return event_total, negative_total, trial_total


def score_spread(scores: np.ndarray, trials: np.ndarray | None = None) -> dict[str, Any]:
    weights = np.ones(scores.shape[0], dtype=DTYPE) if trials is None else np.asarray(trials, dtype=DTYPE)
    unique = np.unique(scores)
    minimum = float(np.min(scores))
    maximum = float(np.max(scores))
    mean = float(np.average(scores, weights=weights))
    variance = float(np.average((scores - mean) ** 2, weights=weights))
    return {
        "n_rows": int(scores.shape[0]),
        "n_unique": int(unique.shape[0]),
        "minimum": minimum,
        "maximum": maximum,
        "spread": maximum - minimum,
        "mean": mean,
        "std": math.sqrt(max(variance, 0.0)),
        "constant": bool(unique.shape[0] < DISPERSION_MIN_UNIQUE),
    }


def classify_separation(scores: np.ndarray, events: np.ndarray, trials: np.ndarray) -> str | None:
    """Return a separation class for the free-slope mapping, or None if overlapped."""
    positive_mask = events > 0.0
    negative_mask = (trials - events) > 0.0
    if not bool(np.any(positive_mask) and np.any(negative_mask)):
        return None
    unique = np.unique(scores)
    if unique.shape[0] < DISPERSION_MIN_UNIQUE:
        return FAILURE_CONSTANT_SCORE
    pos_scores = scores[positive_mask]
    neg_scores = scores[negative_mask]
    min_pos = float(np.min(pos_scores))
    max_pos = float(np.max(pos_scores))
    min_neg = float(np.min(neg_scores))
    max_neg = float(np.max(neg_scores))
    if min_pos > max_neg or min_neg > max_pos:
        return FAILURE_COMPLETE_SEPARATION
    if min_pos == max_neg or min_neg == max_pos:
        return FAILURE_QUASI_SEPARATION
    return None


def _linear(intercept: float, slope: float, scores: np.ndarray) -> np.ndarray:
    return intercept + slope * scores


def _nll(intercept: float, slope: float, scores: np.ndarray, events: np.ndarray, trials: np.ndarray) -> float:
    linear = _linear(intercept, slope, scores)
    log_p = -np.logaddexp(0.0, -linear)
    log_not_p = -np.logaddexp(0.0, linear)
    value = -float(np.sum(events * log_p + (trials - events) * log_not_p))
    if not math.isfinite(value):
        raise CalibrationFitError(FAILURE_NONFINITE_COEFFICIENTS, "mapping objective is not finite")
    return value


def _mean_score_residual(
    intercept: float,
    slope: float,
    scores: np.ndarray,
    events: np.ndarray,
    trials: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probabilities = sigmoid_array(_linear(intercept, slope, scores))
    residual = trials * probabilities - events
    gradient = np.array(
        [float(np.sum(residual)), float(np.sum(scores * residual))],
        dtype=DTYPE,
    )
    weights = trials * probabilities * (1.0 - probabilities)
    return probabilities, residual, weights


def _hessian(scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    hessian = np.array(
        [
            [float(np.sum(weights)), float(np.sum(weights * scores))],
            [float(np.sum(weights * scores)), float(np.sum(weights * scores * scores))],
        ],
        dtype=DTYPE,
    )
    return hessian


def _invert_information(hessian: np.ndarray, *, free_slope: bool) -> dict[str, Any]:
    if not free_slope:
        info = float(hessian[0, 0])
        if not math.isfinite(info) or info <= HESSIAN_RCOND:
            return {
                "method": UNCERTAINTY_METHOD,
                "defined": False,
                "reason": FAILURE_SINGULAR_INFORMATION,
                "intercept_se": None,
                "slope_se": None,
                "covariance": None,
            }
        se = math.sqrt(1.0 / info)
        return {
            "method": UNCERTAINTY_METHOD,
            "defined": True,
            "reason": None,
            "intercept_se": se,
            "slope_se": 0.0,
            "covariance": [[1.0 / info, 0.0], [0.0, 0.0]],
            "note": "local model-based diagnostic; slope is fixed at one",
        }
    if not np.isfinite(hessian).all():
        return {
            "method": UNCERTAINTY_METHOD,
            "defined": False,
            "reason": FAILURE_SINGULAR_INFORMATION,
            "intercept_se": None,
            "slope_se": None,
            "covariance": None,
        }
    eigenvalues = np.linalg.eigvalsh(hessian)
    if float(np.min(eigenvalues)) <= HESSIAN_RCOND:
        return {
            "method": UNCERTAINTY_METHOD,
            "defined": False,
            "reason": FAILURE_SINGULAR_INFORMATION,
            "intercept_se": None,
            "slope_se": None,
            "covariance": None,
        }
    try:
        covariance = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        return {
            "method": UNCERTAINTY_METHOD,
            "defined": False,
            "reason": FAILURE_SINGULAR_INFORMATION,
            "intercept_se": None,
            "slope_se": None,
            "covariance": None,
        }
    intercept_var = float(covariance[0, 0])
    slope_var = float(covariance[1, 1])
    if intercept_var <= 0.0 or slope_var <= 0.0 or not math.isfinite(intercept_var + slope_var):
        return {
            "method": UNCERTAINTY_METHOD,
            "defined": False,
            "reason": FAILURE_SINGULAR_INFORMATION,
            "intercept_se": None,
            "slope_se": None,
            "covariance": None,
        }
    return {
        "method": UNCERTAINTY_METHOD,
        "defined": True,
        "reason": None,
        "intercept_se": math.sqrt(intercept_var),
        "slope_se": math.sqrt(slope_var),
        "covariance": [
            [float(covariance[0, 0]), float(covariance[0, 1])],
            [float(covariance[1, 0]), float(covariance[1, 1])],
        ],
        "note": "local model-based diagnostic; not used for model selection",
    }


def _newton_fit(
    scores: np.ndarray,
    events: np.ndarray,
    trials: np.ndarray,
    *,
    free_slope: bool,
    max_iter: int,
    gradient_tol: float,
    parameter_tol: float,
) -> tuple[float, float, dict[str, Any]]:
    event_total, _negative_total, trial_total = _require_both_classes(events, trials)
    prevalence = event_total / trial_total
    mean_score = float(np.average(scores, weights=trials))
    intercept = logit(min(max(prevalence, 1e-12), 1.0 - 1e-12)) - (mean_score if not free_slope else 0.0)
    slope = 1.0 if free_slope else 1.0
    if not free_slope:
        intercept = logit(min(max(prevalence, 1e-12), 1.0 - 1e-12)) - mean_score
        slope = 1.0
    nll = _nll(intercept, slope, scores, events, trials)
    last_step = None
    gradient_inf = math.inf
    n_iter = 0
    for iteration in range(1, max_iter + 1):
        n_iter = iteration
        _probabilities, _residual, weights = _mean_score_residual(
            intercept, slope, scores, events, trials
        )
        hessian = _hessian(scores, weights)
        if free_slope:
            gradient = np.array(
                [
                    float(np.sum(trials * sigmoid_array(_linear(intercept, slope, scores)) - events)),
                    float(
                        np.sum(
                            scores * (trials * sigmoid_array(_linear(intercept, slope, scores)) - events)
                        )
                    ),
                ],
                dtype=DTYPE,
            )
            gradient_inf = float(np.max(np.abs(gradient)))
            eigenvalues = np.linalg.eigvalsh(hessian)
            if float(np.min(eigenvalues)) <= HESSIAN_RCOND:
                raise CalibrationFitError(
                    FAILURE_NONCONVERGENCE,
                    "primary mapping information matrix is singular before convergence",
                )
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError as exc:
                raise CalibrationFitError(
                    FAILURE_NONCONVERGENCE,
                    "primary mapping Newton step failed",
                ) from exc
            next_intercept = intercept - float(step[0])
            next_slope = slope - float(step[1])
        else:
            probabilities = sigmoid_array(_linear(intercept, 1.0, scores))
            gradient_value = float(np.sum(trials * probabilities - events))
            gradient_inf = abs(gradient_value)
            info = float(hessian[0, 0])
            if not math.isfinite(info) or info <= HESSIAN_RCOND:
                raise CalibrationFitError(
                    FAILURE_NONCONVERGENCE,
                    "intercept-only information is singular before convergence",
                )
            step_value = gradient_value / info
            next_intercept = intercept - step_value
            next_slope = 1.0
            step = np.array([step_value, 0.0], dtype=DTYPE)
        if not math.isfinite(next_intercept) or not math.isfinite(next_slope):
            raise CalibrationFitError(
                FAILURE_NONFINITE_COEFFICIENTS,
                "mapping coefficients became non-finite",
            )
        next_nll = _nll(next_intercept, next_slope, scores, events, trials)
        step_scale = 1.0
        while next_nll > nll + NLL_IMPROVEMENT_TOL and step_scale > 2.0 ** -20:
            step_scale *= 0.5
            if free_slope:
                next_intercept = intercept - step_scale * float(step[0])
                next_slope = slope - step_scale * float(step[1])
            else:
                next_intercept = intercept - step_scale * float(step[0])
                next_slope = 1.0
            if not math.isfinite(next_intercept) or not math.isfinite(next_slope):
                raise CalibrationFitError(
                    FAILURE_NONFINITE_COEFFICIENTS,
                    "mapping coefficients became non-finite",
                )
            next_nll = _nll(next_intercept, next_slope, scores, events, trials)
        parameter_delta = max(abs(next_intercept - intercept), abs(next_slope - slope))
        intercept = next_intercept
        slope = next_slope
        nll = next_nll
        last_step = parameter_delta
        probabilities = sigmoid_array(_linear(intercept, slope, scores))
        if free_slope:
            gradient = np.array(
                [
                    float(np.sum(trials * probabilities - events)),
                    float(np.sum(scores * (trials * probabilities - events))),
                ],
                dtype=DTYPE,
            )
            gradient_inf = float(np.max(np.abs(gradient)))
        else:
            gradient_inf = abs(float(np.sum(trials * probabilities - events)))
        if gradient_inf <= gradient_tol and parameter_delta <= max(parameter_tol, gradient_tol):
            break
    else:
        raise CalibrationFitError(FAILURE_NONCONVERGENCE, "mapping optimization did not converge")
    if gradient_inf > gradient_tol:
        raise CalibrationFitError(FAILURE_NONCONVERGENCE, "mapping optimization did not converge")
    diagnostics = {
        "solver": SOLVER_NAME,
        "n_iter": n_iter,
        "max_iter": max_iter,
        "gradient_inf": gradient_inf,
        "gradient_tol": gradient_tol,
        "parameter_tol": parameter_tol,
        "last_step": last_step,
        "nll": nll,
        "success": True,
    }
    return intercept, slope, diagnostics


def _require_max_iter(max_iter: int | None) -> int:
    iterations = MAX_ITER if max_iter is None else max_iter
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise CalibrationRequestError("max_iter must be a positive integer")
    return iterations


def _fit_diagnostics(
    *,
    variant: str,
    scores: np.ndarray,
    events: np.ndarray,
    trials: np.ndarray,
    intercept: float,
    slope: float,
    solver: Mapping[str, Any],
    separation: str | None,
) -> dict[str, Any]:
    probabilities = sigmoid_array(_linear(intercept, slope, scores))
    intercept_score = float(np.sum(trials * probabilities - events))
    slope_score = float(np.sum(scores * (trials * probabilities - events)))
    payload = {
        "settings_version": MAPPING_SETTINGS_VERSION,
        "safeguard_version": SAFEGUARD_VERSION,
        "variant": variant,
        "n_groups": int(scores.shape[0]),
        "trial_total": float(np.sum(trials)),
        "event_total": float(np.sum(events)),
        "negative_total": float(np.sum(trials) - np.sum(events)),
        "score_spread": score_spread(scores, trials),
        "separation": separation,
        "constant_score_note": CONSTANT_SCORE_NOTE,
        "intercept_score_equation": intercept_score,
        "slope_score_equation": None if variant == "intercept_only" else slope_score,
        "penalty": None,
        "class_weighting": None,
        "used_penalized_m22_helper": False,
        "probability_logit_round_trip": False,
        "solver": dict(solver),
        "settings": mapping_settings(),
    }
    return payload


def fit_intercept_only(
    scores: Sequence[Any] | np.ndarray,
    labels_or_events: Sequence[Any] | np.ndarray,
    *,
    trials: Sequence[Any] | np.ndarray | None = None,
    max_iter: int | None = None,
) -> MappingFit:
    """Unweighted unpenalized offset MLE. Slope remains fixed at one."""
    margins, events, weights = _grouped_inputs(scores, labels_or_events, trials)
    _require_both_classes(events, weights)
    iterations = _require_max_iter(max_iter)
    intercept, slope, solver = _newton_fit(
        margins,
        events,
        weights,
        free_slope=False,
        max_iter=iterations,
        gradient_tol=GRADIENT_TOL,
        parameter_tol=PARAMETER_TOL,
    )
    if slope != 1.0:
        raise CalibrationFitError(FAILURE_NONFINITE_COEFFICIENTS, "intercept-only slope is not one")
    if not math.isfinite(intercept):
        raise CalibrationFitError(FAILURE_NONFINITE_COEFFICIENTS, "intercept is not finite")
    _probabilities, _residual, info_weights = _mean_score_residual(
        intercept, 1.0, margins, events, weights
    )
    uncertainty = _invert_information(_hessian(margins, info_weights), free_slope=False)
    diagnostics = _fit_diagnostics(
        variant="intercept_only",
        scores=margins,
        events=events,
        trials=weights,
        intercept=intercept,
        slope=1.0,
        solver=solver,
        separation=None,
    )
    return MappingFit(
        variant="intercept_only",
        intercept=float(intercept),
        slope=1.0,
        slope_fixed=True,
        diagnostics=diagnostics,
        uncertainty=uncertainty,
    )


def fit_primary_logistic(
    scores: Sequence[Any] | np.ndarray,
    labels_or_events: Sequence[Any] | np.ndarray,
    *,
    trials: Sequence[Any] | np.ndarray | None = None,
    max_iter: int | None = None,
) -> MappingFit:
    """Unweighted unpenalized two-parameter MLE. Slope must be interior and positive."""
    margins, events, weights = _grouped_inputs(scores, labels_or_events, trials)
    _require_both_classes(events, weights)
    spread = score_spread(margins, weights)
    if spread["constant"]:
        raise CalibrationFitError(
            FAILURE_CONSTANT_SCORE,
            "primary mapping requires dispersed calibration scores",
        )
    if spread["n_unique"] < DISPERSION_MIN_UNIQUE or spread["spread"] <= 0.0:
        raise CalibrationFitError(FAILURE_DISPERSION, "primary mapping scores lack dispersion")
    separation = classify_separation(margins, events, weights)
    if separation == FAILURE_COMPLETE_SEPARATION:
        raise CalibrationFitError(FAILURE_COMPLETE_SEPARATION, "primary mapping is completely separated")
    if separation == FAILURE_QUASI_SEPARATION:
        raise CalibrationFitError(
            FAILURE_QUASI_SEPARATION,
            "primary mapping is quasi-completely separated",
        )
    iterations = _require_max_iter(max_iter)
    intercept, slope, solver = _newton_fit(
        margins,
        events,
        weights,
        free_slope=True,
        max_iter=iterations,
        gradient_tol=GRADIENT_TOL,
        parameter_tol=PARAMETER_TOL,
    )
    if not math.isfinite(intercept) or not math.isfinite(slope):
        raise CalibrationFitError(FAILURE_NONFINITE_COEFFICIENTS, "primary coefficients are not finite")
    if slope <= SLOPE_STRICTLY_POSITIVE:
        raise CalibrationFitError(
            FAILURE_NONPOSITIVE_SLOPE,
            "primary mapping slope is not strictly positive",
        )
    _probabilities, _residual, info_weights = _mean_score_residual(
        intercept, slope, margins, events, weights
    )
    uncertainty = _invert_information(_hessian(margins, info_weights), free_slope=True)
    diagnostics = _fit_diagnostics(
        variant="primary_logistic",
        scores=margins,
        events=events,
        trials=weights,
        intercept=intercept,
        slope=slope,
        solver=solver,
        separation=None,
    )
    diagnostics["interior_positive_slope"] = True
    return MappingFit(
        variant="primary_logistic",
        intercept=float(intercept),
        slope=float(slope),
        slope_fixed=False,
        diagnostics=diagnostics,
        uncertainty=uncertainty,
    )


def independent_intercept_only_offset(
    scores: Sequence[Any] | np.ndarray,
    labels_or_events: Sequence[Any] | np.ndarray,
    *,
    trials: Sequence[Any] | np.ndarray | None = None,
) -> float:
    """Bisection root of the intercept-only score equation. Used as a check."""
    margins, events, weights = _grouped_inputs(scores, labels_or_events, trials)
    _require_both_classes(events, weights)

    def residual(offset: float) -> float:
        probabilities = sigmoid_array(offset + margins)
        return float(np.sum(weights * probabilities - events))

    low = -50.0
    high = 50.0
    if residual(low) >= 0.0 or residual(high) <= 0.0:
        raise CalibrationFitError(FAILURE_NONCONVERGENCE, "intercept-only score equation is unbracketed")
    for _ in range(200):
        mid = 0.5 * (low + high)
        value = residual(mid)
        if abs(value) <= 1e-12 or (high - low) <= 1e-14:
            return mid
        if value > 0.0:
            high = mid
        else:
            low = mid
    return 0.5 * (low + high)
