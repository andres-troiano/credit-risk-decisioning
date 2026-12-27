"""Robust unpenalized calibration mappings for intercept-only and primary fits.

The estimand is unchanged from M2.4: unweighted Bernoulli likelihood on raw
event-oriented margins. The numerical procedure uses centered and scaled
scores, bracketed scalar roots and independent residual checks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from credit_risk.predictive_benchmark.m24_calibration import (
    CalibrationFitError,
    CalibrationRequestError,
    as_binary_labels,
    as_event_counts,
    as_float64_vector,
    as_trial_weights,
)
from credit_risk.predictive_benchmark.m24_calibration_fit import MappingFit, classify_separation, score_spread
from credit_risk.predictive_benchmark.m26_calibration import (
    BRACKET_ABS_TOL,
    BRACKET_REL_TOL,
    CONSTANT_SCORE_NOTE,
    DEFAULT_MAX_ITER,
    DISPERSION_MIN_UNIQUE,
    DTYPE,
    EVAL_BUDGET_FACTOR,
    FAILURE_COMPLETE_SEPARATION,
    FAILURE_CONSTANT_SCORE,
    FAILURE_DISPERSION,
    FAILURE_NONCONVERGENCE,
    FAILURE_NONFINITE_COEFFICIENTS,
    FAILURE_NONPOSITIVE_SLOPE,
    FAILURE_ONE_CLASS,
    FAILURE_QUASI_SEPARATION,
    FAILURE_SINGULAR_INFORMATION,
    INFO_REL_RCOND,
    LOCAL_BRACKET_SPAN,
    MAPPING_SETTINGS_VERSION,
    MAX_BRACKET_EXPANSIONS,
    MEAN_RESIDUAL_TOL,
    NEWTON_CORRECTION_TOL,
    SAFEGUARD_VERSION,
    SCALED_RESIDUAL_TOL,
    SLOPE_STRICTLY_POSITIVE,
    SOLVER_NAME,
    SOLVER_OFFSET,
    SOLVER_PRIMARY,
    UNCERTAINTY_METHOD,
    mapping_settings,
)


class MappingSolveError(CalibrationFitError):
    """Unsupported or numerically exhausted mapping, with aggregate diagnostics."""

    def __init__(
        self,
        reason: str,
        message: str | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(reason, message)
        self.diagnostics = dict(diagnostics or {})


@dataclass
class _SolveState:
    n_evaluations: int = 0
    n_iterations: int = 0
    max_iter: int = DEFAULT_MAX_ITER

    def tick(self, count: int = 1) -> None:
        self.n_evaluations += int(count)
        if self.n_evaluations > max(self.max_iter, 1) * EVAL_BUDGET_FACTOR:
            raise MappingSolveError(
                FAILURE_NONCONVERGENCE,
                "mapping search exhausted the evaluation budget",
            )

    def bump_iteration(self) -> None:
        self.n_iterations += 1


@dataclass(frozen=True)
class _Sample:
    scores: np.ndarray
    events: np.ndarray
    trials: np.ndarray
    event_total: float
    negative_total: float
    trial_total: float
    center: float
    scale: float
    scaled_scores: np.ndarray
    spread: dict[str, Any]


def _require_max_iter(max_iter: int | None) -> int:
    iterations = DEFAULT_MAX_ITER if max_iter is None else max_iter
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise CalibrationRequestError("max_iter must be a positive integer")
    return iterations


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


def _prepare_sample(
    scores: Sequence[Any] | np.ndarray,
    labels_or_events: Sequence[Any] | np.ndarray,
    trials: Sequence[Any] | np.ndarray | None,
) -> _Sample:
    margins, events, weights = _grouped_inputs(scores, labels_or_events, trials)
    event_total = float(np.sum(events))
    trial_total = float(np.sum(weights))
    negative_total = trial_total - event_total
    if event_total <= 0.0 or negative_total <= 0.0:
        raise MappingSolveError(FAILURE_ONE_CLASS, "calibration mapping requires both classes")
    spread = score_spread(margins, weights)
    center = float(np.average(margins, weights=weights))
    if not math.isfinite(center):
        raise MappingSolveError(FAILURE_NONFINITE_COEFFICIENTS, "score center is not finite")
    variance = float(np.average((margins - center) ** 2, weights=weights))
    if not math.isfinite(variance):
        raise MappingSolveError(FAILURE_NONFINITE_COEFFICIENTS, "score variance is not finite")
    scale = math.sqrt(max(variance, 0.0))
    scaled = margins - center if scale <= 0.0 else (margins - center) / scale
    if scaled.size and not np.isfinite(scaled).all():
        raise MappingSolveError(FAILURE_NONFINITE_COEFFICIENTS, "scaled scores are not finite")
    return _Sample(
        scores=margins,
        events=events,
        trials=weights,
        event_total=event_total,
        negative_total=negative_total,
        trial_total=trial_total,
        center=center,
        scale=scale,
        scaled_scores=np.asarray(scaled, dtype=DTYPE),
        spread=spread,
    )


def _linear(intercept: float, slope: float, scores: np.ndarray) -> np.ndarray:
    return intercept + slope * scores


def _probabilities(intercept: float, slope: float, scores: np.ndarray) -> np.ndarray:
    linear = _linear(intercept, slope, scores)
    if linear.size and not np.isfinite(linear).all():
        raise MappingSolveError(
            FAILURE_NONFINITE_COEFFICIENTS,
            "linear predictor is not finite",
        )
    return np.asarray(expit(linear), dtype=DTYPE)


def _nll(sample: _Sample, intercept: float, slope: float) -> float:
    linear = _linear(intercept, slope, sample.scores)
    log_p = -np.logaddexp(0.0, -linear)
    log_not_p = -np.logaddexp(0.0, linear)
    value = -float(np.sum(sample.events * log_p + (sample.trials - sample.events) * log_not_p))
    if not math.isfinite(value):
        raise MappingSolveError(FAILURE_NONFINITE_COEFFICIENTS, "mapping objective is not finite")
    return value


def _score_components(
    sample: _Sample,
    intercept: float,
    slope: float,
) -> dict[str, float]:
    probabilities = _probabilities(intercept, slope, sample.scores)
    residual = sample.trials * probabilities - sample.events
    intercept_sum = float(np.sum(residual))
    slope_sum = float(np.sum(sample.scores * residual))
    scaled_slope_sum = float(np.sum(sample.scaled_scores * residual))
    rms = sample.scale if sample.scale > 0.0 else 1.0
    return {
        "intercept_score_sum": intercept_sum,
        "slope_score_sum": slope_sum,
        "scaled_slope_score_sum": scaled_slope_sum,
        "intercept_score_mean": intercept_sum / sample.trial_total,
        "slope_score_mean": slope_sum / sample.trial_total,
        "scaled_slope_score_mean": scaled_slope_sum / sample.trial_total,
        "slope_score_mean_per_rms": (slope_sum / sample.trial_total) / rms,
        "nll": _nll(sample, intercept, slope),
        "p_min": float(np.min(probabilities)),
        "p_max": float(np.max(probabilities)),
    }


def _information(sample: _Sample, intercept: float, slope: float) -> dict[str, Any]:
    probabilities = _probabilities(intercept, slope, sample.scores)
    weights = sample.trials * probabilities * (1.0 - probabilities)
    hessian = np.array(
        [
            [float(np.sum(weights)), float(np.sum(weights * sample.scores))],
            [
                float(np.sum(weights * sample.scores)),
                float(np.sum(weights * sample.scores * sample.scores)),
            ],
        ],
        dtype=DTYPE,
    )
    finite = bool(np.isfinite(hessian).all())
    eigenvalues = np.linalg.eigvalsh(hessian) if finite else np.array([math.nan, math.nan])
    min_eig = float(np.min(eigenvalues)) if finite else None
    max_eig = float(np.max(eigenvalues)) if finite else None
    cond = None
    rcond = None
    if min_eig is not None and max_eig is not None and max_eig > 0.0:
        cond = max_eig / min_eig if min_eig > 0.0 else None
        rcond = min_eig / max_eig
    return {
        "hessian": hessian,
        "eigenvalues": None if not finite else [float(eigenvalues[0]), float(eigenvalues[1])],
        "min_eigenvalue": min_eig,
        "max_eigenvalue": max_eig,
        "condition_number": cond,
        "relative_condition": rcond,
        "info_intercept": float(hessian[0, 0]) if finite else None,
        "finite": finite,
        "positive_definite": bool(
            finite
            and min_eig is not None
            and max_eig is not None
            and min_eig > INFO_REL_RCOND * max_eig
        ),
    }


def _offset_information_ok(info: dict[str, Any]) -> bool:
    value = info["info_intercept"]
    return bool(info["finite"] and value is not None and value > 0.0)


def _uncertainty(info: dict[str, Any], *, free_slope: bool) -> dict[str, Any]:
    hessian = info["hessian"]
    unavailable = {
        "method": UNCERTAINTY_METHOD,
        "defined": False,
        "reason": FAILURE_SINGULAR_INFORMATION,
        "intercept_se": None,
        "slope_se": None,
        "covariance": None,
        "status": "unavailable",
    }
    if not info["finite"]:
        return unavailable
    if not free_slope:
        value = float(hessian[0, 0])
        if value <= 0.0:
            return unavailable
        se = math.sqrt(1.0 / value)
        return {
            "method": UNCERTAINTY_METHOD,
            "defined": True,
            "reason": None,
            "intercept_se": se,
            "slope_se": 0.0,
            "covariance": [[1.0 / value, 0.0], [0.0, 0.0]],
            "status": "defined",
            "note": "local model-based diagnostic; slope is fixed at one",
        }
    if not info["positive_definite"]:
        return unavailable
    try:
        covariance = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        return unavailable
    intercept_var = float(covariance[0, 0])
    slope_var = float(covariance[1, 1])
    if intercept_var <= 0.0 or slope_var <= 0.0 or not math.isfinite(intercept_var + slope_var):
        return unavailable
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
        "status": "defined",
        "note": "local model-based diagnostic; not used for model selection",
    }


def _expanding_bracket(
    fn: Callable[[float], float],
    state: _SolveState,
    *,
    start_low: float,
    start_high: float,
    search_iter: list[int],
) -> tuple[float, float, float, float]:
    low = float(start_low)
    high = float(start_high)
    f_low = float(fn(low))
    f_high = float(fn(high))
    expansion_limit = min(MAX_BRACKET_EXPANSIONS, state.max_iter)
    for _expansion in range(expansion_limit):
        search_iter[0] += 1
        state.bump_iteration()
        if search_iter[0] > state.max_iter:
            raise MappingSolveError(
                FAILURE_NONCONVERGENCE,
                "mapping search exhausted the iteration budget",
            )
        if f_low == 0.0:
            return low, low, f_low, f_low
        if f_high == 0.0:
            return high, high, f_high, f_high
        if f_low * f_high < 0.0:
            return (low, high, f_low, f_high) if low < high else (high, low, f_high, f_low)
        if abs(f_low) <= abs(f_high):
            step = max(1.0, abs(low) + 1.0)
            low = low * 2.0 if low < 0.0 else low - step
            f_low = float(fn(low))
        else:
            step = max(1.0, abs(high) + 1.0)
            high = high * 2.0 if high > 0.0 else high + step
            f_high = float(fn(high))
        if not math.isfinite(low) or not math.isfinite(high) or abs(low) > 1e6 or abs(high) > 1e6:
            break
    raise MappingSolveError(
        FAILURE_NONCONVERGENCE,
        "scalar root is unbracketed within the evaluation budget",
    )


def _bisect_until_width(
    fn: Callable[[float], float],
    state: _SolveState,
    low: float,
    high: float,
    f_low: float,
    f_high: float,
    search_iter: list[int],
) -> tuple[float, float, float, float, float]:
    left = float(low)
    right = float(high)
    f_left = float(f_low)
    f_right = float(f_high)
    while True:
        width = abs(right - left)
        mid = 0.5 * (left + right)
        target = max(BRACKET_ABS_TOL, BRACKET_REL_TOL * max(1.0, abs(mid)))
        if width <= target:
            return left, right, f_left, f_right, mid
        search_iter[0] += 1
        state.bump_iteration()
        if search_iter[0] > state.max_iter:
            raise MappingSolveError(
                FAILURE_NONCONVERGENCE,
                "mapping search exhausted the iteration budget",
            )
        f_mid = float(fn(mid))
        if f_mid == 0.0:
            return mid, mid, f_mid, f_mid, mid
        if f_left * f_mid < 0.0:
            right = mid
            f_right = f_mid
        else:
            left = mid
            f_left = f_mid


def _solve_scalar_root(
    fn: Callable[[float], float],
    state: _SolveState,
    *,
    start_low: float,
    start_high: float,
) -> dict[str, Any]:
    search_iter = [0]
    low, high, f_low, f_high = _expanding_bracket(
        fn,
        state,
        start_low=start_low,
        start_high=start_high,
        search_iter=search_iter,
    )
    initial_width = abs(high - low)
    if low == high:
        root = low
        width = 0.0
        method = "exact"
        iterations = 0
        evaluations = 0
    else:
        remaining = max(state.max_iter - search_iter[0], 1)
        try:
            root, report = brentq(
                fn,
                low,
                high,
                xtol=BRACKET_ABS_TOL,
                rtol=BRACKET_REL_TOL,
                maxiter=remaining,
                full_output=True,
                disp=False,
            )
        except (RuntimeError, ValueError) as exc:
            raise MappingSolveError(
                FAILURE_NONCONVERGENCE,
                "scalar root search failed",
            ) from exc
        iterations = int(getattr(report, "iterations", 0))
        evaluations = int(getattr(report, "function_calls", 0))
        for _ in range(iterations):
            search_iter[0] += 1
            state.bump_iteration()
            if search_iter[0] > state.max_iter:
                raise MappingSolveError(
                    FAILURE_NONCONVERGENCE,
                    "mapping search exhausted the iteration budget",
                )
        if not bool(getattr(report, "converged", False)):
            left, right, f_left, f_right, root = _bisect_until_width(
                fn, state, low, high, f_low, f_high, search_iter
            )
            low, high, f_low, f_high = left, right, f_left, f_right
            method = "bisection"
            width = abs(high - low)
        else:
            root = float(root)
            method = "brentq"
            span = max(
                BRACKET_ABS_TOL,
                BRACKET_REL_TOL * max(1.0, abs(root)),
            )
            local_low = root - span
            local_high = root + span
            f_local_low = float(fn(local_low))
            f_local_high = float(fn(local_high))
            if f_local_low == 0.0 or f_local_high == 0.0:
                width = 0.0
                method = "exact"
                low = high = root if f_local_low != 0.0 and f_local_high != 0.0 else (
                    local_low if f_local_low == 0.0 else local_high
                )
                root = low
            elif f_local_low * f_local_high < 0.0:
                low, high = local_low, local_high
                f_low, f_high = f_local_low, f_local_high
                width = abs(high - low)
                method = "brentq_local_interval"
            else:
                width = span
    value = float(fn(root))
    return {
        "root": float(root),
        "method": method,
        "bracket": [float(low), float(high)],
        "bracket_width": float(width if low != high else 0.0),
        "initial_bracket_width": initial_width,
        "function_value": value,
        "endpoint_values": [float(f_low), float(f_high)],
        "n_iter": search_iter[0],
        "n_evaluations": evaluations,
    }


def _offset_residual(sample: _Sample, intercept: float, slope: float) -> float:
    probabilities = _probabilities(intercept, slope, sample.scores)
    return float(np.sum(sample.trials * probabilities - sample.events))


def _newton_polish_offset(
    sample: _Sample,
    intercept: float,
    slope: float,
    scores: dict[str, float],
    info: dict[str, Any],
) -> tuple[float, dict[str, float], dict[str, Any], float | None]:
    correction = None
    value = info["info_intercept"]
    if value is None or value <= 0.0:
        return intercept, scores, info, correction
    correction = scores["intercept_score_sum"] / float(value)
    polished = intercept - correction
    if not math.isfinite(polished):
        return intercept, scores, info, correction
    polished_scores = _score_components(sample, polished, slope)
    if abs(polished_scores["intercept_score_mean"]) <= abs(scores["intercept_score_mean"]):
        intercept = polished
        scores = polished_scores
        info = _information(sample, intercept, slope)
        value = info["info_intercept"]
        if value is not None and value > 0.0:
            correction = scores["intercept_score_sum"] / float(value)
    return intercept, scores, info, correction


def _information_scaled_offset_correction(
    scores: dict[str, float],
    info: dict[str, Any],
) -> float | None:
    value = info["info_intercept"]
    if value is None or value <= 0.0:
        return None
    se = math.sqrt(1.0 / float(value))
    if se <= 0.0:
        return None
    correction = scores["intercept_score_sum"] / float(value)
    return abs(correction) / se


def _offset_root(sample: _Sample, state: _SolveState, slope: float) -> dict[str, Any]:
    def residual(intercept: float) -> float:
        state.tick(1)
        return _offset_residual(sample, intercept, slope)

    solved = _solve_scalar_root(residual, state, start_low=-2.0, start_high=2.0)
    intercept = float(solved["root"])
    info = _information(sample, intercept, slope)
    scores = _score_components(sample, intercept, slope)
    intercept, scores, info, _correction = _newton_polish_offset(
        sample, intercept, slope, scores, info
    )
    return {
        "intercept": intercept,
        "root": solved,
        "scores": scores,
        "information": info,
        "newton_correction": None
        if info["info_intercept"] in (None, 0.0)
        else scores["intercept_score_sum"] / float(info["info_intercept"]),
        "information_scaled_correction": _information_scaled_offset_correction(scores, info),
    }


def _bracket_accuracy_ok(root: dict[str, Any]) -> bool:
    if root["method"] == "exact" or float(root["bracket_width"]) == 0.0:
        return True
    mid = 0.5 * (float(root["bracket"][0]) + float(root["bracket"][1]))
    target = max(BRACKET_ABS_TOL, BRACKET_REL_TOL * max(1.0, abs(mid)))
    return float(root["bracket_width"]) <= max(target, LOCAL_BRACKET_SPAN)


def _accept_offset(result: dict[str, Any]) -> None:
    scores = result["scores"]
    if not math.isfinite(result["intercept"]):
        raise MappingSolveError(FAILURE_NONFINITE_COEFFICIENTS, "offset is not finite")
    if abs(scores["intercept_score_mean"]) > MEAN_RESIDUAL_TOL:
        raise MappingSolveError(
            FAILURE_NONCONVERGENCE,
            "offset mean residual exceeds the normalized tolerance",
        )
    if not _offset_information_ok(result["information"]):
        raise MappingSolveError(
            FAILURE_SINGULAR_INFORMATION,
            "offset information is not identified",
        )
    correction = result["information_scaled_correction"]
    if correction is None:
        raise MappingSolveError(
            FAILURE_NONCONVERGENCE,
            "offset information-scaled correction is unavailable",
        )
    if correction > NEWTON_CORRECTION_TOL and not _bracket_accuracy_ok(result["root"]):
        raise MappingSolveError(
            FAILURE_NONCONVERGENCE,
            "offset information-scaled correction remains material",
        )
    if correction > NEWTON_CORRECTION_TOL:
        raise MappingSolveError(
            FAILURE_NONCONVERGENCE,
            "offset information-scaled correction remains material",
        )


def _work_sample(sample: _Sample) -> _Sample:
    if sample.scale > 0.0:
        return _Sample(
            scores=sample.scaled_scores,
            events=sample.events,
            trials=sample.trials,
            event_total=sample.event_total,
            negative_total=sample.negative_total,
            trial_total=sample.trial_total,
            center=0.0,
            scale=1.0,
            scaled_scores=sample.scaled_scores,
            spread=sample.spread,
        )
    return sample


def _profile_slope_root(sample: _Sample, state: _SolveState) -> dict[str, Any]:
    work = _work_sample(sample)

    def profile_score(slope_work: float) -> float:
        offset = _offset_root(work, state, slope_work)
        intercept_work = float(offset["intercept"])
        probabilities = _probabilities(intercept_work, slope_work, work.scores)
        residual = work.trials * probabilities - work.events
        return float(np.sum(work.scaled_scores * residual))

    solved = _solve_scalar_root(profile_score, state, start_low=-1.0, start_high=1.0)
    slope_work = float(solved["root"])
    offset = _offset_root(work, state, slope_work)
    intercept_work = float(offset["intercept"])
    if sample.scale > 0.0:
        slope = slope_work / sample.scale
        intercept = intercept_work - slope * sample.center
    else:
        slope = slope_work
        intercept = intercept_work
    scores = _score_components(sample, intercept, slope)
    info = _information(sample, intercept, slope)
    newton = None
    scaled = None
    if info["positive_definite"]:
        gradient = np.array(
            [scores["intercept_score_sum"], scores["slope_score_sum"]],
            dtype=DTYPE,
        )
        try:
            step = np.linalg.solve(info["hessian"], gradient)
            newton = [float(step[0]), float(step[1])]
            uncertainty = _uncertainty(info, free_slope=True)
            if uncertainty["defined"]:
                scaled = max(
                    abs(step[0]) / float(uncertainty["intercept_se"]),
                    abs(step[1]) / float(uncertainty["slope_se"]),
                )
            polished_intercept = intercept - float(step[0])
            polished_slope = slope - float(step[1])
            if math.isfinite(polished_intercept) and math.isfinite(polished_slope):
                polished_scores = _score_components(sample, polished_intercept, polished_slope)
                current = max(
                    abs(scores["intercept_score_mean"]),
                    abs(scores["scaled_slope_score_mean"]),
                )
                candidate = max(
                    abs(polished_scores["intercept_score_mean"]),
                    abs(polished_scores["scaled_slope_score_mean"]),
                )
                if candidate <= current:
                    intercept = polished_intercept
                    slope = polished_slope
                    scores = polished_scores
                    info = _information(sample, intercept, slope)
                    if info["positive_definite"]:
                        gradient = np.array(
                            [scores["intercept_score_sum"], scores["slope_score_sum"]],
                            dtype=DTYPE,
                        )
                        step = np.linalg.solve(info["hessian"], gradient)
                        newton = [float(step[0]), float(step[1])]
                        uncertainty = _uncertainty(info, free_slope=True)
                        if uncertainty["defined"]:
                            scaled = max(
                                abs(step[0]) / float(uncertainty["intercept_se"]),
                                abs(step[1]) / float(uncertainty["slope_se"]),
                            )
        except np.linalg.LinAlgError:
            newton = None
            scaled = None
    return {
        "intercept": intercept,
        "slope": slope,
        "root": solved,
        "offset": offset,
        "scores": scores,
        "information": info,
        "newton_correction": newton,
        "information_scaled_correction": scaled,
        "work_slope": slope_work,
        "work_intercept": intercept_work,
    }


def _accept_primary(result: dict[str, Any]) -> None:
    scores = result["scores"]
    if not math.isfinite(result["intercept"]) or not math.isfinite(result["slope"]):
        raise MappingSolveError(
            FAILURE_NONFINITE_COEFFICIENTS,
            "primary coefficients are not finite",
        )
    if not result["information"]["positive_definite"]:
        raise MappingSolveError(
            FAILURE_SINGULAR_INFORMATION,
            "primary information is not identified",
        )
    if abs(scores["intercept_score_mean"]) > MEAN_RESIDUAL_TOL:
        raise MappingSolveError(
            FAILURE_NONCONVERGENCE,
            "primary intercept mean residual exceeds the normalized tolerance",
        )
    if abs(scores["scaled_slope_score_mean"]) > SCALED_RESIDUAL_TOL:
        raise MappingSolveError(
            FAILURE_NONCONVERGENCE,
            "primary scaled slope mean residual exceeds the normalized tolerance",
        )
    scaled = result["information_scaled_correction"]
    if scaled is None:
        raise MappingSolveError(
            FAILURE_NONCONVERGENCE,
            "primary information-scaled correction is unavailable",
        )
    if scaled > NEWTON_CORRECTION_TOL:
        raise MappingSolveError(
            FAILURE_NONCONVERGENCE,
            "primary information-scaled correction remains material",
        )


def _base_diagnostics(
    *,
    variant: str,
    sample: _Sample,
    solver_name: str,
    state: _SolveState,
    intercept: float | None,
    slope: float | None,
    scores: dict[str, float] | None,
    info: dict[str, Any] | None,
    uncertainty: dict[str, Any] | None,
    root: dict[str, Any] | None,
    stopping_rule: str,
    stopping_reason: str,
    success: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "settings_version": MAPPING_SETTINGS_VERSION,
        "safeguard_version": SAFEGUARD_VERSION,
        "variant": variant,
        "n_groups": int(sample.scores.shape[0]),
        "trial_total": sample.trial_total,
        "event_total": sample.event_total,
        "negative_total": sample.negative_total,
        "score_spread": sample.spread,
        "score_center": sample.center,
        "score_scale": sample.scale if sample.scale > 0.0 else None,
        "score_scale_status": "defined" if sample.scale > 0.0 else "unavailable",
        "constant_score_note": CONSTANT_SCORE_NOTE,
        "penalty": None,
        "class_weighting": None,
        "used_penalized_m22_helper": False,
        "probability_logit_round_trip": False,
        "settings": mapping_settings(),
        "solver": {
            "solver": SOLVER_NAME,
            "procedure": solver_name,
            "success": success,
            "n_iter": state.n_iterations,
            "n_evaluations": state.n_evaluations,
            "max_iter": state.max_iter,
            "stopping_rule": stopping_rule,
            "stopping_reason": stopping_reason,
            "mean_residual_tol": MEAN_RESIDUAL_TOL,
            "scaled_residual_tol": SCALED_RESIDUAL_TOL,
            "newton_correction_tol": NEWTON_CORRECTION_TOL,
            "bracket_abs_tol": BRACKET_ABS_TOL,
            "root": None
            if root is None
            else {
                "method": root.get("method"),
                "bracket": root.get("bracket"),
                "bracket_width": root.get("bracket_width"),
                "function_value": root.get("function_value"),
            },
        },
        "residuals": None
        if scores is None
        else {
            "units": {
                "intercept_score_mean": "mean_probability_residual",
                "slope_score_mean": "mean_score_weighted_probability_residual",
                "scaled_slope_score_mean": "mean_centered_scaled_score_residual",
                "intercept_score_sum": "summed_probability_residual",
                "slope_score_sum": "summed_score_weighted_probability_residual",
            },
            "intercept_score_sum": scores["intercept_score_sum"],
            "slope_score_sum": scores["slope_score_sum"],
            "intercept_score_mean": scores["intercept_score_mean"],
            "slope_score_mean": scores["slope_score_mean"],
            "scaled_slope_score_mean": scores["scaled_slope_score_mean"],
            "nll": scores["nll"],
        },
        "conditioning": None
        if info is None
        else {
            "min_eigenvalue": info["min_eigenvalue"],
            "max_eigenvalue": info["max_eigenvalue"],
            "condition_number": info["condition_number"],
            "relative_condition": info["relative_condition"],
            "eigenvalues": info["eigenvalues"],
            "status": "defined" if info["finite"] else "unavailable",
        },
        "uncertainty_status": None if uncertainty is None else uncertainty.get("status"),
        "intercept_score_equation": None if scores is None else scores["intercept_score_sum"],
        "slope_score_equation": None
        if scores is None or variant == "intercept_only"
        else scores["slope_score_sum"],
        "nll": None if scores is None else scores["nll"],
        "success": success,
        "coefficients": {"intercept": intercept, "slope": slope},
    }
    if extra:
        payload.update(extra)
    return payload


def _fail(
    reason: str,
    message: str,
    diagnostics: dict[str, Any],
) -> None:
    raise MappingSolveError(reason, message, diagnostics)


def _request_failure_diagnostics(
    *,
    variant: str,
    reason: str,
    sample: _Sample | None,
    state: _SolveState,
    solver_name: str,
) -> dict[str, Any]:
    if sample is None:
        return {
            "settings_version": MAPPING_SETTINGS_VERSION,
            "variant": variant,
            "failure_reason": reason,
            "success": False,
            "solver": {
                "solver": SOLVER_NAME,
                "procedure": solver_name,
                "success": False,
                "n_iter": state.n_iterations,
                "n_evaluations": state.n_evaluations,
                "max_iter": state.max_iter,
                "stopping_reason": reason,
            },
        }
    return _base_diagnostics(
        variant=variant,
        sample=sample,
        solver_name=solver_name,
        state=state,
        intercept=None,
        slope=1.0 if variant == "intercept_only" else None,
        scores=None,
        info=None,
        uncertainty=None,
        root=None,
        stopping_rule="mapping_support_or_numerics",
        stopping_reason=reason,
        success=False,
        extra={"failure_reason": reason},
    )


def fit_intercept_only(
    scores: Sequence[Any] | np.ndarray,
    labels_or_events: Sequence[Any] | np.ndarray,
    *,
    trials: Sequence[Any] | np.ndarray | None = None,
    max_iter: int | None = None,
) -> MappingFit:
    """Unweighted unpenalized offset MLE. Slope remains fixed at one."""
    state = _SolveState(max_iter=_require_max_iter(max_iter))
    sample: _Sample | None = None
    solved: dict[str, Any] | None = None
    try:
        sample = _prepare_sample(scores, labels_or_events, trials)
        solved = _offset_root(sample, state, 1.0)
        _accept_offset(solved)
    except MappingSolveError as exc:
        diagnostics = _request_failure_diagnostics(
            variant="intercept_only",
            reason=exc.reason,
            sample=sample,
            state=state,
            solver_name=SOLVER_OFFSET,
        )
        if sample is not None and solved is not None:
            diagnostics = _base_diagnostics(
                variant="intercept_only",
                sample=sample,
                solver_name=SOLVER_OFFSET,
                state=state,
                intercept=solved.get("intercept"),
                slope=1.0,
                scores=solved.get("scores"),
                info=solved.get("information"),
                uncertainty=None,
                root=solved.get("root"),
                stopping_rule="normalized_mean_residual_and_information_scaled_correction",
                stopping_reason=exc.reason,
                success=False,
                extra={"failure_reason": exc.reason},
            )
        raise MappingSolveError(exc.reason, str(exc), diagnostics) from exc
    intercept = float(solved["intercept"])
    if not math.isfinite(intercept):
        _fail(
            FAILURE_NONFINITE_COEFFICIENTS,
            "intercept is not finite",
            _base_diagnostics(
                variant="intercept_only",
                sample=sample,
                solver_name=SOLVER_OFFSET,
                state=state,
                intercept=None,
                slope=1.0,
                scores=solved["scores"],
                info=solved["information"],
                uncertainty=None,
                root=solved["root"],
                stopping_rule="finite_coefficients",
                stopping_reason=FAILURE_NONFINITE_COEFFICIENTS,
                success=False,
            ),
        )
    uncertainty = _uncertainty(solved["information"], free_slope=False)
    diagnostics = _base_diagnostics(
        variant="intercept_only",
        sample=sample,
        solver_name=SOLVER_OFFSET,
        state=state,
        intercept=intercept,
        slope=1.0,
        scores=solved["scores"],
        info=solved["information"],
        uncertainty=uncertainty,
        root=solved["root"],
        stopping_rule="normalized_mean_residual_and_information_scaled_correction",
        stopping_reason="accepted_offset_root",
        success=True,
        extra={
            "separation": None,
            "newton_correction": solved["newton_correction"],
            "information_scaled_correction": solved["information_scaled_correction"],
        },
    )
    diagnostics["solver"]["nll"] = solved["scores"]["nll"]
    diagnostics["solver"]["gradient_inf_mean"] = abs(solved["scores"]["intercept_score_mean"])
    return MappingFit(
        variant="intercept_only",
        intercept=intercept,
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
    state = _SolveState(max_iter=_require_max_iter(max_iter))
    sample: _Sample | None = None
    solved: dict[str, Any] | None = None
    try:
        sample = _prepare_sample(scores, labels_or_events, trials)
        if sample.spread["constant"]:
            _fail(
                FAILURE_CONSTANT_SCORE,
                "primary mapping requires dispersed calibration scores",
                _base_diagnostics(
                    variant="primary_logistic",
                    sample=sample,
                    solver_name=SOLVER_PRIMARY,
                    state=state,
                    intercept=None,
                    slope=None,
                    scores=None,
                    info=None,
                    uncertainty=None,
                    root=None,
                    stopping_rule="score_dispersion",
                    stopping_reason=FAILURE_CONSTANT_SCORE,
                    success=False,
                    extra={"separation": FAILURE_CONSTANT_SCORE},
                ),
            )
        if sample.spread["n_unique"] < DISPERSION_MIN_UNIQUE or sample.spread["spread"] <= 0.0:
            _fail(
                FAILURE_DISPERSION,
                "primary mapping scores lack dispersion",
                _base_diagnostics(
                    variant="primary_logistic",
                    sample=sample,
                    solver_name=SOLVER_PRIMARY,
                    state=state,
                    intercept=None,
                    slope=None,
                    scores=None,
                    info=None,
                    uncertainty=None,
                    root=None,
                    stopping_rule="score_dispersion",
                    stopping_reason=FAILURE_DISPERSION,
                    success=False,
                ),
            )
        separation = classify_separation(sample.scores, sample.events, sample.trials)
        if separation == FAILURE_COMPLETE_SEPARATION:
            _fail(
                FAILURE_COMPLETE_SEPARATION,
                "primary mapping is completely separated",
                _base_diagnostics(
                    variant="primary_logistic",
                    sample=sample,
                    solver_name=SOLVER_PRIMARY,
                    state=state,
                    intercept=None,
                    slope=None,
                    scores=None,
                    info=None,
                    uncertainty=None,
                    root=None,
                    stopping_rule="separation",
                    stopping_reason=FAILURE_COMPLETE_SEPARATION,
                    success=False,
                    extra={"separation": separation},
                ),
            )
        if separation == FAILURE_QUASI_SEPARATION:
            _fail(
                FAILURE_QUASI_SEPARATION,
                "primary mapping is quasi-completely separated",
                _base_diagnostics(
                    variant="primary_logistic",
                    sample=sample,
                    solver_name=SOLVER_PRIMARY,
                    state=state,
                    intercept=None,
                    slope=None,
                    scores=None,
                    info=None,
                    uncertainty=None,
                    root=None,
                    stopping_rule="separation",
                    stopping_reason=FAILURE_QUASI_SEPARATION,
                    success=False,
                    extra={"separation": separation},
                ),
            )
        solved = _profile_slope_root(sample, state)
        _accept_primary(solved)
    except MappingSolveError as exc:
        if sample is not None and exc.diagnostics:
            raise
        diagnostics = _request_failure_diagnostics(
            variant="primary_logistic",
            reason=exc.reason,
            sample=sample,
            state=state,
            solver_name=SOLVER_PRIMARY,
        )
        if sample is not None and solved is not None:
            diagnostics = _base_diagnostics(
                variant="primary_logistic",
                sample=sample,
                solver_name=SOLVER_PRIMARY,
                state=state,
                intercept=solved.get("intercept"),
                slope=solved.get("slope"),
                scores=solved.get("scores"),
                info=solved.get("information"),
                uncertainty=None,
                root=solved.get("root"),
                stopping_rule="normalized_mean_residual_and_information_scaled_correction",
                stopping_reason=exc.reason,
                success=False,
                extra={
                    "failure_reason": exc.reason,
                    "newton_correction": solved.get("newton_correction"),
                    "information_scaled_correction": solved.get("information_scaled_correction"),
                },
            )
        raise MappingSolveError(exc.reason, str(exc), diagnostics) from exc
    intercept = float(solved["intercept"])
    slope = float(solved["slope"])
    if slope <= SLOPE_STRICTLY_POSITIVE:
        uncertainty = _uncertainty(solved["information"], free_slope=True)
        _fail(
            FAILURE_NONPOSITIVE_SLOPE,
            "primary mapping slope is not strictly positive",
            _base_diagnostics(
                variant="primary_logistic",
                sample=sample,
                solver_name=SOLVER_PRIMARY,
                state=state,
                intercept=intercept,
                slope=slope,
                scores=solved["scores"],
                info=solved["information"],
                uncertainty=uncertainty,
                root=solved["root"],
                stopping_rule="strictly_positive_unconstrained_mle",
                stopping_reason=FAILURE_NONPOSITIVE_SLOPE,
                success=False,
                extra={"separation": None, "interior_positive_slope": False},
            ),
        )
    uncertainty = _uncertainty(solved["information"], free_slope=True)
    diagnostics = _base_diagnostics(
        variant="primary_logistic",
        sample=sample,
        solver_name=SOLVER_PRIMARY,
        state=state,
        intercept=intercept,
        slope=slope,
        scores=solved["scores"],
        info=solved["information"],
        uncertainty=uncertainty,
        root=solved["root"],
        stopping_rule="normalized_mean_residual_and_information_scaled_correction",
        stopping_reason="accepted_profiled_slope_root",
        success=True,
        extra={
            "separation": None,
            "interior_positive_slope": True,
            "newton_correction": solved["newton_correction"],
            "information_scaled_correction": solved["information_scaled_correction"],
            "work_scale_slope": solved["work_slope"],
        },
    )
    diagnostics["solver"]["nll"] = solved["scores"]["nll"]
    diagnostics["solver"]["gradient_inf_mean"] = max(
        abs(solved["scores"]["intercept_score_mean"]),
        abs(solved["scores"]["scaled_slope_score_mean"]),
    )
    return MappingFit(
        variant="primary_logistic",
        intercept=intercept,
        slope=slope,
        slope_fixed=False,
        diagnostics=diagnostics,
        uncertainty=uncertainty,
    )


def fit_calibration_mapping(
    variant: str,
    scores: Sequence[Any] | np.ndarray,
    labels_or_events: Sequence[Any] | np.ndarray,
    *,
    trials: Sequence[Any] | np.ndarray | None = None,
    max_iter: int | None = None,
) -> MappingFit:
    """Small integration entry point for the later M2.4 dispatch."""
    if variant == "intercept_only":
        return fit_intercept_only(scores, labels_or_events, trials=trials, max_iter=max_iter)
    if variant == "primary_logistic":
        return fit_primary_logistic(scores, labels_or_events, trials=trials, max_iter=max_iter)
    raise CalibrationRequestError("estimated mapping variant is not declared")
