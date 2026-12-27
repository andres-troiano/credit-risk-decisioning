"""L2-penalized binary logistic helper. Finite design matrix and aligned target only."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

HELPER_VERSION = "m2.2-logit-l2-mean-nll-v1"
SOLVER_NAME = "L-BFGS-B"
DTYPE = np.float64
DEFAULT_MAX_ITER = 1000
DEFAULT_TOL = 1e-9
PENALTY_CONVENTION = "mean_binary_nll_plus_0.5_l2_sum_coef_sq"
FIRST_ORDER_TOL_FLOOR = 1e-7
FIRST_ORDER_TOL_MULTIPLIER = 100.0
SOLVER_FTOL = 0.0
BOUND_ACTIVE_TOL = 1e-12


class LogitInputError(ValueError):
    """Invalid helper input. Messages never include row contents."""


class LogitOptimizationError(RuntimeError):
    """Failed numerical optimization. Messages never include row contents."""


@dataclass(frozen=True)
class LogitFit:
    """Fitted intercept and slopes. Scores are intercept + X @ coef."""

    intercept: float
    coef: np.ndarray
    diagnostics: dict[str, Any]

    def __post_init__(self) -> None:
        coef = np.array(self.coef, dtype=DTYPE, copy=True)
        coef.setflags(write=False)
        object.__setattr__(self, "coef", coef)
        object.__setattr__(self, "intercept", float(self.intercept))
        object.__setattr__(self, "diagnostics", dict(self.diagnostics))


def _as_float64_matrix(X: Any) -> np.ndarray:
    try:
        array = np.asarray(X, dtype=DTYPE)
    except (TypeError, ValueError) as exc:
        raise LogitInputError("design matrix is not numeric") from exc
    if array.ndim == 1:
        raise LogitInputError("design matrix must be two-dimensional")
    if array.ndim != 2:
        raise LogitInputError("design matrix must be two-dimensional")
    if array.shape[0] < 1:
        raise LogitInputError("design matrix has no rows")
    if not np.isfinite(array).all():
        raise LogitInputError("design matrix contains non-finite values")
    return np.array(array, dtype=DTYPE, copy=True)


def _as_binary_target(y: Any, n_rows: int) -> np.ndarray:
    try:
        array = np.asarray(y, dtype=DTYPE)
    except (TypeError, ValueError) as exc:
        raise LogitInputError("target is not numeric") from exc
    if array.ndim != 1:
        raise LogitInputError("target must be one-dimensional")
    if array.shape[0] != n_rows:
        raise LogitInputError("target is not aligned with the design matrix")
    if not np.isfinite(array).all():
        raise LogitInputError("target contains non-finite values")
    if not np.isin(array, (0.0, 1.0)).all():
        raise LogitInputError("target must contain only binary values")
    unique = set(array.tolist())
    if unique != {0.0, 1.0}:
        raise LogitInputError("target does not contain both classes")
    return np.array(array, dtype=DTYPE, copy=True)


def _require_positive_finite(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise LogitInputError(f"{label} is not numeric") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise LogitInputError(f"{label} must be positive and finite")
    return number


def _require_max_iter(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise LogitInputError("max_iter must be a positive integer")
    iterations = int(value)
    if iterations < 1:
        raise LogitInputError("max_iter must be a positive integer")
    return iterations


def _require_nonnegative_indices(nonnegative: Any, n_features: int) -> tuple[int, ...]:
    if nonnegative is None:
        raise LogitInputError("nonnegative indices are invalid")
    try:
        raw = list(nonnegative)
    except TypeError as exc:
        raise LogitInputError("nonnegative indices are invalid") from exc
    indices: list[int] = []
    seen: set[int] = set()
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise LogitInputError("nonnegative indices must be integers")
        index = int(item)
        if index < 0 or index >= n_features:
            raise LogitInputError("nonnegative index is out of range")
        if index in seen:
            raise LogitInputError("nonnegative indices contain duplicates")
        seen.add(index)
        indices.append(index)
    return tuple(indices)


def _sigmoid(linear: np.ndarray) -> np.ndarray:
    probabilities = np.empty_like(linear, dtype=DTYPE)
    positive = linear >= 0.0
    probabilities[positive] = 1.0 / (1.0 + np.exp(-linear[positive]))
    exp_neg = np.exp(linear[~positive])
    probabilities[~positive] = exp_neg / (1.0 + exp_neg)
    return probabilities


def mean_nll(linear: np.ndarray, y: np.ndarray) -> float:
    """Stable mean binary negative log likelihood."""
    return float(np.mean(np.logaddexp(0.0, linear) - y * linear))


def objective_and_gradient(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    l2: float,
) -> tuple[float, np.ndarray]:
    intercept = float(theta[0])
    coef = np.asarray(theta[1:], dtype=DTYPE)
    linear = intercept + X @ coef
    residual = _sigmoid(linear) - y
    n_rows = float(X.shape[0])
    nll = mean_nll(linear, y)
    penalty = 0.5 * l2 * float(np.dot(coef, coef))
    gradient = np.empty(theta.shape[0], dtype=DTYPE)
    gradient[0] = float(np.sum(residual) / n_rows)
    if coef.size:
        gradient[1:] = (X.T @ residual) / n_rows + l2 * coef
    return nll + penalty, gradient


def projected_gradient(
    gradient: np.ndarray,
    theta: np.ndarray,
    nonnegative: tuple[int, ...],
) -> np.ndarray:
    projected = np.array(gradient, dtype=DTYPE, copy=True)
    for index in nonnegative:
        slope_index = index + 1
        if theta[slope_index] <= BOUND_ACTIVE_TOL:
            projected[slope_index] = min(float(projected[slope_index]), 0.0)
    return projected


def first_order_tolerance(tol: float) -> float:
    return max(FIRST_ORDER_TOL_FLOOR, FIRST_ORDER_TOL_MULTIPLIER * float(tol))


def fit_logit(
    X: Any,
    y: Any,
    *,
    l2: float,
    nonnegative: Any = (),
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
) -> LogitFit:
    """Fit an unpenalized intercept and L2 slopes. No silent solver fallback."""
    design = _as_float64_matrix(X)
    target = _as_binary_target(y, design.shape[0])
    penalty = _require_positive_finite(l2, "l2")
    iterations = _require_max_iter(max_iter)
    tolerance = _require_positive_finite(tol, "tol")
    n_features = int(design.shape[1])
    bound_indices = _require_nonnegative_indices(nonnegative, n_features)
    theta0 = np.zeros(n_features + 1, dtype=DTYPE)
    bounds: list[tuple[float | None, float | None]] = [(None, None)]
    bound_set = set(bound_indices)
    for index in range(n_features):
        bounds.append((0.0, None) if index in bound_set else (None, None))

    def _fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return objective_and_gradient(theta, design, target, penalty)

    try:
        result = minimize(
            _fun,
            theta0,
            method=SOLVER_NAME,
            jac=True,
            bounds=bounds,
            options={"maxiter": iterations, "ftol": SOLVER_FTOL, "gtol": tolerance},
        )
    except Exception as exc:  # noqa: BLE001
        raise LogitOptimizationError("logistic optimization failed before completion") from exc

    theta = np.asarray(result.x, dtype=DTYPE)
    if theta.shape != theta0.shape or not np.isfinite(theta).all():
        raise LogitOptimizationError("logistic optimization returned a non-finite parameter")
    objective, gradient = objective_and_gradient(theta, design, target, penalty)
    if not math.isfinite(objective) or not np.isfinite(gradient).all():
        raise LogitOptimizationError("logistic optimization returned a non-finite objective")
    projected = projected_gradient(gradient, theta, bound_indices)
    projected_inf = float(np.max(np.abs(projected))) if projected.size else 0.0
    kkt_tol = first_order_tolerance(tolerance)
    success = bool(result.success)
    status = int(result.status)
    n_iter = int(getattr(result, "nit", 0) or 0)
    if (not success) or projected_inf > kkt_tol:
        raise LogitOptimizationError(
            "logistic optimization failed first-order or termination checks"
        )
    intercept = float(theta[0])
    coef = np.array(theta[1:], dtype=DTYPE, copy=True)
    linear = intercept + design @ coef
    diagnostics = {
        "helper_version": HELPER_VERSION,
        "solver": SOLVER_NAME,
        "penalty_convention": PENALTY_CONVENTION,
        "dtype": "float64",
        "l2": penalty,
        "max_iter": iterations,
        "tol": tolerance,
        "solver_ftol": SOLVER_FTOL,
        "solver_gtol": tolerance,
        "nonnegative": list(bound_indices),
        "n_rows": int(design.shape[0]),
        "n_features": n_features,
        "success": success,
        "status": status,
        "message": str(result.message),
        "n_iter": n_iter,
        "objective": float(objective),
        "mean_nll": mean_nll(linear, target),
        "penalty_value": 0.5 * penalty * float(np.dot(coef, coef)),
        "projected_gradient_inf": projected_inf,
        "first_order_tolerance": kkt_tol,
        "gradient_inf": float(np.max(np.abs(gradient))) if gradient.size else 0.0,
        "intercept_unpenalized": True,
        "weights": None,
        "initialization": "zeros",
    }
    return LogitFit(intercept=intercept, coef=coef, diagnostics=diagnostics)
