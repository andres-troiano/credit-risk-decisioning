"""Synthetic tests for the M2.2 logistic numerical helper."""

from __future__ import annotations

import math

import numpy as np
import pytest

from credit_risk.predictive_benchmark.m22_logit import (
    LogitFit,
    fit_logit,
    mean_nll,
    objective_and_gradient,
)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def test_constant_design_matches_training_log_odds() -> None:
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0], dtype=np.float64)
    X = np.zeros((y.size, 0), dtype=np.float64)
    fitted = fit_logit(X, y, l2=1.0)
    prevalence = float(y.mean())
    assert fitted.coef.shape == (0,)
    assert fitted.intercept == pytest.approx(_logit(prevalence), abs=1e-8)
    assert fitted.diagnostics["success"] is True
    assert fitted.diagnostics["penalty_convention"].startswith("mean_binary_nll")


def test_known_positive_risk_signal() -> None:
    rng_x = np.linspace(-2.0, 2.0, 40)
    X = rng_x.reshape(-1, 1)
    linear = -0.4 + 1.6 * rng_x
    p = 1.0 / (1.0 + np.exp(-linear))
    y = (p >= 0.5).astype(np.float64)
    # Keep both classes and a monotone signal without separation collapse.
    y[:8] = 0.0
    y[-8:] = 1.0
    fitted = fit_logit(X, y, l2=0.05)
    assert fitted.coef[0] > 0.0
    scores = fitted.intercept + X @ fitted.coef
    assert scores[-1] > scores[0]


def test_bound_active_at_zero() -> None:
    x = np.linspace(-1.5, 1.5, 30)
    X = x.reshape(-1, 1)
    y = (x < 0.0).astype(np.float64)
    unconstrained = fit_logit(X, y, l2=0.2)
    assert unconstrained.coef[0] < 0.0
    bounded = fit_logit(X, y, l2=0.2, nonnegative=(0,))
    assert bounded.coef[0] == pytest.approx(0.0, abs=1e-10)
    assert bounded.diagnostics["nonnegative"] == [0]
    assert bounded.diagnostics["projected_gradient_inf"] <= bounded.diagnostics["first_order_tolerance"]
    gradient = objective_and_gradient(
        np.concatenate([[bounded.intercept], bounded.coef]),
        X,
        y,
        0.2,
    )[1]
    # Active bound x=0 requires a nonnegative slope derivative.
    assert gradient[1] >= -bounded.diagnostics["first_order_tolerance"]


def test_unpenalized_intercept_at_non_half_prevalence() -> None:
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    X = np.zeros((y.size, 2), dtype=np.float64)
    fitted = fit_logit(X, y, l2=2.5)
    assert fitted.intercept == pytest.approx(_logit(0.1), abs=1e-8)
    assert np.allclose(fitted.coef, 0.0, atol=1e-10)


def test_row_replication_invariance_under_mean_objective() -> None:
    X = np.array(
        [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.5, -0.5], [-0.2, 0.8], [0.3, -1.0]],
        dtype=np.float64,
    )
    y = np.array([0, 1, 0, 1, 0, 1], dtype=np.float64)
    base = fit_logit(X, y, l2=0.7)
    replicated = fit_logit(np.vstack([X, X, X]), np.concatenate([y, y, y]), l2=0.7)
    assert replicated.intercept == pytest.approx(base.intercept, abs=1e-8)
    assert replicated.coef == pytest.approx(base.coef, abs=1e-8)


def test_gradient_matches_finite_difference() -> None:
    X = np.array([[0.2, -0.4], [1.0, 0.3], [-0.7, 0.8], [0.0, -1.1]], dtype=np.float64)
    y = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    theta = np.array([0.15, -0.4, 0.25], dtype=np.float64)
    l2 = 0.9
    value, gradient = objective_and_gradient(theta, X, y, l2)
    numeric = np.zeros_like(theta)
    eps = 1e-6
    for index in range(theta.size):
        step = np.zeros_like(theta)
        step[index] = eps
        up, _ = objective_and_gradient(theta + step, X, y, l2)
        down, _ = objective_and_gradient(theta - step, X, y, l2)
        numeric[index] = (up - down) / (2.0 * eps)
    assert value == pytest.approx(
        mean_nll(theta[0] + X @ theta[1:], y) + 0.5 * l2 * float(np.dot(theta[1:], theta[1:])),
        abs=1e-12,
    )
    assert gradient == pytest.approx(numeric, abs=1e-6)


def test_invalid_inputs_and_class_support() -> None:
    X = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="two-dimensional"):
        fit_logit(np.array([0.0, 1.0, 2.0]), y, l2=1.0)
    with pytest.raises(ValueError, match="aligned"):
        fit_logit(X, np.array([0.0, 1.0]), l2=1.0)
    with pytest.raises(ValueError, match="non-finite"):
        fit_logit(np.array([[0.0], [np.nan], [1.0]]), y, l2=1.0)
    with pytest.raises(ValueError, match="binary"):
        fit_logit(X, np.array([0.0, 2.0, 1.0]), l2=1.0)
    with pytest.raises(ValueError, match="both classes"):
        fit_logit(X, np.array([1.0, 1.0, 1.0]), l2=1.0)
    with pytest.raises(ValueError, match="positive and finite"):
        fit_logit(X, y, l2=0.0)
    with pytest.raises(ValueError, match="out of range"):
        fit_logit(X, y, l2=1.0, nonnegative=(3,))
    with pytest.raises(ValueError, match="positive integer"):
        fit_logit(X, y, l2=1.0, max_iter=0)


def test_nonconvergence_raises_runtime_error() -> None:
    X = np.linspace(-3.0, 3.0, 25).reshape(-1, 1)
    y = (X[:, 0] > 0.0).astype(np.float64)
    with pytest.raises(RuntimeError, match="optimization failed"):
        fit_logit(X, y, l2=1e-6, max_iter=1, tol=1e-12)


def test_fit_does_not_mutate_inputs_and_returns_logit_fit() -> None:
    X = np.array([[0.0], [1.0], [0.5], [1.5]], dtype=np.float64)
    y = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    X_before = X.copy()
    y_before = y.copy()
    fitted = fit_logit(X, y, l2=1.0)
    assert isinstance(fitted, LogitFit)
    assert np.array_equal(X, X_before)
    assert np.array_equal(y, y_before)
    scores = fitted.intercept + X @ fitted.coef
    assert np.isfinite(scores).all()
    with pytest.raises(ValueError):
        fitted.coef[0] = 0.0
