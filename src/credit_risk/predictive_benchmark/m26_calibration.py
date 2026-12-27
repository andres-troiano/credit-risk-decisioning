"""M2.6 versioned calibration-solver settings.

This module is a numerical correction proposed after the M2 development
ranking. Historical M2.4 defaults remain unchanged. The later integrator
dispatches mapping fits through this version; retrospective assessment
diagnostics in ``m24_metrics`` keep their own solver path.
"""

from __future__ import annotations

from typing import Any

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
    SAFEGUARD_VERSION,
    SLOPE_STRICTLY_POSITIVE,
    UNCERTAINTY_METHOD,
)

MAPPING_SETTINGS_VERSION = "m2.6-calibration-mapping-v1"
SOLVER_NAME = "profiled_scalar_root"
SOLVER_OFFSET = "bracketed_offset_root"
SOLVER_PRIMARY = "intercept_profiled_slope_root"

# Acceptance thresholds are derived from float64 precision and 1-D root
# behaviour on synthetic problems. They are not tuned to any development case.
#
# float64 machine epsilon is about 2.22e-16. A mean residual of 1e-12 is
# several thousand ulps and remains negligible for probability calibration,
# including samples of order 1e5. Summed residuals are never compared with a
# fixed absolute cutoff independent of sample size or score scale.
MEAN_RESIDUAL_TOL = 1e-12
SCALED_RESIDUAL_TOL = 1e-12
BRACKET_ABS_TOL = 1e-12
BRACKET_REL_TOL = 1e-14
NEWTON_CORRECTION_TOL = 1e-8
INFO_REL_RCOND = 1e-12
DEFAULT_MAX_ITER = 200
MAX_BRACKET_EXPANSIONS = 80
EVAL_BUDGET_FACTOR = 400
LOCAL_BRACKET_SPAN = 1e-8

INTEGRATION_DISPATCH = {
    "boundary": "m2.4 mapping-fit dispatch",
    "current_module": "credit_risk.predictive_benchmark.m24_calibration_run",
    "current_calls": (
        "fit_intercept_only",
        "fit_primary_logistic",
    ),
    "current_function": "_fit_variant",
    "replacement_module": "credit_risk.predictive_benchmark.m26_calibration_fit",
    "replacement_calls": (
        "fit_intercept_only",
        "fit_primary_logistic",
        "fit_calibration_mapping",
    ),
    "settings_version_consumers": (
        "credit_risk.predictive_benchmark.m24_calibration_run mapping_ref construction",
        "credit_risk.predictive_benchmark.m24_calibration_run CalibrationRunResult.settings",
        "credit_risk.predictive_benchmark.m25_manifest frozen mapping settings",
        "credit_risk.predictive_benchmark.m25_benchmark mapping dispatch through _fit_variant",
    ),
    "lomo_and_sensitivity": (
        "Leave-one-calibration-month-out refits and sensitivity mappings "
        "reuse the same _fit_variant path and must switch with the primary "
        "and intercept-only calls."
    ),
    "retrospective_diagnostics": (
        "credit_risk.predictive_benchmark.m24_metrics._fit_intercept_slope and "
        "calibration_in_the_large use a separate BFGS path and are not "
        "changed by this solver"
    ),
    "historical_defaults": "credit_risk.predictive_benchmark.m24_calibration mapping_settings remain v0",
    "probability_safeguard": "unchanged m2.4-probability-safeguard-v1 staging safeguard",
}


def mapping_settings() -> dict[str, Any]:
    """Return the explicit M2.6 mapping-solver settings."""
    return {
        "settings_version": MAPPING_SETTINGS_VERSION,
        "safeguard_version": SAFEGUARD_VERSION,
        "dtype": "float64",
        "solver": SOLVER_NAME,
        "offset_solver": SOLVER_OFFSET,
        "primary_solver": SOLVER_PRIMARY,
        "max_iter": DEFAULT_MAX_ITER,
        "mean_residual_tol": MEAN_RESIDUAL_TOL,
        "scaled_residual_tol": SCALED_RESIDUAL_TOL,
        "bracket_abs_tol": BRACKET_ABS_TOL,
        "bracket_rel_tol": BRACKET_REL_TOL,
        "newton_correction_tol": NEWTON_CORRECTION_TOL,
        "info_rel_rcond": INFO_REL_RCOND,
        "max_bracket_expansions": MAX_BRACKET_EXPANSIONS,
        "eval_budget_factor": EVAL_BUDGET_FACTOR,
        "dispersion_min_unique": DISPERSION_MIN_UNIQUE,
        "slope_rule": "strictly_positive_unconstrained_mle",
        "penalty": None,
        "class_weighting": None,
        "event_count_gate": None,
        "slope_floor": None,
        "slope_cap": None,
        "score_centering": "weighted_mean",
        "score_scaling": "weighted_std_if_positive",
        "offset_slope": 1.0,
        "uncertainty_method": UNCERTAINTY_METHOD,
        "constant_score_note": CONSTANT_SCORE_NOTE,
        "legacy_settings_version": "m2.4-calibration-mapping-v0",
        "correction_status": "proposed_after_m2_development_ranking",
    }


__all__ = [
    "BRACKET_ABS_TOL",
    "BRACKET_REL_TOL",
    "CONSTANT_SCORE_NOTE",
    "DEFAULT_MAX_ITER",
    "DISPERSION_MIN_UNIQUE",
    "DTYPE",
    "EVAL_BUDGET_FACTOR",
    "FAILURE_COMPLETE_SEPARATION",
    "FAILURE_CONSTANT_SCORE",
    "FAILURE_DISPERSION",
    "FAILURE_NONCONVERGENCE",
    "FAILURE_NONFINITE_COEFFICIENTS",
    "FAILURE_NONPOSITIVE_SLOPE",
    "FAILURE_ONE_CLASS",
    "FAILURE_QUASI_SEPARATION",
    "FAILURE_SINGULAR_INFORMATION",
    "INFO_REL_RCOND",
    "INTEGRATION_DISPATCH",
    "LOCAL_BRACKET_SPAN",
    "MAPPING_SETTINGS_VERSION",
    "MAX_BRACKET_EXPANSIONS",
    "MEAN_RESIDUAL_TOL",
    "NEWTON_CORRECTION_TOL",
    "SAFEGUARD_VERSION",
    "SCALED_RESIDUAL_TOL",
    "SLOPE_STRICTLY_POSITIVE",
    "SOLVER_NAME",
    "SOLVER_OFFSET",
    "SOLVER_PRIMARY",
    "UNCERTAINTY_METHOD",
    "mapping_settings",
]
