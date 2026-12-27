"""Public M2.6 calibration-solver settings tests. Synthetic fixtures only."""

from __future__ import annotations

import inspect

from credit_risk.predictive_benchmark.m24_calibration import mapping_settings as legacy_mapping_settings
from credit_risk.predictive_benchmark.m24_metrics import _fit_intercept_slope, _fit_offset
from credit_risk.predictive_benchmark.m26_calibration import (
    INTEGRATION_DISPATCH,
    MAPPING_SETTINGS_VERSION,
    SOLVER_NAME,
    mapping_settings,
)
from credit_risk.predictive_benchmark.m26_calibration_fit import (
    fit_calibration_mapping,
    fit_intercept_only,
    fit_primary_logistic,
)


def test_m26_settings_are_versioned_and_leave_historical_defaults_intact() -> None:
    settings = mapping_settings()
    legacy = legacy_mapping_settings()
    assert settings["settings_version"] == MAPPING_SETTINGS_VERSION
    assert settings["settings_version"] == "m2.6-calibration-mapping-v1"
    assert settings["solver"] == SOLVER_NAME == "profiled_scalar_root"
    assert settings["penalty"] is None
    assert settings["class_weighting"] is None
    assert settings["slope_floor"] is None
    assert settings["slope_cap"] is None
    assert settings["offset_slope"] == 1.0
    assert settings["mean_residual_tol"] == 1e-12
    assert settings["newton_correction_tol"] == 1e-8
    assert settings["correction_status"] == "proposed_after_m2_development_ranking"
    assert legacy["settings_version"] == "m2.4-calibration-mapping-v0"
    assert legacy["solver"] == "newton_irls"
    assert legacy["gradient_tol"] == 1e-10


def test_integration_dispatch_identifies_later_m24_boundary() -> None:
    assert INTEGRATION_DISPATCH["current_module"] == "credit_risk.predictive_benchmark.m24_calibration_run"
    assert INTEGRATION_DISPATCH["current_function"] == "_fit_variant"
    assert "fit_primary_logistic" in INTEGRATION_DISPATCH["replacement_calls"]
    assert "fit_calibration_mapping" in INTEGRATION_DISPATCH["replacement_calls"]
    assert "m24_metrics" in INTEGRATION_DISPATCH["retrospective_diagnostics"]
    scores = [-1.5, -0.2, 0.0, 0.4, 1.25, -0.8, 0.9]
    labels = [0, 0, 1, 0, 1, 0, 1]
    primary = fit_calibration_mapping("primary_logistic", scores, labels)
    offset = fit_calibration_mapping("intercept_only", scores, labels)
    assert primary.variant == "primary_logistic"
    assert offset.variant == "intercept_only"
    assert offset.slope == 1.0
    assert fit_primary_logistic(scores, labels).slope == primary.slope
    assert fit_intercept_only(scores, labels).intercept == offset.intercept


def test_retrospective_diagnostics_keep_a_separate_bfgs_path() -> None:
    source = inspect.getsource(_fit_intercept_slope) + inspect.getsource(_fit_offset)
    assert "BFGS" in source
    assert "m26_calibration" not in source
    module_source = inspect.getsource(inspect.getmodule(_fit_intercept_slope))
    assert "m26_calibration_fit" not in module_source
