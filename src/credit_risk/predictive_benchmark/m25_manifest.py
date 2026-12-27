"""M2.5 candidate manifest, freeze loader and pure selection routine.

Builds the development benchmark recipes from versioned production settings.
Does not fit, score, assess or open loan-level artifacts.
"""

from __future__ import annotations

import inspect
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import scipy

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_io import write_json
from credit_risk.analytical_dataset.m13_calendar import scoring_months_for_update
from credit_risk.analytical_dataset.m13_contract import (
    ACCESS_VERSION,
    CALENDAR_VERSION,
    DEVELOPMENT_SCORING_END,
    DEVELOPMENT_SCORING_START,
    MATURITY_OFFSET,
    PREDICTOR_FIELDS,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
    TRAIN_MONTHS,
    CALIBRATION_MONTHS,
)
from credit_risk.analytical_dataset.m14_contract import (
    RECONCILIATION_VERSION,
    REFERENCE_SCORING_E,
    REFERENCE_SCORING_ELIGIBLE,
    REFERENCE_SCORING_N,
    REFERENCE_SCORING_U,
)
from credit_risk.predictive_benchmark.m21_contract import (
    CONTRACT_VERSION,
    N_DEVELOPMENT_UPDATES,
    N_UNIQUE_SCORING_MONTHS,
    PRIMARY_CALIBRATION_SCENARIO,
    PRIMARY_MAPPING_VARIANT,
)
from credit_risk.predictive_benchmark.m21_identity import CandidateIdentity, digest_payload, expected_historical_lineage
from credit_risk.predictive_benchmark.m21_schedule import development_updates, unique_scoring_months
from credit_risk.predictive_benchmark.m22_logit import (
    DEFAULT_MAX_ITER,
    DEFAULT_TOL,
    FIRST_ORDER_TOL_FLOOR,
    FIRST_ORDER_TOL_MULTIPLIER,
    HELPER_VERSION,
    PENALTY_CONVENTION,
    SOLVER_FTOL,
    SOLVER_NAME as LOGIT_SOLVER_NAME,
    first_order_tolerance,
    fit_logit,
)
from credit_risk.predictive_benchmark.m22_logistic import (
    CENTER_RULE,
    CLIP_RULE,
    KNOT_QUANTILES,
    KNOT_REDUCTION_RULE,
    MISSING_RULE,
    PIPELINE_VERSION as LOGISTIC_PIPELINE_VERSION,
    QUANTILE_METHOD,
    RCS_NORMALIZATION,
    SCALE_RULE,
    UNSUPPORTED_RULE,
    ZERO_SCALE_RULE,
    fit_logistic,
    logistic_settings,
)
from credit_risk.predictive_benchmark.m22_scorecard import (
    FALLBACK_INFEASIBLE,
    FALLBACK_NO_OBSERVED,
    FALLBACK_SINGLE_CLASS_OBSERVED,
    IV_FORMULA,
    PROFILE_CONSERVATIVE,
    PROFILE_DEFAULTS,
    PROFILE_MODERATE,
    QUANTILE_CONVENTION,
    SCORECARD_VERSION,
    ScorecardSettings,
    _fit_logit_helper,
)
from credit_risk.predictive_benchmark.m23_lightgbm import (
    DEVICE_TYPE,
    DETERMINISTIC,
    FORCE_COL_WISE,
    NUM_THREADS,
    SIGMOID,
    USE_MISSING,
    ZERO_AS_MISSING,
    LightGBMSettings,
    lightgbm_version,
)
from credit_risk.predictive_benchmark.m23_lightgbm_features import (
    DISABLED_RULE,
    MEDIAN_FALLBACK_RULE,
    NATIVE_MISSING_RULE,
    NO_CLIP_RULE,
    ONE_HOT_RULE,
)
from credit_risk.predictive_benchmark.m24_calibration import (
    DISPERSION_MIN_UNIQUE,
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
    MAX_ITER as MAPPING_MAX_ITER,
    PARAMETER_TOL,
    SAFEGUARD_EPS,
    SAFEGUARD_VERSION,
    SCORE_TIE_TOL,
    SOLVER_NAME as MAPPING_SOLVER_NAME,
    UNCERTAINTY_METHOD,
    mapping_settings,
    require_m24_probability,
)
from credit_risk.predictive_benchmark.m24_metrics import natural_log_loss
from credit_risk.predictive_benchmark.m25_preflight import (
    EXPANDED_TERM_PRODUCTS,
    REQUIRED_DEVELOPMENT_RUN_ID,
)

MANIFEST_VERSION = "m2.5-candidate-manifest-v1"
SELECTION_VERSION = "m2.5-selection-v1"
RECIPE_VERSION = "m2.5-base-recipe-v1"
ADDITIVE_MAX_ITER = 5000
BENCHMARK_SEED = 42
SELECTION_ABS_TOL = 1e-12
N_BASE_RECIPES = 18
N_SCHEDULED_FITS = 198
REFERENCE_SCORING_RESOLVED = REFERENCE_SCORING_E + REFERENCE_SCORING_N
ACCEPTED_PREFLIGHT_RELATIVE = (
    "artifacts/m2_5/20261224T165250Z_full/preflight_20261225T170518Z/preflight.json"
)
ACCEPTED_PILOT_CONFIG_RELATIVE = (
    "artifacts/m2_5/20261224T165250Z_full/pilot_2018_20261225T171626Z/config.json"
)
ACCEPTED_PILOT_STATUS_RELATIVE = (
    "artifacts/m2_5/20261224T165250Z_full/pilot_2018_20261225T171626Z/pilot.json"
)
IMPLEMENTATION_FILES: tuple[str, ...] = (
    "src/credit_risk/predictive_benchmark/m21_contract.py",
    "src/credit_risk/predictive_benchmark/m21_identity.py",
    "src/credit_risk/predictive_benchmark/m21_schedule.py",
    "src/credit_risk/predictive_benchmark/m22_logit.py",
    "src/credit_risk/predictive_benchmark/m22_logistic.py",
    "src/credit_risk/predictive_benchmark/m22_scorecard.py",
    "src/credit_risk/predictive_benchmark/m23_lightgbm.py",
    "src/credit_risk/predictive_benchmark/m23_lightgbm_features.py",
    "src/credit_risk/predictive_benchmark/m24_calibration.py",
    "src/credit_risk/predictive_benchmark/m24_calibration_fit.py",
    "src/credit_risk/predictive_benchmark/m24_metrics.py",
    "src/credit_risk/predictive_benchmark/m25_manifest.py",
)
SPECIFICATION_ORDER: tuple[str, ...] = ("linear", "spline", "scorecard", "lightgbm")
LOGISTIC_L2: tuple[float, ...] = (1e-4, 1e-5, 1e-6)
LIGHTGBM_GRID: tuple[tuple[str, int, int, int, float, int], ...] = (
    ("LGB-01", 15, 4, 1000, 10.0, 75),
    ("LGB-02", 15, 4, 1000, 10.0, 150),
    ("LGB-03", 15, 4, 500, 5.0, 75),
    ("LGB-04", 15, 4, 500, 5.0, 150),
    ("LGB-05", 31, 5, 1000, 10.0, 75),
    ("LGB-06", 31, 5, 1000, 10.0, 150),
    ("LGB-07", 31, 5, 500, 5.0, 75),
    ("LGB-08", 31, 5, 500, 5.0, 150),
)
SCORECARD_GRID: tuple[tuple[str, str, float], ...] = (
    ("WOE-01", PROFILE_CONSERVATIVE, 1e-4),
    ("WOE-02", PROFILE_CONSERVATIVE, 1e-5),
    ("WOE-03", PROFILE_MODERATE, 1e-4),
    ("WOE-04", PROFILE_MODERATE, 1e-5),
)
EXPECTED_CONSERVATIVE = {
    "max_ordinary_bins": 5,
    "min_share": 0.05,
    "min_events": 30,
    "min_negatives": 30,
}
EXPECTED_MODERATE = {
    "max_ordinary_bins": 8,
    "min_share": 0.02,
    "min_events": 20,
    "min_negatives": 20,
}


class ManifestError(Exception):
    """Safe manifest or selection failure. Messages never include row contents."""


class ManifestIntegrityError(ManifestError):
    """Membership, chronology, lineage or tamper failure. Stop and investigate."""


def additive_solver_settings() -> dict[str, Any]:
    return {
        "solver": LOGIT_SOLVER_NAME,
        "helper_version": HELPER_VERSION,
        "penalty_convention": PENALTY_CONVENTION,
        "max_iter": ADDITIVE_MAX_ITER,
        "prior_default_max_iter": DEFAULT_MAX_ITER,
        "tol": DEFAULT_TOL,
        "solver_ftol": SOLVER_FTOL,
        "solver_gtol": DEFAULT_TOL,
        "first_order_check": "projected_gradient_inf",
        "first_order_tol_floor": FIRST_ORDER_TOL_FLOOR,
        "first_order_tol_multiplier": FIRST_ORDER_TOL_MULTIPLIER,
        "first_order_tolerance": first_order_tolerance(DEFAULT_TOL),
        "intercept": "unpenalized",
        "rescale_l2_by_sample_size": False,
        "weights": "none",
    }


def frozen_mapping_settings() -> dict[str, Any]:
    settings = dict(mapping_settings())
    settings["review_before_m25_freeze"] = False
    settings["accepted_for_m25_freeze"] = True
    settings["failure_reasons"] = [
        FAILURE_ONE_CLASS,
        FAILURE_CONSTANT_SCORE,
        FAILURE_COMPLETE_SEPARATION,
        FAILURE_QUASI_SEPARATION,
        FAILURE_NONPOSITIVE_SLOPE,
        FAILURE_NONCONVERGENCE,
        FAILURE_NONFINITE_COEFFICIENTS,
        FAILURE_SINGULAR_INFORMATION,
        FAILURE_DISPERSION,
    ]
    settings["upper_slope_cutoff"] = None
    settings["substitution_or_carry_forward"] = False
    settings["fit_unpenalized_resolved_only_on_frozen_margins"] = True
    return settings


def environment_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "lightgbm": lightgbm_version(),
    }


def verify_settings_against_code() -> None:
    if DEFAULT_MAX_ITER != 1000:
        raise ManifestError("prior additive iteration default is no longer 1000")
    if PENALTY_CONVENTION != "mean_binary_nll_plus_0.5_l2_sum_coef_sq":
        raise ManifestError("additive penalty convention cannot be represented faithfully")
    if dict(PROFILE_DEFAULTS[PROFILE_CONSERVATIVE]) != EXPECTED_CONSERVATIVE:
        raise ManifestError("conservative scorecard profile cannot be represented faithfully")
    if dict(PROFILE_DEFAULTS[PROFILE_MODERATE]) != EXPECTED_MODERATE:
        raise ManifestError("moderate scorecard profile cannot be represented faithfully")
    if not DETERMINISTIC or not FORCE_COL_WISE or DEVICE_TYPE != "cpu" or NUM_THREADS != 1:
        raise ManifestError("LightGBM deterministic execution settings cannot be represented faithfully")
    if SIGMOID != 1.0 or not USE_MISSING or ZERO_AS_MISSING:
        raise ManifestError("LightGBM missingness or sigmoid settings cannot be represented faithfully")
    logistic_src = inspect.getsource(fit_logistic)
    if "max_iter=max_iter" not in logistic_src:
        raise ManifestError("logistic factory does not pass the declared iteration budget")
    helper_src = inspect.getsource(_fit_logit_helper)
    if "max_iter=settings.max_iter" not in helper_src:
        raise ManifestError("scorecard factory does not pass the declared iteration budget")
    logit_src = inspect.getsource(fit_logit)
    if '"maxiter": iterations' not in logit_src:
        raise ManifestError("additive solver does not receive the declared iteration budget")
    linear = logistic_settings(specification="linear", l2=1e-4, max_iter=ADDITIVE_MAX_ITER)
    spline = logistic_settings(specification="spline", l2=1e-6, max_iter=ADDITIVE_MAX_ITER)
    if dict(linear.values).get("max_iter") != str(ADDITIVE_MAX_ITER):
        raise ManifestError("logistic settings omit the declared iteration budget")
    if dict(spline.values).get("max_iter") != str(ADDITIVE_MAX_ITER):
        raise ManifestError("spline settings omit the declared iteration budget")
    scorecard = scorecard_settings_for(PROFILE_CONSERVATIVE, 1e-4)
    if scorecard.max_iter != ADDITIVE_MAX_ITER:
        raise ManifestError("scorecard settings omit the declared iteration budget")
    mapping = mapping_settings()
    if mapping.get("event_count_gate") is not None or mapping.get("safeguard_eps") != 1e-12:
        raise ManifestError("mapping settings cannot be represented faithfully")
    if mapping.get("slope_rule") != "strictly_positive_unconstrained_mle":
        raise ManifestError("mapping slope rule cannot be represented faithfully")


def _identity_for(family: str, specification: str, settings: Any) -> dict[str, Any]:
    identity = CandidateIdentity(
        family=family,
        specification=specification,
        settings=settings,
        seed=BENCHMARK_SEED,
        lineage=expected_historical_lineage(),
    )
    return {
        "family": identity.family,
        "specification": identity.specification,
        "settings_version": identity.settings.settings_version,
        "settings_digest": identity.settings_digest,
        "seed": identity.seed,
        "candidate_id": identity.candidate_id,
        "settings": dict(identity.settings.values),
    }


def logistic_recipe(specification: str, l2: float, alias: str, priority: int) -> dict[str, Any]:
    settings = logistic_settings(
        specification=specification,
        l2=l2,
        term_vocabulary="expanded",
        max_iter=ADDITIVE_MAX_ITER,
        tol=DEFAULT_TOL,
    )
    recorded = dict(settings.values)
    if recorded.get("max_iter") != str(ADDITIVE_MAX_ITER):
        raise ManifestError("logistic factory did not record the declared iteration budget")
    if recorded.get("l2") != repr(float(l2)):
        raise ManifestError("logistic factory did not record the declared penalty")
    payload = {
        "alias": alias,
        "priority": priority,
        "recipe_version": RECIPE_VERSION,
        "l2": float(l2),
        "max_iter": ADDITIVE_MAX_ITER,
        "term_vocabulary": "expanded",
        "term_products": list(EXPANDED_TERM_PRODUCTS),
        "pipeline_version": LOGISTIC_PIPELINE_VERSION,
        "solver": additive_solver_settings(),
        "representation": {
            "center_rule": CENTER_RULE,
            "scale_rule": SCALE_RULE,
            "clip_rule": CLIP_RULE,
            "missing_rule": MISSING_RULE,
            "unsupported_rule": UNSUPPORTED_RULE,
            "zero_scale_rule": ZERO_SCALE_RULE,
            "quantile_method": QUANTILE_METHOD,
            "knot_quantiles": list(KNOT_QUANTILES) if specification == "spline" else None,
            "knot_reduction_rule": KNOT_REDUCTION_RULE if specification == "spline" else None,
            "rcs_normalization": RCS_NORMALIZATION if specification == "spline" else None,
        },
    }
    payload.update(_identity_for("logistic", specification, settings))
    return payload


def scorecard_settings_for(profile: str, l2: float) -> ScorecardSettings:
    defaults = PROFILE_DEFAULTS[profile]
    return ScorecardSettings(
        profile=profile,
        l2=l2,
        h=200.0,
        max_prebins=20,
        max_ordinary_bins=int(defaults["max_ordinary_bins"]),
        min_share=float(defaults["min_share"]),
        min_events=int(defaults["min_events"]),
        min_negatives=int(defaults["min_negatives"]),
        term_vocabulary=EXPANDED_TERM_PRODUCTS,
        ltv_special_cuts=False,
        max_iter=ADDITIVE_MAX_ITER,
        tol=DEFAULT_TOL,
        seed=BENCHMARK_SEED,
    )


def scorecard_recipe(alias: str, profile: str, l2: float, priority: int) -> dict[str, Any]:
    settings = scorecard_settings_for(profile, l2)
    if settings.max_iter != ADDITIVE_MAX_ITER:
        raise ManifestError("scorecard factory did not record the declared iteration budget")
    payload = {
        "alias": alias,
        "priority": priority,
        "recipe_version": RECIPE_VERSION,
        "profile": profile,
        "l2": float(l2),
        "max_iter": ADDITIVE_MAX_ITER,
        "h": 200.0,
        "max_prebins": 20,
        "ltv_special_cuts": False,
        "share_denominator": "observed_nonmissing_training_count",
        "share_minimum": "round_up",
        "evidence_scaled": False,
        "quantile_convention": QUANTILE_CONVENTION,
        "iv_formula": IV_FORMULA,
        "tie_break": "fewer_bins_then_lexicographic_prebin_cuts",
        "fico_nonnegative_bound": True,
        "fallback_policies": [
            FALLBACK_NO_OBSERVED,
            FALLBACK_INFEASIBLE,
            FALLBACK_SINGLE_CLASS_OBSERVED,
        ],
        "neutral_fallback": "neutral_ordinary_evidence_keep_supported_missing",
        "solver": additive_solver_settings(),
        "term_products": list(EXPANDED_TERM_PRODUCTS),
        "scorecard_version": SCORECARD_VERSION,
    }
    payload.update(_identity_for("scorecard", "scorecard", settings.versioned()))
    return payload


def lightgbm_settings_for(
    num_leaves: int,
    max_depth: int,
    min_data_in_leaf: int,
    lambda_l2: float,
    num_boost_round: int,
) -> LightGBMSettings:
    return LightGBMSettings(
        num_leaves=num_leaves,
        max_depth=max_depth,
        min_data_in_leaf=min_data_in_leaf,
        lambda_l2=lambda_l2,
        num_boost_round=num_boost_round,
        learning_rate=0.05,
        seed=BENCHMARK_SEED,
        term_vocabulary="expanded",
    )


def lightgbm_recipe(
    alias: str,
    num_leaves: int,
    max_depth: int,
    min_data_in_leaf: int,
    lambda_l2: float,
    num_boost_round: int,
    priority: int,
) -> dict[str, Any]:
    settings = lightgbm_settings_for(
        num_leaves, max_depth, min_data_in_leaf, lambda_l2, num_boost_round
    )
    payload = {
        "alias": alias,
        "priority": priority,
        "recipe_version": RECIPE_VERSION,
        "coupled_leaves_depth": [num_leaves, max_depth],
        "coupled_min_data_lambda": [min_data_in_leaf, float(lambda_l2)],
        "num_boost_round": num_boost_round,
        "learning_rate": 0.05,
        "pilot_hyperparameters": alias == "LGB-04",
        "native_l2_convention": "lightgbm_lambda_l2",
        "booster_params": settings.booster_params(),
        "missingness": {
            "native_missing_rule": NATIVE_MISSING_RULE,
            "median_fallback_rule": MEDIAN_FALLBACK_RULE,
            "disabled_rule": DISABLED_RULE,
            "zero_as_missing": False,
            "use_missing": True,
            "mixed_training_missingness": "native_missing",
            "median_substitution": "only_when_training_complete",
        },
        "clip_rule": NO_CLIP_RULE,
        "one_hot_rule": ONE_HOT_RULE,
        "term_products": list(EXPANDED_TERM_PRODUCTS),
        "lightgbm_version": lightgbm_version(),
    }
    payload.update(_identity_for("lightgbm", "lightgbm", settings.versioned()))
    return payload


def build_candidate_grid() -> dict[str, list[dict[str, Any]]]:
    linear = [
        logistic_recipe("linear", l2, f"LIN-0{index}", index)
        for index, l2 in enumerate(LOGISTIC_L2, start=1)
    ]
    spline = [
        logistic_recipe("spline", l2, f"RCS-0{index}", index)
        for index, l2 in enumerate(LOGISTIC_L2, start=1)
    ]
    scorecard = [
        scorecard_recipe(alias, profile, l2, priority)
        for priority, (alias, profile, l2) in enumerate(SCORECARD_GRID, start=1)
    ]
    lightgbm = [
        lightgbm_recipe(alias, leaves, depth, min_data, l2, rounds, priority)
        for priority, (alias, leaves, depth, min_data, l2, rounds) in enumerate(
            LIGHTGBM_GRID, start=1
        )
    ]
    return {
        "linear": linear,
        "spline": spline,
        "scorecard": scorecard,
        "lightgbm": lightgbm,
    }


def expected_calendar() -> dict[str, Any]:
    updates = []
    collected: list[str] = []
    for year in development_updates():
        months = scoring_months_for_update(year)
        if any(month > DEVELOPMENT_SCORING_END for month in months):
            raise ManifestError("later decisions are not authorized")
        collected.extend(months)
        updates.append({"update_year": year, "scoring_months": list(months)})
    unique = unique_scoring_months()
    if len(development_updates()) != N_DEVELOPMENT_UPDATES:
        raise ManifestError("development update count does not match the accepted calendar")
    if set(unique) != set(collected):
        raise ManifestError("scoring months do not match the accepted unique calendar")
    if unique[0] != DEVELOPMENT_SCORING_START or unique[-1] != DEVELOPMENT_SCORING_END:
        raise ManifestError("scoring bounds do not match the accepted development calendar")
    if DEVELOPMENT_SCORING_END != "2018-09":
        raise ManifestError("later decisions are not authorized")
    if updates[-1]["scoring_months"][-1] != "2018-09":
        raise ManifestError("2018 scoring does not end in September")
    return {
        "updates": list(development_updates()),
        "n_updates": N_DEVELOPMENT_UPDATES,
        "train_months": TRAIN_MONTHS,
        "calibration_months": CALIBRATION_MONTHS,
        "maturity_offset_months": MATURITY_OFFSET,
        "scoring_start": DEVELOPMENT_SCORING_START,
        "scoring_end": DEVELOPMENT_SCORING_END,
        "n_unique_scoring_months": N_UNIQUE_SCORING_MONTHS,
        "unique_scoring_months": list(unique),
        "by_update": updates,
        "reject_later_decisions": True,
        "expected_months_independent_of_results": True,
    }


def implementation_fingerprints(root: Path) -> dict[str, str]:
    fingerprints = {}
    for relative in IMPLEMENTATION_FILES:
        path = root / relative
        if not path.is_file():
            raise ManifestError(f"implementation file is missing: {relative}")
        fingerprints[relative] = sha256_file(path)
    return fingerprints


def lockfile_fingerprint(root: Path) -> str:
    path = root / "uv.lock"
    if not path.is_file():
        raise ManifestError("lockfile is missing")
    return sha256_file(path)


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ManifestError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ManifestError(f"{label} must be a JSON object")
    return payload


def lineage_references(root: Path, *, require_present: bool) -> dict[str, Any]:
    references = {
        "expected_run_id": REQUIRED_DEVELOPMENT_RUN_ID,
        "index_version": REQUIRED_INDEX_VERSION,
        "m11_dataset_version": REQUIRED_M11_DATASET_VERSION,
        "m12_dataset_version": REQUIRED_M12_DATASET_VERSION,
        "access_version": ACCESS_VERSION,
        "calendar_version": CALENDAR_VERSION,
        "reconciliation_version": RECONCILIATION_VERSION,
        "contract_version": CONTRACT_VERSION,
        "accepted_preflight": "preflight_20261225T170518Z",
        "accepted_pilot": "pilot_2018_20261225T171626Z",
        "preflight_relative": ACCEPTED_PREFLIGHT_RELATIVE,
        "pilot_config_relative": ACCEPTED_PILOT_CONFIG_RELATIVE,
        "pilot_status_relative": ACCEPTED_PILOT_STATUS_RELATIVE,
        "pilot_excluded_from_benchmark": True,
        "require_fresh_benchmark_fits_including_2018": True,
        "references_are_not_live_input_verification": True,
        "lightgbm_reporting_semantics": {
            "mixed_training_missingness": "native_missing",
            "median_substitution": "only_when_training_complete",
            "historical_dti_fallback_counts": "misclassified_native_missing_as_fallback",
            "historical_counts_overwritten": False,
            "historical_counts_are_imputation_evidence": False,
        },
    }
    if not require_present:
        return references
    preflight = _read_json(root / ACCEPTED_PREFLIGHT_RELATIVE, "accepted preflight metadata")
    if preflight.get("ok") is not True or preflight.get("status") != "READY FOR PILOT REVIEW":
        raise ManifestError("accepted preflight metadata is not the successful review record")
    identity = dict(preflight.get("identity") or {})
    if identity.get("run_id") != REQUIRED_DEVELOPMENT_RUN_ID:
        raise ManifestError("accepted preflight identity does not match the development run")
    config = _read_json(root / ACCEPTED_PILOT_CONFIG_RELATIVE, "accepted pilot configuration")
    status = _read_json(root / ACCEPTED_PILOT_STATUS_RELATIVE, "accepted pilot status")
    if config.get("pilot_only") is not True or config.get("benchmark_manifest") is not False:
        raise ManifestError("accepted pilot configuration is not the excluded pilot record")
    if status.get("ok") is not True or status.get("status") != "READY FOR MANIFEST REVIEW":
        raise ManifestError("accepted pilot status is not the successful pilot review record")
    if (status.get("identity") or {}).get("run_id") != REQUIRED_DEVELOPMENT_RUN_ID:
        raise ManifestError("accepted pilot identity does not match the development run")
    references["preflight_status"] = preflight.get("status")
    references["pilot_status"] = status.get("status")
    references["pilot_only"] = True
    return references


def substantive_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {"content_digest", "output_dir", "frozen_at"}
    return {key: value for key, value in payload.items() if key not in excluded}


def manifest_digest(payload: Mapping[str, Any]) -> str:
    return digest_payload(substantive_manifest(payload))


def build_manifest(root: Path, *, require_lineage_files: bool = False) -> dict[str, Any]:
    verify_settings_against_code()
    grid = build_candidate_grid()
    recipes = [item for specification in SPECIFICATION_ORDER for item in grid[specification]]
    aliases = [item["alias"] for item in recipes]
    candidate_ids = [item["candidate_id"] for item in recipes]
    if len(recipes) != N_BASE_RECIPES or len(set(aliases)) != N_BASE_RECIPES:
        raise ManifestError("candidate grid does not contain 18 distinct aliases")
    if len(set(candidate_ids)) != N_BASE_RECIPES:
        raise ManifestError("candidate grid contains duplicate effective recipes")
    calendar = expected_calendar()
    scheduled = [
        {"alias": item["alias"], "candidate_id": item["candidate_id"], "update_year": year}
        for item in recipes
        for year in calendar["updates"]
    ]
    if len(scheduled) != N_SCHEDULED_FITS:
        raise ManifestError("scheduled candidate-update fits are not 198")
    payload = {
        "manifest_version": MANIFEST_VERSION,
        "selection_version": SELECTION_VERSION,
        "recipe_version": RECIPE_VERSION,
        "status": "FROZEN FOR BENCHMARK REVIEW",
        "lineage": lineage_references(root, require_present=require_lineage_files),
        "predictors": list(PREDICTOR_FIELDS),
        "labels": "accepted_m1_binary_resolved_only_for_fitting",
        "prevalence": "natural",
        "sample_weighting": None,
        "class_weighting": None,
        "seed": BENCHMARK_SEED,
        "term_vocabulary": "expanded",
        "term_products": list(EXPANDED_TERM_PRODUCTS),
        "term_levels": ["120", "180", "240", "300", "360", "other_valid", "missing"],
        "calendar": calendar,
        "cross_checks": {
            "eligible_loans": REFERENCE_SCORING_ELIGIBLE,
            "resolved_loans": REFERENCE_SCORING_RESOLVED,
            "events": REFERENCE_SCORING_E,
            "negatives": REFERENCE_SCORING_N,
            "unresolved": REFERENCE_SCORING_U,
            "note": "cross-checks only; membership checks remain authoritative",
        },
        "additive_solver": additive_solver_settings(),
        "mapping": frozen_mapping_settings(),
        "environment": environment_versions(),
        "selection": {
            "version": SELECTION_VERSION,
            "metric": "pooled_resolved_mean_natural_log_loss",
            "mapping_variant": PRIMARY_MAPPING_VARIANT,
            "calibration_scenario": PRIMARY_CALIBRATION_SCENARIO,
            "weighting": "equal_loan",
            "summation": "stable_float64_deterministic_key_order",
            "tie_rule": "absolute_1e-12_of_actual_minimum_then_priority",
            "tie_abs_tol": SELECTION_ABS_TOL,
            "relative_tolerance": None,
            "pairwise_tie_chaining": False,
            "round_before_selection": False,
            "priority": {
                specification: [item["alias"] for item in grid[specification]]
                for specification in SPECIFICATION_ORDER
            },
            "excluded_from_selection": [
                "raw",
                "intercept_only",
                "equal_month_summaries",
                "auc",
                "brier",
                "age_sensitivity",
                "uncertainty",
                "calibration_label_scenarios",
                "maintenance_effects",
                "economics",
            ],
            "linear_control_role": "m3_sensitivity_only",
            "post_ranking_diagnostics": ["sensitivity_mappings", "leave_one_month_out"],
        },
        "failure_policy": {
            "base_or_primary_statistical_failure": "candidate_incomplete",
            "drop_month_to_qualify": False,
            "diagnostic_or_sensitivity_failure_invalidates_primary": False,
            "substitution_or_carry_forward": False,
            "integrity_errors": "stop_and_investigate",
            "no_viable_candidate": "report_gap_without_winner",
        },
        "grid": grid,
        "n_base_recipes": N_BASE_RECIPES,
        "n_scheduled_fits": N_SCHEDULED_FITS,
        "scheduled_fits": scheduled,
        "pilot_differences": {
            "pilot_excluded": True,
            "pilot_max_iter": DEFAULT_MAX_ITER,
            "benchmark_max_iter": ADDITIVE_MAX_ITER,
            "pilot_linear_l2": 1e-5,
            "pilot_scorecard": "conservative_l2_1e-5",
            "pilot_lightgbm_alias": "LGB-04",
            "fresh_fits_required": True,
        },
        "lockfile_fingerprint": lockfile_fingerprint(root),
        "implementation_fingerprints": implementation_fingerprints(root),
    }
    payload["content_digest"] = manifest_digest(payload)
    return payload


def validate_manifest(payload: Mapping[str, Any], *, expected_digest: str) -> dict[str, Any]:
    if not isinstance(expected_digest, str) or len(expected_digest) != 64:
        raise ManifestIntegrityError("expected manifest digest is required")
    observed = manifest_digest(payload)
    recorded = payload.get("content_digest")
    if observed != expected_digest or recorded != expected_digest:
        raise ManifestIntegrityError("manifest digest does not match the expected freeze")
    if payload.get("manifest_version") != MANIFEST_VERSION:
        raise ManifestIntegrityError("manifest version mismatch")
    if payload.get("n_base_recipes") != N_BASE_RECIPES or payload.get("n_scheduled_fits") != N_SCHEDULED_FITS:
        raise ManifestIntegrityError("manifest cardinality mismatch")
    grid = payload.get("grid") or {}
    aliases = [item["alias"] for specification in SPECIFICATION_ORDER for item in grid.get(specification) or []]
    ids = [item["candidate_id"] for specification in SPECIFICATION_ORDER for item in grid.get(specification) or []]
    if len(aliases) != N_BASE_RECIPES or len(set(aliases)) != N_BASE_RECIPES or len(set(ids)) != N_BASE_RECIPES:
        raise ManifestIntegrityError("manifest recipes are not unique")
    calendar = payload.get("calendar") or {}
    if calendar.get("scoring_end") != "2018-09" or calendar.get("n_unique_scoring_months") != 129:
        raise ManifestIntegrityError("manifest calendar bounds mismatch")
    if payload.get("additive_solver", {}).get("max_iter") != ADDITIVE_MAX_ITER:
        raise ManifestIntegrityError("manifest iteration budget mismatch")
    return dict(payload)


def load_frozen_manifest(path: Path, *, expected_digest: str) -> dict[str, Any]:
    payload = _read_json(path, "frozen manifest")
    return validate_manifest(payload, expected_digest=expected_digest)


def existing_freeze_dirs(root: Path, run_id: str) -> list[Path]:
    base = root / "artifacts" / "m2_5" / run_id
    if not base.exists():
        return []
    return sorted(path for path in base.glob("manifest_*") if path.is_dir())


def freeze_manifest(
    root: Path,
    *,
    expected_run_id: str,
    stamp: str | None = None,
    require_lineage_files: bool = True,
) -> dict[str, Any]:
    if expected_run_id != REQUIRED_DEVELOPMENT_RUN_ID:
        raise ManifestError("expected run id does not match the authorized development run")
    if existing_freeze_dirs(root, expected_run_id):
        raise ManifestError("an existing freeze cannot be overwritten")
    payload = build_manifest(root, require_lineage_files=require_lineage_files)
    token = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = root / "artifacts" / "m2_5" / expected_run_id / f"manifest_{token}"
    if out_dir.exists():
        raise ManifestError("manifest output path already exists")
    out_dir.mkdir(parents=True, exist_ok=False)
    payload["output_dir"] = str(out_dir)
    payload["frozen_at"] = token
    write_json(out_dir / "manifest.json", payload)
    (out_dir / "digest.sha256").write_text(payload["content_digest"] + "\n")
    loaded = load_frozen_manifest(out_dir / "manifest.json", expected_digest=payload["content_digest"])
    if loaded["content_digest"] != payload["content_digest"]:
        raise ManifestIntegrityError("frozen manifest failed round-trip validation")
    return payload


def _pair(row: Mapping[str, Any]) -> tuple[str, str]:
    loan = str(row.get("loan_identifier") or "")
    month = str(row.get("decision_month") or "")
    if not loan or not month:
        raise ManifestIntegrityError("selection row is missing a key")
    if month > DEVELOPMENT_SCORING_END:
        raise ManifestIntegrityError("selection row is outside the development scoring boundary")
    return loan, month


def _canonical_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], ...]:
    keyed = [(_pair(row), row) for row in rows]
    keys = [key for key, _row in keyed]
    if len(keys) != len(set(keys)):
        raise ManifestIntegrityError("selection rows contain duplicate keys")
    return tuple(row for _key, row in sorted(keyed, key=lambda item: (item[0][1], item[0][0])))


def _canonical_keys(keys: Sequence[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    unique = tuple(sorted(((str(loan), str(month)) for loan, month in keys), key=lambda item: (item[1], item[0])))
    if len(unique) != len(set(unique)):
        raise ManifestIntegrityError("expected membership contains duplicate keys")
    for _loan, month in unique:
        if month > DEVELOPMENT_SCORING_END:
            raise ManifestIntegrityError("expected membership is outside the development scoring boundary")
    return unique


def _stable_mean(values: Sequence[float]) -> float:
    if not values:
        raise ManifestIntegrityError("resolved selection support is empty")
    array = np.asarray(list(values), dtype=np.float64)
    if not np.isfinite(array).all():
        raise ManifestIntegrityError("selection loss is not finite")
    total = np.float64(0.0)
    for value in array:
        total = np.float64(total + value)
    return float(total / np.float64(len(array)))


def select_specification(
    specification: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    expected_updates: Sequence[int],
    expected_eligible: Mapping[int, Sequence[tuple[str, str]]],
    expected_resolved: Mapping[int, Sequence[tuple[str, str]]],
) -> dict[str, Any]:
    if specification not in SPECIFICATION_ORDER:
        raise ManifestError("specification is not declared")
    priority = [item["alias"] for item in build_candidate_grid()[specification]]
    by_alias = {str(item.get("alias")): item for item in candidates}
    if set(by_alias) != set(priority) or len(by_alias) != len(candidates):
        raise ManifestIntegrityError("selection candidates do not match the frozen aliases")
    scored: list[dict[str, Any]] = []
    for alias in priority:
        candidate = by_alias[alias]
        if candidate.get("specification") != specification:
            raise ManifestIntegrityError("candidate specification does not match the selection group")
        incomplete_reason = None
        losses: list[float] = []
        for year in expected_updates:
            updates = candidate.get("updates") or {}
            update = updates.get(year) if year in updates else updates.get(str(year))
            if not isinstance(update, Mapping):
                raise ManifestIntegrityError("candidate is missing an expected update")
            if update.get("integrity_error"):
                raise ManifestIntegrityError(str(update.get("integrity_error")))
            if not update.get("base_success") or not update.get("primary_success"):
                incomplete_reason = "base_or_primary_statistical_failure"
                continue
            eligible_expected = _canonical_keys(expected_eligible[year])
            resolved_expected = _canonical_keys(expected_resolved[year])
            if not set(resolved_expected).issubset(eligible_expected):
                raise ManifestIntegrityError("resolved membership is not a subset of eligible membership")
            eligible_rows = _canonical_rows(update.get("eligible") or [])
            observed_eligible = tuple(_pair(row) for row in eligible_rows)
            if observed_eligible != eligible_expected:
                raise ManifestIntegrityError("candidate eligible keys do not match the expected membership")
            if update.get("claimed_complete") is False:
                incomplete_reason = "incomplete_primary_predictions"
                continue
            for row in eligible_rows:
                try:
                    require_m24_probability(row.get("predicted_probability"))
                except Exception as exc:  # noqa: BLE001
                    raise ManifestIntegrityError("complete candidate is missing a valid primary prediction") from exc
            resolved_rows = _canonical_rows(update.get("resolved") or [])
            observed_resolved = tuple(_pair(row) for row in resolved_rows)
            if observed_resolved != resolved_expected:
                raise ManifestIntegrityError("candidate resolved keys do not match the expected membership")
            for row in resolved_rows:
                label = row.get("binary_label")
                if label not in {0, 1}:
                    raise ManifestIntegrityError("selection requires resolved binary labels")
                probability = require_m24_probability(row.get("predicted_probability"))
                losses.append(natural_log_loss(probability, int(label)))
        if incomplete_reason is None and not losses:
            raise ManifestIntegrityError("complete candidate has no resolved selection rows")
        mean_loss = None if incomplete_reason else _stable_mean(losses)
        scored.append(
            {
                "alias": alias,
                "complete": incomplete_reason is None,
                "reason": incomplete_reason,
                "mean_loss": mean_loss,
                "n_resolved": 0 if incomplete_reason else len(losses),
            }
        )
    viable = [item for item in scored if item["complete"]]
    if not viable:
        return {
            "specification": specification,
            "winner": None,
            "gap": "no_viable_candidate",
            "candidates": scored,
        }
    minimum = min(float(item["mean_loss"]) for item in viable)
    tied = [
        item
        for item in viable
        if abs(float(item["mean_loss"]) - minimum) <= SELECTION_ABS_TOL
    ]
    winner = min(tied, key=lambda item: priority.index(item["alias"]))
    return {
        "specification": specification,
        "winner": winner["alias"],
        "minimum_mean_loss": minimum,
        "tied_aliases": [item["alias"] for item in tied],
        "candidates": scored,
        "gap": None,
    }
