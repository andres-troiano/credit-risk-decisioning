"""M2.5 January 2018 development pilot. Fit, calibrate and stage. No assessment."""

from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm
import numpy
import scipy

from credit_risk.feasibility.m02_io import iter_csv_gz, write_csv_gz, write_json
from credit_risk.analytical_dataset.m13_access import FittingBatch, KeyRow, TemporalAccess, TemporalAccessError
from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule, is_mature_at, scoring_months_for_update
from credit_risk.analytical_dataset.m13_contract import (
    ACCESS_VERSION,
    CALENDAR_VERSION,
    PREDICTOR_FIELDS,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
)
from credit_risk.analytical_dataset.m14_contract import (
    RECONCILIATION_VERSION,
    REFERENCE_2018_CAL_RESOLVED,
    REFERENCE_2018_TRAIN_E,
    REFERENCE_2018_TRAIN_RESOLVED,
)
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, BenchmarkAccessError, fitting_target
from credit_risk.predictive_benchmark.m21_contract import (
    CONTRACT_VERSION,
    MAPPING_VARIANTS,
    PRIMARY_CALIBRATION_SCENARIO,
    PRIMARY_MAPPING_VARIANT,
)
from credit_risk.predictive_benchmark.m21_estimator import fitted_candidate_identity
from credit_risk.predictive_benchmark.m21_predictions import FailureRecord, PredictionStore
from credit_risk.predictive_benchmark.m21_schedule import fresh_fit_source
from credit_risk.predictive_benchmark.m22_logistic import (
    LogisticContractError,
    LogisticFitError,
    fit_logistic,
)
from credit_risk.predictive_benchmark.m22_logit import PENALTY_CONVENTION
from credit_risk.predictive_benchmark.m22_scorecard import (
    PROFILE_CONSERVATIVE,
    ScorecardError,
    ScorecardSettings,
    fit_scorecard,
    support_report as scorecard_support_report,
)
from credit_risk.predictive_benchmark.m23_lightgbm import (
    LightGBMContractError,
    LightGBMFitError,
    LightGBMSettings,
    fit_lightgbm,
)
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION, mapping_settings, require_m24_probability
from credit_risk.predictive_benchmark.m24_calibration_run import (
    CalibrationIntegrityError,
    run_calibration_update,
)
from credit_risk.predictive_benchmark.m25_preflight import (
    PREFLIGHT_VERSION,
    PreflightError,
    inspect_m14_identity,
    open_bulk_session,
    require_development_run_id,
    validate_specification_domains,
)

PILOT_VERSION = "m2.5-january-2018-pilot-v1"
PILOT_UPDATE_YEAR = 2018
PILOT_SEED = 42
PILOT_L2 = 1e-5
EXPANDED_TERM_VOCABULARY = "expanded"
ACCEPTED_PREFLIGHT_RELATIVE = (
    "artifacts/m2_5/20261224T165250Z_full/preflight_20261225T170518Z/preflight.json"
)
FAILED_PREFLIGHT_RELATIVE = (
    "artifacts/m2_5/20261224T165250Z_full/preflight_20261225T170137Z/preflight.json"
)
EXPECTED_2018_CAL_EVENTS = 210
EXPECTED_2018_SCORING_LOANS = 36589
EXPECTED_LOGICAL_PREDICTIONS_PER_SPEC = 109767
EXPECTED_LOGICAL_PREDICTIONS_TOTAL = 439068
PILOT_SPECS: tuple[tuple[str, str], ...] = (
    ("logistic", "linear"),
    ("logistic", "spline"),
    ("scorecard", "scorecard"),
    ("lightgbm", "lightgbm"),
)
PREDICTION_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "raw_margin",
    "predicted_probability",
    "mapping_variant",
    "calibration_scenario",
    "candidate_id",
    "base_ref",
    "mapping_ref",
)


class PilotError(Exception):
    """Safe pilot failure. Messages never include row contents."""


class PilotAccess(BenchmarkAccess):
    """Pilot boundary over BenchmarkAccess. Assessment and sensitivity stay closed."""

    def __init__(self, inner: BenchmarkAccess) -> None:
        if not isinstance(inner, BenchmarkAccess):
            raise PilotError("pilot requires the M2 access adapter")
        self.source = inner.source
        self.lineage = inner.lineage
        self.contract_version = inner.contract_version
        self._scoring: dict[str, Any] = {}
        self.calls: Counter[str] = Counter()

    def training(self, update_year: int, **kwargs: Any) -> FittingBatch:
        self.calls["training"] += 1
        if int(update_year) != PILOT_UPDATE_YEAR:
            raise PilotError("pilot training is limited to the January 2018 update")
        return super().training(update_year, **kwargs)

    def primary_calibration(self, update_year: int, **kwargs: Any) -> FittingBatch:
        self.calls["primary_calibration"] += 1
        if int(update_year) != PILOT_UPDATE_YEAR:
            raise PilotError("pilot calibration is limited to the January 2018 update")
        return super().primary_calibration(update_year, **kwargs)

    def calibration_sensitivity(self, update_year: int, **kwargs: Any) -> Any:
        self.calls["calibration_sensitivity"] += 1
        raise PilotError("pilot cannot request calibration sensitivity")

    def monthly_scoring(self, scoring_month: str, **kwargs: Any) -> Any:
        self.calls["monthly_scoring"] += 1
        month = str(scoring_month)
        allowed = scoring_months_for_update(PILOT_UPDATE_YEAR)
        if month not in allowed:
            raise PilotError("pilot scoring month is outside January-September 2018")
        if month not in self._scoring:
            self._scoring[month] = super().monthly_scoring(month, **kwargs)
        return self._scoring[month]

    def later_assessment(self, *args: Any, **kwargs: Any) -> Any:
        self.calls["later_assessment"] += 1
        raise PilotError("pilot cannot request later assessment")


def peak_memory_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def environment_record() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "lightgbm": lightgbm.__version__,
        "cpu_count": os.cpu_count(),
    }


def scorecard_settings() -> ScorecardSettings:
    return ScorecardSettings(
        profile=PROFILE_CONSERVATIVE,
        l2=PILOT_L2,
        h=200.0,
        max_prebins=20,
        max_ordinary_bins=5,
        min_share=0.05,
        min_events=30,
        min_negatives=30,
        term_vocabulary=(120, 180, 240, 300, 360),
        ltv_special_cuts=False,
        seed=PILOT_SEED,
    )


def lightgbm_settings() -> LightGBMSettings:
    return LightGBMSettings(
        num_leaves=15,
        max_depth=4,
        min_data_in_leaf=500,
        lambda_l2=5.0,
        num_boost_round=150,
        learning_rate=0.05,
        seed=PILOT_SEED,
        term_vocabulary=EXPANDED_TERM_VOCABULARY,
    )


def pilot_configuration(*, identity: Mapping[str, Any], preflight: Mapping[str, Any]) -> dict[str, Any]:
    logistic = {
        "pipeline": "m2.2-logistic-v1",
        "l2": PILOT_L2,
        "penalty_convention": PENALTY_CONVENTION,
        "intercept": "unpenalized",
        "term_vocabulary": EXPANDED_TERM_VOCABULARY,
        "seed": PILOT_SEED,
        "rescale_l2_by_sample_size": False,
    }
    scorecard = scorecard_settings().as_mapping()
    trees = lightgbm_settings().as_mapping()
    return {
        "pilot_version": PILOT_VERSION,
        "pilot_only": True,
        "benchmark_manifest": False,
        "contract_version": CONTRACT_VERSION,
        "update_year": PILOT_UPDATE_YEAR,
        "seed": PILOT_SEED,
        "term_vocabulary": EXPANDED_TERM_VOCABULARY,
        "term_products": [120, 180, 240, 300, 360],
        "safeguard_version": SAFEGUARD_VERSION,
        "safeguard_eps": SAFEGUARD_EPS,
        "mapping_settings": mapping_settings(),
        "identity": dict(identity),
        "preflight": {
            "path": preflight.get("path"),
            "preflight_version": preflight.get("preflight_version"),
            "status": preflight.get("status"),
            "ok": preflight.get("ok"),
        },
        "specifications": {
            "linear": {**logistic, "specification": "linear", "knots": None},
            "spline": {
                **logistic,
                "specification": "spline",
                "knots": "five_observed_training_quantiles_with_documented_reductions",
            },
            "scorecard": scorecard,
            "lightgbm": trees,
        },
        "environment": environment_record(),
        "prohibited": [
            "later_assessment",
            "scoring_outcomes",
            "sensitivity",
            "leave_one_month_out",
            "other_updates",
            "protected_months",
        ],
    }


def verify_accepted_preflight(
    root: Path,
    *,
    relative_path: str = ACCEPTED_PREFLIGHT_RELATIVE,
) -> dict[str, Any]:
    if relative_path == FAILED_PREFLIGHT_RELATIVE or relative_path.endswith("preflight_20261225T170137Z/preflight.json"):
        raise PilotError("failed preflight attempt cannot authorize the pilot")
    path = root / relative_path
    if not path.exists():
        raise PilotError("accepted preflight record is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise PilotError("accepted preflight record is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PilotError("accepted preflight record must be a JSON object")
    if payload.get("ok") is not True or payload.get("status") != "READY FOR PILOT REVIEW":
        raise PilotError("accepted preflight record is not a successful review record")
    if payload.get("preflight_version") != PREFLIGHT_VERSION:
        raise PilotError("accepted preflight version mismatch")
    identity = payload.get("identity") or {}
    require_development_run_id(identity.get("expected_run_id") or identity.get("run_id"))
    expected_identity = {
        "run_id": "20261224T165250Z_full",
        "index_version": REQUIRED_INDEX_VERSION,
        "m11_dataset_version": REQUIRED_M11_DATASET_VERSION,
        "m12_dataset_version": REQUIRED_M12_DATASET_VERSION,
        "access_version": ACCESS_VERSION,
        "calendar_version": CALENDAR_VERSION,
        "reconciliation_version": RECONCILIATION_VERSION,
    }
    for field, expected in expected_identity.items():
        if identity.get(field) != expected:
            raise PilotError("accepted preflight lineage mismatch")
    if identity.get("index_version") != "m0.1-entry-v2":
        raise PilotError("accepted preflight lineage mismatch")
    update = next((row for row in payload.get("updates") or [] if row.get("update_year") == 2018), None)
    if update is None:
        raise PilotError("accepted preflight is missing the January 2018 update")
    if update.get("training_resolved") != REFERENCE_2018_TRAIN_RESOLVED:
        raise PilotError("accepted preflight January 2018 training count mismatch")
    if update.get("training_events") != REFERENCE_2018_TRAIN_E:
        raise PilotError("accepted preflight January 2018 training events mismatch")
    calibration = update.get("calibration") or {}
    if calibration.get("resolved") != REFERENCE_2018_CAL_RESOLVED or calibration.get("E") != EXPECTED_2018_CAL_EVENTS:
        raise PilotError("accepted preflight January 2018 calibration support mismatch")
    payload = dict(payload)
    payload["path"] = relative_path
    return payload


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def pool_diagnostics(predictors: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    n = len(predictors)
    missing_dti = sum(1 for row in predictors if _blank(row.get("original_dti")))
    purpose_r = sum(1 for row in predictors if str(row.get("loan_purpose") or "").strip() == "R")
    missing_purpose = sum(1 for row in predictors if _blank(row.get("loan_purpose")))
    terms = Counter()
    for row in predictors:
        token = str(row.get("original_term") or "").strip()
        if token == "":
            terms["missing"] += 1
        elif token.isdigit() and int(token) in {120, 180, 240, 300, 360}:
            terms[token] += 1
        elif token.isdigit() and int(token) > 0:
            terms["other_valid"] += 1
        else:
            terms["invalid"] += 1
    return {
        "n": n,
        "missing_dti": missing_dti,
        "purpose_r": purpose_r,
        "missing_purpose": missing_purpose,
        "terms": dict(terms),
    }


def _aggregate_logistic_support(fitted: Any, keys: Sequence[KeyRow], predictors: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    report = fitted.support_report(keys, predictors)
    fields = list(PREDICTOR_FIELDS)
    missing = {name: 0 for name in fields}
    excursion = {name: 0 for name in fields}
    clipped = {name: 0 for name in fields}
    for row in report:
        for name in fields:
            missing[name] += int(bool(row["missing"].get(name)))
            excursion[name] += int(bool(row["support_excursion"].get(name)))
            clipped[name] += int(bool(row["clipped"].get(name)))
    return {"n": len(report), "missing": missing, "support_excursion": excursion, "clipped": clipped}


def _aggregate_scorecard_support(fitted: Any, predictors: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    report = scorecard_support_report(fitted.representation, predictors)
    return {"n": report["n_rows"], "fields": report["fields"]}


def _aggregate_lightgbm_support(fitted: Any, keys: Sequence[KeyRow], predictors: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    report = fitted.support_report(keys, predictors)
    fields = list(PREDICTOR_FIELDS)
    missing = {name: 0 for name in fields}
    excursion = {name: 0 for name in fields}
    fallback = {name: 0 for name in fields}
    native_missing = {name: 0 for name in fields}
    disabled_constant = {name: 0 for name in fields}
    for row in report:
        for name in fields:
            missing[name] += int(bool(row["missing"].get(name)))
            excursion[name] += int(bool(row["support_excursion"].get(name)))
            label = (row.get("fallback") or {}).get(name)
            if label == "training_median":
                fallback[name] += 1
            elif label == "native_missing":
                native_missing[name] += 1
            elif label == "disabled_constant":
                disabled_constant[name] += 1
    return {
        "n": len(report),
        "missing": missing,
        "support_excursion": excursion,
        "fallback": fallback,
        "native_missing": native_missing,
        "disabled_constant": disabled_constant,
    }


def _fit_specification(
    family: str,
    specification: str,
    train: FittingBatch,
    *,
    lineage: Any,
) -> Any:
    target = fitting_target(train)
    if family == "logistic":
        return fit_logistic(
            train.keys,
            train.predictors,
            target,
            specification=specification,
            l2=PILOT_L2,
            lineage=lineage,
            update_year=PILOT_UPDATE_YEAR,
            seed=PILOT_SEED,
            term_vocabulary=EXPANDED_TERM_VOCABULARY,
        )
    if family == "scorecard":
        return fit_scorecard(
            train.keys,
            train.predictors,
            target,
            lineage=lineage,
            update_year=PILOT_UPDATE_YEAR,
            settings=scorecard_settings(),
        )
    if family == "lightgbm":
        return fit_lightgbm(
            train.keys,
            train.predictors,
            target,
            settings=lightgbm_settings(),
            lineage=lineage,
            update_year=PILOT_UPDATE_YEAR,
        )
    raise PilotError("specification is not declared")


def _fit_diagnostics(family: str, fitted: Any) -> dict[str, Any]:
    if family == "logistic":
        helper = dict((fitted.diagnostics or {}).get("helper") or {})
        preprocessing = (fitted.diagnostics or {}).get("preprocessing") or {}
        continuous = []
        for item in preprocessing.get("continuous") or []:
            continuous.append(
                {
                    "name": item.get("name"),
                    "enabled": item.get("enabled"),
                    "disabled_reason": item.get("disabled_reason"),
                    "basis_kind": item.get("basis_kind"),
                    "n_knots": len(item.get("knots") or []),
                }
            )
        unsupported = [
            name
            for name, flag in zip(
                (fitted.diagnostics or {}).get("column_names") or [],
                (fitted.diagnostics or {}).get("supported_mask") or [],
                strict=False,
            )
            if not flag
        ]
        return {
            "success": True,
            "n_iter": helper.get("n_iter"),
            "projected_gradient_inf": helper.get("projected_gradient_inf"),
            "first_order_tolerance": helper.get("first_order_tolerance"),
            "solver_success": helper.get("success"),
            "penalty_convention": helper.get("penalty_convention"),
            "l2": helper.get("l2"),
            "continuous": continuous,
            "unsupported_columns": unsupported,
        }
    if family == "scorecard":
        diagnostics = dict(fitted.fit_diagnostics or {})
        helper = dict(diagnostics.get("helper") or {})
        bins = {
            field.name: {
                "n_ordinary_bins": len([item for item in field.bins if item.kind == "ordinary"]),
                "fallback_reason": field.fallback_reason,
            }
            for field in fitted.representation.fields
        }
        return {
            "success": True,
            "n_iter": helper.get("n_iter"),
            "projected_gradient_inf": helper.get("projected_gradient_inf"),
            "first_order_tolerance": helper.get("first_order_tolerance"),
            "solver_success": helper.get("success"),
            "fico_bound_active": diagnostics.get("fico_bound_active"),
            "fico_coefficient": diagnostics.get("fico_coefficient"),
            "fallback_reasons": diagnostics.get("fallback_reasons"),
            "bins": bins,
            "l2": PILOT_L2,
        }
    diagnostics = dict(fitted.diagnostics or {})
    return {
        "success": True,
        "requested_rounds": diagnostics.get("requested_rounds"),
        "actual_iterations": diagnostics.get("actual_iterations"),
        "num_trees": diagnostics.get("num_trees"),
        "early_end": diagnostics.get("early_end"),
        "early_end_reason": diagnostics.get("early_end_reason"),
        "package_version": diagnostics.get("package_version"),
        "effective_params": {
            key: diagnostics.get("effective_params", {}).get(key)
            for key in (
                "num_leaves",
                "max_depth",
                "min_data_in_leaf",
                "lambda_l2",
                "learning_rate",
                "num_threads",
                "device_type",
                "deterministic",
                "force_col_wise",
            )
        },
        "unexpressed_settings": _lightgbm_unexpressed_settings(diagnostics.get("effective_params") or {}),
    }


def _lightgbm_unexpressed_settings(effective: Mapping[str, Any]) -> list[str]:
    prescribed = lightgbm_settings().booster_params()
    notes: list[str] = []
    for key in (
        "num_leaves",
        "max_depth",
        "min_data_in_leaf",
        "lambda_l2",
        "learning_rate",
        "num_threads",
        "device_type",
        "deterministic",
        "force_col_wise",
    ):
        if key not in effective:
            notes.append(f"{key}:not_reported")
            continue
        left = effective.get(key)
        right = prescribed.get(key)
        if isinstance(right, bool):
            matched = bool(left) is right
        elif isinstance(right, float):
            try:
                matched = abs(float(left) - right) <= 1e-12
            except (TypeError, ValueError):
                matched = False
        else:
            matched = str(left).lower() == str(right).lower() if key == "device_type" else left == right
            if not matched:
                try:
                    matched = float(left) == float(right)
                except (TypeError, ValueError):
                    matched = False
        if not matched:
            notes.append(f"{key}:mismatch")
    return notes


def _fitted_state_token(fitted: Any) -> tuple[Any, ...]:
    fingerprint = getattr(fitted, "learned_fingerprint", None)
    if callable(fingerprint):
        return tuple(fingerprint())
    identity = fitted_candidate_identity(fitted)
    representation = getattr(fitted, "representation", None)
    return (
        identity.candidate_id,
        getattr(fitted, "intercept", None),
        tuple(getattr(fitted, "coef", ()) or ()),
        None if representation is None else representation.n_rows,
        None if representation is None else representation.n_events,
    )


def ranking_preserved(margins: Sequence[float], probabilities: Sequence[float]) -> dict[str, Any]:
    if len(margins) != len(probabilities):
        raise PilotError("ranking inputs are not aligned")
    pairs = sorted(
        ((float(margin), float(probability)) for margin, probability in zip(margins, probabilities, strict=True)),
        key=lambda item: (item[0], item[1]),
    )
    reversals = 0
    added_ties = 0
    for index in range(1, len(pairs)):
        previous_margin, previous_probability = pairs[index - 1]
        margin, probability = pairs[index]
        require_m24_probability(probability)
        if probability < previous_probability:
            reversals += 1
        if margin == previous_margin and probability != previous_probability:
            reversals += 1
        if margin != previous_margin and probability == previous_probability:
            added_ties += 1
    if pairs:
        require_m24_probability(pairs[0][1])
    return {
        "reversals": reversals,
        "numerical_ties": added_ties,
        "order_preserved": reversals == 0,
    }


def _first_present(payload: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in payload and payload[name] is not None:
            return payload[name]
    return None


def _mapping_summary(mapping: Any) -> dict[str, Any]:
    uncertainty = dict(mapping.uncertainty or {})
    diagnostics = dict(mapping.diagnostics or {})
    solver = diagnostics.get("solver") if isinstance(diagnostics.get("solver"), Mapping) else {}
    solver = dict(solver or {})
    spread = diagnostics.get("score_spread")
    if not isinstance(spread, Mapping):
        spread = diagnostics.get("spread") if isinstance(diagnostics.get("spread"), Mapping) else {}
    intercept_only = mapping.mapping_variant == "intercept_only"
    slope_se = _first_present(uncertainty, "slope_se", "se_slope")
    return {
        "mapping_variant": mapping.mapping_variant,
        "calibration_scenario": mapping.calibration_scenario,
        "success": mapping.success,
        "reason": mapping.reason,
        "failure_kind": mapping.failure_kind,
        "intercept": mapping.intercept,
        "slope": mapping.slope,
        "slope_fixed": True if intercept_only else False,
        "included_count": mapping.included_count,
        "omitted_count": mapping.omitted_count,
        "event_count": mapping.event_count,
        "negative_count": mapping.negative_count,
        "uncertainty": {
            "available": uncertainty.get("defined") if "defined" in uncertainty else uncertainty.get("available"),
            "reason": uncertainty.get("reason"),
            "intercept_se": _first_present(uncertainty, "intercept_se", "se_intercept"),
            "slope_se": None if intercept_only else slope_se,
            "slope_se_estimated": False if intercept_only else slope_se is not None,
            "structural_slope_se": slope_se if intercept_only else None,
            "note": uncertainty.get("note"),
        },
        "score_spread": dict(spread),
        "n_iter": _first_present(solver, "n_iter") if solver else _first_present(diagnostics, "n_iter", "iterations"),
        "solver_success": solver.get("success") if "success" in solver else diagnostics.get("success"),
        "converged": mapping.success,
        "gradient_inf": solver.get("gradient_inf"),
        "gradient_tol": solver.get("gradient_tol"),
        "parameter_tol": solver.get("parameter_tol"),
        "max_iter": solver.get("max_iter"),
        "optimizer_stopping": {
            "n_iter": _first_present(solver, "n_iter") if solver else _first_present(diagnostics, "n_iter", "iterations"),
            "success": solver.get("success") if "success" in solver else diagnostics.get("success"),
            "gradient_inf": solver.get("gradient_inf"),
            "gradient_tol": solver.get("gradient_tol"),
            "parameter_tol": solver.get("parameter_tol"),
        },
        "post_fit_accepted": mapping.success,
    }


def _prediction_rows(result: Any, month: str, variant: str) -> list[dict[str, str]]:
    identity = result.frozen.identity
    if variant == "raw":
        rows = result.raw_probability_rows[month]
        return [
            {
                "loan_identifier": row.loan_identifier,
                "decision_month": row.decision_month,
                "raw_margin": repr(float(row.raw_margin)),
                "predicted_probability": repr(float(row.predicted_probability)),
                "mapping_variant": "raw",
                "calibration_scenario": PRIMARY_CALIBRATION_SCENARIO,
                "candidate_id": identity.candidate_id,
                "base_ref": row.base_ref,
                "mapping_ref": "",
            }
            for row in rows
        ]
    mapping = result.mappings[(variant, PRIMARY_CALIBRATION_SCENARIO)]
    applied = result.mapped_rows[(month, variant, PRIMARY_CALIBRATION_SCENARIO)]
    mapping_ref = "" if mapping.mapping_ref is None else mapping.mapping_ref.token
    return [
        {
            "loan_identifier": row.loan_identifier,
            "decision_month": row.decision_month,
            "raw_margin": repr(float(row.raw_margin)),
            "predicted_probability": repr(float(row.predicted_probability)),
            "mapping_variant": variant,
            "calibration_scenario": PRIMARY_CALIBRATION_SCENARIO,
            "candidate_id": identity.candidate_id,
            "base_ref": result.frozen.base_token,
            "mapping_ref": mapping_ref,
        }
        for row in applied
    ]


def _verify_month_outputs(
    result: Any,
    scored: Any,
    month: str,
    *,
    expected_keys: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    expected = {(key.loan_identifier, key.decision_month) for key in scored.keys}
    if expected_keys is not None and expected != expected_keys:
        raise PilotError("scoring coverage does not match the independently recorded monthly keys")
    if expected_keys is not None:
        expected = expected_keys
    clipping = 0
    added_ties = 0
    reversals = 0
    variants_ok = True
    n_logical = 0
    raw_rows = result.raw_probability_rows.get(month) or ()
    observed_raw = {(row.loan_identifier, row.decision_month) for row in raw_rows}
    if observed_raw != expected or len(raw_rows) != len(scored.keys):
        raise PilotError("raw scoring coverage does not match the monthly pool")
    for row in raw_rows:
        require_m24_probability(row.predicted_probability)
        n_logical += 1
    raw_margins = [row.raw_margin for row in raw_rows]
    for variant in ("intercept_only", PRIMARY_MAPPING_VARIANT):
        mapping = result.mappings[(variant, PRIMARY_CALIBRATION_SCENARIO)]
        if not mapping.success:
            variants_ok = False
            continue
        applied = result.mapped_rows.get((month, variant, PRIMARY_CALIBRATION_SCENARIO)) or ()
        observed = {(row.loan_identifier, row.decision_month) for row in applied}
        if observed != expected or len(applied) != len(scored.keys):
            raise PilotError("mapped scoring coverage does not match the monthly pool")
        probs = []
        margins = []
        for row in applied:
            require_m24_probability(row.predicted_probability)
            clipping += int(bool(row.clipped) or bool(row.saturated))
            probs.append(row.predicted_probability)
            margins.append(row.raw_margin)
            n_logical += 1
        ranking = ranking_preserved(margins, probs)
        reversals += int(ranking["reversals"])
        added_ties += int(ranking["numerical_ties"])
        if ranking["reversals"]:
            raise PilotError("mapped probabilities reversed the original margin order")
        if mapping.fit is None or mapping.mapping_ref is None:
            raise PilotError("successful mapping is missing lineage references")
        if mapping.fit.candidate != result.frozen.identity:
            raise PilotError("mapping lineage does not match the frozen candidate")
    return {
        "month": month,
        "n_keys": len(scored.keys),
        "n_logical_predictions": n_logical,
        "variants_complete": variants_ok,
        "clipped_or_saturated": clipping,
        "numerical_ties": added_ties,
        "reversals": reversals,
        "source_launch": scored.source_launch,
        "raw_margin_finite": all(numpy.isfinite(value) for value in raw_margins),
    }


def _readback_predictions(
    path: Path,
    expected_n: int,
    *,
    expected_keys: set[tuple[str, str]] | None = None,
) -> set[tuple[str, str]]:
    rows = list(iter_csv_gz(path, PREDICTION_FIELDS))
    if len(rows) != expected_n:
        raise PilotError("saved prediction count does not match the staged scope")
    observed: set[tuple[str, str]] = set()
    for row in rows:
        require_m24_probability(float(row["predicted_probability"]))
        if not numpy.isfinite(float(row["raw_margin"])):
            raise PilotError("saved margin is not finite")
        pair = (row["loan_identifier"], row["decision_month"])
        if pair in observed:
            raise PilotError("saved predictions contain a duplicate scoring key")
        observed.add(pair)
    if expected_keys is not None and observed != expected_keys:
        raise PilotError("saved prediction keys do not match the independently recorded monthly keys")
    return observed


def fresh_pilot_dir(root: Path, run_id: str, *, stamp: str | None = None) -> Path:
    token = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root / "artifacts" / "m2_5" / run_id / f"pilot_2018_{token}"
    if path.exists():
        raise PilotError("pilot output path already exists")
    path.mkdir(parents=True, exist_ok=False)
    return path


def persist_fitted_component(path: Path, family: str, fitted: Any) -> None:
    identity = fitted_candidate_identity(fitted)
    payload: dict[str, Any] = {
        "family": family,
        "specification": identity.specification,
        "candidate_id": identity.candidate_id,
        "settings_digest": identity.settings_digest,
        "seed": identity.seed,
        "update_year": PILOT_UPDATE_YEAR,
    }
    if family == "logistic":
        payload.update(
            {
                "intercept": fitted.intercept,
                "coefficients": [float(value) for value in fitted.coefficients],
                "column_names": list(fitted.column_names),
                "fit_token": fitted.fit_ref.fit_token,
            }
        )
    elif family == "scorecard":
        payload.update(
            {
                "intercept": fitted.intercept,
                "coefficients": [float(value) for value in fitted.coef],
                "fit_token": fitted.fit_ref.fit_token,
                "n_rows": fitted.representation.n_rows,
                "n_events": fitted.representation.n_events,
            }
        )
    else:
        payload.update(
            {
                "fit_token": fitted.fit_ref.fit_token,
                "model_string": fitted.booster.model_to_string(),
                "column_names": list(fitted.column_names),
            }
        )
    write_json(path, payload)


def _membership_checks(
    train: FittingBatch,
    primary: FittingBatch,
    scored_months: Mapping[str, Any],
    *,
    require_real_counts: bool,
) -> dict[str, Any]:
    schedule = authorized_update_schedule(PILOT_UPDATE_YEAR)
    if train.T != "2017-12" or primary.T != "2017-12":
        raise PilotError("January 2018 information cutoff is not December 2017")
    if train.window_start != schedule.train_start or train.window_end != schedule.train_end:
        raise PilotError("training window does not match the canonical January 2018 schedule")
    if primary.window_start != schedule.cal_start or primary.window_end != schedule.cal_end:
        raise PilotError("calibration window does not match the canonical January 2018 schedule")
    if not all(is_mature_at(month, schedule.T) for month in schedule.train_months + schedule.cal_months):
        raise PilotError("fitting window contains an immature cohort")
    train_ids = {key.loan_identifier for key in train.keys}
    cal_ids = {key.loan_identifier for key in primary.keys}
    if train_ids & cal_ids:
        raise PilotError("training and calibration keys overlap")
    if any(label not in {0, 1} for label in train.labels + primary.labels):
        raise PilotError("fitting target is not a resolved binary label")
    train_domain = validate_specification_domains(
        train.keys, train.predictors, role="training", update_year=2018, exposure=train.exposure, labels=train.labels
    )
    cal_domain = validate_specification_domains(
        primary.keys,
        primary.predictors,
        role="primary_calibration",
        update_year=2018,
        exposure=primary.exposure,
        labels=primary.labels,
    )
    if not train_domain["ok"] or not cal_domain["ok"]:
        raise PilotError("feature-domain violation on a fitting input")
    scoring_keys: set[str] = set()
    scoring_n = 0
    months = scoring_months_for_update(PILOT_UPDATE_YEAR)
    if tuple(scored_months) != months:
        raise PilotError("scoring months do not match the January 2018 development pool")
    month_counts = {}
    for month in months:
        batch = scored_months[month]
        source = fresh_fit_source(month)
        if batch.source_launch != source["source_launch"]:
            raise PilotError("scoring source membership is not the canonical launch")
        if any(key.decision_month != month for key in batch.keys):
            raise PilotError("scoring batch contains a key outside the requested month")
        month_pairs = [(key.loan_identifier, key.decision_month) for key in batch.keys]
        if len(month_pairs) != len(set(month_pairs)):
            raise PilotError("scoring batch contains a duplicate key")
        domain = validate_specification_domains(
            batch.keys, batch.predictors, role="monthly_scoring", update_year=2018, exposure=batch.exposure
        )
        if not domain["ok"]:
            raise PilotError("feature-domain violation on a scoring input")
        leaked = [
            name
            for row in batch.predictors
            for name in row
            if name in {"binary_label", "outcome_state", "unresolved_collision"}
        ]
        if leaked:
            raise PilotError("scoring predictors contain outcome fields")
        scoring_n += len(batch.keys)
        before = len(scoring_keys)
        scoring_keys.update(key.loan_identifier for key in batch.keys)
        if len(scoring_keys) != before + len(batch.keys):
            raise PilotError("scoring keys are not unique across months")
        month_counts[month] = len(batch.keys)
    payload = {
        "T": schedule.T,
        "train_window": [schedule.train_start, schedule.train_end],
        "cal_window": [schedule.cal_start, schedule.cal_end],
        "training_resolved": len(train.keys),
        "training_events": sum(train.labels),
        "calibration_resolved": len(primary.keys),
        "calibration_events": sum(primary.labels),
        "training_calibration_disjoint": True,
        "scoring_months": list(months),
        "scoring_month_counts": month_counts,
        "scoring_distinct_loans": len(scoring_keys),
        "scoring_occurrences": scoring_n,
        "domains_ok": True,
    }
    if require_real_counts:
        if payload["training_resolved"] != REFERENCE_2018_TRAIN_RESOLVED:
            raise PilotError("January 2018 training membership does not match the accepted count")
        if payload["training_events"] != REFERENCE_2018_TRAIN_E:
            raise PilotError("January 2018 training events do not match the accepted count")
        if payload["calibration_resolved"] != REFERENCE_2018_CAL_RESOLVED:
            raise PilotError("January 2018 calibration membership does not match the accepted count")
        if payload["calibration_events"] != EXPECTED_2018_CAL_EVENTS:
            raise PilotError("January 2018 calibration events do not match the accepted count")
        if payload["scoring_distinct_loans"] != EXPECTED_2018_SCORING_LOANS:
            raise PilotError("January 2018 scoring membership does not match the expected count")
    return payload


def run_pilot_on_access(
    access: BenchmarkAccess | PilotAccess,
    *,
    out_dir: Path,
    identity: Mapping[str, Any],
    preflight: Mapping[str, Any],
    require_real_counts: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    timings: dict[str, float] = {}
    guarded = access if isinstance(access, PilotAccess) else PilotAccess(access)
    config = pilot_configuration(identity=identity, preflight=preflight)
    config_path = out_dir / "config.json"
    if config_path.exists():
        raise PilotError("pilot configuration already exists")
    write_json(config_path, config)
    frozen_config = json.loads(config_path.read_text())
    if frozen_config != config:
        raise PilotError("pilot configuration was not persisted immutably")

    access_started = time.perf_counter()
    train = guarded.training(PILOT_UPDATE_YEAR)
    primary = guarded.primary_calibration(PILOT_UPDATE_YEAR)
    months = scoring_months_for_update(PILOT_UPDATE_YEAR)
    scored = {month: guarded.monthly_scoring(month) for month in months}
    membership = _membership_checks(train, primary, scored, require_real_counts=require_real_counts)
    canonical_month_keys = {
        month: {(key.loan_identifier, key.decision_month) for key in scored[month].keys} for month in months
    }
    canonical_keys = set().union(*canonical_month_keys.values())
    timings["access_integrity_seconds"] = round(time.perf_counter() - access_started, 3)

    diagnostics = {
        "training": pool_diagnostics(train.predictors),
        "calibration": pool_diagnostics(primary.predictors),
        "scoring": pool_diagnostics([row for month in months for row in scored[month].predictors]),
    }
    store = PredictionStore()
    spec_results: list[dict[str, Any]] = []
    n_base_fits = 0
    n_successful_fits = 0
    logical_total = 0
    keysets: dict[str, set[tuple[str, str]]] = {}

    for family, specification in PILOT_SPECS:
        spec_started = time.perf_counter()
        spec_payload: dict[str, Any] = {
            "family": family,
            "specification": specification,
            "fit_success": False,
            "disposition": "not_started",
        }
        try:
            fit_started = time.perf_counter()
            fitted = _fit_specification(family, specification, train, lineage=guarded.lineage)
            n_base_fits += 1
            timings[f"fit_{specification}_seconds"] = round(time.perf_counter() - fit_started, 3)
        except (
            LogisticContractError,
            LogisticFitError,
            ScorecardError,
            LightGBMContractError,
            LightGBMFitError,
        ) as exc:
            n_base_fits += 1
            spec_payload.update(
                {
                    "fit_success": False,
                    "disposition": "unsupported_fit_recorded",
                    "reason": str(exc),
                    "elapsed_seconds": round(time.perf_counter() - spec_started, 3),
                }
            )
            store.record_failure(
                FailureRecord(
                    lineage=guarded.lineage,
                    candidate=_placeholder_candidate(family, specification, guarded.lineage),
                    update_year=PILOT_UPDATE_YEAR,
                    mapping_variant="raw",
                    calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                    stage="base_fit",
                    reason=str(exc),
                )
            )
            write_json(out_dir / "fits" / f"{specification}.json", spec_payload)
            spec_results.append(spec_payload)
            continue
        try:
            identity_before = fitted_candidate_identity(fitted)
            fingerprint = _fitted_state_token(fitted)
            persist_fitted_component(out_dir / "fits" / f"{specification}_component.json", family, fitted)
            cal_started = time.perf_counter()
            result = run_calibration_update(
                guarded,
                fitted,
                update_year=PILOT_UPDATE_YEAR,
                scoring_months=months,
                store=store,
                include_sensitivity=False,
                include_lomo=False,
                primary_batch=primary,
            )
            timings[f"calibrate_score_{specification}_seconds"] = round(time.perf_counter() - cal_started, 3)
            if _fitted_state_token(fitted) != fingerprint:
                raise PilotError("fitted state changed after scoring")
            persist_started = time.perf_counter()
            month_rows = []
            spec_logical = 0
            spec_keys: set[tuple[str, str]] = set()
            for month in months:
                verified = _verify_month_outputs(
                    result,
                    scored[month],
                    month,
                    expected_keys=canonical_month_keys[month],
                )
                month_rows.append(verified)
                spec_logical += int(verified["n_logical_predictions"])
                spec_keys.update(canonical_month_keys[month])
                for variant in MAPPING_VARIANTS:
                    mapping = None if variant == "raw" else result.mappings[(variant, PRIMARY_CALIBRATION_SCENARIO)]
                    if variant != "raw" and mapping is not None and not mapping.success:
                        continue
                    rows = _prediction_rows(result, month, variant)
                    path = out_dir / "predictions" / specification / month / f"{variant}.csv.gz"
                    write_csv_gz(path, PREDICTION_FIELDS, rows)
                    _readback_predictions(
                        path,
                        len(canonical_month_keys[month]),
                        expected_keys=canonical_month_keys[month],
                    )
            if spec_keys != canonical_keys:
                raise PilotError("specification scoring keys do not match the recorded membership")
            keysets[specification] = spec_keys
            support = {}
            if family == "logistic":
                support = {
                    "training": _aggregate_logistic_support(fitted, train.keys, train.predictors),
                    "calibration": _aggregate_logistic_support(fitted, primary.keys, primary.predictors),
                    "scoring": _aggregate_logistic_support(
                        fitted,
                        [key for month in months for key in scored[month].keys],
                        [row for month in months for row in scored[month].predictors],
                    ),
                }
            elif family == "scorecard":
                support = {
                    "training": _aggregate_scorecard_support(fitted, train.predictors),
                    "calibration": _aggregate_scorecard_support(fitted, primary.predictors),
                    "scoring": _aggregate_scorecard_support(
                        fitted, [row for month in months for row in scored[month].predictors]
                    ),
                }
            else:
                support = {
                    "training": _aggregate_lightgbm_support(fitted, train.keys, train.predictors),
                    "calibration": _aggregate_lightgbm_support(fitted, primary.keys, primary.predictors),
                    "scoring": _aggregate_lightgbm_support(
                        fitted,
                        [key for month in months for key in scored[month].keys],
                        [row for month in months for row in scored[month].predictors],
                    ),
                }
            mappings = {
                "intercept_only": _mapping_summary(result.mappings[("intercept_only", PRIMARY_CALIBRATION_SCENARIO)]),
                "primary_logistic": _mapping_summary(result.mappings[(PRIMARY_MAPPING_VARIANT, PRIMARY_CALIBRATION_SCENARIO)]),
            }
            monthly_support = []
            for row in result.monthly_support:
                spread = dict(row.get("score_spread") or {})
                monthly_support.append(
                    {
                        "decision_month": row.get("decision_month"),
                        "n": row.get("n"),
                        "events": row.get("events"),
                        "negatives": row.get("negatives"),
                        "n_unique_scores": spread.get("n_unique"),
                        "spread": spread.get("spread"),
                        "std": spread.get("std"),
                        "constant": spread.get("constant"),
                    }
                )
            fit_info = _fit_diagnostics(family, fitted)
            complete = all(item["variants_complete"] for item in month_rows) and all(
                item["success"] for item in mappings.values()
            )
            spec_payload.update(
                {
                    "fit_success": True,
                    "disposition": "complete" if complete else "mapping_failure_recorded",
                    "candidate_id": identity_before.candidate_id,
                    "settings_digest": identity_before.settings_digest,
                    "fit": fit_info,
                    "mappings": mappings,
                    "monthly_calibration_support": monthly_support,
                    "scoring": month_rows,
                    "n_logical_predictions": spec_logical,
                    "n_distinct_scoring_keys": len(spec_keys),
                    "support": support,
                    "elapsed_seconds": round(time.perf_counter() - spec_started, 3),
                }
            )
            write_json(out_dir / "fits" / f"{specification}.json", spec_payload)
            timings[f"persist_{specification}_seconds"] = round(time.perf_counter() - persist_started, 3)
            if complete:
                n_successful_fits += 1
            logical_total += spec_logical
        except (
            PilotError,
            CalibrationIntegrityError,
            BenchmarkAccessError,
            LogisticContractError,
            LogisticFitError,
            ScorecardError,
            LightGBMContractError,
            LightGBMFitError,
        ) as exc:
            spec_payload.update({"disposition": "integrity_stop", "reason": str(exc)})
            write_json(out_dir / "fits" / f"{specification}.json", spec_payload)
            raise PilotError(str(exc)) from exc
        spec_results.append(spec_payload)

    if keysets:
        if any(keys != canonical_keys for keys in keysets.values()):
            raise PilotError("scoring key sets differ across specifications")
    failures = [
        {
            "family": item.candidate.family,
            "specification": item.candidate.specification,
            "stage": item.stage,
            "reason": item.reason,
            "mapping_variant": item.mapping_variant,
        }
        for item in store.failures()
    ]
    complete = (
        n_successful_fits == 4
        and logical_total == (EXPECTED_LOGICAL_PREDICTIONS_TOTAL if require_real_counts else logical_total)
        and all(item.get("disposition") == "complete" for item in spec_results)
    )
    if require_real_counts and complete:
        for item in spec_results:
            if item.get("n_logical_predictions") != EXPECTED_LOGICAL_PREDICTIONS_PER_SPEC:
                complete = False
            if item.get("n_distinct_scoring_keys") != EXPECTED_2018_SCORING_LOANS:
                complete = False
    status = "READY FOR MANIFEST REVIEW" if complete else "NEEDS REVIEW"
    cause = None if complete else "one or more pilot fits or mappings did not complete under the prescribed settings"
    payload = {
        "ok": complete,
        "status": status,
        "cause": cause,
        "pilot_version": PILOT_VERSION,
        "pilot_only": True,
        "identity": dict(identity),
        "preflight_path": preflight.get("path"),
        "membership": membership,
        "diagnostics": diagnostics,
        "specifications": spec_results,
        "failures": failures,
        "n_base_fits": n_base_fits,
        "n_successful_complete_specs": n_successful_fits,
        "n_logical_predictions": logical_total,
        "access_calls": dict(guarded.calls),
        "later_assessment_called": guarded.calls["later_assessment"] > 0,
        "sensitivity_called": guarded.calls["calibration_sensitivity"] > 0,
        "scoring_outcomes_consulted": False,
        "protected_records_accessed": False,
        "git_writes": False,
        "integrity_policy": {
            "session": "TemporalAccess",
            "adapter": "PilotAccess",
            "requests": "M1.3 public request objects on the validated reader",
            "per_request_recheck": False,
            "recheck_at_start_and_end": True,
            "request_level_calendar_and_visibility": True,
        },
        "timings": timings,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "peak_memory_bytes": peak_memory_bytes(),
        "artifact_bytes": directory_bytes(out_dir),
        "output_dir": str(out_dir),
    }
    write_json(out_dir / "pilot.json", payload)
    payload["artifact_bytes"] = directory_bytes(out_dir)
    write_json(out_dir / "pilot.json", payload)
    return payload


def _placeholder_candidate(family: str, specification: str, lineage: Any) -> Any:
    from credit_risk.predictive_benchmark.m21_identity import CandidateIdentity, VersionedSettings

    settings = VersionedSettings.from_mapping("m2.5-pilot-failure-v1", {"specification": specification})
    return CandidateIdentity(
        family=family,
        specification=specification,
        settings=settings,
        seed=PILOT_SEED,
        lineage=lineage,
    )


def run_m25_pilot(
    root: Path,
    expected_run_id: str | None = None,
    *,
    preflight_relative: str = ACCEPTED_PREFLIGHT_RELATIVE,
) -> dict[str, Any]:
    started = time.perf_counter()
    session_started = time.perf_counter()
    try:
        if preflight_relative != ACCEPTED_PREFLIGHT_RELATIVE:
            raise PilotError("pilot requires the accepted preflight record")
        run_id = require_development_run_id(expected_run_id)
        preflight = verify_accepted_preflight(root, relative_path=preflight_relative)
        session, access, identity = open_bulk_session(root, run_id)
    except (PilotError, PreflightError, TemporalAccessError) as exc:
        return {
            "ok": False,
            "status": "NEEDS REVIEW",
            "cause": str(exc),
            "later_assessment_called": False,
            "scoring_outcomes_consulted": False,
            "git_writes": False,
        }
    session_open_seconds = round(time.perf_counter() - session_started, 3)
    out_dir = fresh_pilot_dir(root, run_id)
    try:
        payload = run_pilot_on_access(
            access,
            out_dir=out_dir,
            identity=identity,
            preflight=preflight,
            require_real_counts=True,
        )
        recheck_started = time.perf_counter()
        session.recheck()
        end_identity = inspect_m14_identity(root, session.pinned_m0["run_id"])
        if end_identity["reconciliation_version"] != identity["reconciliation_version"]:
            raise PilotError("M1.4 reconciliation identity changed after pin")
        payload["identity_rechecked"] = True
        payload["timings"]["end_recheck_seconds"] = round(time.perf_counter() - recheck_started, 3)
    except (PilotError, TemporalAccessError, PreflightError) as exc:
        partial = {}
        existing = out_dir / "pilot.json"
        if existing.exists():
            try:
                loaded = json.loads(existing.read_text())
                if isinstance(loaded, dict):
                    partial = loaded
            except json.JSONDecodeError:
                partial = {}
        payload = {
            **partial,
            "ok": False,
            "status": "NEEDS REVIEW",
            "cause": str(exc),
            "identity": identity,
            "output_dir": str(out_dir),
            "later_assessment_called": False,
            "scoring_outcomes_consulted": False,
            "git_writes": False,
            "config_written": (out_dir / "config.json").exists(),
        }
        write_json(out_dir / "pilot.json", payload)
        payload["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        return payload
    payload["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    payload["shared_session_seconds"] = round(
        session_open_seconds
        + float((payload.get("timings") or {}).get("access_integrity_seconds") or 0.0)
        + float((payload.get("timings") or {}).get("end_recheck_seconds") or 0.0),
        3,
    )
    payload["timings"]["session_open_seconds"] = session_open_seconds
    write_json(out_dir / "pilot.json", payload)
    return payload
