"""M2.6 calibration dispatch for the corrected development path.

Historical M2.4 mapping fits remain on ``m24_calibration_run``. This module
reuses those staging helpers and fits every intercept-only, primary,
sensitivity and leave-one-month-out mapping with the M2.6 solver.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any

from credit_risk.analytical_dataset.m13_access import FittingBatch, SensitivityBatch
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess
from credit_risk.predictive_benchmark.m21_contract import (
    PRIMARY_CALIBRATION_SCENARIO,
    PRIMARY_MAPPING_VARIANT,
    SENSITIVITY_CALIBRATION_SCENARIOS,
)
from credit_risk.predictive_benchmark.m21_identity import ArtifactRef, IdentityError, make_artifact_ref, validate_mapping_request
from credit_risk.predictive_benchmark.m21_predictions import PredictionStore, records_from_margins
from credit_risk.predictive_benchmark.m24_calibration import (
    SAFEGUARD_VERSION,
    CalibrationFitError,
    CalibrationIntegrityError,
    CalibrationRequestError,
)
from credit_risk.predictive_benchmark.m24_calibration_fit import MappingFit
from credit_risk.predictive_benchmark.m24_calibration_run import (
    FAILURE_STAGE_BY_VARIANT,
    AppliedRow,
    CalibrationRunResult,
    FrozenBase,
    ScopedMapping,
    _align_margins_to_keys,
    _apply_mapping_rows,
    _assert_frozen_unchanged,
    _bind_raw_probability_rows,
    _count_labels,
    _pair,
    _raw_rows,
    _record_failure,
    _require_primary_batch,
    _require_scoring_batch,
    _require_sensitivity_batch,
    _score_keys,
    _stage_mapped,
    _stage_raw,
    consume_frozen_base,
    mapped_fit_ref,
    monthly_calibration_support,
    ranking_report,
    scenario_labels,
    verify_sensitivity_resolved_subset,
)
from credit_risk.predictive_benchmark.m26_calibration import MAPPING_SETTINGS_VERSION, mapping_settings
from credit_risk.predictive_benchmark.m26_calibration_fit import (
    MappingSolveError,
    fit_intercept_only,
    fit_primary_logistic,
)

# Imported for diagnostics and identity checks in the corrected executor.
__all__ = [
    "AppliedRow",
    "CalibrationRunResult",
    "FrozenBase",
    "ScopedMapping",
    "consume_frozen_base",
    "leave_one_month_out_primary",
    "mapped_fit_ref",
    "ranking_report",
    "run_calibration_update",
    "scenario_labels",
    "verify_sensitivity_resolved_subset",
    "_apply_mapping_rows",
    "_fit_variant",
    "_score_keys",
]


def _mapping_ref(
    frozen: FrozenBase,
    *,
    mapping_variant: str,
    calibration_scenario: str,
    intercept: float,
    slope: float,
) -> ArtifactRef:
    return make_artifact_ref(
        "mapping",
        frozen.identity.candidate_id,
        frozen.update_year,
        frozen.preprocessing_token,
        frozen.base_token,
        mapping_variant,
        calibration_scenario,
        MAPPING_SETTINGS_VERSION,
        SAFEGUARD_VERSION,
        float(intercept),
        float(slope),
    )


def _failed_mapping(
    *,
    mapping_variant: str,
    calibration_scenario: str,
    reason: str,
    failure_kind: str,
    fit_keys: tuple[tuple[str, str], ...],
    included_count: int,
    omitted_count: int,
    event_count: int,
    negative_count: int,
    diagnostics: dict[str, Any] | None = None,
) -> ScopedMapping:
    payload = dict(diagnostics or {})
    payload.setdefault("settings_version", MAPPING_SETTINGS_VERSION)
    payload.setdefault("failure_reason", reason)
    return ScopedMapping(
        mapping_variant=mapping_variant,
        calibration_scenario=calibration_scenario,
        success=False,
        intercept=None,
        slope=None,
        mapping_ref=None,
        fit=None,
        reason=reason,
        failure_kind=failure_kind,
        diagnostics=payload,
        uncertainty={"defined": False, "reason": reason, "status": "unavailable"},
        fit_keys=fit_keys,
        included_count=included_count,
        omitted_count=omitted_count,
        event_count=event_count,
        negative_count=negative_count,
    )


def _successful_mapping(
    frozen: FrozenBase,
    fitted: MappingFit,
    *,
    calibration_scenario: str,
    fit_keys: tuple[tuple[str, str], ...],
    included_count: int,
    omitted_count: int,
    event_count: int,
    negative_count: int,
) -> ScopedMapping:
    diagnostics = dict(fitted.diagnostics)
    if diagnostics.get("settings_version") != MAPPING_SETTINGS_VERSION:
        raise CalibrationIntegrityError("corrected mapping diagnostics do not record the M2.6 settings version")
    ref = _mapping_ref(
        frozen,
        mapping_variant=fitted.variant,
        calibration_scenario=calibration_scenario,
        intercept=fitted.intercept,
        slope=fitted.slope,
    )
    mapping = ScopedMapping(
        mapping_variant=fitted.variant,
        calibration_scenario=calibration_scenario,
        success=True,
        intercept=fitted.intercept,
        slope=fitted.slope,
        mapping_ref=ref,
        fit=None,
        reason=None,
        failure_kind=None,
        diagnostics=diagnostics,
        uncertainty=dict(fitted.uncertainty),
        fit_keys=fit_keys,
        included_count=included_count,
        omitted_count=omitted_count,
        event_count=event_count,
        negative_count=negative_count,
    )
    return replace(mapping, fit=mapped_fit_ref(frozen, mapping))


def _fit_variant(
    frozen: FrozenBase,
    *,
    mapping_variant: str,
    calibration_scenario: str,
    scores: Any,
    labels: Any,
    fit_keys: tuple[tuple[str, str], ...],
    omitted_count: int,
    max_iter: int | None,
) -> ScopedMapping:
    included = len(labels)
    events, negatives = _count_labels(labels)
    try:
        validate_mapping_request(mapping_variant, calibration_scenario)
    except IdentityError as exc:
        raise CalibrationRequestError(str(exc)) from exc
    try:
        if mapping_variant == "intercept_only":
            if calibration_scenario != PRIMARY_CALIBRATION_SCENARIO:
                raise CalibrationRequestError("diagnostic mapping variants use resolved-only labels")
            fitted = fit_intercept_only(scores, labels, max_iter=max_iter)
        elif mapping_variant == PRIMARY_MAPPING_VARIANT:
            fitted = fit_primary_logistic(scores, labels, max_iter=max_iter)
        else:
            raise CalibrationRequestError("estimated mapping variant is not declared")
    except CalibrationRequestError:
        raise
    except CalibrationFitError as exc:
        kind = "sensitivity_mapping" if calibration_scenario != PRIMARY_CALIBRATION_SCENARIO else "model"
        diagnostics = dict(getattr(exc, "diagnostics", {}) or {})
        if isinstance(exc, MappingSolveError):
            diagnostics = dict(exc.diagnostics)
        return _failed_mapping(
            mapping_variant=mapping_variant,
            calibration_scenario=calibration_scenario,
            reason=exc.reason,
            failure_kind=kind,
            fit_keys=fit_keys,
            included_count=included,
            omitted_count=omitted_count,
            event_count=events,
            negative_count=negatives,
            diagnostics=diagnostics,
        )
    return _successful_mapping(
        frozen,
        fitted,
        calibration_scenario=calibration_scenario,
        fit_keys=fit_keys,
        included_count=included,
        omitted_count=omitted_count,
        event_count=events,
        negative_count=negatives,
    )


def _fit_or_empty_failure(
    frozen: FrozenBase,
    *,
    mapping_variant: str,
    calibration_scenario: str,
    scores: Any,
    labels: Any,
    fit_keys: tuple[tuple[str, str], ...],
    omitted_count: int,
    max_iter: int | None,
) -> ScopedMapping:
    if not scores or not labels:
        events, negatives = _count_labels(labels)
        return _failed_mapping(
            mapping_variant=mapping_variant,
            calibration_scenario=calibration_scenario,
            reason="empty_calibration_subset",
            failure_kind="model",
            fit_keys=fit_keys,
            included_count=len(labels),
            omitted_count=omitted_count,
            event_count=events,
            negative_count=negatives,
        )
    return _fit_variant(
        frozen,
        mapping_variant=mapping_variant,
        calibration_scenario=calibration_scenario,
        scores=scores,
        labels=labels,
        fit_keys=fit_keys,
        omitted_count=omitted_count,
        max_iter=max_iter,
    )


def leave_one_month_out_primary(
    frozen: FrozenBase,
    primary: FittingBatch,
    margins: Any,
    *,
    max_iter: int | None = None,
) -> tuple[dict[str, Any], ...]:
    months = sorted({key.decision_month for key in primary.keys})
    rows: list[dict[str, Any]] = []
    for omitted in months:
        keep_scores: list[float] = []
        keep_labels: list[int] = []
        keep_keys: list[tuple[str, str]] = []
        omitted_count = 0
        for key, label, margin in zip(primary.keys, primary.labels, margins, strict=True):
            if key.decision_month == omitted:
                omitted_count += 1
                continue
            keep_keys.append(_pair(key))
            keep_scores.append(float(margin))
            keep_labels.append(int(label))
        fitted = _fit_or_empty_failure(
            frozen,
            mapping_variant=PRIMARY_MAPPING_VARIANT,
            calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
            scores=keep_scores,
            labels=keep_labels,
            fit_keys=tuple(keep_keys),
            omitted_count=omitted_count,
            max_iter=max_iter,
        )
        diagnostics = dict(fitted.diagnostics or {})
        rows.append(
            {
                "omitted_month": omitted,
                "omitted_count": omitted_count,
                "success": fitted.success,
                "reason": fitted.reason,
                "intercept": fitted.intercept,
                "slope": fitted.slope,
                "included_count": fitted.included_count,
                "event_count": fitted.event_count,
                "negative_count": fitted.negative_count,
                "settings_version": MAPPING_SETTINGS_VERSION,
                "stopping_reason": (diagnostics.get("solver") or {}).get("stopping_reason"),
                "uncertainty_status": diagnostics.get("uncertainty_status")
                or (fitted.uncertainty or {}).get("status"),
                "conditioning": diagnostics.get("conditioning"),
                "residuals": diagnostics.get("residuals"),
            }
        )
    return tuple(rows)


def run_calibration_update(
    access: BenchmarkAccess,
    fitted: Any,
    *,
    update_year: int,
    scoring_months: Any,
    store: PredictionStore,
    include_sensitivity: bool = True,
    include_lomo: bool = False,
    max_iter: int | None = None,
    primary_batch: FittingBatch | None = None,
    sensitivity_batch: SensitivityBatch | None = None,
) -> CalibrationRunResult:
    if not isinstance(access, BenchmarkAccess):
        raise CalibrationRequestError("calibration requires the M2 access adapter")
    if not isinstance(store, PredictionStore):
        raise CalibrationRequestError("calibration requires an M2.1 prediction store")
    if not scoring_months:
        raise CalibrationRequestError("at least one scoring month is required")
    frozen = consume_frozen_base(
        fitted,
        update_year=update_year,
        lineage=access.lineage,
    )
    primary = access.primary_calibration(update_year) if primary_batch is None else primary_batch
    _require_primary_batch(primary, frozen)
    cal_margins = _score_keys(frozen, primary.keys, primary.predictors)
    _assert_frozen_unchanged(frozen)
    monthly_support = monthly_calibration_support(primary.keys, primary.labels, cal_margins)
    fit_keys = tuple(_pair(key) for key in primary.keys)
    mappings: dict[tuple[str, str], ScopedMapping] = {}
    intercept = _fit_variant(
        frozen,
        mapping_variant="intercept_only",
        calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
        scores=cal_margins,
        labels=primary.labels,
        fit_keys=fit_keys,
        omitted_count=0,
        max_iter=max_iter,
    )
    primary_map = _fit_variant(
        frozen,
        mapping_variant=PRIMARY_MAPPING_VARIANT,
        calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
        scores=cal_margins,
        labels=primary.labels,
        fit_keys=fit_keys,
        omitted_count=0,
        max_iter=max_iter,
    )
    mappings[("intercept_only", PRIMARY_CALIBRATION_SCENARIO)] = intercept
    mappings[(PRIMARY_MAPPING_VARIANT, PRIMARY_CALIBRATION_SCENARIO)] = primary_map
    sensitivity_shift: dict[str, dict[str, Any]] = {}
    if include_sensitivity:
        sensitivity = (
            access.calibration_sensitivity(update_year)
            if sensitivity_batch is None
            else sensitivity_batch
        )
        _require_sensitivity_batch(sensitivity, frozen)
        verify_sensitivity_resolved_subset(primary, sensitivity)
        sensitivity_margins = _score_keys(frozen, sensitivity.keys, sensitivity.predictors)
        _assert_frozen_unchanged(frozen)
        for scenario in SENSITIVITY_CALIBRATION_SCENARIOS:
            scenario_keys, scenario_y, omitted = scenario_labels(sensitivity, scenario)
            aligned_scores = _align_margins_to_keys(sensitivity.keys, sensitivity_margins, scenario_keys)
            fitted_scenario = _fit_variant(
                frozen,
                mapping_variant=PRIMARY_MAPPING_VARIANT,
                calibration_scenario=scenario,
                scores=aligned_scores,
                labels=scenario_y,
                fit_keys=tuple(_pair(key) for key in scenario_keys),
                omitted_count=omitted,
                max_iter=max_iter,
            )
            mappings[(PRIMARY_MAPPING_VARIANT, scenario)] = fitted_scenario
    lomo = (
        leave_one_month_out_primary(frozen, primary, cal_margins, max_iter=max_iter)
        if include_lomo
        else ()
    )
    if include_lomo:
        current_primary = mappings[(PRIMARY_MAPPING_VARIANT, PRIMARY_CALIBRATION_SCENARIO)]
        if current_primary != primary_map:
            raise CalibrationIntegrityError("leave-one-month-out diagnostics altered the primary fit")
    for mapping in mappings.values():
        if not mapping.success:
            _record_failure(store, frozen, mapping)
    raw_rows: dict[str, tuple[AppliedRow, ...]] = {}
    raw_probability_rows: dict[str, tuple[Any, ...]] = {}
    mapped_rows: dict[tuple[str, str, str], tuple[AppliedRow, ...]] = {}
    staged_scopes: list[tuple[str, str, str]] = []
    primary_snapshot = deepcopy(
        {
            "intercept": primary_map.intercept,
            "slope": primary_map.slope,
            "success": primary_map.success,
            "mapping_token": None if primary_map.mapping_ref is None else primary_map.mapping_ref.token,
        }
    )
    for month in scoring_months:
        scored = access.monthly_scoring(month)
        _require_scoring_batch(scored, frozen)
        scoring_margins = _score_keys(frozen, scored.keys, scored.predictors)
        _assert_frozen_unchanged(frozen)
        raw_records = records_from_margins(frozen.raw_fit, scored.keys, scoring_margins)
        _stage_raw(store, frozen, scored, scoring_margins)
        staged_scopes.append((month, "raw", PRIMARY_CALIBRATION_SCENARIO))
        raw_rows[month] = _raw_rows(scored.keys, scoring_margins)
        raw_probability_rows[month] = _bind_raw_probability_rows(
            frozen,
            scored,
            raw_records,
            raw_rows[month],
        )
        for mapping in mappings.values():
            if not mapping.success:
                continue
            applied = _apply_mapping_rows(mapping, scored.keys, scoring_margins)
            ranking = ranking_report(scoring_margins, [row.predicted_probability for row in applied])
            if ranking["reversals"]:
                raise CalibrationIntegrityError("mapped probabilities reversed the original margin order")
            _stage_mapped(store, frozen, scored, raw_records, mapping, applied)
            staged_scopes.append((month, mapping.mapping_variant, mapping.calibration_scenario))
            mapped_rows[(month, mapping.mapping_variant, mapping.calibration_scenario)] = applied
        if include_sensitivity and primary_map.success:
            primary_applied = mapped_rows.get((month, PRIMARY_MAPPING_VARIANT, PRIMARY_CALIBRATION_SCENARIO))
            for scenario in SENSITIVITY_CALIBRATION_SCENARIOS:
                scenario_map = mappings[(PRIMARY_MAPPING_VARIANT, scenario)]
                shift: dict[str, Any] = {
                    "scenario": scenario,
                    "success": scenario_map.success,
                    "reason": scenario_map.reason,
                    "included_count": scenario_map.included_count,
                    "omitted_count": scenario_map.omitted_count,
                    "event_count": scenario_map.event_count,
                    "negative_count": scenario_map.negative_count,
                    "intercept_shift": None,
                    "slope_shift": None,
                    "probability_changes": None,
                }
                if scenario_map.success and primary_applied is not None and scenario_map.intercept is not None:
                    scenario_applied = mapped_rows[(month, PRIMARY_MAPPING_VARIANT, scenario)]
                    shift["intercept_shift"] = float(scenario_map.intercept - primary_map.intercept)
                    shift["slope_shift"] = float(scenario_map.slope - primary_map.slope)
                    shift["probability_changes"] = tuple(
                        {
                            "loan_identifier": left.loan_identifier,
                            "decision_month": left.decision_month,
                            "delta": float(right.predicted_probability - left.predicted_probability),
                        }
                        for left, right in zip(primary_applied, scenario_applied, strict=True)
                    )
                sensitivity_shift[f"{month}:{scenario}"] = shift
    current_primary = mappings[(PRIMARY_MAPPING_VARIANT, PRIMARY_CALIBRATION_SCENARIO)]
    if (
        current_primary.success != primary_snapshot["success"]
        or current_primary.intercept != primary_snapshot["intercept"]
        or current_primary.slope != primary_snapshot["slope"]
        or (
            None if current_primary.mapping_ref is None else current_primary.mapping_ref.token
        )
        != primary_snapshot["mapping_token"]
    ):
        raise CalibrationIntegrityError("sensitivity or staging altered the primary mapping")
    _assert_frozen_unchanged(frozen)
    return CalibrationRunResult(
        frozen=frozen,
        mappings=mappings,
        monthly_support=monthly_support,
        lomo=lomo,
        staged_scopes=tuple(staged_scopes),
        raw_rows=raw_rows,
        raw_probability_rows=raw_probability_rows,
        mapped_rows=mapped_rows,
        sensitivity_shift=sensitivity_shift,
        settings=mapping_settings(),
    )
