"""Corrected M2.6 stage-and-assess executor.

Staging seals predictions and stops. Assessment requires an independent seal
digest and never starts from the staging command. Historical M2.5 artifacts
are not accepted.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_io import iter_csv_gz
from credit_risk.analytical_dataset.m13_access import TemporalAccessError
from credit_risk.analytical_dataset.m13_calendar import scoring_months_for_update
from credit_risk.analytical_dataset.m13_contract import OUTER_ASSESSMENT_CUTOFF
from credit_risk.predictive_benchmark.m21_contract import (
    MAPPING_VARIANTS,
    PRIMARY_CALIBRATION_SCENARIO,
    PRIMARY_MAPPING_VARIANT,
    SENSITIVITY_CALIBRATION_SCENARIOS,
)
from credit_risk.predictive_benchmark.m21_estimator import fitted_raw_fit_ref
from credit_risk.predictive_benchmark.m21_identity import ArtifactRef, UpdateFitRef, digest_payload
from credit_risk.predictive_benchmark.m21_predictions import PredictionStore
from credit_risk.predictive_benchmark.m21_schedule import development_updates
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION, require_m24_probability
from credit_risk.predictive_benchmark.m24_calibration_run import CalibrationIntegrityError
from credit_risk.predictive_benchmark.m24_metrics import MetricsError, assess_month, paired_month_loss, summarize_months
from credit_risk.predictive_benchmark.m25_benchmark import (
    INTEGRITY_FIT_ERRORS,
    PREDICTION_FIELDS,
    RAW_SIDE_FIELDS,
    STATISTICAL_FIT_ERRORS,
    BenchmarkAccess,
    BenchmarkError,
    BenchmarkIntegrityError,
    GuardedBenchmarkAccess,
    _jsonable,
    _load_prediction_file,
    _mapping_payload,
    _prediction_rows_from_result,
    _verify_saved_keys,
    atomic_write_csv_gz,
    atomic_write_json,
    directory_bytes,
    independent_membership,
    peak_memory_bytes,
    read_json,
    recipe_index,
    recipes_from_manifest,
    scheduled_scoring_months,
)
from credit_risk.predictive_benchmark.m25_fitted import FittedStateError, consume_recipe_settings, fit_recipe, identity_from_recipe, load_fitted, persist_fitted
from credit_risk.predictive_benchmark.m25_manifest import ADDITIVE_MAX_ITER, N_BASE_RECIPES, N_SCHEDULED_FITS, SELECTION_VERSION, SPECIFICATION_ORDER, select_specification
from credit_risk.predictive_benchmark.m25_preflight import (
    REQUIRED_DEVELOPMENT_RUN_ID,
    PreflightError,
    inspect_m14_identity,
    open_bulk_session,
    require_development_run_id,
    validate_specification_domains,
)
from credit_risk.predictive_benchmark.m21_access import fitting_target
from credit_risk.predictive_benchmark.m26_calibration import MAPPING_SETTINGS_VERSION, SOLVER_NAME, mapping_settings
from credit_risk.predictive_benchmark.m26_calibration_run import (
    _apply_mapping_rows,
    _fit_variant,
    _score_keys,
    consume_frozen_base,
    leave_one_month_out_primary,
    ranking_report,
    run_calibration_update,
    scenario_labels,
    verify_sensitivity_resolved_subset,
)
from credit_risk.predictive_benchmark.m25_manifest import load_frozen_manifest as load_parent_manifest
from credit_risk.predictive_benchmark.m26_manifest import (
    EXECUTOR_VERSION,
    MANIFEST_VERSION,
    ManifestError,
    ManifestIntegrityError,
    load_corrected_manifest,
)
from credit_risk.predictive_benchmark.m26_seal import (
    SEAL_FILENAME,
    SealError,
    SealIntegrityError,
    SealSchedule,
    VerifiedSeal,
    authorize_assessment_join,
    schedule_from_validated_manifest,
    synthetic_schedule,
    verify_seal_for_assessment,
    write_prediction_seal,
)

PARENT_MANIFEST_DIGEST = "b5170e7ff02022319552be1f65eda7c1802ce141b653c0c81cae298342acfe18"


def _unit_dir(out_dir: Path, alias: str, year: int) -> Path:
    return out_dir / "units" / alias / str(year)


def _unit_key(alias: str, year: int) -> str:
    return f"{alias}:{year}"


def _schedule_for_run(
    manifest: Mapping[str, Any],
    *,
    recipes: Sequence[Mapping[str, Any]],
    updates: Sequence[int],
    production: bool,
    run_id: str,
) -> SealSchedule:
    if production:
        return schedule_from_validated_manifest(
            manifest,
            expected_digest=str(manifest["content_digest"]),
            run_id=run_id,
        )
    months = {int(year): scoring_months_for_update(int(year)) for year in updates}
    return synthetic_schedule(
        run_id=run_id,
        manifest_digest=str(manifest["content_digest"]),
        candidates=recipes,
        updates=updates,
        months_by_update=months,
        lineage=dict(manifest.get("lineage") or {"expected_run_id": run_id}),
    )


def validate_corrected_execution(
    root: Path,
    *,
    manifest_path: Path,
    expected_digest: str,
    expected_run_id: str,
    require_live_inputs: bool = True,
) -> dict[str, Any]:
    run_id = require_development_run_id(expected_run_id)
    parent_path = root / "artifacts/m2_5/20261224T165250Z_full/manifest_20261225T181610Z/manifest.json"
    parent = None
    if parent_path.is_file() and require_live_inputs:
        parent = load_parent_manifest(parent_path, expected_digest=PARENT_MANIFEST_DIGEST)
    try:
        manifest = load_corrected_manifest(
            manifest_path,
            expected_digest=expected_digest,
            parent=parent,
            root=root,
        )
    except (ManifestError, ManifestIntegrityError) as exc:
        raise BenchmarkIntegrityError(str(exc)) from exc
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise BenchmarkIntegrityError("corrected manifest version mismatch")
    if manifest.get("executor_version") != EXECUTOR_VERSION:
        raise BenchmarkIntegrityError("corrected executor version mismatch")
    if (manifest.get("mapping") or {}).get("safeguard_eps") != SAFEGUARD_EPS:
        raise BenchmarkIntegrityError("probability safeguard epsilon mismatch")
    if int((manifest.get("additive_solver") or {}).get("max_iter") or 0) != ADDITIVE_MAX_ITER:
        raise BenchmarkIntegrityError("additive iteration budget mismatch")
    for recipe in recipes_from_manifest(manifest):
        consume_recipe_settings(recipe)
    if require_live_inputs:
        try:
            session, _access, identity = open_bulk_session(root, run_id)
            session.recheck()
        except (PreflightError, TemporalAccessError) as exc:
            raise BenchmarkIntegrityError(str(exc)) from exc
        lineage = dict(manifest.get("lineage") or {})
        for field in (
            "index_version",
            "m11_dataset_version",
            "m12_dataset_version",
            "access_version",
            "calendar_version",
            "reconciliation_version",
        ):
            if identity.get(field) != lineage.get(field):
                raise BenchmarkIntegrityError(f"{field} does not match the frozen identity")
    return manifest


def run_candidate_update(
    access: GuardedBenchmarkAccess,
    recipe: Mapping[str, Any],
    update_year: int,
    *,
    unit_dir: Path,
    membership: Mapping[str, Any],
    lineage: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    if unit_dir.exists():
        shutil.rmtree(unit_dir)
    unit_dir.mkdir(parents=True, exist_ok=False)
    months = scoring_months_for_update(update_year)
    expected_by_month = {month: {tuple(pair) for pair in (membership["by_month"][month])} for month in months}
    train = access.training(update_year)
    primary = access.primary_calibration(update_year)
    train_ids = {key.loan_identifier for key in train.keys}
    cal_ids = {key.loan_identifier for key in primary.keys}
    if train_ids & cal_ids:
        raise BenchmarkIntegrityError("training and calibration keys overlap")
    train_domain = validate_specification_domains(
        train.keys, train.predictors, role="training", update_year=update_year, exposure=train.exposure, labels=train.labels
    )
    cal_domain = validate_specification_domains(
        primary.keys,
        primary.predictors,
        role="primary_calibration",
        update_year=update_year,
        exposure=primary.exposure,
        labels=primary.labels,
    )
    if not train_domain["ok"] or not cal_domain["ok"]:
        raise BenchmarkIntegrityError("feature-domain violation on a fitting input")
    payload: dict[str, Any] = {
        "alias": recipe["alias"],
        "candidate_id": recipe["candidate_id"],
        "family": recipe["family"],
        "specification": recipe["specification"],
        "update_year": int(update_year),
        "base_success": False,
        "primary_success": False,
        "intercept_success": False,
        "status": "started",
        "scoring_months": list(months),
        "n_logical_predictions": 0,
        "executor_version": EXECUTOR_VERSION,
        "mapping_settings_version": MAPPING_SETTINGS_VERSION,
        "mapping_solver": SOLVER_NAME,
    }
    try:
        fitted = fit_recipe(
            recipe,
            train.keys,
            train.predictors,
            fitting_target(train),
            lineage=lineage,
            update_year=update_year,
        )
    except INTEGRITY_FIT_ERRORS as exc:
        raise BenchmarkIntegrityError(str(exc)) from exc
    except STATISTICAL_FIT_ERRORS as exc:
        payload.update(
            {
                "status": "statistical_failure",
                "failure_stage": "base_fit",
                "reason": str(exc),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        )
        atomic_write_json(unit_dir / "failure.json", payload)
        files = {"failure.json": sha256_file(unit_dir / "failure.json")}
        payload["files"] = files
        atomic_write_json(unit_dir / "unit.json", payload)
        return payload
    persist_info = persist_fitted(unit_dir / "fitted.pkl", fitted, recipe=recipe, update_year=update_year)
    store = PredictionStore()
    try:
        result = run_calibration_update(
            access,
            fitted,
            update_year=update_year,
            scoring_months=months,
            store=store,
            include_sensitivity=False,
            include_lomo=False,
            primary_batch=primary,
        )
    except (CalibrationIntegrityError, Exception) as exc:
        from credit_risk.predictive_benchmark.m21_access import BenchmarkAccessError

        if isinstance(exc, (CalibrationIntegrityError, BenchmarkAccessError, BenchmarkIntegrityError)):
            raise BenchmarkIntegrityError(str(exc)) from exc
        raise
    if result.settings.get("settings_version") != MAPPING_SETTINGS_VERSION:
        raise BenchmarkIntegrityError("corrected calibration result is not bound to M2.6 mapping settings")
    intercept = result.mappings[("intercept_only", PRIMARY_CALIBRATION_SCENARIO)]
    primary_map = result.mappings[(PRIMARY_MAPPING_VARIANT, PRIMARY_CALIBRATION_SCENARIO)]
    files: dict[str, str] = {
        "fitted.pkl": persist_info["sha256"],
        "fitted.json": sha256_file(unit_dir / "fitted.json"),
    }
    n_logical = 0
    month_rows = []
    safeguard_events = 0
    numerical_ties = 0
    for month in months:
        expected = expected_by_month[month]
        raw_rows = _prediction_rows_from_result(result, month, "raw")
        raw_path = unit_dir / "predictions" / month / "raw.csv.gz"
        files[str(raw_path.relative_to(unit_dir))] = atomic_write_csv_gz(raw_path, RAW_SIDE_FIELDS, raw_rows)
        _verify_saved_keys(raw_path, expected, RAW_SIDE_FIELDS)
        n_logical += len(raw_rows)
        variants_ok = {"raw": True, "intercept_only": intercept.success, "primary_logistic": primary_map.success}
        for variant, mapping in (("intercept_only", intercept), (PRIMARY_MAPPING_VARIANT, primary_map)):
            if not mapping.success:
                continue
            rows = _prediction_rows_from_result(result, month, variant)
            path = unit_dir / "predictions" / month / f"{variant}.csv.gz"
            files[str(path.relative_to(unit_dir))] = atomic_write_csv_gz(path, PREDICTION_FIELDS, rows)
            _verify_saved_keys(path, expected, PREDICTION_FIELDS)
            n_logical += len(rows)
            applied = result.mapped_rows[(month, variant, PRIMARY_CALIBRATION_SCENARIO)]
            ranking = ranking_report(
                [row.raw_margin for row in applied],
                [row.predicted_probability for row in applied],
            )
            if ranking["reversals"]:
                raise BenchmarkIntegrityError("mapped probabilities reversed the original margin order")
            safeguard_events += sum(int(bool(row.clipped) or bool(row.saturated)) for row in applied)
            numerical_ties += int(ranking["numerical_ties"])
        month_rows.append(
            {
                "month": month,
                "n_keys": len(expected),
                "variants": variants_ok,
                "source_launch": access.monthly_scoring(month).source_launch,
            }
        )
    mappings = {
        "intercept_only": _mapping_payload(intercept),
        "primary_logistic": _mapping_payload(primary_map),
    }
    atomic_write_json(unit_dir / "mappings.json", mappings)
    files["mappings.json"] = sha256_file(unit_dir / "mappings.json")
    from credit_risk.predictive_benchmark.m21_estimator import emit_margins

    cal_margins = emit_margins(fitted, primary.keys, primary.predictors, expected_keys=primary.keys)
    cal_rows = [
        {
            "loan_identifier": key.loan_identifier,
            "decision_month": key.decision_month,
            "raw_margin": repr(float(margin)),
        }
        for key, margin in zip(primary.keys, cal_margins, strict=True)
    ]
    files["calibration_margins.csv.gz"] = atomic_write_csv_gz(
        unit_dir / "calibration_margins.csv.gz",
        ("loan_identifier", "decision_month", "raw_margin"),
        cal_rows,
    )
    diagnostics = {
        "fit": _jsonable(getattr(fitted, "diagnostics", None) or getattr(fitted, "fit_diagnostics", {})),
        "monthly_calibration_support": _jsonable(result.monthly_support),
        "safeguard_events": safeguard_events,
        "numerical_ties": numerical_ties,
        "safeguard_version": SAFEGUARD_VERSION,
        "mapping_settings": mapping_settings(),
        "mapping_settings_version": MAPPING_SETTINGS_VERSION,
        "solver": SOLVER_NAME,
        "intercept_diagnostics": _jsonable(intercept.diagnostics),
        "primary_diagnostics": _jsonable(primary_map.diagnostics),
    }
    if recipe["family"] == "lightgbm":
        fit_diag = dict(getattr(fitted, "diagnostics", {}) or {})
        diagnostics["requested_rounds"] = fit_diag.get("requested_rounds")
        diagnostics["actual_iterations"] = fit_diag.get("actual_iterations")
    atomic_write_json(unit_dir / "diagnostics.json", diagnostics)
    files["diagnostics.json"] = sha256_file(unit_dir / "diagnostics.json")
    payload.update(
        {
            "status": "complete" if primary_map.success else "statistical_failure",
            "base_success": True,
            "primary_success": bool(primary_map.success),
            "intercept_success": bool(intercept.success),
            "failure_stage": None if primary_map.success else "mapping",
            "reason": None if primary_map.success else primary_map.reason,
            "n_logical_predictions": n_logical,
            "preprocessing_token": result.frozen.preprocessing_token,
            "base_token": result.frozen.base_token,
            "fit_token": result.frozen.raw_fit.fit_token,
            "months": month_rows,
            "files": files,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
    )
    if not intercept.success:
        payload["diagnostic_failure"] = intercept.reason
    atomic_write_json(unit_dir / "unit.json", payload)
    return payload


def _completed_unit(unit_dir: Path) -> dict[str, Any] | None:
    marker = unit_dir / "unit.json"
    if not marker.is_file():
        return None
    payload = read_json(marker, "unit record")
    if payload.get("executor_version") != EXECUTOR_VERSION:
        raise BenchmarkIntegrityError("completed unit is not from the corrected executor")
    if payload.get("mapping_settings_version") != MAPPING_SETTINGS_VERSION:
        raise BenchmarkIntegrityError("completed unit is not bound to the corrected mapping settings")
    files = dict(payload.get("files") or {})
    for relative, digest in files.items():
        path = unit_dir / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise BenchmarkIntegrityError("completed unit failed integrity verification")
    return payload


def _collect_units(out_dir: Path, recipes: Sequence[Mapping[str, Any]], years: Sequence[int]) -> dict[str, Any]:
    units = {}
    for recipe in recipes:
        for year in years:
            unit_dir = _unit_dir(out_dir, str(recipe["alias"]), int(year))
            payload = _completed_unit(unit_dir)
            if payload is None:
                raise BenchmarkIntegrityError("schedule contains an unfinished candidate-update")
            units[_unit_key(str(recipe["alias"]), int(year))] = payload
    return units


def _membership_payload(membership: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n_eligible": membership["n_eligible"],
        "n_unique_scoring_months": membership["n_unique_scoring_months"],
        "by_month": membership["by_month"],
        "by_update": membership["by_update"],
        "source_launches": membership["source_launches"],
    }


def stage_on_access(
    access: GuardedBenchmarkAccess | BenchmarkAccess,
    *,
    out_dir: Path,
    manifest: Mapping[str, Any],
    source_root: Path,
    recipes: Sequence[Mapping[str, Any]] | None = None,
    updates: Sequence[int] | None = None,
    production: bool = True,
    stop_after_units: int | None = None,
    expected_run_id: str = REQUIRED_DEVELOPMENT_RUN_ID,
) -> dict[str, Any]:
    guarded = access if isinstance(access, GuardedBenchmarkAccess) else GuardedBenchmarkAccess(access.source)
    selected_recipes = list(recipes) if recipes is not None else recipes_from_manifest(manifest)
    selected_updates = list(updates) if updates is not None else list(development_updates())
    if production:
        if len(selected_recipes) != N_BASE_RECIPES or tuple(selected_updates) != tuple(development_updates()):
            raise BenchmarkIntegrityError("a synthetic or partial schedule cannot authorize a production run")
        if expected_run_id != REQUIRED_DEVELOPMENT_RUN_ID:
            raise BenchmarkIntegrityError("production execution requires the authorized development run")
    if (out_dir / "predictions_seal.json").exists():
        raise BenchmarkIntegrityError("historical seal is present; corrected staging requires a new run directory")
    started = time.perf_counter()
    membership = independent_membership(guarded, updates=selected_updates)
    atomic_write_json(out_dir / "membership_private.json", _membership_payload(membership))
    log_path = out_dir / "progress.jsonl"
    units: dict[str, Any] = {}
    repeated = 0
    processed = 0
    scheduled = [(recipe, year) for recipe in selected_recipes for year in selected_updates]
    for recipe, year in scheduled:
        unit_dir = _unit_dir(out_dir, str(recipe["alias"]), int(year))
        existing = _completed_unit(unit_dir) if unit_dir.exists() else None
        if existing is not None:
            units[_unit_key(str(recipe["alias"]), int(year))] = existing
            continue
        if unit_dir.exists():
            shutil.rmtree(unit_dir)
            repeated += 1
        payload = run_candidate_update(
            guarded,
            recipe,
            int(year),
            unit_dir=unit_dir,
            membership=membership,
            lineage=guarded.lineage,
        )
        units[_unit_key(str(recipe["alias"]), int(year))] = payload
        processed += 1
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "alias": recipe["alias"],
                        "update_year": year,
                        "status": payload.get("status"),
                        "repeated_partial": repeated,
                    }
                )
                + "\n"
            )
        if stop_after_units is not None and processed >= stop_after_units:
            interrupted = {
                "ok": False,
                "status": "INTERRUPTED",
                "processed_units": processed,
                "output_dir": str(out_dir),
                "resume_required": True,
                "later_assessment_called": guarded.calls["later_assessment"] > 0,
            }
            atomic_write_json(out_dir / "stage.json", interrupted)
            return interrupted
    if production and len(units) != N_SCHEDULED_FITS:
        raise BenchmarkIntegrityError("production schedule is incomplete")
    schedule = _schedule_for_run(
        manifest,
        recipes=selected_recipes,
        updates=selected_updates,
        production=production,
        run_id=expected_run_id,
    )
    if (out_dir / SEAL_FILENAME).exists():
        raise BenchmarkIntegrityError("prediction seal already exists")
    try:
        seal = write_prediction_seal(
            out_dir=out_dir,
            schedule=schedule,
            membership=_membership_payload(membership),
            source_root=source_root,
            expected_manifest_digest=str(manifest["content_digest"]),
        )
    except (SealError, SealIntegrityError) as exc:
        raise BenchmarkIntegrityError(str(exc)) from exc
    payload = {
        "ok": True,
        "status": "SEALED FOR ASSESSMENT REVIEW" if production else "SYNTHETIC STAGED",
        "executor_version": EXECUTOR_VERSION,
        "mapping_settings_version": MAPPING_SETTINGS_VERSION,
        "manifest_digest": manifest.get("content_digest"),
        "seal_digest": seal["digest"],
        "n_units": len(units),
        "counts": seal["counts"],
        "repeated_partial_units": repeated,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "peak_memory_bytes": peak_memory_bytes(),
        "artifact_bytes": directory_bytes(out_dir),
        "output_dir": str(out_dir),
        "later_assessment_called": False,
        "sensitivity_called": False,
        "assessment_started": False,
        "production": production,
    }
    if guarded.calls["later_assessment"] or guarded.calls["calibration_sensitivity"]:
        raise BenchmarkIntegrityError("staging opened a retrospective request")
    atomic_write_json(out_dir / "stage.json", payload)
    return payload


def _load_verified_fitted(
    verified: VerifiedSeal,
    *,
    out_dir: Path,
    recipe: Mapping[str, Any],
    alias: str,
    year: int,
) -> Any:
    path = verified.require_artifact_before_deserialization(out_dir, alias, year, "fitted.pkl")
    verified.require_artifact_before_deserialization(out_dir, alias, year, "fitted.json")
    return load_fitted(
        path,
        recipe=recipe,
        update_year=year,
        expected_sha256=verified.unit(alias, year).file_digest("fitted.pkl"),
    )


def _summary_payload(summary: Any) -> dict[str, Any]:
    return {
        "complete": summary.complete,
        "n_eligible": summary.n_eligible,
        "n_resolved": summary.n_resolved,
        "n_events": summary.n_events,
        "n_negatives": summary.n_negatives,
        "n_unresolved": summary.n_unresolved,
        "loan_weighted_log_loss": _jsonable(summary.loan_weighted_log_loss),
        "loan_weighted_brier": _jsonable(summary.loan_weighted_brier),
        "equal_month_log_loss": _jsonable(summary.equal_month_log_loss),
        "equal_month_brier": _jsonable(summary.equal_month_brier),
        "equal_month_auc": _jsonable(summary.equal_month_auc),
        "observed_event_rate": _jsonable(summary.loan_weighted_observed_event_rate),
        "predicted_event_rate": _jsonable(summary.loan_weighted_predicted_event_rate),
        "observed_expected_ratio": _jsonable(summary.loan_weighted_observed_expected_ratio),
        "annual_log_loss": _jsonable(summary.annual_log_loss),
        "n_single_class_months": summary.n_single_class_months,
        "n_contributing_auc_months": summary.n_contributing_auc_months,
    }


def assess_saved_predictions(
    access: GuardedBenchmarkAccess,
    *,
    out_dir: Path,
    recipes: Sequence[Mapping[str, Any]],
    membership: Mapping[str, Any],
    verified: VerifiedSeal,
    updates: Sequence[int] | None = None,
) -> dict[str, Any]:
    selected = tuple(int(year) for year in (updates or development_updates()))
    if not isinstance(verified, VerifiedSeal):
        raise BenchmarkIntegrityError("assessment join requires a verified seal inventory")
    access.allow_assessment = True
    outcome_counts = {"E": 0, "N": 0, "U": 0}
    seen_outcomes: set[tuple[str, str]] = set()
    resolved_by_update: dict[int, list[tuple[str, str]]] = {year: [] for year in selected}
    candidate_summaries: dict[str, Any] = {}
    private_monthly: dict[str, Any] = {}
    shard_dir = out_dir / "selection_inputs"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for recipe in recipes:
        alias = str(recipe["alias"])
        identity = identity_from_recipe(recipe, access.lineage)
        spec_updates: dict[str, Any] = {}
        month_assessments: dict[str, list[Any]] = {variant: [] for variant in MAPPING_VARIANTS}
        age_assessments: list[Any] = []
        complete_primary = True
        for year in selected:
            unit = read_json(_unit_dir(out_dir, alias, year) / "unit.json", "unit record")
            verified.unit(alias, year)
            unit_dir = _unit_dir(out_dir, alias, year)
            eligible_rows: list[dict[str, Any]] = []
            resolved_rows: list[dict[str, Any]] = []
            if not unit.get("base_success"):
                complete_primary = False
                spec_updates[str(year)] = {
                    "base_success": False,
                    "primary_success": False,
                    "eligible": [],
                    "resolved": [],
                    "claimed_complete": False,
                }
                continue
            if not unit.get("primary_success"):
                complete_primary = False
            fitted = _load_verified_fitted(verified, out_dir=out_dir, recipe=recipe, alias=alias, year=year)
            mappings = read_json(
                verified.require_artifact_before_deserialization(out_dir, alias, year, "mappings.json"),
                "unit mappings",
            )
            store = PredictionStore()
            for month in scoring_months_for_update(year):
                scored = access.monthly_scoring(month)
                expected_keys = scored.keys
                raw_path = verified.prediction_path(out_dir, alias, year, month, "raw")
                raw_rows = _load_prediction_file(raw_path, RAW_SIDE_FIELDS)
                from credit_risk.predictive_benchmark.m25_benchmark import _restage_month

                _restage_month(
                    store,
                    identity=identity,
                    fitted=fitted,
                    unit=unit,
                    unit_dir=unit_dir,
                    month=month,
                    scored=scored,
                    variant="raw",
                )
                raw_batch = access.later_assessment(
                    store,
                    candidate=identity,
                    scoring_month=month,
                    mapping_variant="raw",
                    calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                    assessment_cutoff=OUTER_ASSESSMENT_CUTOFF,
                    fit=fitted_raw_fit_ref(fitted),
                    require_probabilities=False,
                )
                raw_staged = [
                    {
                        **row,
                        "run_id": access.lineage.run_id,
                        "candidate_id": identity.candidate_id,
                        "mapping_variant": "raw",
                        "calibration_scenario": PRIMARY_CALIBRATION_SCENARIO,
                    }
                    for row in raw_rows
                ]
                month_assessments["raw"].append(assess_month(raw_batch, expected_keys, staged_rows=raw_staged))
                if unit.get("intercept_success"):
                    verified.prediction_path(out_dir, alias, year, month, "intercept_only")
                    fit = _restage_month(
                        store,
                        identity=identity,
                        fitted=fitted,
                        unit=unit,
                        unit_dir=unit_dir,
                        month=month,
                        scored=scored,
                        variant="intercept_only",
                        mapping=mappings["intercept_only"],
                    )
                    intercept_batch = access.later_assessment(
                        store,
                        candidate=identity,
                        scoring_month=month,
                        mapping_variant="intercept_only",
                        calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                        assessment_cutoff=OUTER_ASSESSMENT_CUTOFF,
                        fit=fit,
                    )
                    intercept_staged = store.staged(
                        lineage=access.lineage,
                        candidate=identity,
                        update_year=year,
                        scoring_month=month,
                        mapping_variant="intercept_only",
                        calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                        fit=fit,
                    )
                    month_assessments["intercept_only"].append(
                        assess_month(intercept_batch, expected_keys, staged_rows=intercept_staged)
                    )
                if unit.get("primary_success"):
                    primary_path = verified.prediction_path(out_dir, alias, year, month, PRIMARY_MAPPING_VARIANT)
                    fit = _restage_month(
                        store,
                        identity=identity,
                        fitted=fitted,
                        unit=unit,
                        unit_dir=unit_dir,
                        month=month,
                        scored=scored,
                        variant=PRIMARY_MAPPING_VARIANT,
                        mapping=mappings["primary_logistic"],
                    )
                    primary_batch = access.later_assessment(
                        store,
                        candidate=identity,
                        scoring_month=month,
                        mapping_variant=PRIMARY_MAPPING_VARIANT,
                        calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                        assessment_cutoff=OUTER_ASSESSMENT_CUTOFF,
                        fit=fit,
                    )
                    primary_staged = store.staged(
                        lineage=access.lineage,
                        candidate=identity,
                        update_year=year,
                        scoring_month=month,
                        mapping_variant=PRIMARY_MAPPING_VARIANT,
                        calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                        fit=fit,
                    )
                    assessed = assess_month(primary_batch, expected_keys, staged_rows=primary_staged)
                    month_assessments[PRIMARY_MAPPING_VARIANT].append(assessed)
                    age_assessments.append(
                        assess_month(
                            primary_batch,
                            expected_keys,
                            staged_rows=primary_staged,
                            age_at_most_six_only=True,
                        )
                    )
                    pred_lookup = {
                        (row["loan_identifier"], row["decision_month"]): row
                        for row in _load_prediction_file(primary_path, PREDICTION_FIELDS)
                    }
                    for key, outcome in zip(primary_batch.keys, primary_batch.outcomes, strict=True):
                        pair = (key.loan_identifier, key.decision_month)
                        prediction = pred_lookup[pair]
                        eligible_rows.append(
                            {
                                "loan_identifier": key.loan_identifier,
                                "decision_month": key.decision_month,
                                "predicted_probability": prediction["predicted_probability"],
                            }
                        )
                        state = str(outcome.get("outcome_state") or "")
                        if pair not in seen_outcomes:
                            if state not in outcome_counts:
                                raise BenchmarkIntegrityError("assessment outcome state is invalid")
                            outcome_counts[state] += 1
                            seen_outcomes.add(pair)
                            if state in {"E", "N"}:
                                resolved_by_update[year].append(pair)
                        if state in {"E", "N"}:
                            resolved_rows.append(
                                {
                                    "loan_identifier": key.loan_identifier,
                                    "decision_month": key.decision_month,
                                    "predicted_probability": prediction["predicted_probability"],
                                    "binary_label": int(outcome["binary_label"]),
                                }
                            )
                else:
                    raw_batch_keys = raw_batch
                    for key, outcome in zip(raw_batch_keys.keys, raw_batch_keys.outcomes, strict=True):
                        pair = (key.loan_identifier, key.decision_month)
                        state = str(outcome.get("outcome_state") or "")
                        if pair not in seen_outcomes:
                            if state not in outcome_counts:
                                raise BenchmarkIntegrityError("assessment outcome state is invalid")
                            outcome_counts[state] += 1
                            seen_outcomes.add(pair)
                            if state in {"E", "N"}:
                                resolved_by_update[year].append(pair)
            spec_updates[str(year)] = {
                "base_success": True,
                "primary_success": bool(unit.get("primary_success")),
                "eligible": eligible_rows,
                "resolved": resolved_rows,
                "claimed_complete": bool(unit.get("primary_success")),
            }
        summaries = {}
        expected_months = list(scheduled_scoring_months(selected))
        common_months = None
        for variant in MAPPING_VARIANTS:
            present = month_assessments[variant]
            if not present:
                summaries[variant] = {"complete": False, "reason": "no_successful_variant_months"}
                continue
            present_months = [item.scope.decision_month for item in present]
            common_months = set(present_months) if common_months is None else common_months & set(present_months)
            try:
                summary = summarize_months(
                    present,
                    expected_months=expected_months if len(present) == len(expected_months) else present_months,
                    mapping_variant=variant,
                    calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                )
                summaries[variant] = _summary_payload(summary)
                summaries[variant]["complete"] = len(present) == len(expected_months)
                private_monthly.setdefault(alias, {})[variant] = [
                    {
                        "month": item.scope.decision_month,
                        "log_loss": _jsonable(item.log_loss),
                        "brier": _jsonable(item.brier),
                        "auc": _jsonable(item.auc),
                        "single_class": item.single_class,
                        "support": _jsonable(item.support),
                        "calibration_in_the_large": _jsonable(item.calibration_in_the_large),
                        "calibration_intercept_slope": _jsonable(item.calibration_intercept_slope),
                    }
                    for item in present
                ]
            except MetricsError as exc:
                raise BenchmarkIntegrityError(str(exc)) from exc
        summaries["common_support"] = {
            "months": sorted(common_months or []),
            "n_months": len(common_months or []),
            "note": "variants are compared on months present for every successful variant",
        }
        if age_assessments:
            try:
                age_summary = summarize_months(
                    age_assessments,
                    expected_months=[item.scope.decision_month for item in age_assessments],
                    mapping_variant=PRIMARY_MAPPING_VARIANT,
                    calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                )
                summaries["age_at_most_six"] = {
                    "n_eligible": age_summary.n_eligible,
                    "n_resolved": age_summary.n_resolved,
                    "loan_weighted_log_loss": _jsonable(age_summary.loan_weighted_log_loss),
                    "equal_month_log_loss": _jsonable(age_summary.equal_month_log_loss),
                }
            except MetricsError as exc:
                raise BenchmarkIntegrityError(str(exc)) from exc
        candidate_summaries[alias] = {
            "complete_primary": complete_primary,
            "summaries": summaries,
        }
        atomic_write_json(
            shard_dir / f"{alias}.json",
            {"alias": alias, "specification": recipe["specification"], "updates": spec_updates},
        )
        del spec_updates
    expected_all = {tuple(pair) for pairs in membership["by_month"].values() for pair in pairs}
    if seen_outcomes != expected_all:
        raise BenchmarkIntegrityError("assessment keys do not match independent scoring membership")
    assessment = {
        "n_eligible": len(seen_outcomes),
        "n_events": outcome_counts["E"],
        "n_negatives": outcome_counts["N"],
        "n_unresolved": outcome_counts["U"],
        "n_resolved": outcome_counts["E"] + outcome_counts["N"],
        "candidates": candidate_summaries,
        "resolved_by_update": {str(year): [list(pair) for pair in pairs] for year, pairs in resolved_by_update.items()},
        "seal_digest": verified.digest,
        "selection_input_dir": "selection_inputs",
    }
    atomic_write_json(out_dir / "assessment_private.json", assessment)
    atomic_write_json(out_dir / "assessment_monthly_private.json", private_monthly)
    atomic_write_json(
        out_dir / "assessment_summary.json",
        {
            "n_eligible": assessment["n_eligible"],
            "n_events": assessment["n_events"],
            "n_negatives": assessment["n_negatives"],
            "n_unresolved": assessment["n_unresolved"],
            "n_resolved": assessment["n_resolved"],
            "candidates": assessment["candidates"],
            "seal_digest": verified.digest,
        },
    )
    return assessment


def lock_selection(
    out_dir: Path,
    *,
    manifest: Mapping[str, Any],
    membership: Mapping[str, Any],
    assessment: Mapping[str, Any],
    seal_digest: str,
    updates: Sequence[int] | None = None,
) -> dict[str, Any]:
    selected = tuple(int(year) for year in (updates or development_updates()))
    ranking_path = out_dir / "ranking.json"
    if ranking_path.exists():
        existing = read_json(ranking_path, "ranking record")
        observed = digest_payload({key: value for key, value in existing.items() if key != "digest"})
        if existing.get("digest") != observed:
            raise BenchmarkIntegrityError("existing ranking digest is not immutable")
        return existing
    expected_eligible = {
        int(year): [tuple(pair) for pair in pairs] for year, pairs in (membership.get("by_update") or {}).items()
    }
    expected_resolved = {
        int(year): [tuple(pair) for pair in pairs]
        for year, pairs in (assessment.get("resolved_by_update") or {}).items()
    }
    results = {}
    recipes = recipe_index(manifest)
    shard_dir = out_dir / "selection_inputs"
    for specification in SPECIFICATION_ORDER:
        candidates = []
        for alias, recipe in recipes.items():
            if recipe["specification"] != specification:
                continue
            payload = read_json(shard_dir / f"{alias}.json", "selection shard")
            candidates.append(
                {
                    "alias": alias,
                    "specification": specification,
                    "updates": payload.get("updates") or {},
                }
            )
        results[specification] = select_specification(
            specification,
            candidates,
            expected_updates=selected,
            expected_eligible=expected_eligible,
            expected_resolved=expected_resolved,
        )
    ranking = {
        "selection_version": SELECTION_VERSION,
        "manifest_digest": manifest.get("content_digest"),
        "seal_digest": seal_digest,
        "n_eligible": assessment.get("n_eligible"),
        "n_resolved": assessment.get("n_resolved"),
        "n_events": assessment.get("n_events"),
        "n_negatives": assessment.get("n_negatives"),
        "n_unresolved": assessment.get("n_unresolved"),
        "evaluated_support": {
            "n_eligible": assessment.get("n_eligible"),
            "n_resolved": assessment.get("n_resolved"),
        },
        "specifications": results,
        "winners": {specification: results[specification].get("winner") for specification in SPECIFICATION_ORDER},
        "immutable": True,
    }
    ranking["digest"] = digest_payload({key: value for key, value in ranking.items() if key != "digest"})
    atomic_write_json(ranking_path, ranking)
    verified = read_json(ranking_path, "ranking record")
    if verified.get("digest") != ranking["digest"]:
        raise BenchmarkIntegrityError("ranking digest failed round-trip verification")
    return ranking


def _verify_ranking(out_dir: Path, expected_digest: str) -> dict[str, Any]:
    ranking = read_json(out_dir / "ranking.json", "ranking record")
    observed = digest_payload({key: value for key, value in ranking.items() if key != "digest"})
    if ranking.get("digest") != expected_digest or observed != expected_digest:
        raise BenchmarkIntegrityError("ranking digest changed after lock")
    return ranking


def run_selected_diagnostics(
    access: GuardedBenchmarkAccess,
    *,
    out_dir: Path,
    manifest: Mapping[str, Any],
    ranking: Mapping[str, Any],
    verified: VerifiedSeal,
    updates: Sequence[int] | None = None,
) -> dict[str, Any]:
    selected = tuple(int(year) for year in (updates or development_updates()))
    _verify_ranking(out_dir, str(ranking["digest"]))
    access.allow_assessment = True
    access.allow_sensitivity = True
    recipes = recipe_index(manifest)
    findings: dict[str, Any] = {"selected": {}, "matched_penalty_logistic": []}
    for specification, winner in (ranking.get("winners") or {}).items():
        if not winner:
            findings["selected"][specification] = {"winner": None, "gap": "no_viable_candidate"}
            continue
        recipe = recipes[str(winner)]
        identity = identity_from_recipe(recipe, access.lineage)
        spec_payload: dict[str, Any] = {"winner": winner, "updates": {}}
        for year in selected:
            unit = read_json(_unit_dir(out_dir, str(winner), year) / "unit.json", "unit record")
            if not unit.get("primary_success"):
                raise BenchmarkIntegrityError("selected recipe is missing a successful primary update")
            unit_dir = _unit_dir(out_dir, str(winner), year)
            fitted = _load_verified_fitted(
                verified, out_dir=out_dir, recipe=recipe, alias=str(winner), year=year
            )
            frozen = consume_frozen_base(fitted, update_year=year, lineage=access.lineage, candidate=identity)
            if frozen.base_token != unit.get("base_token") or frozen.preprocessing_token != unit.get("preprocessing_token"):
                raise BenchmarkIntegrityError("stored base identity changed before diagnostics")
            primary = access.primary_calibration(year)
            sensitivity = access.calibration_sensitivity(year)
            verify_sensitivity_resolved_subset(primary, sensitivity)
            stored_margins = {
                (row["loan_identifier"], row["decision_month"]): float(row["raw_margin"])
                for row in iter_csv_gz(
                    verified.require_artifact_before_deserialization(
                        out_dir, str(winner), year, "calibration_margins.csv.gz"
                    ),
                    ("loan_identifier", "decision_month", "raw_margin"),
                )
            }
            primary_margins = _score_keys(frozen, primary.keys, primary.predictors)
            for key, margin in zip(primary.keys, primary_margins, strict=True):
                saved = stored_margins.get((key.loan_identifier, key.decision_month))
                if saved is None or saved != float(margin):
                    raise BenchmarkIntegrityError("recomputed calibration margin does not match the stored base")
            mappings = read_json(
                verified.require_artifact_before_deserialization(out_dir, str(winner), year, "mappings.json"),
                "unit mappings",
            )
            scenario_maps = {}
            for scenario in SENSITIVITY_CALIBRATION_SCENARIOS:
                scenario_keys, scenario_y, omitted = scenario_labels(sensitivity, scenario)
                sensitivity_margins = _score_keys(frozen, sensitivity.keys, sensitivity.predictors)
                lookup = {
                    (key.loan_identifier, key.decision_month): float(margin)
                    for key, margin in zip(sensitivity.keys, sensitivity_margins, strict=True)
                }
                aligned = tuple(lookup[(key.loan_identifier, key.decision_month)] for key in scenario_keys)
                fitted_scenario = _fit_variant(
                    frozen,
                    mapping_variant=PRIMARY_MAPPING_VARIANT,
                    calibration_scenario=scenario,
                    scores=aligned,
                    labels=scenario_y,
                    fit_keys=tuple((key.loan_identifier, key.decision_month) for key in scenario_keys),
                    omitted_count=omitted,
                    max_iter=None,
                )
                scenario_maps[scenario] = fitted_scenario
            lomo = leave_one_month_out_primary(frozen, primary, primary_margins)
            scenario_month_rows = []
            store = PredictionStore()
            from credit_risk.predictive_benchmark.m25_benchmark import _restage_month

            for month in scoring_months_for_update(year):
                scored = access.monthly_scoring(month)
                saved_primary = _load_prediction_file(
                    verified.prediction_path(out_dir, str(winner), year, month, PRIMARY_MAPPING_VARIANT),
                    PREDICTION_FIELDS,
                )
                recomputed = _score_keys(frozen, scored.keys, scored.predictors)
                for row, margin in zip(saved_primary, recomputed, strict=True):
                    if float(row["raw_margin"]) != float(margin):
                        raise BenchmarkIntegrityError("recomputed scoring margin does not match the stored prediction")
                _restage_month(
                    store,
                    identity=identity,
                    fitted=fitted,
                    unit=unit,
                    unit_dir=unit_dir,
                    month=month,
                    scored=scored,
                    variant=PRIMARY_MAPPING_VARIANT,
                    mapping=mappings["primary_logistic"],
                )
                raw_fit = fitted_raw_fit_ref(fitted)
                primary_fit = UpdateFitRef(
                    lineage=identity.lineage,
                    candidate=identity,
                    update_year=year,
                    preprocessing=raw_fit.preprocessing,
                    base=raw_fit.base,
                    mapping_variant=PRIMARY_MAPPING_VARIANT,
                    calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                    mapping=ArtifactRef(kind="mapping", token=str(mappings["primary_logistic"]["mapping_ref"])),
                )
                primary_batch = access.later_assessment(
                    store,
                    candidate=identity,
                    scoring_month=month,
                    mapping_variant=PRIMARY_MAPPING_VARIANT,
                    calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                    assessment_cutoff=OUTER_ASSESSMENT_CUTOFF,
                    fit=primary_fit,
                )
                for scenario, mapping in scenario_maps.items():
                    record = {
                        "month": month,
                        "scenario": scenario,
                        "success": mapping.success,
                        "reason": mapping.reason,
                        "intercept": mapping.intercept,
                        "slope": mapping.slope,
                        "settings_version": MAPPING_SETTINGS_VERSION,
                        "intercept_shift": None
                        if not mapping.success
                        else float(mapping.intercept - mappings["primary_logistic"]["intercept"]),
                        "slope_shift": None
                        if not mapping.success
                        else float(mapping.slope - mappings["primary_logistic"]["slope"]),
                    }
                    if mapping.success:
                        applied = _apply_mapping_rows(mapping, scored.keys, recomputed)
                        rows = [
                            {
                                "loan_identifier": row.loan_identifier,
                                "decision_month": row.decision_month,
                                "raw_margin": repr(float(row.raw_margin)),
                                "predicted_probability": repr(float(row.predicted_probability)),
                                "mapping_variant": PRIMARY_MAPPING_VARIANT,
                                "calibration_scenario": scenario,
                                "candidate_id": identity.candidate_id,
                                "base_ref": frozen.base_token,
                                "mapping_ref": mapping.mapping_ref.token,
                            }
                            for row in applied
                        ]
                        path = unit_dir / "diagnostics_predictions" / scenario / month / "primary_logistic.csv.gz"
                        atomic_write_csv_gz(path, PREDICTION_FIELDS, rows)
                        _verify_saved_keys(
                            path,
                            {(key.loan_identifier, key.decision_month) for key in scored.keys},
                            PREDICTION_FIELDS,
                        )
                        mapping_payload = _mapping_payload(mapping)
                        fit = _restage_month(
                            store,
                            identity=identity,
                            fitted=fitted,
                            unit=unit,
                            unit_dir=unit_dir,
                            month=month,
                            scored=scored,
                            variant=PRIMARY_MAPPING_VARIANT,
                            scenario=scenario,
                            mapping=mapping_payload,
                        )
                        scenario_batch = access.later_assessment(
                            store,
                            candidate=identity,
                            scoring_month=month,
                            mapping_variant=PRIMARY_MAPPING_VARIANT,
                            calibration_scenario=scenario,
                            assessment_cutoff=OUTER_ASSESSMENT_CUTOFF,
                            fit=fit,
                        )
                        paired = paired_month_loss(primary_batch, scenario_batch, scored.keys)
                        record["paired_loss"] = _jsonable(paired)
                    scenario_month_rows.append(record)
            spec_payload["updates"][str(year)] = {
                "lomo": _jsonable(lomo),
                "scenarios": scenario_month_rows,
                "primary_mapping": mappings["primary_logistic"],
            }
        findings["selected"][specification] = spec_payload
    assessment = read_json(out_dir / "assessment_summary.json", "assessment summary")
    for left, right, penalty in (
        ("LIN-01", "RCS-01", 1e-4),
        ("LIN-02", "RCS-02", 1e-5),
        ("LIN-03", "RCS-03", 1e-6),
    ):
        left_loss = (((assessment.get("candidates") or {}).get(left) or {}).get("summaries") or {}).get(
            PRIMARY_MAPPING_VARIANT, {}
        ).get("loan_weighted_log_loss")
        right_loss = (((assessment.get("candidates") or {}).get(right) or {}).get("summaries") or {}).get(
            PRIMARY_MAPPING_VARIANT, {}
        ).get("loan_weighted_log_loss")
        findings["matched_penalty_logistic"].append(
            {
                "penalty": penalty,
                "linear": left,
                "spline": right,
                "linear_loss": left_loss,
                "spline_loss": right_loss,
            }
        )
    _verify_ranking(out_dir, str(ranking["digest"]))
    atomic_write_json(out_dir / "diagnostics_private.json", findings)
    atomic_write_json(
        out_dir / "diagnostics_summary.json",
        {
            "winners": ranking.get("winners"),
            "matched_penalty_logistic": findings["matched_penalty_logistic"],
            "selected_complete": {
                specification: payload.get("winner") is not None
                for specification, payload in findings["selected"].items()
            },
        },
    )
    return findings


def assess_on_access(
    access: GuardedBenchmarkAccess | BenchmarkAccess,
    *,
    out_dir: Path,
    manifest: Mapping[str, Any],
    source_root: Path,
    expected_seal_digest: str,
    recipes: Sequence[Mapping[str, Any]] | None = None,
    updates: Sequence[int] | None = None,
    production: bool = True,
    expected_run_id: str = REQUIRED_DEVELOPMENT_RUN_ID,
    resume: bool = False,
) -> dict[str, Any]:
    guarded = access if isinstance(access, GuardedBenchmarkAccess) else GuardedBenchmarkAccess(access.source)
    selected_recipes = list(recipes) if recipes is not None else recipes_from_manifest(manifest)
    selected_updates = list(updates) if updates is not None else list(development_updates())
    if production:
        if len(selected_recipes) != N_BASE_RECIPES or tuple(selected_updates) != tuple(development_updates()):
            raise BenchmarkIntegrityError("a synthetic or partial schedule cannot authorize a production run")
    if (out_dir / "predictions_seal.json").exists() and not (out_dir / SEAL_FILENAME).exists():
        raise BenchmarkIntegrityError("historical seal cannot authorize corrected assessment")
    membership = independent_membership(guarded, updates=selected_updates)
    stored = read_json(out_dir / "membership_private.json", "stored membership")
    if stored != _membership_payload(membership) and {
        key: stored.get(key) for key in ("n_eligible", "by_month", "by_update", "source_launches")
    } != {
        key: _membership_payload(membership).get(key)
        for key in ("n_eligible", "by_month", "by_update", "source_launches")
    }:
        raise BenchmarkIntegrityError("independent membership does not match the sealed run")
    schedule = _schedule_for_run(
        manifest,
        recipes=selected_recipes,
        updates=selected_updates,
        production=production,
        run_id=expected_run_id,
    )

    def join(verified: VerifiedSeal) -> dict[str, Any]:
        assessment = assess_saved_predictions(
            guarded,
            out_dir=out_dir,
            recipes=selected_recipes,
            membership=membership,
            verified=verified,
            updates=selected_updates,
        )
        ranking = None
        aliases = {str(recipe["alias"]) for recipe in selected_recipes}
        expected_aliases = {str(item["alias"]) for item in recipes_from_manifest(manifest)}
        if production or aliases == expected_aliases:
            ranking = lock_selection(
                out_dir,
                manifest=manifest,
                membership=membership,
                assessment=assessment,
                seal_digest=verified.digest,
                updates=selected_updates,
            )
            diagnostics = run_selected_diagnostics(
                guarded,
                out_dir=out_dir,
                manifest=manifest,
                ranking=ranking,
                verified=verified,
                updates=selected_updates,
            )
            del diagnostics
        return {
            "ok": True,
            "status": "READY FOR M2.6 REVIEW" if production else "SYNTHETIC COMPLETE",
            "executor_version": EXECUTOR_VERSION,
            "manifest_digest": manifest.get("content_digest"),
            "seal_digest": verified.digest,
            "ranking_digest": None if ranking is None else ranking.get("digest"),
            "winners": None if ranking is None else ranking.get("winners"),
            "n_eligible": assessment["n_eligible"],
            "n_events": assessment["n_events"],
            "n_negatives": assessment["n_negatives"],
            "n_unresolved": assessment["n_unresolved"],
            "n_resolved": assessment["n_resolved"],
            "later_assessment_called": guarded.calls["later_assessment"] > 0,
            "sensitivity_called": guarded.calls["calibration_sensitivity"] > 0,
            "output_dir": str(out_dir),
        }

    try:
        verified = verify_seal_for_assessment(
            out_dir=out_dir,
            schedule=schedule,
            membership=_membership_payload(membership),
            source_root=source_root,
            expected_manifest_digest=str(manifest["content_digest"]),
            expected_seal_digest=expected_seal_digest,
            resume=resume,
        )
        payload = authorize_assessment_join(verified, join)
    except (SealError, SealIntegrityError) as exc:
        raise BenchmarkIntegrityError(str(exc)) from exc
    atomic_write_json(out_dir / "benchmark.json", payload)
    return payload


def _fresh_output_dir(root: Path, run_id: str, *, stamp: str | None = None) -> Path:
    token = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root / "artifacts" / "m2_6" / run_id / f"benchmark_{token}"
    if path.exists():
        raise BenchmarkError("benchmark output path already exists")
    path.mkdir(parents=True, exist_ok=False)
    return path


def run_m26_stage(
    root: Path,
    *,
    manifest_path: Path,
    expected_digest: str,
    expected_run_id: str,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    run_id = require_development_run_id(expected_run_id)
    manifest = validate_corrected_execution(
        root,
        manifest_path=manifest_path,
        expected_digest=expected_digest,
        expected_run_id=run_id,
        require_live_inputs=True,
    )
    session, inner, identity = open_bulk_session(root, run_id)
    access = GuardedBenchmarkAccess(inner.source)
    if resume_dir is None:
        out_dir = _fresh_output_dir(root, run_id)
        atomic_write_json(
            out_dir / "config.json",
            {
                "executor_version": EXECUTOR_VERSION,
                "mapping_settings_version": MAPPING_SETTINGS_VERSION,
                "manifest_digest": expected_digest,
                "run_id": run_id,
                "identity": identity,
                "production": True,
                "stage": "predictions_only",
            },
        )
    else:
        out_dir = resume_dir if resume_dir.is_absolute() else (root / resume_dir)
        config = read_json(out_dir / "config.json", "benchmark configuration")
        if config.get("manifest_digest") != expected_digest or config.get("run_id") != run_id:
            raise BenchmarkIntegrityError("resume inputs do not match the interrupted run")
        if config.get("executor_version") != EXECUTOR_VERSION:
            raise BenchmarkIntegrityError("resume executor version mismatch")
        status_path = out_dir / "stage.json"
        if status_path.is_file():
            prior = read_json(status_path, "stage status")
            if prior.get("status") == "INTEGRITY_REJECTED":
                raise BenchmarkIntegrityError("an integrity-rejected run cannot be resumed as accepted work")
            if prior.get("ok") is True:
                raise BenchmarkError("completed staging cannot be resumed")
    try:
        payload = stage_on_access(
            access,
            out_dir=out_dir,
            manifest=manifest,
            source_root=root,
            production=True,
            expected_run_id=run_id,
        )
        session.recheck()
        inspect_m14_identity(root, session.pinned_m0["run_id"])
        validate_corrected_execution(
            root,
            manifest_path=manifest_path,
            expected_digest=expected_digest,
            expected_run_id=run_id,
            require_live_inputs=True,
        )
        payload["identity_rechecked"] = True
        atomic_write_json(out_dir / "stage.json", payload)
        return payload
    except BenchmarkIntegrityError as exc:
        atomic_write_json(
            out_dir / "stage.json",
            {"ok": False, "status": "INTEGRITY_REJECTED", "cause": str(exc), "output_dir": str(out_dir)},
        )
        raise


def run_m26_assess(
    root: Path,
    *,
    run_dir: Path,
    manifest_path: Path,
    expected_digest: str,
    expected_run_id: str,
    expected_seal_digest: str,
    resume: bool = False,
) -> dict[str, Any]:
    run_id = require_development_run_id(expected_run_id)
    if not expected_seal_digest or len(expected_seal_digest) != 64:
        raise BenchmarkIntegrityError("independent expected seal digest is required")
    manifest = validate_corrected_execution(
        root,
        manifest_path=manifest_path,
        expected_digest=expected_digest,
        expected_run_id=run_id,
        require_live_inputs=True,
    )
    out_dir = run_dir if run_dir.is_absolute() else (root / run_dir)
    config = read_json(out_dir / "config.json", "benchmark configuration")
    if config.get("manifest_digest") != expected_digest or config.get("run_id") != run_id:
        raise BenchmarkIntegrityError("assessment inputs do not match the sealed run")
    if config.get("executor_version") != EXECUTOR_VERSION:
        raise BenchmarkIntegrityError("assessment executor version mismatch")
    session, inner, identity = open_bulk_session(root, run_id)
    access = GuardedBenchmarkAccess(inner.source)
    payload = assess_on_access(
        access,
        out_dir=out_dir,
        manifest=manifest,
        source_root=root,
        expected_seal_digest=expected_seal_digest,
        production=True,
        expected_run_id=run_id,
        resume=resume,
    )
    session.recheck()
    payload["identity"] = identity
    atomic_write_json(out_dir / "benchmark.json", payload)
    return payload
