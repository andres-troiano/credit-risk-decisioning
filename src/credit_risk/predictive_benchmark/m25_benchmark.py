"""M2.5 frozen development benchmark executor.

Fits, stages, assesses and locks the accepted candidate comparison.
Does not edit the freeze, open archives, or authorize M2.6/M3 work.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_io import iter_csv_gz, write_csv_gz, write_json
from credit_risk.analytical_dataset.m13_access import KeyRow, TemporalAccessError
from credit_risk.analytical_dataset.m13_calendar import scoring_months_for_update
from credit_risk.analytical_dataset.m13_contract import (
    DEVELOPMENT_SCORING_END,
    OUTER_ASSESSMENT_CUTOFF,
    PREDICTOR_FIELDS,
)
from credit_risk.analytical_dataset.m14_contract import (
    REFERENCE_SCORING_E,
    REFERENCE_SCORING_ELIGIBLE,
    REFERENCE_SCORING_N,
    REFERENCE_SCORING_U,
)
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, BenchmarkAccessError, fitting_target
from credit_risk.predictive_benchmark.m21_contract import (
    MAPPING_VARIANTS,
    PRIMARY_CALIBRATION_SCENARIO,
    PRIMARY_MAPPING_VARIANT,
    SENSITIVITY_CALIBRATION_SCENARIOS,
)
from credit_risk.predictive_benchmark.m21_estimator import emit_margins, fitted_candidate_identity, fitted_raw_fit_ref
from credit_risk.predictive_benchmark.m21_identity import CandidateIdentity, digest_payload
from credit_risk.predictive_benchmark.m21_predictions import (
    FailureRecord,
    MappedPrediction,
    MarginRecord,
    PredictionStore,
    attach_mapping,
    records_from_margins,
)
from credit_risk.predictive_benchmark.m21_schedule import development_updates, fresh_fit_source, unique_scoring_months
from credit_risk.predictive_benchmark.m22_logistic import LogisticContractError, LogisticFitError
from credit_risk.predictive_benchmark.m22_scorecard import ScorecardError
from credit_risk.predictive_benchmark.m23_lightgbm import LightGBMContractError, LightGBMFitError
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION, require_m24_probability
from credit_risk.predictive_benchmark.m24_calibration_run import (
    CalibrationIntegrityError,
    CalibrationRequestError,
    _apply_mapping_rows,
    consume_frozen_base,
    leave_one_month_out_primary,
    ranking_report,
    run_calibration_update,
    scenario_labels,
    verify_sensitivity_resolved_subset,
    _fit_variant,
    _score_keys,
)
from credit_risk.predictive_benchmark.m24_metrics import (
    MetricsError,
    assess_month,
    paired_month_loss,
    summarize_months,
)
from credit_risk.predictive_benchmark.m25_fitted import (
    FittedStateError,
    consume_recipe_settings,
    fit_recipe,
    identity_from_recipe,
    load_fitted,
    persist_fitted,
)
from credit_risk.predictive_benchmark.m25_manifest import (
    ADDITIVE_MAX_ITER,
    BENCHMARK_SEED,
    IMPLEMENTATION_FILES,
    MANIFEST_VERSION,
    N_BASE_RECIPES,
    N_SCHEDULED_FITS,
    RECIPE_VERSION,
    SELECTION_VERSION,
    SPECIFICATION_ORDER,
    ManifestError,
    ManifestIntegrityError,
    environment_versions,
    implementation_fingerprints,
    load_frozen_manifest,
    lockfile_fingerprint,
    select_specification,
    verify_settings_against_code,
)
from credit_risk.predictive_benchmark.m25_preflight import (
    REQUIRED_DEVELOPMENT_RUN_ID,
    PreflightError,
    inspect_m14_identity,
    open_bulk_session,
    require_development_run_id,
    validate_specification_domains,
)

EXECUTOR_VERSION = "m2.5-benchmark-executor-v1"
MIN_FREE_BYTES = 5 * 1024 * 1024 * 1024
REFERENCE_SCORING_RESOLVED = REFERENCE_SCORING_E + REFERENCE_SCORING_N
EXPECTED_LOGICAL_PER_CANDIDATE = REFERENCE_SCORING_ELIGIBLE * 3
EXPECTED_CANDIDATE_LOANS = N_BASE_RECIPES * REFERENCE_SCORING_ELIGIBLE
EXPECTED_LOGICAL_TOTAL = N_BASE_RECIPES * EXPECTED_LOGICAL_PER_CANDIDATE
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
RAW_SIDE_FIELDS: tuple[str, ...] = PREDICTION_FIELDS + ("safeguard_version",)
STATISTICAL_FIT_ERRORS = (LogisticFitError, ScorecardError, LightGBMFitError)
INTEGRITY_FIT_ERRORS = (LogisticContractError, LightGBMContractError, FittedStateError)


class BenchmarkError(Exception):
    """Safe benchmark failure. Messages never include row contents."""


class BenchmarkIntegrityError(BenchmarkError):
    """Membership, chronology, lineage or tamper failure. Stop and investigate."""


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


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def atomic_write_csv_gz(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write_csv_gz(tmp, tuple(fieldnames), rows)
    os.replace(tmp, path)
    return sha256_file(path)


def read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise BenchmarkIntegrityError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise BenchmarkIntegrityError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise BenchmarkIntegrityError(f"{label} must be a JSON object")
    return payload


def recipes_from_manifest(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    grid = manifest.get("grid") or {}
    recipes = [dict(item) for specification in SPECIFICATION_ORDER for item in grid.get(specification) or []]
    if len(recipes) != N_BASE_RECIPES:
        raise BenchmarkIntegrityError("validated manifest does not contain 18 recipes")
    return recipes


def recipe_index(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["alias"]): item for item in recipes_from_manifest(manifest)}


class GuardedBenchmarkAccess(BenchmarkAccess):
    """Cached M2 adapter. Assessment and sensitivity stay closed until authorized."""

    def __init__(self, source: Any) -> None:
        super().__init__(source)
        self.allow_assessment = False
        self.allow_sensitivity = False
        self._training: dict[int, Any] = {}
        self._calibration: dict[int, Any] = {}
        self._sensitivity: dict[int, Any] = {}
        self._scoring: dict[str, Any] = {}
        self.calls: Counter[str] = Counter()

    def training(self, update_year: int, **kwargs: Any) -> Any:
        self.calls["training"] += 1
        year = int(update_year)
        if year not in development_updates():
            raise BenchmarkIntegrityError("training update is outside the development calendar")
        if year not in self._training:
            self._training[year] = super().training(year, **kwargs)
        return self._training[year]

    def primary_calibration(self, update_year: int, **kwargs: Any) -> Any:
        self.calls["primary_calibration"] += 1
        year = int(update_year)
        if year not in development_updates():
            raise BenchmarkIntegrityError("calibration update is outside the development calendar")
        if year not in self._calibration:
            self._calibration[year] = super().primary_calibration(year, **kwargs)
        return self._calibration[year]

    def calibration_sensitivity(self, update_year: int, **kwargs: Any) -> Any:
        self.calls["calibration_sensitivity"] += 1
        if not self.allow_sensitivity:
            raise BenchmarkError("calibration sensitivity is closed until ranking is locked")
        year = int(update_year)
        if year not in self._sensitivity:
            self._sensitivity[year] = super().calibration_sensitivity(year, **kwargs)
        return self._sensitivity[year]

    def monthly_scoring(self, scoring_month: str, **kwargs: Any) -> Any:
        self.calls["monthly_scoring"] += 1
        month = str(scoring_month)
        if month > DEVELOPMENT_SCORING_END:
            raise BenchmarkIntegrityError("scoring month is outside the development boundary")
        if month not in unique_scoring_months():
            raise BenchmarkIntegrityError("scoring month is not on the canonical development calendar")
        if month not in self._scoring:
            self._scoring[month] = super().monthly_scoring(month, **kwargs)
        return self._scoring[month]

    def later_assessment(self, *args: Any, **kwargs: Any) -> Any:
        self.calls["later_assessment"] += 1
        if not self.allow_assessment:
            raise BenchmarkError("later assessment is closed until predictions are sealed")
        return super().later_assessment(*args, **kwargs)


def validate_execution_freeze(
    root: Path,
    *,
    manifest_path: Path,
    expected_digest: str,
    expected_run_id: str,
    require_lineage_files: bool = True,
    require_live_inputs: bool = True,
) -> dict[str, Any]:
    if not expected_digest or len(str(expected_digest)) != 64:
        raise BenchmarkIntegrityError("expected manifest digest is required")
    run_id = require_development_run_id(expected_run_id)
    try:
        manifest = load_frozen_manifest(manifest_path, expected_digest=expected_digest)
        verify_settings_against_code()
    except (ManifestError, ManifestIntegrityError, PreflightError) as exc:
        raise BenchmarkIntegrityError(str(exc)) from exc
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise BenchmarkIntegrityError("manifest version mismatch")
    if manifest.get("selection_version") != SELECTION_VERSION or manifest.get("recipe_version") != RECIPE_VERSION:
        raise BenchmarkIntegrityError("selection or recipe version mismatch")
    lineage = dict(manifest.get("lineage") or {})
    if lineage.get("expected_run_id") != run_id:
        raise BenchmarkIntegrityError("manifest lineage does not match the authorized development run")
    if lineage.get("accepted_preflight") != "preflight_20261225T170518Z":
        raise BenchmarkIntegrityError("accepted preflight lineage mismatch")
    if lineage.get("accepted_pilot") != "pilot_2018_20261225T171626Z":
        raise BenchmarkIntegrityError("accepted pilot lineage mismatch")
    if lineage.get("pilot_excluded_from_benchmark") is not True:
        raise BenchmarkIntegrityError("pilot reuse is not excluded")
    live_fps = implementation_fingerprints(root)
    frozen_fps = dict(manifest.get("implementation_fingerprints") or {})
    if live_fps != frozen_fps:
        raise BenchmarkIntegrityError("implementation fingerprints do not match the freeze")
    if lockfile_fingerprint(root) != manifest.get("lockfile_fingerprint"):
        raise BenchmarkIntegrityError("lockfile fingerprint does not match the freeze")
    if environment_versions() != dict(manifest.get("environment") or {}):
        raise BenchmarkIntegrityError("environment versions do not match the freeze")
    if int((manifest.get("additive_solver") or {}).get("max_iter") or 0) != ADDITIVE_MAX_ITER:
        raise BenchmarkIntegrityError("additive iteration budget mismatch")
    if (manifest.get("mapping") or {}).get("safeguard_version") != SAFEGUARD_VERSION:
        raise BenchmarkIntegrityError("probability safeguard version mismatch")
    if (manifest.get("mapping") or {}).get("safeguard_eps") != SAFEGUARD_EPS:
        raise BenchmarkIntegrityError("probability safeguard epsilon mismatch")
    if int(manifest.get("seed") or 0) != BENCHMARK_SEED:
        raise BenchmarkIntegrityError("benchmark seed mismatch")
    recipes = recipes_from_manifest(manifest)
    for recipe in recipes:
        consume_recipe_settings(recipe)
        if int(recipe.get("max_iter") or ADDITIVE_MAX_ITER) != ADDITIVE_MAX_ITER and recipe["family"] != "lightgbm":
            raise BenchmarkIntegrityError("recipe iteration budget mismatch")
    if require_lineage_files:
        preflight = read_json(root / str(lineage["preflight_relative"]), "accepted preflight metadata")
        if preflight.get("ok") is not True or preflight.get("status") != "READY FOR PILOT REVIEW":
            raise BenchmarkIntegrityError("accepted preflight metadata is not the successful review record")
        config = read_json(root / str(lineage["pilot_config_relative"]), "accepted pilot configuration")
        status = read_json(root / str(lineage["pilot_status_relative"]), "accepted pilot status")
        if config.get("pilot_only") is not True or config.get("benchmark_manifest") is not False:
            raise BenchmarkIntegrityError("accepted pilot configuration is not the excluded pilot record")
        if status.get("ok") is not True or status.get("status") != "READY FOR MANIFEST REVIEW":
            raise BenchmarkIntegrityError("accepted pilot status is not the successful pilot review record")
    if require_live_inputs:
        try:
            session, _access, identity = open_bulk_session(root, run_id)
            session.recheck()
        except (PreflightError, TemporalAccessError) as exc:
            raise BenchmarkIntegrityError(str(exc)) from exc
        for field, expected in (
            ("index_version", lineage.get("index_version")),
            ("m11_dataset_version", lineage.get("m11_dataset_version")),
            ("m12_dataset_version", lineage.get("m12_dataset_version")),
            ("access_version", lineage.get("access_version")),
            ("calendar_version", lineage.get("calendar_version")),
            ("reconciliation_version", lineage.get("reconciliation_version")),
        ):
            if identity.get(field) != expected:
                raise BenchmarkIntegrityError(f"{field} does not match the frozen identity")
    return manifest


def scheduled_scoring_months(updates: Sequence[int]) -> tuple[str, ...]:
    months: list[str] = []
    for year in updates:
        months.extend(scoring_months_for_update(int(year)))
    if tuple(updates) == tuple(development_updates()) and tuple(months) != unique_scoring_months():
        raise BenchmarkIntegrityError("scheduled scoring months do not match the canonical calendar")
    return tuple(months)


def independent_membership(
    access: GuardedBenchmarkAccess,
    *,
    updates: Sequence[int] | None = None,
) -> dict[str, Any]:
    selected = tuple(int(year) for year in (updates or development_updates()))
    months = scheduled_scoring_months(selected)
    by_month: dict[str, list[tuple[str, str]]] = {}
    by_update: dict[int, list[tuple[str, str]]] = {year: [] for year in selected}
    seen: set[tuple[str, str]] = set()
    sources: dict[str, int] = {}
    for month in months:
        batch = access.monthly_scoring(month)
        source = fresh_fit_source(month)
        if batch.source_launch != source["source_launch"]:
            raise BenchmarkIntegrityError("scoring source membership is not the canonical launch")
        if batch.update_year != source["update_year"]:
            raise BenchmarkIntegrityError("scoring update does not match the canonical calendar")
        pairs = [(key.loan_identifier, key.decision_month) for key in batch.keys]
        if len(pairs) != len(set(pairs)):
            raise BenchmarkIntegrityError("scoring batch contains a duplicate key")
        if any(item[1] != month for item in pairs):
            raise BenchmarkIntegrityError("scoring batch contains a key outside the requested month")
        domain = validate_specification_domains(
            batch.keys,
            batch.predictors,
            role="monthly_scoring",
            update_year=batch.update_year,
            exposure=batch.exposure,
        )
        if not domain["ok"]:
            raise BenchmarkIntegrityError("feature-domain violation on a scoring input")
        leaked = [
            name
            for row in batch.predictors
            for name in row
            if name in {"binary_label", "outcome_state", "unresolved_collision"}
        ]
        if leaked:
            raise BenchmarkIntegrityError("scoring predictors contain outcome fields")
        for pair in pairs:
            if pair in seen:
                raise BenchmarkIntegrityError("scoring keys are duplicated across months")
            seen.add(pair)
        by_month[month] = pairs
        by_update[int(source["update_year"])].extend(pairs)
        sources[month] = int(batch.source_launch)
    return {
        "months": list(months),
        "n_unique_scoring_months": len(months),
        "updates": list(selected),
        "n_eligible": len(seen),
        "by_month": {month: [list(pair) for pair in pairs] for month, pairs in by_month.items()},
        "by_update": {str(year): [list(pair) for pair in pairs] for year, pairs in by_update.items()},
        "source_launches": sources,
        "keys": seen,
    }


def _prediction_rows_from_result(result: Any, month: str, variant: str) -> list[dict[str, str]]:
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
                "safeguard_version": row.safeguard_version,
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


def _verify_saved_keys(path: Path, expected: set[tuple[str, str]], fields: Sequence[str]) -> None:
    rows = list(iter_csv_gz(path, tuple(fields)))
    observed: set[tuple[str, str]] = set()
    for row in rows:
        require_m24_probability(float(row["predicted_probability"]))
        pair = (row["loan_identifier"], row["decision_month"])
        if pair in observed:
            raise BenchmarkIntegrityError("saved predictions contain a duplicate scoring key")
        observed.add(pair)
        if float(row["raw_margin"]) != float(row["raw_margin"]):
            raise BenchmarkIntegrityError("saved margin is not finite")
    if observed != expected or len(rows) != len(expected):
        raise BenchmarkIntegrityError("saved prediction keys do not match independent scoring membership")


def _unit_dir(out_dir: Path, alias: str, year: int) -> Path:
    return out_dir / "units" / alias / str(year)


def _completed_unit(unit_dir: Path) -> dict[str, Any] | None:
    marker = unit_dir / "unit.json"
    if not marker.is_file():
        return None
    payload = read_json(marker, "unit record")
    files = dict(payload.get("files") or {})
    for relative, digest in files.items():
        path = unit_dir / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise BenchmarkIntegrityError("completed unit failed integrity verification")
    return payload


def _mapping_payload(mapping: Any) -> dict[str, Any]:
    return {
        "mapping_variant": mapping.mapping_variant,
        "calibration_scenario": mapping.calibration_scenario,
        "success": mapping.success,
        "reason": mapping.reason,
        "failure_kind": mapping.failure_kind,
        "intercept": mapping.intercept,
        "slope": mapping.slope,
        "mapping_ref": None if mapping.mapping_ref is None else mapping.mapping_ref.token,
        "fit_token": None if mapping.fit is None else mapping.fit.fit_token,
        "included_count": mapping.included_count,
        "omitted_count": mapping.omitted_count,
        "event_count": mapping.event_count,
        "negative_count": mapping.negative_count,
        "uncertainty": dict(mapping.uncertainty or {}),
        "diagnostics": dict(mapping.diagnostics or {}),
    }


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
    expected_by_month = {
        month: {tuple(pair) for pair in (membership["by_month"][month])}
        for month in months
    }
    train = access.training(update_year)
    primary = access.primary_calibration(update_year)
    train_ids = {key.loan_identifier for key in train.keys}
    cal_ids = {key.loan_identifier for key in primary.keys}
    if train_ids & cal_ids:
        raise BenchmarkIntegrityError("training and calibration keys overlap")
    train_domain = validate_specification_domains(
        train.keys,
        train.predictors,
        role="training",
        update_year=update_year,
        exposure=train.exposure,
        labels=train.labels,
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
    except (CalibrationIntegrityError, BenchmarkAccessError, BenchmarkIntegrityError) as exc:
        raise BenchmarkIntegrityError(str(exc)) from exc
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


def _load_prediction_file(path: Path, fields: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for row in iter_csv_gz(path, tuple(fields)):
        rows.append(
            {
                "loan_identifier": row["loan_identifier"],
                "decision_month": row["decision_month"],
                "raw_margin": float(row["raw_margin"]),
                "predicted_probability": require_m24_probability(float(row["predicted_probability"])),
                "mapping_variant": row["mapping_variant"],
                "calibration_scenario": row["calibration_scenario"],
                "candidate_id": row["candidate_id"],
                "base_ref": row["base_ref"],
                "mapping_ref": row["mapping_ref"] or None,
            }
        )
        if "safeguard_version" in row:
            rows[-1]["safeguard_version"] = row["safeguard_version"]
    return rows


def seal_predictions(
    out_dir: Path,
    *,
    recipes: Sequence[Mapping[str, Any]],
    membership: Mapping[str, Any],
    units: Mapping[str, Mapping[str, Any]],
    updates: Sequence[int] | None = None,
) -> dict[str, Any]:
    selected = tuple(int(year) for year in (updates or development_updates()))
    n_logical = 0
    n_failures = 0
    n_complete_primary = 0
    coverage = []
    for recipe in recipes:
        alias = str(recipe["alias"])
        candidate_logical = 0
        candidate_complete = True
        for year in selected:
            unit = units[f"{alias}:{year}"]
            if unit.get("status") == "statistical_failure":
                n_failures += 1
                candidate_complete = False
                continue
            if unit.get("status") != "complete":
                raise BenchmarkIntegrityError("schedule contains an unfinished candidate-update")
            unit_dir = _unit_dir(out_dir, alias, year)
            for month in scoring_months_for_update(year):
                expected = {tuple(pair) for pair in membership["by_month"][month]}
                raw_path = unit_dir / "predictions" / month / "raw.csv.gz"
                if not raw_path.is_file():
                    raise BenchmarkIntegrityError("complete unit is missing raw predictions")
                _verify_saved_keys(raw_path, expected, RAW_SIDE_FIELDS)
                candidate_logical += len(expected)
                if unit.get("intercept_success"):
                    path = unit_dir / "predictions" / month / "intercept_only.csv.gz"
                    _verify_saved_keys(path, expected, PREDICTION_FIELDS)
                    candidate_logical += len(expected)
                primary_path = unit_dir / "predictions" / month / "primary_logistic.csv.gz"
                if not primary_path.is_file():
                    raise BenchmarkIntegrityError("successful primary unit is missing predictions")
                _verify_saved_keys(primary_path, expected, PREDICTION_FIELDS)
                candidate_logical += len(expected)
        n_logical += candidate_logical
        if candidate_complete:
            n_complete_primary += 1
        coverage.append(
            {
                "alias": alias,
                "complete_primary": candidate_complete,
                "n_logical_predictions": candidate_logical,
            }
        )
    seal = {
        "sealed": True,
        "n_units": len(units),
        "n_statistical_failures": n_failures,
        "n_complete_primary_candidates": n_complete_primary,
        "n_logical_predictions": n_logical,
        "n_eligible": membership["n_eligible"],
        "coverage": coverage,
        "assessment_authorized": False,
    }
    seal["digest"] = digest_payload({key: value for key, value in seal.items() if key != "digest"})
    atomic_write_json(out_dir / "predictions_seal.json", seal)
    return seal


def _restage_month(
    store: PredictionStore,
    *,
    identity: CandidateIdentity,
    fitted: Any,
    unit: Mapping[str, Any],
    unit_dir: Path,
    month: str,
    scored: Any,
    variant: str,
    scenario: str = PRIMARY_CALIBRATION_SCENARIO,
    mapping: Mapping[str, Any] | None = None,
) -> None:
    raw_fit = fitted_raw_fit_ref(fitted)
    if variant == "raw":
        rows = _load_prediction_file(unit_dir / "predictions" / month / "raw.csv.gz", RAW_SIDE_FIELDS)
        records = records_from_margins(raw_fit, scored.keys, [row["raw_margin"] for row in rows])
        store.stage(
            records,
            scored.keys,
            lineage=identity.lineage,
            candidate=identity,
            update_year=int(unit["update_year"]),
            scoring_month=month,
            mapping_variant="raw",
            calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
            source_launch=scored.source_launch,
            fit=raw_fit,
        )
        return
    if mapping is None or not mapping.get("success"):
        raise BenchmarkIntegrityError("mapped restaging requires a successful mapping")
    rows = _load_prediction_file(
        unit_dir / "predictions" / month / f"{variant}.csv.gz"
        if scenario == PRIMARY_CALIBRATION_SCENARIO
        else unit_dir / "diagnostics_predictions" / scenario / month / f"{variant}.csv.gz",
        PREDICTION_FIELDS,
    )
    raw_records = records_from_margins(raw_fit, scored.keys, [row["raw_margin"] for row in rows])
    from credit_risk.predictive_benchmark.m21_identity import ArtifactRef, UpdateFitRef

    mapping_ref = ArtifactRef(kind="mapping", token=str(mapping["mapping_ref"]))
    fit = UpdateFitRef(
        lineage=identity.lineage,
        candidate=identity,
        update_year=int(unit["update_year"]),
        preprocessing=raw_fit.preprocessing,
        base=raw_fit.base,
        mapping_variant=variant,
        calibration_scenario=scenario,
        mapping=mapping_ref,
    )
    mapped = tuple(
        attach_mapping(
            record,
            mapping_variant=variant,
            calibration_scenario=scenario,
            mapping_ref=mapping_ref.token,
            predicted_probability=row["predicted_probability"],
        )
        for record, row in zip(raw_records, rows, strict=True)
    )
    store.stage(
        mapped,
        scored.keys,
        lineage=identity.lineage,
        candidate=identity,
        update_year=int(unit["update_year"]),
        scoring_month=month,
        mapping_variant=variant,
        calibration_scenario=scenario,
        source_launch=scored.source_launch,
        fit=fit,
    )
    return fit


def assess_saved_predictions(
    access: GuardedBenchmarkAccess,
    *,
    out_dir: Path,
    recipes: Sequence[Mapping[str, Any]],
    membership: Mapping[str, Any],
    units: Mapping[str, Mapping[str, Any]],
    updates: Sequence[int] | None = None,
) -> dict[str, Any]:
    selected = tuple(int(year) for year in (updates or development_updates()))
    seal_path = out_dir / "predictions_seal.json"
    if not seal_path.is_file():
        raise BenchmarkError("assessment requires a sealed prediction schedule")
    seal = read_json(seal_path, "prediction seal")
    if seal.get("sealed") is not True:
        raise BenchmarkError("assessment requires a sealed prediction schedule")
    access.allow_assessment = True
    resolved_by_update: dict[int, list[tuple[str, str]]] = {year: [] for year in selected}
    outcome_counts = {"E": 0, "N": 0, "U": 0}
    seen_outcomes: set[tuple[str, str]] = set()
    candidate_payloads: dict[str, Any] = {}
    private_monthly: dict[str, Any] = {}
    for recipe in recipes:
        alias = str(recipe["alias"])
        identity = identity_from_recipe(recipe, access.lineage)
        spec_updates: dict[int, Any] = {}
        month_assessments: dict[str, list[Any]] = {variant: [] for variant in MAPPING_VARIANTS}
        age_assessments: list[Any] = []
        complete_primary = True
        for year in selected:
            unit = units[f"{alias}:{year}"]
            unit_dir = _unit_dir(out_dir, alias, year)
            eligible_rows = []
            resolved_rows = []
            if not unit.get("base_success") or not unit.get("primary_success"):
                complete_primary = False
                spec_updates[year] = {
                    "base_success": bool(unit.get("base_success")),
                    "primary_success": bool(unit.get("primary_success")),
                    "eligible": [],
                    "resolved": [],
                    "claimed_complete": False,
                }
                continue
            fitted = load_fitted(
                unit_dir / "fitted.pkl",
                recipe=recipe,
                update_year=year,
                expected_sha256=(unit.get("files") or {}).get("fitted.pkl"),
            )
            mappings = read_json(unit_dir / "mappings.json", "unit mappings")
            store = PredictionStore()
            for month in scoring_months_for_update(year):
                scored = access.monthly_scoring(month)
                expected_keys = scored.keys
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
                raw_rows = _load_prediction_file(unit_dir / "predictions" / month / "raw.csv.gz", RAW_SIDE_FIELDS)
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
                raw_month = assess_month(raw_batch, expected_keys, staged_rows=raw_staged)
                month_assessments["raw"].append(raw_month)
                if unit.get("intercept_success"):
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
                    for row in _load_prediction_file(
                        unit_dir / "predictions" / month / "primary_logistic.csv.gz",
                        PREDICTION_FIELDS,
                    )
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
            spec_updates[year] = {
                "base_success": True,
                "primary_success": True,
                "eligible": eligible_rows,
                "resolved": resolved_rows,
                "claimed_complete": True,
            }
        summaries = {}
        expected_months = list(scheduled_scoring_months(selected))
        for variant in MAPPING_VARIANTS:
            present = month_assessments[variant]
            if not present:
                summaries[variant] = {"complete": False, "reason": "no_successful_variant_months"}
                continue
            present_months = [item.scope.decision_month for item in present]
            if complete_primary or variant != PRIMARY_MAPPING_VARIANT:
                try:
                    summary = summarize_months(
                        present,
                        expected_months=expected_months if len(present) == len(expected_months) else present_months,
                        mapping_variant=variant,
                        calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                    )
                    summaries[variant] = {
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
        candidate_payloads[alias] = {
            "alias": alias,
            "specification": recipe["specification"],
            "family": recipe["family"],
            "complete_primary": complete_primary,
            "updates": spec_updates,
            "summaries": summaries,
        }
    expected_all = {tuple(pair) for pairs in membership["by_month"].values() for pair in pairs}
    if seen_outcomes != expected_all:
        raise BenchmarkIntegrityError("assessment keys do not match independent scoring membership")
    assessment = {
        "n_eligible": len(seen_outcomes),
        "n_events": outcome_counts["E"],
        "n_negatives": outcome_counts["N"],
        "n_unresolved": outcome_counts["U"],
        "n_resolved": outcome_counts["E"] + outcome_counts["N"],
        "candidates": {
            alias: {
                "complete_primary": payload["complete_primary"],
                "summaries": payload["summaries"],
            }
            for alias, payload in candidate_payloads.items()
        },
        "selection_inputs": {
            alias: {
                "specification": payload["specification"],
                "updates": payload["updates"],
            }
            for alias, payload in candidate_payloads.items()
        },
        "resolved_by_update": {str(year): [list(pair) for pair in pairs] for year, pairs in resolved_by_update.items()},
    }
    atomic_write_json(out_dir / "assessment_private.json", assessment)
    atomic_write_json(out_dir / "assessment_monthly_private.json", private_monthly)
    public = {
        "n_eligible": assessment["n_eligible"],
        "n_events": assessment["n_events"],
        "n_negatives": assessment["n_negatives"],
        "n_unresolved": assessment["n_unresolved"],
        "n_resolved": assessment["n_resolved"],
        "candidates": assessment["candidates"],
    }
    atomic_write_json(out_dir / "assessment_summary.json", public)
    return assessment


def lock_selection(
    out_dir: Path,
    *,
    manifest: Mapping[str, Any],
    membership: Mapping[str, Any],
    assessment: Mapping[str, Any],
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
    selection_inputs = assessment.get("selection_inputs") or {}
    recipes = recipe_index(manifest)
    for specification in SPECIFICATION_ORDER:
        candidates = []
        for alias, recipe in recipes.items():
            if recipe["specification"] != specification:
                continue
            payload = selection_inputs.get(alias) or {}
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
        "n_eligible": assessment.get("n_eligible"),
        "n_resolved": assessment.get("n_resolved"),
        "n_events": assessment.get("n_events"),
        "n_negatives": assessment.get("n_negatives"),
        "n_unresolved": assessment.get("n_unresolved"),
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
    units: Mapping[str, Mapping[str, Any]],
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
            unit = units[f"{winner}:{year}"]
            if not unit.get("primary_success"):
                raise BenchmarkIntegrityError("selected recipe is missing a successful primary update")
            unit_dir = _unit_dir(out_dir, str(winner), year)
            fitted = load_fitted(
                unit_dir / "fitted.pkl",
                recipe=recipe,
                update_year=year,
                expected_sha256=(unit.get("files") or {}).get("fitted.pkl"),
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
                    unit_dir / "calibration_margins.csv.gz",
                    ("loan_identifier", "decision_month", "raw_margin"),
                )
            }
            primary_margins = _score_keys(frozen, primary.keys, primary.predictors)
            for key, margin in zip(primary.keys, primary_margins, strict=True):
                saved = stored_margins.get((key.loan_identifier, key.decision_month))
                if saved is None or saved != float(margin):
                    raise BenchmarkIntegrityError("recomputed calibration margin does not match the stored base")
            mappings = read_json(unit_dir / "mappings.json", "unit mappings")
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
            for month in scoring_months_for_update(year):
                scored = access.monthly_scoring(month)
                saved_primary = _load_prediction_file(
                    unit_dir / "predictions" / month / "primary_logistic.csv.gz",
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
                primary_fit = None
                # restage returns fit for mapped variants
                from credit_risk.predictive_benchmark.m21_identity import ArtifactRef, UpdateFitRef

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
    public = {
        "winners": ranking.get("winners"),
        "matched_penalty_logistic": findings["matched_penalty_logistic"],
        "selected_complete": {
            specification: payload.get("winner") is not None
            for specification, payload in findings["selected"].items()
        },
    }
    atomic_write_json(out_dir / "diagnostics_summary.json", public)
    return findings


def _unit_key(alias: str, year: int) -> str:
    return f"{alias}:{year}"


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


def _fresh_output_dir(root: Path, run_id: str, *, stamp: str | None = None) -> Path:
    token = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root / "artifacts" / "m2_5" / run_id / f"benchmark_{token}"
    if path.exists():
        raise BenchmarkError("benchmark output path already exists")
    path.mkdir(parents=True, exist_ok=False)
    return path


def _disk_ok(path: Path) -> None:
    usage = shutil.disk_usage(path)
    if usage.free < MIN_FREE_BYTES:
        raise BenchmarkError("available storage is below the execution floor")


def run_benchmark_on_access(
    access: GuardedBenchmarkAccess | BenchmarkAccess,
    *,
    out_dir: Path,
    manifest: Mapping[str, Any],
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
    started = time.perf_counter()
    membership = independent_membership(guarded, updates=selected_updates)
    atomic_write_json(
        out_dir / "membership_private.json",
        {
            "n_eligible": membership["n_eligible"],
            "n_unique_scoring_months": membership["n_unique_scoring_months"],
            "by_month": membership["by_month"],
            "by_update": membership["by_update"],
            "source_launches": membership["source_launches"],
        },
    )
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
            }
            atomic_write_json(out_dir / "benchmark.json", interrupted)
            return interrupted
    if production and len(units) != N_SCHEDULED_FITS:
        raise BenchmarkIntegrityError("production schedule is incomplete")
    seal = seal_predictions(
        out_dir,
        recipes=selected_recipes,
        membership=membership,
        units=units,
        updates=selected_updates,
    )
    assessment = assess_saved_predictions(
        guarded,
        out_dir=out_dir,
        recipes=selected_recipes,
        membership=membership,
        units=units,
        updates=selected_updates,
    )
    ranking = lock_selection(
        out_dir,
        manifest=manifest,
        membership=membership,
        assessment=assessment,
        updates=selected_updates,
    )
    diagnostics = run_selected_diagnostics(
        guarded,
        out_dir=out_dir,
        manifest=manifest,
        ranking=ranking,
        units=units,
        updates=selected_updates,
    )
    payload = {
        "ok": True,
        "status": "READY FOR M2.6 REVIEW" if production else "SYNTHETIC COMPLETE",
        "executor_version": EXECUTOR_VERSION,
        "manifest_digest": manifest.get("content_digest"),
        "ranking_digest": ranking.get("digest"),
        "seal": {key: seal[key] for key in seal if key != "coverage"},
        "n_units": len(units),
        "n_statistical_failures": seal["n_statistical_failures"],
        "n_logical_predictions": seal["n_logical_predictions"],
        "n_eligible": assessment["n_eligible"],
        "n_events": assessment["n_events"],
        "n_negatives": assessment["n_negatives"],
        "n_unresolved": assessment["n_unresolved"],
        "n_resolved": assessment["n_resolved"],
        "winners": ranking.get("winners"),
        "repeated_partial_units": repeated,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "peak_memory_bytes": peak_memory_bytes(),
        "artifact_bytes": directory_bytes(out_dir),
        "output_dir": str(out_dir),
        "later_assessment_called": guarded.calls["later_assessment"] > 0,
        "sensitivity_called": guarded.calls["calibration_sensitivity"] > 0,
        "protected_records_accessed": False,
        "git_writes": False,
        "production": production,
        "diagnostics_complete": True,
    }
    atomic_write_json(out_dir / "benchmark.json", payload)
    del diagnostics
    return payload


def _append_command(out_dir: Path, command: Sequence[str]) -> None:
    path = out_dir / "commands.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"command": list(command), "utc": datetime.now(timezone.utc).isoformat()}) + "\n")


def run_m25_benchmark(
    root: Path,
    *,
    manifest_path: Path,
    expected_digest: str,
    expected_run_id: str,
    resume_dir: Path | None = None,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    run_id = require_development_run_id(expected_run_id)
    manifest = validate_execution_freeze(
        root,
        manifest_path=manifest_path,
        expected_digest=expected_digest,
        expected_run_id=run_id,
        require_lineage_files=True,
        require_live_inputs=True,
    )
    _disk_ok(root)
    session, inner, identity = open_bulk_session(root, run_id)
    access = GuardedBenchmarkAccess(inner.source)
    if resume_dir is None:
        out_dir = _fresh_output_dir(root, run_id)
        config = {
            "executor_version": EXECUTOR_VERSION,
            "manifest_path": str(manifest_path),
            "manifest_digest": expected_digest,
            "run_id": run_id,
            "identity": identity,
            "recipes": [item["alias"] for item in recipes_from_manifest(manifest)],
            "n_scheduled_fits": N_SCHEDULED_FITS,
            "production": True,
            "environment": environment_versions(),
            "implementation_files": list(IMPLEMENTATION_FILES),
        }
        atomic_write_json(out_dir / "config.json", config)
    else:
        out_dir = resume_dir if resume_dir.is_absolute() else (root / resume_dir)
        if not out_dir.is_dir():
            raise BenchmarkError("resume directory is missing")
        config = read_json(out_dir / "config.json", "benchmark configuration")
        if config.get("manifest_digest") != expected_digest or config.get("run_id") != run_id:
            raise BenchmarkIntegrityError("resume inputs do not match the interrupted run")
        if config.get("executor_version") != EXECUTOR_VERSION:
            raise BenchmarkIntegrityError("resume executor version mismatch")
        status_path = out_dir / "benchmark.json"
        if status_path.is_file():
            prior = read_json(status_path, "benchmark status")
            if prior.get("status") == "INTEGRITY_REJECTED":
                raise BenchmarkIntegrityError("an integrity-rejected run cannot be resumed as accepted work")
            if prior.get("ok") is True:
                raise BenchmarkError("completed run cannot be resumed")
    if command:
        _append_command(out_dir, command)
    try:
        payload = run_benchmark_on_access(
            access,
            out_dir=out_dir,
            manifest=manifest,
            production=True,
            expected_run_id=run_id,
        )
        session.recheck()
        end_identity = inspect_m14_identity(root, session.pinned_m0["run_id"])
        if end_identity["reconciliation_version"] != identity["reconciliation_version"]:
            raise BenchmarkIntegrityError("M1.4 reconciliation identity changed after pin")
        validate_execution_freeze(
            root,
            manifest_path=manifest_path,
            expected_digest=expected_digest,
            expected_run_id=run_id,
        )
        payload["identity_rechecked"] = True
        payload["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        payload["identity"] = identity
        atomic_write_json(out_dir / "benchmark.json", payload)
        return payload
    except BenchmarkIntegrityError as exc:
        failure = {
            "ok": False,
            "status": "INTEGRITY_REJECTED",
            "cause": str(exc),
            "output_dir": str(out_dir),
            "comparison_outcomes_viewed": (out_dir / "assessment_summary.json").exists(),
            "git_writes": False,
        }
        atomic_write_json(out_dir / "benchmark.json", failure)
        raise
    except (BenchmarkError, FittedStateError, PreflightError, TemporalAccessError, ManifestIntegrityError) as exc:
        failure = {
            "ok": False,
            "status": "BLOCKED",
            "cause": str(exc),
            "output_dir": str(out_dir),
            "git_writes": False,
        }
        atomic_write_json(out_dir / "benchmark.json", failure)
        return failure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="credit-risk-m25-benchmark")
    parser.add_argument("--root", default=".")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--expected-manifest-digest", required=True)
    parser.add_argument("--expected-run-id", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = (root / manifest_path).resolve()
    resume = None if args.resume is None else Path(args.resume)
    command = [
        "uv",
        "run",
        "python",
        "-m",
        "credit_risk.predictive_benchmark.m25_benchmark",
        "--root",
        str(root),
        "--manifest",
        str(manifest_path),
        "--expected-manifest-digest",
        args.expected_manifest_digest,
        "--expected-run-id",
        args.expected_run_id,
    ]
    if resume is not None:
        command.extend(["--resume", str(resume)])
    try:
        payload = run_m25_benchmark(
            root,
            manifest_path=manifest_path,
            expected_digest=args.expected_manifest_digest,
            expected_run_id=args.expected_run_id,
            resume_dir=resume,
            command=command,
        )
    except BenchmarkIntegrityError as exc:
        print(f"m25_error={exc}")
        print("status=INTEGRITY_REJECTED")
        return 1
    print(f"status={payload.get('status')}")
    print(f"output_dir={payload.get('output_dir')}")
    if payload.get("manifest_digest"):
        print(f"manifest_digest={payload['manifest_digest']}")
    if payload.get("ranking_digest"):
        print(f"ranking_digest={payload['ranking_digest']}")
    if payload.get("cause"):
        print(f"cause={payload['cause']}")
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
