"""Versioned M2.6 prediction seal and fail-closed assessment gate.

This component is a documented correction proposed after the original M2.5
ranking was seen. It applies only to a future corrected run. It does not
rewrite the historical seal, ranking or executor.

The historical executor still looks for ``predictions_seal.json`` and a
boolean ``sealed`` flag. This module writes ``predictions_seal_v1.json`` and
never authorizes assessment from that historical file.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_io import M02IOError, iter_csv_gz
from credit_risk.analytical_dataset.m13_calendar import scoring_months_for_update
from credit_risk.analytical_dataset.m13_contract import DEVELOPMENT_SCORING_END
from credit_risk.predictive_benchmark.m21_contract import (
    MAPPING_VARIANTS,
    PRIMARY_CALIBRATION_SCENARIO,
    PRIMARY_MAPPING_VARIANT,
)
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.predictive_benchmark.m21_schedule import development_updates, unique_scoring_months
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_VERSION, require_m24_probability
from credit_risk.predictive_benchmark.m25_manifest import (
    IMPLEMENTATION_FILES,
    N_BASE_RECIPES,
    N_SCHEDULED_FITS,
    SPECIFICATION_ORDER,
    ManifestIntegrityError,
    load_frozen_manifest,
)
from credit_risk.predictive_benchmark.m25_preflight import REQUIRED_DEVELOPMENT_RUN_ID

SEAL_VERSION = "m2.6-prediction-seal-v1"
SEAL_FILENAME = "predictions_seal_v1.json"
HISTORICAL_SEAL_FILENAME = "predictions_seal.json"
MEMBERSHIP_FILENAME = "membership_private.json"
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
SEAL_SOURCE_FILES: tuple[str, ...] = IMPLEMENTATION_FILES + (
    "src/credit_risk/analytical_dataset/m13_calendar.py",
    "src/credit_risk/predictive_benchmark/m21_access.py",
    "src/credit_risk/predictive_benchmark/m21_predictions.py",
    "src/credit_risk/predictive_benchmark/m24_calibration_run.py",
    "src/credit_risk/predictive_benchmark/m25_benchmark.py",
    "src/credit_risk/predictive_benchmark/m25_fitted.py",
    "src/credit_risk/predictive_benchmark/m25_preflight.py",
    "src/credit_risk/predictive_benchmark/m26_benchmark.py",
    "src/credit_risk/predictive_benchmark/m26_calibration.py",
    "src/credit_risk/predictive_benchmark/m26_calibration_fit.py",
    "src/credit_risk/predictive_benchmark/m26_calibration_run.py",
    "src/credit_risk/predictive_benchmark/m26_manifest.py",
    "src/credit_risk/predictive_benchmark/m26_seal.py",
)
ABSENCE_BASE_FAILURE = "base_fit_failure"
ABSENCE_PRIMARY_FAILURE = "primary_mapping_failure"
ABSENCE_DIAGNOSTIC_FAILURE = "diagnostic_mapping_failure"

INTEGRATION_NOTES = (
    "A later executor must derive the schedule from the validated manifest and "
    "calendar, write this seal only after every expected unit is complete, retain "
    "the returned digest outside the run directory, and call "
    "verify_seal_for_assessment with that explicit digest immediately before the "
    "first outcome join. Resume after interruption requires the same independent "
    "expected digest. Verify fitted-artifact digests against the returned inventory "
    "before deserialization. Do not treat predictions_seal.json, a sealed boolean, "
    "a sidecar digest, or a scan performed long before assessment as authorization. "
    "The historical assess_saved_predictions path is not wired to this seal."
)


class SealError(Exception):
    """Safe seal failure. Messages never include row contents."""


class SealIntegrityError(SealError):
    """Tamper, coverage, lineage or membership failure. Fail closed."""


@dataclass(frozen=True)
class CandidateScope:
    alias: str
    candidate_id: str
    family: str
    specification: str


@dataclass(frozen=True)
class SealSchedule:
    run_id: str
    manifest_digest: str
    candidates: tuple[CandidateScope, ...]
    updates: tuple[int, ...]
    months_by_update: tuple[tuple[int, tuple[str, ...]], ...]
    lineage: tuple[tuple[str, str], ...]
    production: bool

    def months_for(self, update_year: int) -> tuple[str, ...]:
        for year, months in self.months_by_update:
            if year == update_year:
                return months
        raise SealIntegrityError("update year is not on the seal schedule")

    def expected_units(self) -> tuple[tuple[str, int], ...]:
        return tuple((candidate.alias, year) for candidate in self.candidates for year in self.updates)

    def candidate(self, alias: str) -> CandidateScope:
        for item in self.candidates:
            if item.alias == alias:
                return item
        raise SealIntegrityError("candidate alias is not on the seal schedule")


@dataclass(frozen=True)
class VerifiedUnit:
    alias: str
    update_year: int
    unit_json_sha256: str
    files: tuple[tuple[str, str], ...]
    base_token: str | None
    primary_success: bool
    intercept_success: bool
    base_success: bool

    def file_digest(self, relative: str) -> str:
        for name, digest in self.files:
            if name == relative:
                return digest
        raise SealIntegrityError("requested artifact is not in the verified unit inventory")

    def prediction_relative(self, month: str, variant: str) -> str:
        return f"predictions/{month}/{variant}.csv.gz"


@dataclass(frozen=True)
class VerifiedSeal:
    """Inventory returned by the assessment gate. Already verified once."""

    digest: str
    run_id: str
    manifest_digest: str
    membership_digest: str
    seal_path: Path
    units: tuple[VerifiedUnit, ...]
    counts: Mapping[str, Any]

    def unit(self, alias: str, update_year: int) -> VerifiedUnit:
        for item in self.units:
            if item.alias == alias and item.update_year == update_year:
                return item
        raise SealIntegrityError("verified inventory is missing an expected unit")

    def prediction_path(self, out_dir: Path, alias: str, update_year: int, month: str, variant: str) -> Path:
        verified = self.unit(alias, update_year)
        relative = verified.prediction_relative(month, variant)
        return self.require_artifact_before_deserialization(out_dir, alias, update_year, relative)

    def require_artifact_before_deserialization(
        self,
        out_dir: Path,
        alias: str,
        update_year: int,
        relative: str,
    ) -> Path:
        """Re-hash one listed artifact immediately before loading it."""
        verified = self.unit(alias, update_year)
        expected = verified.file_digest(relative)
        path = _unit_dir(out_dir, alias, update_year) / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise SealIntegrityError("artifact changed after seal verification")
        return path


def _unit_dir(out_dir: Path, alias: str, year: int) -> Path:
    return out_dir / "units" / alias / str(year)


def _require_digest(value: Any, label: str) -> str:
    token = str(value or "")
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise SealIntegrityError(f"{label} is required")
    return token


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise SealIntegrityError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise SealIntegrityError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise SealIntegrityError(f"{label} must be a JSON object")
    return payload


def _canonical_relative(relative: str) -> str:
    token = str(relative or "").replace("\\", "/")
    if not token or token.startswith("/") or token.startswith("../") or "/../" in f"/{token}/" or token == "..":
        raise SealIntegrityError("unit artifact path is not a safe relative path")
    if token.startswith("./") or "//" in token:
        raise SealIntegrityError("unit artifact path is not a safe relative path")
    return token


def source_fingerprints(source_root: Path) -> dict[str, str]:
    fingerprints = {}
    for relative in SEAL_SOURCE_FILES:
        path = source_root / relative
        if not path.is_file():
            raise SealIntegrityError("required source file is missing")
        fingerprints[relative] = sha256_file(path)
    return fingerprints


def _canonical_lineage(lineage: Mapping[str, Any] | Sequence[tuple[str, str]] | None, *, run_id: str) -> tuple[tuple[str, str], ...]:
    if lineage is None:
        items = {"expected_run_id": run_id}
    elif isinstance(lineage, Mapping):
        items = {str(key): str(value) for key, value in lineage.items() if not isinstance(value, (dict, list))}
        nested = {str(key): value for key, value in lineage.items() if isinstance(value, (dict, list))}
        if nested:
            items["nested_digest"] = digest_payload(nested)
    else:
        items = {str(key): str(value) for key, value in lineage}
    if str(items.get("expected_run_id") or run_id) != run_id:
        raise SealIntegrityError("lineage run identity does not match the seal schedule")
    items["expected_run_id"] = run_id
    return tuple(sorted(items.items()))


def lineage_digest(schedule: SealSchedule) -> str:
    return digest_payload({"run_id": schedule.run_id, "lineage": list(schedule.lineage)})


def schedule_from_validated_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_digest: str,
    run_id: str,
) -> SealSchedule:
    digest = _require_digest(expected_digest, "expected manifest digest")
    if manifest.get("content_digest") != digest:
        raise SealIntegrityError("manifest digest does not match the expected freeze")
    if run_id != REQUIRED_DEVELOPMENT_RUN_ID:
        raise SealIntegrityError("production seal requires the authorized development run")
    recipes = []
    grid = manifest.get("grid") or {}
    for specification in SPECIFICATION_ORDER:
        recipes.extend(list(grid.get(specification) or []))
    if len(recipes) != N_BASE_RECIPES:
        raise SealIntegrityError("validated manifest does not contain 18 recipes")
    calendar = dict(manifest.get("calendar") or {})
    updates = tuple(int(year) for year in (calendar.get("updates") or development_updates()))
    if updates != tuple(development_updates()):
        raise SealIntegrityError("manifest updates do not match the development calendar")
    months_by_update = []
    collected: list[str] = []
    by_update = {int(row["update_year"]): tuple(row["scoring_months"]) for row in calendar.get("by_update") or []}
    for year in updates:
        expected = scoring_months_for_update(year)
        observed = by_update.get(year, expected)
        if tuple(observed) != expected:
            raise SealIntegrityError("manifest scoring months do not match the calendar")
        if any(month > DEVELOPMENT_SCORING_END for month in expected):
            raise SealIntegrityError("later decisions are not authorized")
        months_by_update.append((year, expected))
        collected.extend(expected)
    if tuple(collected) != unique_scoring_months():
        raise SealIntegrityError("scheduled scoring months do not match the canonical calendar")
    if len(recipes) * len(updates) != N_SCHEDULED_FITS:
        raise SealIntegrityError("production schedule cardinality mismatch")
    candidates = tuple(
        CandidateScope(
            alias=str(recipe["alias"]),
            candidate_id=str(recipe["candidate_id"]),
            family=str(recipe["family"]),
            specification=str(recipe["specification"]),
        )
        for recipe in recipes
    )
    aliases = [item.alias for item in candidates]
    ids = [item.candidate_id for item in candidates]
    if len(set(aliases)) != len(aliases) or len(set(ids)) != len(ids):
        raise SealIntegrityError("manifest recipes are not unique")
    lineage = dict(manifest.get("lineage") or {})
    if str(lineage.get("expected_run_id") or "") != run_id:
        raise SealIntegrityError("manifest lineage does not match the authorized development run")
    return SealSchedule(
        run_id=run_id,
        manifest_digest=digest,
        candidates=candidates,
        updates=updates,
        months_by_update=tuple(months_by_update),
        lineage=_canonical_lineage(lineage, run_id=run_id),
        production=True,
    )


def synthetic_schedule(
    *,
    run_id: str,
    manifest_digest: str,
    candidates: Sequence[Mapping[str, Any]],
    updates: Sequence[int],
    months_by_update: Mapping[int, Sequence[str]],
    lineage: Mapping[str, Any] | None = None,
) -> SealSchedule:
    """Miniature schedule for public synthetic fixtures only."""
    digest = _require_digest(manifest_digest, "synthetic manifest digest")
    selected_updates = tuple(int(year) for year in updates)
    if not selected_updates or len(set(selected_updates)) != len(selected_updates):
        raise SealError("synthetic updates must be unique")
    scopes = []
    for item in candidates:
        scopes.append(
            CandidateScope(
                alias=str(item["alias"]),
                candidate_id=str(item["candidate_id"]),
                family=str(item["family"]),
                specification=str(item["specification"]),
            )
        )
    if not scopes or len({item.alias for item in scopes}) != len(scopes):
        raise SealError("synthetic candidates must be unique")
    months = []
    for year in selected_updates:
        year_months = tuple(str(month) for month in months_by_update[year])
        if not year_months or any(month > DEVELOPMENT_SCORING_END for month in year_months):
            raise SealError("synthetic scoring months are outside the development boundary")
        months.append((year, year_months))
    return SealSchedule(
        run_id=str(run_id),
        manifest_digest=digest,
        candidates=tuple(scopes),
        updates=selected_updates,
        months_by_update=tuple(months),
        lineage=_canonical_lineage(lineage, run_id=str(run_id)),
        production=False,
    )


def canonical_membership(membership: Mapping[str, Any], schedule: SealSchedule) -> dict[str, Any]:
    expected_months = [month for _year, months in schedule.months_by_update for month in months]
    by_month_in = membership.get("by_month") or {}
    if set(by_month_in) != set(expected_months):
        raise SealIntegrityError("membership months do not match the seal schedule")
    canonical_months: dict[str, list[list[str]]] = {}
    seen: set[tuple[str, str]] = set()
    for month in expected_months:
        rows = []
        for item in by_month_in[month]:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise SealIntegrityError("membership key is invalid")
            pair = (str(item[0]), str(item[1]))
            if pair[1] != month:
                raise SealIntegrityError("membership key is outside the requested month")
            if pair in seen:
                raise SealIntegrityError("membership contains a duplicate key")
            seen.add(pair)
            rows.append([pair[0], pair[1]])
        rows.sort(key=lambda item: (item[1], item[0]))
        canonical_months[month] = rows
    n_eligible = len(seen)
    if int(membership.get("n_eligible") or n_eligible) != n_eligible:
        raise SealIntegrityError("membership eligible count does not match the key inventory")
    by_update = {}
    for year, months in schedule.months_by_update:
        keys = [pair for month in months for pair in canonical_months[month]]
        by_update[str(year)] = keys
    stored_by_update = membership.get("by_update")
    if stored_by_update is not None:
        for year, keys in by_update.items():
            observed = stored_by_update.get(year) or stored_by_update.get(int(year))
            if observed is None:
                raise SealIntegrityError("membership update inventory is incomplete")
            observed_keys = sorted(
                ([str(item[0]), str(item[1])] for item in observed),
                key=lambda item: (item[1], item[0]),
            )
            if observed_keys != keys:
                raise SealIntegrityError("membership update keys do not match monthly membership")
    source_launches = {}
    raw_launches = membership.get("source_launches")
    if raw_launches is not None:
        for month in expected_months:
            if month not in raw_launches:
                raise SealIntegrityError("membership source launch is missing")
            source_launches[month] = int(raw_launches[month])
    payload = {
        "n_eligible": n_eligible,
        "n_unique_scoring_months": len(expected_months),
        "months": expected_months,
        "by_month": canonical_months,
        "by_update": by_update,
    }
    if source_launches:
        payload["source_launches"] = source_launches
    return payload


def membership_digest(membership: Mapping[str, Any], schedule: SealSchedule) -> str:
    return digest_payload(canonical_membership(membership, schedule))


def _month_keys(membership: Mapping[str, Any], month: str) -> set[tuple[str, str]]:
    return {(str(item[0]), str(item[1])) for item in membership["by_month"][month]}


def _update_n_keys(membership: Mapping[str, Any], schedule: SealSchedule, year: int) -> int:
    return sum(len(membership["by_month"][month]) for month in schedule.months_for(year))


def _safe_unit_file(unit_dir: Path, relative: str) -> Path:
    token = _canonical_relative(relative)
    path = (unit_dir / token).resolve()
    try:
        path.relative_to(unit_dir.resolve())
    except ValueError as exc:
        raise SealIntegrityError("unit artifact path escapes the unit directory") from exc
    return path


def _listed_prediction_files(unit_dir: Path) -> set[str]:
    found: set[str] = set()
    pred_root = unit_dir / "predictions"
    if not pred_root.exists():
        return found
    for path in pred_root.rglob("*"):
        if path.is_file():
            found.add(str(path.relative_to(unit_dir)).replace("\\", "/"))
    return found


def _stream_prediction_file(
    path: Path,
    *,
    fields: tuple[str, ...],
    expected_keys: set[tuple[str, str]],
    month: str,
    variant: str,
    candidate_id: str,
    base_ref: str,
    mapping_ref: str,
) -> int:
    observed: set[tuple[str, str]] = set()
    n_rows = 0
    try:
        rows = iter_csv_gz(path, fields)
        for row in rows:
            n_rows += 1
            pair = (str(row.get("loan_identifier") or ""), str(row.get("decision_month") or ""))
            if pair[1] != month:
                raise SealIntegrityError("saved prediction month does not match the file scope")
            if pair in observed:
                raise SealIntegrityError("saved predictions contain a duplicate scoring key")
            observed.add(pair)
            if str(row.get("mapping_variant") or "") != variant:
                raise SealIntegrityError("saved prediction variant does not match the file scope")
            if str(row.get("calibration_scenario") or "") != PRIMARY_CALIBRATION_SCENARIO:
                raise SealIntegrityError("saved prediction scenario does not match the primary staging scenario")
            if str(row.get("candidate_id") or "") != candidate_id:
                raise SealIntegrityError("saved prediction candidate does not match the unit")
            if str(row.get("base_ref") or "") != base_ref:
                raise SealIntegrityError("saved prediction base reference does not match the unit")
            observed_mapping = str(row.get("mapping_ref") or "")
            if observed_mapping != mapping_ref:
                raise SealIntegrityError("saved prediction mapping reference does not match the unit")
            try:
                margin = float(row.get("raw_margin"))
            except (TypeError, ValueError) as exc:
                raise SealIntegrityError("saved margin is not finite") from exc
            if not math.isfinite(margin):
                raise SealIntegrityError("saved margin is not finite")
            try:
                require_m24_probability(float(row.get("predicted_probability")))
            except Exception as exc:  # noqa: BLE001
                raise SealIntegrityError("saved probability is outside the safeguarded domain") from exc
            if variant == "raw" and str(row.get("safeguard_version") or "") != SAFEGUARD_VERSION:
                raise SealIntegrityError("raw prediction safeguard version mismatch")
    except M02IOError as exc:
        raise SealIntegrityError("saved prediction schema mismatch") from exc
    if observed != expected_keys or n_rows != len(expected_keys):
        raise SealIntegrityError("saved prediction keys do not match independent scoring membership")
    return n_rows


def _variant_coverage(
    *,
    expected: int,
    persisted: int,
    success: bool,
    absence_reason: str | None,
) -> dict[str, Any]:
    if success:
        if persisted != expected:
            raise SealIntegrityError("complete variant coverage does not match expected membership")
        return {
            "expected": expected,
            "persisted": persisted,
            "absent": 0,
            "absence_reason": None,
            "available": True,
        }
    if persisted != 0:
        raise SealIntegrityError("failed variant retained unexpected prediction rows")
    return {
        "expected": expected,
        "persisted": 0,
        "absent": expected,
        "absence_reason": absence_reason,
        "available": False,
    }


def _inspect_unit(
    *,
    out_dir: Path,
    schedule: SealSchedule,
    membership: Mapping[str, Any],
    alias: str,
    year: int,
) -> dict[str, Any]:
    candidate = schedule.candidate(alias)
    unit_dir = _unit_dir(out_dir, alias, year)
    unit_path = unit_dir / "unit.json"
    if not unit_path.is_file():
        raise SealIntegrityError("expected unit is missing")
    unit_bytes_digest = sha256_file(unit_path)
    unit = _read_json(unit_path, "unit record")
    if str(unit.get("alias") or "") != alias or int(unit.get("update_year") or 0) != year:
        raise SealIntegrityError("unit identity does not match its directory scope")
    if str(unit.get("candidate_id") or "") != candidate.candidate_id:
        raise SealIntegrityError("unit candidate identity does not match the schedule")
    if str(unit.get("family") or "") != candidate.family or str(unit.get("specification") or "") != candidate.specification:
        raise SealIntegrityError("unit specification does not match the schedule")
    if schedule.production:
        if str(unit.get("executor_version") or "") != "m2.6-benchmark-executor-v1":
            raise SealIntegrityError("unit executor version is not the corrected path")
        if str(unit.get("mapping_settings_version") or "") != "m2.6-calibration-mapping-v1":
            raise SealIntegrityError("unit mapping settings are not the corrected version")
    expected_months = schedule.months_for(year)
    recorded_months = tuple(str(month) for month in (unit.get("scoring_months") or []))
    if recorded_months != expected_months:
        raise SealIntegrityError("unit scoring months do not match the calendar schedule")
    files_in = dict(unit.get("files") or {})
    files: dict[str, str] = {}
    for relative, digest in files_in.items():
        token = _canonical_relative(str(relative))
        expected_digest = _require_digest(digest, "unit artifact digest")
        path = _safe_unit_file(unit_dir, token)
        if not path.is_file():
            raise SealIntegrityError("listed unit artifact is missing")
        observed = sha256_file(path)
        if observed != expected_digest:
            raise SealIntegrityError("listed unit artifact digest mismatch")
        files[token] = observed
    listed_predictions = {name for name in files if name.startswith("predictions/")}
    observed_predictions = _listed_prediction_files(unit_dir)
    if observed_predictions != listed_predictions:
        raise SealIntegrityError("unit contains unexpected or unlisted prediction files")

    base_success = bool(unit.get("base_success"))
    primary_success = bool(unit.get("primary_success"))
    intercept_success = bool(unit.get("intercept_success"))
    status = str(unit.get("status") or "")
    expected_rows = _update_n_keys(membership, schedule, year)
    persisted = {variant: 0 for variant in MAPPING_VARIANTS}

    if not base_success:
        if status != "statistical_failure":
            raise SealIntegrityError("base-fit failure status is not recorded")
        if primary_success or intercept_success:
            raise SealIntegrityError("failed base unit cannot declare mapping success")
        if "failure.json" not in files:
            raise SealIntegrityError("base-fit failure record is missing")
        if listed_predictions:
            raise SealIntegrityError("failed base unit contains prediction files")
        coverage = {
            "raw": _variant_coverage(
                expected=expected_rows, persisted=0, success=False, absence_reason=ABSENCE_BASE_FAILURE
            ),
            "intercept_only": _variant_coverage(
                expected=expected_rows, persisted=0, success=False, absence_reason=ABSENCE_BASE_FAILURE
            ),
            "primary_logistic": _variant_coverage(
                expected=expected_rows, persisted=0, success=False, absence_reason=ABSENCE_BASE_FAILURE
            ),
        }
        return {
            "alias": alias,
            "candidate_id": candidate.candidate_id,
            "family": candidate.family,
            "specification": candidate.specification,
            "update_year": year,
            "status": status,
            "base_success": False,
            "primary_success": False,
            "intercept_success": False,
            "complete_primary": False,
            "failure_stage": unit.get("failure_stage"),
            "reason": unit.get("reason"),
            "unit_json_sha256": unit_bytes_digest,
            "files": {key: files[key] for key in sorted(files)},
            "base_token": None,
            "preprocessing_token": None,
            "fit_token": None,
            "coverage": coverage,
        }

    required_meta = ("fitted.pkl", "fitted.json", "mappings.json", "diagnostics.json", "calibration_margins.csv.gz")
    for name in required_meta:
        if name not in files:
            raise SealIntegrityError("successful base unit is missing a required artifact")
    fitted_meta = _read_json(unit_dir / "fitted.json", "fitted sidecar")
    if str(fitted_meta.get("candidate_id") or "") != candidate.candidate_id:
        raise SealIntegrityError("fitted sidecar candidate does not match the unit")
    if int(fitted_meta.get("update_year") or 0) != year:
        raise SealIntegrityError("fitted sidecar update does not match the unit")
    if str(fitted_meta.get("alias") or alias) != alias:
        raise SealIntegrityError("fitted sidecar alias does not match the unit")
    if str(fitted_meta.get("family") or candidate.family) != candidate.family:
        raise SealIntegrityError("fitted sidecar family does not match the schedule")
    if str(fitted_meta.get("specification") or candidate.specification) != candidate.specification:
        raise SealIntegrityError("fitted sidecar specification does not match the schedule")
    sidecar_base = str(fitted_meta.get("base_token") or "")
    if sidecar_base and sidecar_base != str(unit.get("base_token") or ""):
        raise SealIntegrityError("fitted sidecar base reference does not match the unit")
    mappings = _read_json(unit_dir / "mappings.json", "unit mappings")
    intercept_map = dict(mappings.get("intercept_only") or {})
    primary_map = dict(mappings.get(PRIMARY_MAPPING_VARIANT) or {})
    if bool(intercept_map.get("success")) != intercept_success:
        raise SealIntegrityError("intercept success does not match the mapping record")
    if bool(primary_map.get("success")) != primary_success:
        raise SealIntegrityError("primary success does not match the mapping record")
    if str(intercept_map.get("calibration_scenario") or PRIMARY_CALIBRATION_SCENARIO) != PRIMARY_CALIBRATION_SCENARIO:
        raise SealIntegrityError("intercept mapping scenario mismatch")
    if str(primary_map.get("calibration_scenario") or PRIMARY_CALIBRATION_SCENARIO) != PRIMARY_CALIBRATION_SCENARIO:
        raise SealIntegrityError("primary mapping scenario mismatch")
    base_token = str(unit.get("base_token") or "")
    if not base_token:
        raise SealIntegrityError("successful base unit is missing a base reference")
    intercept_ref = "" if not intercept_success else str(intercept_map.get("mapping_ref") or "")
    primary_ref = "" if not primary_success else str(primary_map.get("mapping_ref") or "")
    if intercept_success and not intercept_ref:
        raise SealIntegrityError("successful intercept mapping is missing a mapping reference")
    if primary_success and not primary_ref:
        raise SealIntegrityError("successful primary mapping is missing a mapping reference")

    month_records = {str(row.get("month")): row for row in (unit.get("months") or [])}
    if set(month_records) != set(expected_months):
        raise SealIntegrityError("unit month inventory does not match the calendar schedule")

    for month in expected_months:
        expected_keys = _month_keys(membership, month)
        record = month_records[month]
        if int(record.get("n_keys") or -1) != len(expected_keys):
            raise SealIntegrityError("unit month key count does not match membership")
        variants = dict(record.get("variants") or {})
        if bool(variants.get("raw")) is not True:
            raise SealIntegrityError("successful base unit must declare raw coverage")
        if bool(variants.get("intercept_only")) != intercept_success:
            raise SealIntegrityError("unit diagnostic availability does not match intercept success")
        if bool(variants.get("primary_logistic")) != primary_success:
            raise SealIntegrityError("unit primary availability does not match primary success")
        raw_rel = f"predictions/{month}/raw.csv.gz"
        if raw_rel not in files:
            raise SealIntegrityError("successful base unit is missing raw predictions")
        persisted["raw"] += _stream_prediction_file(
            unit_dir / raw_rel,
            fields=RAW_SIDE_FIELDS,
            expected_keys=expected_keys,
            month=month,
            variant="raw",
            candidate_id=candidate.candidate_id,
            base_ref=base_token,
            mapping_ref="",
        )
        intercept_rel = f"predictions/{month}/intercept_only.csv.gz"
        if intercept_success:
            if intercept_rel not in files:
                raise SealIntegrityError("successful diagnostic variant is missing predictions")
            persisted["intercept_only"] += _stream_prediction_file(
                unit_dir / intercept_rel,
                fields=PREDICTION_FIELDS,
                expected_keys=expected_keys,
                month=month,
                variant="intercept_only",
                candidate_id=candidate.candidate_id,
                base_ref=base_token,
                mapping_ref=intercept_ref,
            )
        elif intercept_rel in files or (unit_dir / intercept_rel).exists():
            raise SealIntegrityError("failed diagnostic variant retained prediction files")
        primary_rel = f"predictions/{month}/{PRIMARY_MAPPING_VARIANT}.csv.gz"
        if primary_success:
            if primary_rel not in files:
                raise SealIntegrityError("successful primary variant is missing predictions")
            persisted[PRIMARY_MAPPING_VARIANT] += _stream_prediction_file(
                unit_dir / primary_rel,
                fields=PREDICTION_FIELDS,
                expected_keys=expected_keys,
                month=month,
                variant=PRIMARY_MAPPING_VARIANT,
                candidate_id=candidate.candidate_id,
                base_ref=base_token,
                mapping_ref=primary_ref,
            )
        elif primary_rel in files or (unit_dir / primary_rel).exists():
            raise SealIntegrityError("failed primary variant retained prediction files")

    if primary_success and status != "complete":
        raise SealIntegrityError("successful primary unit is not marked complete")
    if not primary_success and status != "statistical_failure":
        raise SealIntegrityError("failed primary unit is not marked as a statistical failure")

    coverage = {
        "raw": _variant_coverage(expected=expected_rows, persisted=persisted["raw"], success=True, absence_reason=None),
        "intercept_only": _variant_coverage(
            expected=expected_rows,
            persisted=persisted["intercept_only"],
            success=intercept_success,
            absence_reason=None if intercept_success else ABSENCE_DIAGNOSTIC_FAILURE,
        ),
        "primary_logistic": _variant_coverage(
            expected=expected_rows,
            persisted=persisted[PRIMARY_MAPPING_VARIANT],
            success=primary_success,
            absence_reason=None if primary_success else ABSENCE_PRIMARY_FAILURE,
        ),
    }
    return {
        "alias": alias,
        "candidate_id": candidate.candidate_id,
        "family": candidate.family,
        "specification": candidate.specification,
        "update_year": year,
        "status": status,
        "base_success": True,
        "primary_success": primary_success,
        "intercept_success": intercept_success,
        "complete_primary": primary_success,
        "failure_stage": unit.get("failure_stage"),
        "reason": None if primary_success else unit.get("reason"),
        "diagnostic_failure": None if intercept_success else unit.get("diagnostic_failure") or intercept_map.get("reason"),
        "unit_json_sha256": unit_bytes_digest,
        "files": {key: files[key] for key in sorted(files)},
        "base_token": base_token,
        "preprocessing_token": unit.get("preprocessing_token"),
        "fit_token": unit.get("fit_token"),
        "coverage": coverage,
    }


def _discover_units(out_dir: Path) -> set[tuple[str, int]]:
    found: set[tuple[str, int]] = set()
    root = out_dir / "units"
    if not root.is_dir():
        return found
    for alias_dir in root.iterdir():
        if not alias_dir.is_dir():
            continue
        for year_dir in alias_dir.iterdir():
            if year_dir.is_dir() and (year_dir / "unit.json").is_file():
                try:
                    year = int(year_dir.name)
                except ValueError as exc:
                    raise SealIntegrityError("unit directory year is invalid") from exc
                found.add((alias_dir.name, year))
    return found


def _candidate_eligibility(units: Sequence[Mapping[str, Any]], schedule: SealSchedule) -> list[dict[str, Any]]:
    by_alias: dict[str, list[Mapping[str, Any]]] = {candidate.alias: [] for candidate in schedule.candidates}
    for unit in units:
        by_alias[str(unit["alias"])].append(unit)
    rows = []
    for candidate in schedule.candidates:
        items = by_alias[candidate.alias]
        complete_primary = all(bool(item["complete_primary"]) for item in items) and len(items) == len(schedule.updates)
        rows.append(
            {
                "alias": candidate.alias,
                "complete_primary": complete_primary,
                "diagnostic_intercept_available": all(bool(item["intercept_success"]) for item in items),
                "raw_available": all(bool(item["base_success"]) for item in items),
                "n_updates": len(items),
            }
        )
    return rows


def build_seal_payload(
    *,
    out_dir: Path,
    schedule: SealSchedule,
    membership: Mapping[str, Any],
    source_root: Path,
    expected_manifest_digest: str,
) -> dict[str, Any]:
    if schedule.production and schedule.manifest_digest != expected_manifest_digest:
        raise SealIntegrityError("schedule manifest digest mismatch")
    if expected_manifest_digest != schedule.manifest_digest:
        raise SealIntegrityError("expected manifest digest does not match the schedule")
    canonical = canonical_membership(membership, schedule)
    stored_path = out_dir / MEMBERSHIP_FILENAME
    if stored_path.is_file():
        stored = canonical_membership(_read_json(stored_path, "stored membership"), schedule)
        if stored != canonical:
            raise SealIntegrityError("stored membership does not match the independent membership")
    expected_units = schedule.expected_units()
    discovered = _discover_units(out_dir)
    if discovered != set(expected_units):
        missing = set(expected_units) - discovered
        extra = discovered - set(expected_units)
        if missing:
            raise SealIntegrityError("schedule contains an unfinished or missing candidate-update")
        if extra:
            raise SealIntegrityError("schedule contains an unexpected candidate-update")
    inspected = [
        _inspect_unit(
            out_dir=out_dir,
            schedule=schedule,
            membership=canonical,
            alias=alias,
            year=year,
        )
        for alias, year in expected_units
    ]
    counts_by_variant = {variant: 0 for variant in MAPPING_VARIANTS}
    absent_by_variant = {variant: 0 for variant in MAPPING_VARIANTS}
    expected_by_variant = {variant: 0 for variant in MAPPING_VARIANTS}
    for unit in inspected:
        for variant in MAPPING_VARIANTS:
            coverage = unit["coverage"][variant]
            counts_by_variant[variant] += int(coverage["persisted"])
            absent_by_variant[variant] += int(coverage["absent"])
            expected_by_variant[variant] += int(coverage["expected"])
    eligibility = _candidate_eligibility(inspected, schedule)
    payload = {
        "seal_version": SEAL_VERSION,
        "run_id": schedule.run_id,
        "manifest_digest": schedule.manifest_digest,
        "source_fingerprints": source_fingerprints(source_root),
        "membership_digest": digest_payload(canonical),
        "lineage_digest": lineage_digest(schedule),
        "lineage": dict(schedule.lineage),
        "n_eligible": canonical["n_eligible"],
        "n_units": len(inspected),
        "expected_units": [{"alias": alias, "update_year": year} for alias, year in expected_units],
        "units": inspected,
        "candidate_eligibility": eligibility,
        "counts": {
            "expected_by_variant": expected_by_variant,
            "persisted_by_variant": counts_by_variant,
            "absent_by_variant": absent_by_variant,
            "n_logical_predictions": sum(counts_by_variant.values()),
            "n_complete_primary_candidates": sum(1 for row in eligibility if row["complete_primary"]),
            "n_primary_failures": sum(1 for unit in inspected if not unit["primary_success"]),
            "n_diagnostic_failures": sum(
                1 for unit in inspected if unit["base_success"] and not unit["intercept_success"]
            ),
        },
        "assessment_authorized": False,
        "historical_seal_filename": HISTORICAL_SEAL_FILENAME,
        "integration_notes": INTEGRATION_NOTES,
    }
    payload["digest"] = digest_payload({key: value for key, value in payload.items() if key != "digest"})
    return payload


def write_prediction_seal(
    *,
    out_dir: Path,
    schedule: SealSchedule,
    membership: Mapping[str, Any],
    source_root: Path,
    expected_manifest_digest: str,
) -> dict[str, Any]:
    path = out_dir / SEAL_FILENAME
    sidecar = out_dir / "predictions_seal_v1.sha256"
    if path.exists() or sidecar.exists():
        raise SealError("prediction seal already exists")
    if (out_dir / HISTORICAL_SEAL_FILENAME).exists() and schedule.production:
        raise SealIntegrityError("historical seal is present; a new seal requires a new run directory")
    payload = build_seal_payload(
        out_dir=out_dir,
        schedule=schedule,
        membership=membership,
        source_root=source_root,
        expected_manifest_digest=expected_manifest_digest,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    sidecar_tmp = sidecar.with_name(sidecar.name + ".tmp")
    sidecar_tmp.write_text(payload["digest"] + "\n")
    os.replace(sidecar_tmp, sidecar)
    return payload


def _verified_from_payload(payload: Mapping[str, Any], seal_path: Path) -> VerifiedSeal:
    units = []
    for item in payload.get("units") or []:
        files = tuple(sorted((str(name), str(digest)) for name, digest in dict(item.get("files") or {}).items()))
        units.append(
            VerifiedUnit(
                alias=str(item["alias"]),
                update_year=int(item["update_year"]),
                unit_json_sha256=str(item["unit_json_sha256"]),
                files=files,
                base_token=None if item.get("base_token") in {None, ""} else str(item.get("base_token")),
                primary_success=bool(item.get("primary_success")),
                intercept_success=bool(item.get("intercept_success")),
                base_success=bool(item.get("base_success")),
            )
        )
    return VerifiedSeal(
        digest=str(payload["digest"]),
        run_id=str(payload["run_id"]),
        manifest_digest=str(payload["manifest_digest"]),
        membership_digest=str(payload["membership_digest"]),
        seal_path=seal_path,
        units=tuple(units),
        counts=dict(payload.get("counts") or {}),
    )


def verify_seal_for_assessment(
    *,
    out_dir: Path,
    schedule: SealSchedule,
    membership: Mapping[str, Any],
    source_root: Path,
    expected_manifest_digest: str,
    expected_seal_digest: str,
    resume: bool = False,
) -> VerifiedSeal:
    """Recompute the seal and fail closed before any outcome join.

    ``expected_seal_digest`` must come from the completed staging phase, not from
    a sidecar written beside the seal. ``resume`` still requires that independent
    digest. Local timestamps are not used.
    """
    expected = _require_digest(expected_seal_digest, "expected seal digest")
    seal_path = out_dir / SEAL_FILENAME
    if not seal_path.is_file():
        raise SealIntegrityError("assessment requires a completed versioned prediction seal")
    recorded = _read_json(seal_path, "versioned prediction seal")
    if recorded.get("seal_version") != SEAL_VERSION:
        raise SealIntegrityError("prediction seal version mismatch")
    if recorded.get("assessment_authorized") is True:
        raise SealIntegrityError("seal boolean cannot authorize assessment")
    recomputed = build_seal_payload(
        out_dir=out_dir,
        schedule=schedule,
        membership=membership,
        source_root=source_root,
        expected_manifest_digest=expected_manifest_digest,
    )
    recorded_digest = digest_payload({key: value for key, value in recorded.items() if key != "digest"})
    if recorded.get("digest") != recorded_digest:
        raise SealIntegrityError("recorded seal digest does not match the seal body")
    if recomputed["digest"] != expected or recorded_digest != expected or recorded.get("digest") != expected:
        raise SealIntegrityError("recomputed seal digest does not match the expected staging digest")
    if recorded.get("membership_digest") != recomputed["membership_digest"]:
        raise SealIntegrityError("sealed membership digest mismatch")
    if recorded.get("lineage_digest") != recomputed["lineage_digest"]:
        raise SealIntegrityError("sealed lineage digest mismatch")
    if recorded.get("run_id") != schedule.run_id:
        raise SealIntegrityError("sealed run identity mismatch")
    if resume and expected != recomputed["digest"]:
        raise SealIntegrityError("resume requires an independent expected seal digest")
    return _verified_from_payload(recomputed, seal_path)


def authorize_assessment_join(
    verified: VerifiedSeal,
    join: Callable[[VerifiedSeal], Any],
) -> Any:
    """Call site for later integration. The join runs only after verification."""
    if not isinstance(verified, VerifiedSeal):
        raise SealIntegrityError("assessment join requires a verified seal inventory")
    return join(verified)


def load_schedule_from_manifest_file(
    manifest_path: Path,
    *,
    expected_digest: str,
    run_id: str,
) -> tuple[dict[str, Any], SealSchedule]:
    try:
        manifest = load_frozen_manifest(manifest_path, expected_digest=expected_digest)
    except ManifestIntegrityError as exc:
        raise SealIntegrityError(str(exc)) from exc
    return manifest, schedule_from_validated_manifest(
        manifest, expected_digest=expected_digest, run_id=run_id
    )
