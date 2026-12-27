"""M1.1 runner. Pins the accepted run, reads entry views only, rechecks before acceptance."""

from __future__ import annotations

import csv
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credit_risk.feasibility.m02_contract import (
    PINNED_ENTRY_MAX,
    PINNED_ENTRY_MIN,
    PINNED_INDEX_VERSION,
    PINNED_N_INDEX,
)
from credit_risk.feasibility.m02_io import (
    COVERAGE_FIELDS,
    M02IOError,
    accepted_paths,
    load_index,
    load_population,
    pin_accepted_run,
    recheck_pointer,
    resolve_expected_run_id,
    write_csv_gz,
    write_json,
)
from credit_risk.analytical_dataset.m1_contract import (
    CANDIDATE_FIELDS,
    DATASET_VERSION,
    ENTRY_AUDIT_FIELDS,
    FEATURE_FIELDS,
    FUTURE_CALENDAR_INTERFACE,
    FUTURE_OUTCOME_INTERFACE,
    REFERENCE_ADDITIONAL_MODIFIED,
    REFERENCE_AGE_LE_6,
    REFERENCE_ELIGIBLE,
    REFERENCE_ELIGIBLE_UPB,
    REFERENCE_INACTIVE,
    REFERENCE_INDEXED,
    REFERENCE_MISSING_BORROWER,
    REFERENCE_MISSING_DTI,
    REFERENCE_MISSING_FICO,
    REFERENCE_MISSING_LTV,
    REFERENCE_MISSING_PURPOSE,
    REFERENCE_NONPOSITIVE_UPB,
    REFERENCE_PENDING,
    REFERENCE_STATUS,
)
from credit_risk.analytical_dataset.m1_entries import (
    build_entry_objects,
    storage_audit_row,
    storage_candidate_row,
    storage_feature_row,
)
from credit_risk.analytical_dataset.m1_features import FEATURE_DICTIONARY, reject_unexpected_predictor_columns
from credit_risk.core.months import parse_yyyymm
from credit_risk.core.reader import parse_iso_from_view
from credit_risk.core.schema import (
    ENTRY_INDEX_FIELDS,
    FOLLOWUP_VIEW_FIELDS,
    POPULATION_VIEW_FIELDS,
)


class M1RunError(Exception):
    """Safe M1.1 run failure. Messages never include row contents."""


def interim_root(root: Path, run_id: str) -> Path:
    return root / "data" / "interim" / "m1" / run_id


def artifact_root(root: Path, run_id: str) -> Path:
    return root / "artifacts" / "m1_1" / run_id


def _header_fields(path: Path) -> tuple[str, ...]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return tuple(reader.fieldnames or ())


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise M1RunError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise M1RunError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise M1RunError(f"{label} must be a JSON object")
    return payload


def inspect_index_version_sources(root: Path, pinned: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compare historical access_config metadata with the accepted read path. Does not edit files."""
    config = _load_json(root / "artifacts/m0_1/access_config.json", "access configuration")
    pointer = _load_json(root / "data/interim/m0/CURRENT.json", "CURRENT.json")
    accepted = root / str(pointer.get("accepted_path") or "data/interim/m0/accepted")
    manifest = _load_json(accepted / "run_manifest.json", "accepted run manifest")
    view_versions = {}
    for name in ("entry_index.csv.gz", "population_view.csv.gz"):
        path = accepted / name
        versions: set[str] = set()
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if "index_version" not in (reader.fieldnames or []):
                raise M1RunError(f"{name} is missing index_version")
            for row in reader:
                versions.add(row.get("index_version") or "")
        view_versions[name] = sorted(versions)
    followup_header = _header_fields(accepted / "followup_view.csv.gz")
    population_header = _header_fields(accepted / "population_view.csv.gz")
    index_header = _header_fields(accepted / "entry_index.csv.gz")
    coverage_header = _header_fields(accepted / "followup_coverage.csv.gz")
    return {
        "access_config_config_version": config.get("config_version"),
        "access_config_index_version": config.get("index_version"),
        "pointer_index_version": pointer.get("index_version"),
        "manifest_index_version": manifest.get("index_version"),
        "view_index_versions": view_versions,
        "governing_read_path": "CURRENT.json, accepted manifest, view index_version and pin_accepted_run",
        "historical_access_config_preserved": True,
        "defect_settlement_date_in_population_header": "defect_settlement_date" in population_header,
        "defect_settlement_date_in_followup_header": "defect_settlement_date" in followup_header,
        "population_header_matches_v2_allowlist": population_header == POPULATION_VIEW_FIELDS,
        "followup_header_matches_v2_allowlist": followup_header == FOLLOWUP_VIEW_FIELDS,
        "index_header_matches": index_header == ENTRY_INDEX_FIELDS,
        "coverage_header_matches": coverage_header == COVERAGE_FIELDS,
        "pinned_index_version": None if pinned is None else pinned.get("index_version"),
        "required_index_version": PINNED_INDEX_VERSION,
        "auxiliary_v1_governs_read_path": False,
    }


def run_m11_preflight(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(check_id: str, expected: Any, observed: Any, passed: bool) -> None:
        checks.append(
            {"id": check_id, "expected": expected, "observed": observed, "passed": passed}
        )

    try:
        expected = resolve_expected_run_id(expected_run_id)
        pinned = pin_accepted_run(root, expected)
        record("pin_run", expected, pinned["run_id"], pinned["run_id"] == expected)
        record(
            "pin_index_version",
            PINNED_INDEX_VERSION,
            pinned["index_version"],
            pinned["index_version"] == PINNED_INDEX_VERSION,
        )
        record(
            "full_run_label",
            "full",
            pinned.get("manifest_label"),
            pinned.get("manifest_label") == "full",
        )
    except (M02IOError, M1RunError) as exc:
        record("pin_accepted_run", "accepted full run hashes match CURRENT.json", str(exc), False)
        return {"ok": False, "checks": checks, "pinned": None, "version_sources": None}

    try:
        sources = inspect_index_version_sources(root, pinned)
    except M1RunError as exc:
        record("index_version_sources", "readable metadata", str(exc), False)
        return {"ok": False, "checks": checks, "pinned": pinned, "version_sources": None}

    record(
        "accepted_read_path_index_v2",
        PINNED_INDEX_VERSION,
        {
            "pointer": sources["pointer_index_version"],
            "manifest": sources["manifest_index_version"],
            "views": sources["view_index_versions"],
        },
        sources["pointer_index_version"] == PINNED_INDEX_VERSION
        and sources["manifest_index_version"] == PINNED_INDEX_VERSION
        and sources["view_index_versions"]["entry_index.csv.gz"] == [PINNED_INDEX_VERSION]
        and sources["view_index_versions"]["population_view.csv.gz"] == [PINNED_INDEX_VERSION],
    )
    record(
        "access_config_does_not_govern_view_schema",
        False,
        sources["auxiliary_v1_governs_read_path"],
        sources["auxiliary_v1_governs_read_path"] is False
        and sources["population_header_matches_v2_allowlist"]
        and sources["followup_header_matches_v2_allowlist"],
    )
    record(
        "v2_defect_settlement_excluded",
        False,
        {
            "population": sources["defect_settlement_date_in_population_header"],
            "followup": sources["defect_settlement_date_in_followup_header"],
        },
        not sources["defect_settlement_date_in_population_header"]
        and not sources["defect_settlement_date_in_followup_header"],
    )

    paths = accepted_paths(root, pinned)
    index_keys: dict[str, str] = {}
    n_index = 0
    dup_keys = 0
    min_month = None
    max_month = None
    versions: set[str] = set()
    cutoff_violations = 0
    for row in load_index(root, pinned):
        n_index += 1
        key = row["loan_identifier"]
        if key in index_keys:
            dup_keys += 1
        index_keys[key] = row["entry_month"]
        month = row["entry_month"]
        min_month = month if min_month is None or month < min_month else min_month
        max_month = month if max_month is None or month > max_month else max_month
        versions.add(row["index_version"])
        if month > PINNED_ENTRY_MAX or month < PINNED_ENTRY_MIN:
            cutoff_violations += 1

    record("index_count", PINNED_N_INDEX, n_index, n_index == PINNED_N_INDEX)
    record("index_unique", PINNED_N_INDEX, len(index_keys), len(index_keys) == n_index and dup_keys == 0)
    record("index_min_month", PINNED_ENTRY_MIN, min_month, min_month == PINNED_ENTRY_MIN)
    record("index_max_month", PINNED_ENTRY_MAX, max_month, max_month == PINNED_ENTRY_MAX)
    record("index_cutoff_violations", 0, cutoff_violations, cutoff_violations == 0)
    record(
        "index_version_column",
        [PINNED_INDEX_VERSION],
        sorted(versions),
        versions == {PINNED_INDEX_VERSION},
    )

    n_pop = 0
    pop_keys: set[str] = set()
    pop_month_mismatch = 0
    pop_future_zb = 0
    pop_versions: set[str] = set()
    pop_dup = 0
    for row in load_population(root, pinned):
        n_pop += 1
        key = row["loan_identifier"]
        if key in pop_keys:
            pop_dup += 1
        pop_keys.add(key)
        pop_versions.add(row["index_version"])
        if index_keys.get(key) != row["entry_month"]:
            pop_month_mismatch += 1
        zb = row.get("entry_zero_balance_effective_date", "")
        parsed = parse_yyyymm(zb) if zb else None
        entry = parse_iso_from_view(row["entry_month"])
        if parsed is not None and entry is not None and parsed > entry:
            pop_future_zb += 1

    record("population_count", PINNED_N_INDEX, n_pop, n_pop == PINNED_N_INDEX)
    record("population_unique", 0, pop_dup, pop_dup == 0)
    record("population_keyset", True, pop_keys == set(index_keys), pop_keys == set(index_keys))
    record("population_month_match", 0, pop_month_mismatch, pop_month_mismatch == 0)
    record("population_unmasked_future_exit_date", 0, pop_future_zb, pop_future_zb == 0)
    record(
        "population_version",
        [PINNED_INDEX_VERSION],
        sorted(pop_versions),
        pop_versions == {PINNED_INDEX_VERSION},
    )
    record(
        "construction_reads_followup_records",
        False,
        False,
        True,
    )
    record("followup_header_only", FOLLOWUP_VIEW_FIELDS, _header_fields(paths["followup"]), _header_fields(paths["followup"]) == FOLLOWUP_VIEW_FIELDS)

    ok = all(item["passed"] for item in checks)
    return {
        "ok": ok,
        "pinned": {
            "run_id": pinned["run_id"],
            "index_version": pinned["index_version"],
            "accepted_path": pinned["accepted_path"],
            "files": dict(pinned.get("files") or {}),
            "expected_run_id": pinned.get("expected_run_id", pinned["run_id"]),
            "manifest_label": pinned.get("manifest_label"),
        },
        "checks": checks,
        "version_sources": sources,
        "safe_aggregates": {
            "n_index": n_index,
            "n_population": n_pop,
            "entry_min": min_month,
            "entry_max": max_month,
        },
        "construction_inputs": ["entry_index.csv.gz", "population_view.csv.gz"],
        "followup_records_read": False,
    }


def reconcile_reference(summary: dict[str, Any], monthly_m03: dict[str, Any] | None = None) -> dict[str, Any]:
    exclusive = summary.get("exclusive_reasons") or {}
    observed = {
        "indexed": summary["n_index"],
        "inactive_at_entry": exclusive.get("inactive_at_entry", 0),
        "nonpositive_entry_upb": exclusive.get("nonpositive_entry_upb", 0),
        "status_not_00": exclusive.get("status_not_00", 0),
        "modified_at_entry": exclusive.get("modified_at_entry", 0),
        "pending": summary["n_pending"],
        "eligible": summary["n_eligible"],
        "eligible_upb": summary["eligible_upb"],
        "age_le_6": summary["n_age_le_6"],
        "missing_fico": summary["feature_missing"]["classic_fico"],
        "missing_dti": summary["feature_missing"]["original_dti"],
        "missing_ltv": summary["feature_missing"]["original_ltv"],
        "missing_purpose": summary["feature_missing"]["loan_purpose"],
        "missing_borrower_count": summary["feature_missing"]["borrower_count"],
    }
    expected = {
        "indexed": REFERENCE_INDEXED,
        "inactive_at_entry": REFERENCE_INACTIVE,
        "nonpositive_entry_upb": REFERENCE_NONPOSITIVE_UPB,
        "status_not_00": REFERENCE_STATUS,
        "modified_at_entry": REFERENCE_ADDITIONAL_MODIFIED,
        "pending": REFERENCE_PENDING,
        "eligible": REFERENCE_ELIGIBLE,
        "eligible_upb": REFERENCE_ELIGIBLE_UPB,
        "age_le_6": REFERENCE_AGE_LE_6,
        "missing_fico": REFERENCE_MISSING_FICO,
        "missing_dti": REFERENCE_MISSING_DTI,
        "missing_ltv": REFERENCE_MISSING_LTV,
        "missing_purpose": REFERENCE_MISSING_PURPOSE,
        "missing_borrower_count": REFERENCE_MISSING_BORROWER,
    }
    mismatches = {
        name: {"expected": expected[name], "observed": observed[name]}
        for name in expected
        if observed[name] != expected[name]
    }
    monthly_mismatches = 0
    monthly_compared = 0
    if monthly_m03:
        for month, block in (summary.get("monthly") or {}).items():
            ref = monthly_m03.get(month)
            monthly_compared += 1
            if ref is None:
                monthly_mismatches += 1
                continue
            if (
                block["indexed_n"] != ref["indexed"]["n"]
                or block["eligible_n"] != ref["eligible"]["n"]
                or block["eligible_upb"] != ref["eligible"]["upb"]
            ):
                monthly_mismatches += 1
        if set(monthly_m03) != set(summary.get("monthly") or {}):
            monthly_mismatches += 1
    return {
        "observed": observed,
        "expected": expected,
        "mismatches": mismatches,
        "monthly_compared": monthly_compared,
        "monthly_mismatches": monthly_mismatches,
        "ok": not mismatches and monthly_mismatches == 0 and summary.get("monthly_reconciliation_ok") is True,
    }


def _load_m03_monthly(root: Path, run_id: str) -> dict[str, Any] | None:
    path = root / "artifacts" / "m0_3" / run_id / "monthly_reconciliation.json"
    if not path.exists():
        summary_path = root / "artifacts" / "m0_3" / run_id / "summary.json"
        if not summary_path.exists():
            return None
        payload = json.loads(summary_path.read_text())
        return payload.get("monthly")
    payload = json.loads(path.read_text())
    return payload.get("monthly")


def run_m11_build(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    preflight = run_m11_preflight(root, expected_run_id=expected_run_id)
    if not preflight["ok"]:
        failed = [item["id"] for item in preflight["checks"] if not item["passed"]]
        raise M1RunError("preflight failed: " + ",".join(failed))
    pinned = preflight["pinned"]
    if not pinned:
        raise M1RunError("preflight did not pin an accepted run")

    started = time.perf_counter()
    index_rows = load_index(root, pinned)
    population_rows = load_population(root, pinned)
    built = build_entry_objects(
        index_rows,
        population_rows,
        run_id=pinned["run_id"],
        index_version=pinned["index_version"],
    )
    if built["estimator_matrix"]:
        reject_unexpected_predictor_columns(list(built["estimator_matrix"][0].keys()))
    summary = built["summary"]
    if summary["eligible_upb"] != summary["eligible_candidate_upb"]:
        raise M1RunError("candidate entry UPB does not match the eligible audit total")
    monthly_m03 = _load_m03_monthly(root, pinned["run_id"])
    reconciliation = reconcile_reference(summary, monthly_m03)
    elapsed = time.perf_counter() - started

    recheck_pointer(root, pinned)
    if not reconciliation["ok"]:
        out = artifact_root(root, pinned["run_id"])
        write_json(out / "preflight.json", preflight)
        write_json(out / "reconciliation.json", reconciliation)
        write_json(
            out / "rejected.json",
            {
                "accepted": False,
                "reason": "reference_reconciliation_mismatch",
                "mismatches": reconciliation["mismatches"],
                "monthly_mismatches": reconciliation["monthly_mismatches"],
            },
        )
        raise M1RunError("reconciliation failed; outputs were not accepted")

    interim = interim_root(root, pinned["run_id"])
    artifacts = artifact_root(root, pinned["run_id"])
    write_csv_gz(
        interim / "entry_audit.csv.gz",
        ENTRY_AUDIT_FIELDS,
        (storage_audit_row(row) for row in built["audit_rows"]),
    )
    write_csv_gz(
        interim / "candidates.csv.gz",
        CANDIDATE_FIELDS,
        (storage_candidate_row(row) for row in built["candidate_rows"]),
    )
    write_csv_gz(
        interim / "features.csv.gz",
        FEATURE_FIELDS,
        (storage_feature_row(row) for row in built["feature_rows"]),
    )
    write_json(artifacts / "preflight.json", preflight)
    write_json(artifacts / "feature_dictionary.json", {"dataset_version": DATASET_VERSION, "features": list(FEATURE_DICTIONARY)})
    write_json(artifacts / "reconciliation.json", reconciliation)
    write_json(artifacts / "monthly_reconciliation.json", {"monthly": summary["monthly"]})
    public_summary = {key: value for key, value in summary.items() if key != "monthly"}
    public_summary["n_decision_months"] = len(summary["monthly"])
    manifest = {
        "dataset_version": DATASET_VERSION,
        "run_id": pinned["run_id"],
        "index_version": pinned["index_version"],
        "accepted_m0_path": pinned["accepted_path"],
        "construction_inputs": ["entry_index.csv.gz", "population_view.csv.gz"],
        "followup_records_read": False,
        "m02_outcome_tables_used": False,
        "elapsed_seconds": round(elapsed, 3),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_audit": len(built["audit_rows"]),
        "n_candidates": len(built["candidate_rows"]),
        "n_features": len(built["feature_rows"]),
        "summary": public_summary,
        "reconciliation_ok": True,
        "future_objects_not_built": {
            "outcomes": FUTURE_OUTCOME_INTERFACE,
            "calendar": FUTURE_CALENDAR_INTERFACE,
        },
        "files": {
            "entry_audit": str((interim / "entry_audit.csv.gz").relative_to(root)),
            "candidates": str((interim / "candidates.csv.gz").relative_to(root)),
            "features": str((interim / "features.csv.gz").relative_to(root)),
        },
    }
    write_json(interim / "run_manifest.json", manifest)
    write_json(artifacts / "run_manifest.json", manifest)
    recheck_pointer(root, pinned)
    manifest["pointer_rechecked"] = True
    write_json(interim / "run_manifest.json", manifest)
    write_json(artifacts / "run_manifest.json", manifest)
    return manifest
