"""Read-only M0.2 preflight. Checks invariants without printing rows."""

from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from credit_risk.feasibility.m02_contract import (
    PINNED_ENTRY_MAX,
    PINNED_ENTRY_MIN,
    PINNED_EXTRACTION_ALLOWANCE_MONTHS,
    PINNED_INDEX_VERSION,
    PINNED_LATEST_FOLLOWUP_MONTH,
    PINNED_N_FOLLOWUP,
    PINNED_N_INDEX,
    PINNED_N_ZERO_HISTORY,
    PINNED_PRETEST_CUTOFF,
)
from credit_risk.feasibility.m02_io import (
    COVERAGE_FIELDS,
    M02IOError,
    accepted_paths,
    iter_csv_gz,
    pin_accepted_run,
    resolve_expected_run_id,
)
from credit_risk.core.months import parse_yyyymm
from credit_risk.core.reader import parse_iso_from_view
from credit_risk.core.schema import ENTRY_INDEX_FIELDS, FOLLOWUP_VIEW_FIELDS, POPULATION_VIEW_FIELDS


def _ignored(root: Path, relative: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(root), "check-ignore", "-q", relative],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def run_preflight(
    root: Path,
    expected_run_id: str | None = None,
    pinned: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(check_id: str, expected: Any, observed: Any, passed: bool) -> None:
        checks.append(
            {
                "id": check_id,
                "expected": expected,
                "observed": observed,
                "passed": passed,
            }
        )

    try:
        expected = resolve_expected_run_id(expected_run_id)
        if pinned is None:
            pinned = pin_accepted_run(root, expected)
        elif pinned.get("run_id") != expected:
            raise M02IOError(
                f"pinned run_id {pinned.get('run_id')} does not match expected {expected}"
            )
        record("pin_run", expected, pinned["run_id"], pinned["run_id"] == expected)
        record(
            "pin_index_version",
            PINNED_INDEX_VERSION,
            pinned["index_version"],
            pinned["index_version"] == PINNED_INDEX_VERSION,
        )
        record("full_run_label", "full", pinned.get("manifest_label"), pinned.get("manifest_label") == "full")
    except M02IOError as exc:
        record("pin_accepted_run", "accepted full run hashes match CURRENT.json", str(exc), False)
        return {"ok": False, "checks": checks, "pinned": None}

    paths = accepted_paths(root, pinned)
    index_keys: dict[str, str] = {}
    n_index = 0
    dup_keys = 0
    min_month = None
    max_month = None
    versions: set[str] = set()
    for row in iter_csv_gz(paths["index"], ENTRY_INDEX_FIELDS):
        n_index += 1
        key = row["loan_identifier"]
        if key in index_keys:
            dup_keys += 1
        index_keys[key] = row["entry_month"]
        month = row["entry_month"]
        min_month = month if min_month is None or month < min_month else min_month
        max_month = month if max_month is None or month > max_month else max_month
        versions.add(row["index_version"])

    record("index_count", PINNED_N_INDEX, n_index, n_index == PINNED_N_INDEX)
    record("index_unique", PINNED_N_INDEX, len(index_keys), len(index_keys) == PINNED_N_INDEX and dup_keys == 0)
    record("index_min_month", PINNED_ENTRY_MIN, min_month, min_month == PINNED_ENTRY_MIN)
    record("index_max_month", PINNED_ENTRY_MAX, max_month, max_month == PINNED_ENTRY_MAX)
    record("index_version_column", [PINNED_INDEX_VERSION], sorted(versions), versions == {PINNED_INDEX_VERSION})

    n_pop = 0
    pop_keys: set[str] = set()
    pop_month_mismatch = 0
    pop_future_zb = 0
    pop_versions: set[str] = set()
    pop_fields_ok = True
    try:
        pop_iter = iter_csv_gz(paths["population"], POPULATION_VIEW_FIELDS)
        for row in pop_iter:
            n_pop += 1
            key = row["loan_identifier"]
            pop_keys.add(key)
            pop_versions.add(row["index_version"])
            if index_keys.get(key) != row["entry_month"]:
                pop_month_mismatch += 1
            zb = row.get("entry_zero_balance_effective_date", "")
            parsed = parse_yyyymm(zb) if zb else None
            entry = parse_iso_from_view(row["entry_month"])
            if parsed is not None and entry is not None and parsed > entry:
                pop_future_zb += 1
    except M02IOError:
        pop_fields_ok = False

    record("population_schema", True, pop_fields_ok, pop_fields_ok)
    record("population_count", PINNED_N_INDEX, n_pop, n_pop == PINNED_N_INDEX)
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
        "population_no_defect_field",
        False,
        "defect_settlement_date" in POPULATION_VIEW_FIELDS,
        "defect_settlement_date" not in POPULATION_VIEW_FIELDS,
    )

    n_cov = 0
    cov_keys: set[str] = set()
    cov_sum = 0
    cov_zero = 0
    cov_counts: dict[str, int] = {}
    cov_month_mismatch = 0
    for row in iter_csv_gz(paths["coverage"], COVERAGE_FIELDS):
        n_cov += 1
        key = row["loan_identifier"]
        cov_keys.add(key)
        n_rows = int(row["n_followup_rows"])
        cov_counts[key] = n_rows
        cov_sum += n_rows
        if n_rows == 0:
            cov_zero += 1
        if index_keys.get(key) != row["entry_month"]:
            cov_month_mismatch += 1

    record("coverage_count", PINNED_N_INDEX, n_cov, n_cov == PINNED_N_INDEX)
    record("coverage_keyset", True, cov_keys == set(index_keys), cov_keys == set(index_keys))
    record("coverage_zero_history", PINNED_N_ZERO_HISTORY, cov_zero, cov_zero == PINNED_N_ZERO_HISTORY)
    record("coverage_month_match", 0, cov_month_mismatch, cov_month_mismatch == 0)

    n_fu = 0
    fu_counts: Counter[str] = Counter()
    min_period = None
    max_period = None
    min_off = None
    max_off = None
    off_out = 0
    offset_mismatch = 0
    unknown_key = 0
    entry_mismatch = 0
    unmasked_future = 0
    fu_versions: set[str] = set()
    schema_ok = True
    try:
        for row in iter_csv_gz(paths["followup"], FOLLOWUP_VIEW_FIELDS):
            n_fu += 1
            key = row["loan_identifier"]
            fu_versions.add(row["index_version"])
            if key not in index_keys:
                unknown_key += 1
                continue
            fu_counts[key] += 1
            if row["entry_month"] != index_keys[key]:
                entry_mismatch += 1
            entry = parse_iso_from_view(row["entry_month"])
            period = parse_iso_from_view(row["period"])
            if entry is None or period is None:
                offset_mismatch += 1
                continue
            off = int(row["months_since_entry"])
            actual = (period.year - entry.year) * 12 + (period.month - entry.month)
            if actual != off:
                offset_mismatch += 1
            min_off = off if min_off is None or off < min_off else min_off
            max_off = off if max_off is None or off > max_off else max_off
            if off < 1 or off > 24:
                off_out += 1
            token = row["period"]
            min_period = token if min_period is None or token < min_period else min_period
            max_period = token if max_period is None or token > max_period else max_period
            zb = row.get("zero_balance_effective_date", "")
            parsed = parse_yyyymm(zb) if zb else None
            if parsed is not None and parsed > period:
                unmasked_future += 1
    except M02IOError:
        schema_ok = False

    record("followup_schema", True, schema_ok, schema_ok)
    record("followup_count", PINNED_N_FOLLOWUP, n_fu, n_fu == PINNED_N_FOLLOWUP)
    record("followup_unknown_keys", 0, unknown_key, unknown_key == 0)
    record("followup_entry_mismatch", 0, entry_mismatch, entry_mismatch == 0)
    record("followup_min_offset", 1, min_off, min_off == 1)
    record("followup_max_offset", 24, max_off, max_off == 24)
    record("followup_offset_outside_1_24", 0, off_out, off_out == 0)
    record("followup_offset_mismatch", 0, offset_mismatch, offset_mismatch == 0)
    record("followup_latest_month", PINNED_LATEST_FOLLOWUP_MONTH, max_period, max_period == PINNED_LATEST_FOLLOWUP_MONTH)
    record("followup_unmasked_future_exit_date", 0, unmasked_future, unmasked_future == 0)
    record(
        "followup_no_defect_field",
        False,
        "defect_settlement_date" in FOLLOWUP_VIEW_FIELDS,
        "defect_settlement_date" not in FOLLOWUP_VIEW_FIELDS,
    )
    record(
        "followup_version",
        [PINNED_INDEX_VERSION],
        sorted(fu_versions),
        fu_versions == {PINNED_INDEX_VERSION},
    )

    hist_mismatch = 0
    for key, n_rows in cov_counts.items():
        if fu_counts.get(key, 0) != n_rows:
            hist_mismatch += 1
    keys_without_fu = sum(1 for key in index_keys if key not in fu_counts)
    record("coverage_matches_histories", 0, hist_mismatch, hist_mismatch == 0)
    record("index_keys_without_followup", PINNED_N_ZERO_HISTORY, keys_without_fu, keys_without_fu == PINNED_N_ZERO_HISTORY)
    record("coverage_sum_equals_followup", n_fu, cov_sum, cov_sum == n_fu)

    record("pretest_cutoff", PINNED_PRETEST_CUTOFF, PINNED_PRETEST_CUTOFF, True)
    record("extraction_allowance_months", PINNED_EXTRACTION_ALLOWANCE_MONTHS, PINNED_EXTRACTION_ALLOWANCE_MONTHS, True)

    ignore_targets = (
        "data/interim/m0/CURRENT.json",
        "artifacts/m0_2/placeholder",
        "internal/reports/m0_2_audit_internal_report.md",
    )
    ignored = {target: _ignored(root, target) for target in ignore_targets}
    record("private_destinations_ignored", True, ignored, all(ignored.values()))

    ok = all(item["passed"] for item in checks)
    return {
        "ok": ok,
        "pinned": {
            "run_id": pinned["run_id"],
            "index_version": pinned["index_version"],
            "accepted_path": pinned["accepted_path"],
            "accepted_dir": pinned.get("accepted_dir"),
            "files": dict(pinned.get("files") or {}),
            "expected_run_id": pinned.get("expected_run_id", pinned["run_id"]),
            "manifest_label": pinned.get("manifest_label"),
        },
        "checks": checks,
        "safe_aggregates": {
            "n_index": n_index,
            "n_population": n_pop,
            "n_followup": n_fu,
            "n_coverage": n_cov,
            "n_zero_history": cov_zero,
            "entry_min": min_month,
            "entry_max": max_month,
            "followup_min_period": min_period,
            "followup_max_period": max_period,
        },
    }
