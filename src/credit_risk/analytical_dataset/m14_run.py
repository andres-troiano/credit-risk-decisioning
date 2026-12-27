"""M1.4 runner. Pins accepted artifacts, reconciles through M1.3 requests, writes aggregates."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credit_risk.feasibility.m02_io import iter_csv_gz, write_json
from credit_risk.feasibility.m03_metrics import money_str, parse_money
from credit_risk.analytical_dataset.m1_contract import ENTRY_AUDIT_FIELDS
from credit_risk.analytical_dataset.m12_contract import OUTCOME_FIELDS
from credit_risk.analytical_dataset.m13_access import (
    CalibrationSensitivityRequest,
    MonthlyScoringRequest,
    PrimaryCalibrationRequest,
    TemporalAccess,
    TemporalAccessError,
    TrainingRequest,
)
from credit_risk.analytical_dataset.m13_contract import (
    CANDIDATE_TABLE_FIELDS,
    FEATURE_TABLE_FIELDS,
    PREDICTOR_FIELDS,
)
from credit_risk.analytical_dataset.m13_run import run_m13_preflight
from credit_risk.analytical_dataset.m14_contract import (
    N_DECISION_MONTHS,
    N_LAUNCH_MONTH_PAIRS,
    N_SCORING_MONTHS,
    N_SHARED_LAUNCH_MONTHS,
    PROFILE_VERSION,
    RECONCILIATION_VERSION,
    REFERENCE_2008_CAL_RESOLVED,
    REFERENCE_2018_CAL_RESOLVED,
    REFERENCE_2018_TRAIN_E,
    REFERENCE_2018_TRAIN_ELIGIBLE,
    REFERENCE_2018_TRAIN_N,
    REFERENCE_2018_TRAIN_RESOLVED,
    REFERENCE_2018_TRAIN_U,
    REFERENCE_AGE_LE_6,
    REFERENCE_E,
    REFERENCE_E_UPB,
    REFERENCE_EARLY_N,
    REFERENCE_EARLY_N_UPB,
    REFERENCE_ELIGIBLE,
    REFERENCE_ELIGIBLE_UPB,
    REFERENCE_EXCLUDED,
    REFERENCE_INDEXED,
    REFERENCE_M03_VOLUNTARY_N,
    REFERENCE_M03_VOLUNTARY_N_UPB,
    REFERENCE_MISSING_BORROWER,
    REFERENCE_MISSING_DTI,
    REFERENCE_MISSING_FICO,
    REFERENCE_MISSING_LTV,
    REFERENCE_MISSING_PURPOSE,
    REFERENCE_MONTH24_N,
    REFERENCE_MONTH24_N_UPB,
    REFERENCE_N,
    REFERENCE_N_UPB,
    REFERENCE_PENDING,
    REFERENCE_SCORING_E,
    REFERENCE_SCORING_ELIGIBLE,
    REFERENCE_SCORING_N,
    REFERENCE_SCORING_U,
    REFERENCE_U,
    REFERENCE_U_COLLISIONS,
    REFERENCE_U_MISSING_MONTHS,
    REFERENCE_U_OTHER_EXITS,
    REFERENCE_U_UPB,
    REQUIRED_ACCESS_VERSION,
    REQUIRED_CALENDAR_VERSION,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
    SOURCE_UNITS,
)
from credit_risk.analytical_dataset.m14_dates import (
    independent_decision_months,
    independent_development_scoring_months,
    independent_launch_month_pairs,
    independent_shared_months,
    independent_update_windows,
)
from credit_risk.analytical_dataset.m14_reconcile import (
    ReconciliationError,
    batch_keyset,
    compare_fitting_batch,
    index_tables,
    monthly_identity,
    profile_population,
    public_bucket,
    rolling_calibration_union,
    summarize_keys,
    verified_exit_counts,
    window_membership,
    window_month_diagnostics,
)


class M14RunError(Exception):
    """Safe M1.4 failure. Messages never include row contents."""


def artifact_root(root: Path, run_id: str) -> Path:
    return root / "artifacts" / "m1_4" / run_id


def interim_root(root: Path, run_id: str) -> Path:
    return root / "data" / "interim" / "m1" / run_id


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    return payload if isinstance(payload, dict) else None


def run_m14_preflight(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    m13 = run_m13_preflight(root, expected_run_id=expected_run_id)
    checks = list(m13.get("checks") or [])

    def record(check_id: str, expected: Any, observed: Any, passed: bool) -> None:
        checks.append({"id": check_id, "expected": expected, "observed": observed, "passed": passed})

    record("m13_preflight", True, m13.get("ok"), m13.get("ok") is True)
    record("access_version", REQUIRED_ACCESS_VERSION, m13.get("access_version"), m13.get("access_version") == REQUIRED_ACCESS_VERSION)
    record(
        "calendar_version",
        REQUIRED_CALENDAR_VERSION,
        m13.get("calendar_version"),
        m13.get("calendar_version") == REQUIRED_CALENDAR_VERSION,
    )
    pinned = m13.get("pinned") or {}
    run_id = pinned.get("run_id")
    audit_path = interim_root(root, str(run_id)) / "entry_audit.csv.gz" if run_id else None
    record("entry_audit_present", True, bool(audit_path and audit_path.exists()), bool(audit_path and audit_path.exists()))
    m03_monthly = root / "artifacts" / "m0_3" / str(run_id) / "monthly_reconciliation.json" if run_id else None
    record(
        "m03_reference_present",
        True,
        bool(m03_monthly and m03_monthly.exists()),
        bool(m03_monthly and m03_monthly.exists()),
    )
    ok = all(item["passed"] for item in checks)
    return {
        "ok": ok,
        "reconciliation_version": RECONCILIATION_VERSION,
        "profile_version": PROFILE_VERSION,
        "pinned": pinned,
        "m13": {
            "ok": m13.get("ok"),
            "access_version": m13.get("access_version"),
            "calendar_version": m13.get("calendar_version"),
            "m1": m13.get("m1"),
        },
        "checks": checks,
        "sample_archives_opened": False,
        "followup_histories_read": False,
    }


def _m03_window_reference(monthly: dict[str, Any], months: list[str]) -> dict[str, Any] | None:
    if not monthly:
        return None
    totals = {"eligible": 0, "E": 0, "N": 0, "U": 0, "upb": None}
    from decimal import Decimal

    upb = Decimal("0")
    for month in months:
        block = ((monthly.get(month) or {}).get("eligible")) or {}
        if not block:
            return None
        totals["eligible"] += int(block.get("n") or 0)
        totals["E"] += int(block.get("E") or 0)
        n_value = block.get("N", block.get("resolved_negatives"))
        totals["N"] += int(n_value or 0)
        totals["U"] += int(block.get("U") or 0)
        amount, missing = parse_money(block.get("upb"))
        if missing or amount is None:
            return None
        upb += amount
    totals["upb"] = money_str(upb)
    totals["resolved"] = totals["E"] + totals["N"]
    return totals


def _excluded_crosstab(
    root: Path,
    run_id: str,
    audit_rows: list[dict[str, str]],
    outcomes: dict[str, dict[str, str]],
) -> dict[str, Any]:
    path = root / "artifacts" / "m0_2" / run_id / "follow_up" / "evidence.csv.gz"
    if not path.exists():
        return {
            "status": "unavailable",
            "reason": "matching M0.2 follow-up evidence is missing",
        }
    disposition = {row["loan_identifier"]: row["disposition"] for row in audit_rows}
    year = {row["loan_identifier"]: row["entry_month"][:4] for row in audit_rows}
    table: dict[str, dict[str, dict[str, dict[str, int]]]] = {
        "eligible": defaultdict(lambda: defaultdict(lambda: defaultdict(int))),
        "excluded": defaultdict(lambda: defaultdict(lambda: defaultdict(int))),
        "pending": defaultdict(lambda: defaultdict(lambda: defaultdict(int))),
    }
    n_rows = 0
    missing_audit = 0
    for row in iter_csv_gz(path):
        n_rows += 1
        key = row.get("loan_identifier") or ""
        state = disposition.get(key)
        if state not in table:
            missing_audit += 1
            continue
        decision_year = year[key]
        exit_code = row.get("exit_code") or "missing"
        if state == "eligible":
            outcome = outcomes.get(key)
            if outcome is None:
                analytical = "missing_m1_outcome"
            elif outcome["outcome_state"] == "U":
                analytical = outcome.get("primary_reason") or "U"
            else:
                analytical = outcome["outcome_state"]
            table[state][decision_year][exit_code][analytical] += 1
        else:
            provisional = row.get("provisional_state") or "missing"
            table[state][decision_year][exit_code][f"m02_{provisional}"] += 1
    public = {
        eligibility: {
            year_key: {code: dict(counts) for code, counts in sorted(codes.items())}
            for year_key, codes in sorted(years.items())
        }
        for eligibility, years in table.items()
    }
    return {
        "status": "compared",
        "n_m02_rows": n_rows,
        "missing_audit_keys": missing_audit,
        "states_kept_separate": True,
        "excluded_loans_have_no_m1_label": True,
        "table": public,
    }


def run_m14_reconcile(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    preflight = run_m14_preflight(root, expected_run_id=expected_run_id)
    if not preflight["ok"]:
        failed = [item["id"] for item in preflight["checks"] if not item["passed"]]
        raise M14RunError("preflight failed: " + ",".join(failed))
    pinned = preflight["pinned"]
    run_id = pinned["run_id"]
    started = time.perf_counter()

    access = TemporalAccess(root, expected_run_id=pinned.get("expected_run_id"), include_outcomes=True)
    access.recheck()

    interim = interim_root(root, run_id)
    audit_rows = list(iter_csv_gz(interim / "entry_audit.csv.gz", ENTRY_AUDIT_FIELDS))
    ref_candidates = list(iter_csv_gz(interim / "candidates.csv.gz", CANDIDATE_TABLE_FIELDS))
    ref_features = list(iter_csv_gz(interim / "features.csv.gz", FEATURE_TABLE_FIELDS))
    ref_outcomes = list(iter_csv_gz(interim / "outcomes.csv.gz", OUTCOME_FIELDS))
    tables = index_tables(ref_candidates, ref_features, ref_outcomes)

    decision_months = independent_decision_months()
    monthly = monthly_identity(audit_rows, tables, decision_months)
    exits = verified_exit_counts(tables)
    overall = public_bucket(summarize_keys(tables, tables["candidates"]))

    m03_monthly_payload = _load_json(root / "artifacts" / "m0_3" / run_id / "monthly_reconciliation.json") or {}
    m03_monthly = m03_monthly_payload.get("monthly") or {}
    m11_monthly_payload = _load_json(root / "artifacts" / "m1_1" / run_id / "monthly_reconciliation.json") or {}
    m11_monthly = m11_monthly_payload.get("monthly") or {}

    monthly_m03_mismatches = 0
    monthly_m11_mismatches = 0
    for month in decision_months:
        observed = monthly["monthly"][month]
        ref = ((m03_monthly.get(month) or {}).get("eligible")) or {}
        if (
            not ref
            or observed["eligible"] != ref.get("n")
            or observed["E"] != ref.get("E")
            or observed["N"] != ref.get("N", ref.get("resolved_negatives"))
            or observed["U"] != ref.get("U")
            or observed["eligible_upb"] != ref.get("upb")
        ):
            monthly_m03_mismatches += 1
        m11 = m11_monthly.get(month) or {}
        if (
            not m11
            or observed["indexed"] != m11.get("indexed_n")
            or observed["eligible"] != m11.get("eligible_n")
            or observed["excluded"] != m11.get("excluded_n")
            or observed["pending"] != m11.get("pending_n")
            or observed["eligible_upb"] != m11.get("eligible_upb")
        ):
            monthly_m11_mismatches += 1

    updates = []
    window_failures = 0
    for year in range(2008, 2019):
        windows = independent_update_windows(year)
        train_batch = access.reader.training(TrainingRequest(update_year=year))
        cal_batch = access.reader.primary_calibration(PrimaryCalibrationRequest(update_year=year))
        sensitivity = access.reader.calibration_sensitivity(CalibrationSensitivityRequest(update_year=year))
        train_ref = window_membership(
            tables, list(windows["train_months"]), resolved_only=True, cutoff=str(windows["T"])
        )
        cal_ref = window_membership(
            tables, list(windows["cal_months"]), resolved_only=True, cutoff=str(windows["T"])
        )
        cal_all = window_membership(
            tables, list(windows["cal_months"]), resolved_only=False, cutoff=str(windows["T"])
        )
        train_cmp = compare_fitting_batch(train_batch, tables, set(train_ref))
        cal_cmp = compare_fitting_batch(cal_batch, tables, set(cal_ref))
        sensitivity_keys = batch_keyset(sensitivity)
        resolved_sensitivity = {
            key.loan_identifier
            for key, side in zip(sensitivity.keys, sensitivity.side, strict=True)
            if side["outcome_state"] != "U"
        }
        train_diag = window_month_diagnostics(tables, list(windows["train_months"]))
        cal_diag = window_month_diagnostics(tables, list(windows["cal_months"]))
        m03_train = _m03_window_reference(m03_monthly, list(windows["train_months"]))
        m03_cal = _m03_window_reference(m03_monthly, list(windows["cal_months"]))
        row = {
            "update_year": year,
            "T": windows["T"],
            "m": windows["m"],
            "train_start": windows["train_start"],
            "train_end": windows["train_end"],
            "cal_start": windows["cal_start"],
            "cal_end": windows["cal_end"],
            "interface_train_window": [train_batch.window_start, train_batch.window_end],
            "interface_cal_window": [cal_batch.window_start, cal_batch.window_end],
            "training": train_diag,
            "calibration": cal_diag,
            "training_compare": train_cmp,
            "calibration_compare": cal_cmp,
            "sensitivity_n": len(sensitivity_keys),
            "sensitivity_equals_all_calibration_candidates": sensitivity_keys == set(cal_all),
            "primary_equals_resolved_sensitivity": batch_keyset(cal_batch) == resolved_sensitivity,
            "training_calibration_disjoint": batch_keyset(train_batch).isdisjoint(batch_keyset(cal_batch)),
            "m03_training": m03_train,
            "m03_calibration": m03_cal,
            "m03_training_match": bool(
                m03_train
                and train_diag["D"] == m03_train["eligible"]
                and train_diag["E"] == m03_train["E"]
                and train_diag["N"] == m03_train["N"]
                and train_diag["U"] == m03_train["U"]
                and train_diag["D_upb"] == m03_train["upb"]
            ),
            "m03_calibration_match": bool(
                m03_cal
                and cal_diag["D"] == m03_cal["eligible"]
                and cal_diag["E"] == m03_cal["E"]
                and cal_diag["N"] == m03_cal["N"]
                and cal_diag["U"] == m03_cal["U"]
                and cal_diag["D_upb"] == m03_cal["upb"]
            ),
        }
        if year >= 2013:
            rolling = rolling_calibration_union(tables, year)
            row["rolling_union"] = {
                "union_months_equal_training": rolling["union_months_equal_training"],
                "union_keys_equal_training": rolling["union_keys_equal_training"],
                "summary": rolling["summary"],
            }
        ok = (
            train_cmp["ok"]
            and cal_cmp["ok"]
            and row["sensitivity_equals_all_calibration_candidates"]
            and row["primary_equals_resolved_sensitivity"]
            and row["training_calibration_disjoint"]
            and row["m03_training_match"]
            and row["m03_calibration_match"]
            and train_batch.window_start == windows["train_start"]
            and train_batch.window_end == windows["train_end"]
            and cal_batch.window_start == windows["cal_start"]
            and cal_batch.window_end == windows["cal_end"]
        )
        if year >= 2013:
            ok = ok and row["rolling_union"]["union_months_equal_training"] and row["rolling_union"]["union_keys_equal_training"]
        row["ok"] = ok
        if not ok:
            window_failures += 1
        updates.append(row)

    scoring_pairs = independent_launch_month_pairs()
    scoring_failures = 0
    scoring_rows = []
    month_keys: dict[str, set[str]] = {}
    for launch, month in scoring_pairs:
        batch = access.reader.monthly_scoring(MonthlyScoringRequest(launch=launch, scoring_month=month))
        expected = {
            key
            for key, candidate in tables["candidates"].items()
            if candidate["decision_month"] == month
        }
        observed = batch_keyset(batch)
        predictor_ok = True
        exposure_ok = True
        leaked = False
        for key_row, predictor, exposure in zip(batch.keys, batch.predictors, batch.exposure, strict=True):
            key = key_row.loan_identifier
            feature = tables["features"][key]
            candidate = tables["candidates"][key]
            expected_predictors = {name: str(feature.get(name) or "") for name in PREDICTOR_FIELDS}
            if predictor != expected_predictors or tuple(predictor) != PREDICTOR_FIELDS:
                predictor_ok = False
            if exposure.get("entry_upb") != candidate.get("entry_upb"):
                exposure_ok = False
            if any(name in predictor for name in ("binary_label", "outcome_state", "unresolved_collision")):
                leaked = True
        ok = observed == expected and predictor_ok and exposure_ok and not leaked
        if not ok:
            scoring_failures += 1
        scoring_rows.append(
            {
                "launch": launch,
                "scoring_month": month,
                "n_keys": len(observed),
                "ok": ok,
            }
        )
        month_keys.setdefault(month, observed)

    shared_failures = 0
    shared_rows = []
    for month in independent_shared_months():
        launches = [launch for launch, item_month in scoring_pairs if item_month == month]
        batches = [
            access.reader.monthly_scoring(MonthlyScoringRequest(launch=launch, scoring_month=month))
            for launch in launches
        ]
        keys_match = all(batch_keyset(batch) == batch_keyset(batches[0]) for batch in batches)
        predictors_match = all(batch.predictors == batches[0].predictors for batch in batches)
        exposure_match = all(batch.exposure == batches[0].exposure for batch in batches)
        ok = keys_match and predictors_match and exposure_match
        if not ok:
            shared_failures += 1
        shared_rows.append({"scoring_month": month, "launches": launches, "n_keys": len(batches[0].keys), "ok": ok})

    scoring_months = independent_development_scoring_months()
    unique_keys: set[str] = set()
    overlap_double_count = 0
    for month in scoring_months:
        keys = month_keys.get(month) or set()
        overlap_double_count += len(unique_keys & keys)
        unique_keys |= keys
    scoring_unique = public_bucket(summarize_keys(tables, unique_keys))

    profiles = profile_population(tables)
    crosstab = _excluded_crosstab(root, run_id, audit_rows, tables["outcomes"])

    access.recheck()
    elapsed = time.perf_counter() - started

    january_2015 = next(row for row in updates if row["update_year"] == 2015)
    reference_checks = {
        "indexed": monthly["n_audit"] == REFERENCE_INDEXED,
        "eligible": monthly["dispositions"]["eligible"] == REFERENCE_ELIGIBLE,
        "excluded": monthly["dispositions"]["excluded"] == REFERENCE_EXCLUDED,
        "pending": monthly["dispositions"]["pending"] == REFERENCE_PENDING,
        "age_le_6": monthly["age_le_6"] == REFERENCE_AGE_LE_6,
        "E": overall["E"] == REFERENCE_E,
        "N": overall["N"] == REFERENCE_N,
        "U": overall["U"] == REFERENCE_U,
        "eligible_upb": overall["D_upb"] == REFERENCE_ELIGIBLE_UPB,
        "E_upb": overall["E_upb"] == REFERENCE_E_UPB,
        "N_upb": overall["N_upb"] == REFERENCE_N_UPB,
        "U_upb": overall["U_upb"] == REFERENCE_U_UPB,
        "early_n": exits["early_n"] == REFERENCE_EARLY_N,
        "early_upb": exits["early_upb"] == REFERENCE_EARLY_N_UPB,
        "month24_n": exits["month24_n"] == REFERENCE_MONTH24_N,
        "month24_upb": exits["month24_upb"] == REFERENCE_MONTH24_N_UPB,
        "inclusive_n": exits["inclusive_n"] == REFERENCE_M03_VOLUNTARY_N,
        "inclusive_upb": exits["inclusive_upb"] == REFERENCE_M03_VOLUNTARY_N_UPB,
        "U_collisions": overall["U_collisions"] == REFERENCE_U_COLLISIONS,
        "U_other_exit": overall["U_reasons"]["other_exit"] == REFERENCE_U_OTHER_EXITS,
        "U_missing_history": overall["U_reasons"]["missing_history"] == REFERENCE_U_MISSING_MONTHS,
        "missing_fico": monthly["feature_missing"]["classic_fico"] == REFERENCE_MISSING_FICO,
        "missing_dti": monthly["feature_missing"]["original_dti"] == REFERENCE_MISSING_DTI,
        "missing_ltv": monthly["feature_missing"]["original_ltv"] == REFERENCE_MISSING_LTV,
        "missing_purpose": monthly["feature_missing"]["loan_purpose"] == REFERENCE_MISSING_PURPOSE,
        "missing_borrower": monthly["feature_missing"]["borrower_count"] == REFERENCE_MISSING_BORROWER,
        "scoring_eligible": scoring_unique["D"] == REFERENCE_SCORING_ELIGIBLE,
        "scoring_E": scoring_unique["E"] == REFERENCE_SCORING_E,
        "scoring_N": scoring_unique["N"] == REFERENCE_SCORING_N,
        "scoring_U": scoring_unique["U"] == REFERENCE_SCORING_U,
        "train_2018_eligible": updates[-1]["training"]["D"] == REFERENCE_2018_TRAIN_ELIGIBLE,
        "train_2018_E": updates[-1]["training"]["E"] == REFERENCE_2018_TRAIN_E,
        "train_2018_N": updates[-1]["training"]["N"] == REFERENCE_2018_TRAIN_N,
        "train_2018_U": updates[-1]["training"]["U"] == REFERENCE_2018_TRAIN_U,
        "train_2018_resolved": updates[-1]["training"]["resolved"] == REFERENCE_2018_TRAIN_RESOLVED,
        "cal_2008_resolved": updates[0]["calibration"]["resolved"] == REFERENCE_2008_CAL_RESOLVED,
        "cal_2018_resolved": updates[-1]["calibration"]["resolved"] == REFERENCE_2018_CAL_RESOLVED,
        "n_decision_months": monthly["n_decision_months"] == N_DECISION_MONTHS,
        "n_scoring_months": len(scoring_months) == N_SCORING_MONTHS,
        "n_launch_month_pairs": len(scoring_pairs) == N_LAUNCH_MONTH_PAIRS,
        "n_shared_months": len(shared_rows) == N_SHARED_LAUNCH_MONTHS,
        "no_scoring_double_count": overlap_double_count == 0,
    }
    interface_ok = (
        monthly["ok"]
        and monthly_m03_mismatches == 0
        and monthly_m11_mismatches == 0
        and window_failures == 0
        and scoring_failures == 0
        and shared_failures == 0
        and profiles["exhaustive_ok"]
        and all(reference_checks.values())
    )
    payload = {
        "ok": interface_ok,
        "reconciliation_version": RECONCILIATION_VERSION,
        "profile_version": PROFILE_VERSION,
        "run_id": run_id,
        "index_version": REQUIRED_INDEX_VERSION,
        "m11_dataset_version": REQUIRED_M11_DATASET_VERSION,
        "m12_dataset_version": REQUIRED_M12_DATASET_VERSION,
        "access_version": REQUIRED_ACCESS_VERSION,
        "calendar_version": REQUIRED_CALENDAR_VERSION,
        "elapsed_seconds": round(elapsed, 3),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "session": {
            "reader": "TemporalAccess opened once",
            "requests": "M1.3 public request objects on the validated reader",
            "per_request_recheck": False,
            "recheck_at_start_and_end": True,
            "reason": "Per-request recheck rehashes accepted follow-up identity and is reserved for M2 request boundaries.",
        },
        "source_units": SOURCE_UNITS,
        "monthly": {
            "n_decision_months": monthly["n_decision_months"],
            "identity_failures": monthly["identity_failures"],
            "m03_mismatches": monthly_m03_mismatches,
            "m11_mismatches": monthly_m11_mismatches,
            "feature_missing": monthly["feature_missing"],
            "dispositions": monthly["dispositions"],
            "age_le_6": monthly["age_le_6"],
        },
        "overall": overall,
        "verified_exits": exits,
        "updates": [
            {
                key: value
                for key, value in row.items()
                if key not in {"training_compare", "calibration_compare"}
            }
            | {
                "training_compare_ok": row["training_compare"]["ok"],
                "calibration_compare_ok": row["calibration_compare"]["ok"],
            }
            for row in updates
        ],
        "january_2015_calibration": january_2015["calibration"],
        "scoring": {
            "n_pairs": len(scoring_rows),
            "failures": scoring_failures,
            "shared_months": len(shared_rows),
            "shared_failures": shared_failures,
            "unique": scoring_unique,
            "double_counted_keys": overlap_double_count,
        },
        "assessment": {
            "real_loan_predictions": False,
            "synthetic_only": True,
            "families": ["logistic", "scorecard", "lightgbm"],
            "strategies": ["F", "C", "R"],
        },
        "profiles_exhaustive": profiles["exhaustive_ok"],
        "crosstab_status": crosstab.get("status"),
        "reference_checks": reference_checks,
        "window_failures": window_failures,
        "sample_archives_opened": False,
        "followup_histories_read": False,
        "upstream_overwritten": False,
        "predictions_on_real_loans": False,
        "pointer_rechecked": True,
    }
    artifacts = artifact_root(root, run_id)
    write_json(artifacts / "preflight.json", preflight)
    write_json(artifacts / "reconciliation.json", payload)
    write_json(artifacts / "monthly_identity.json", {"monthly": monthly["monthly"]})
    write_json(artifacts / "updates.json", {"updates": updates})
    write_json(artifacts / "scoring.json", {"pairs": scoring_rows, "shared": shared_rows, "unique": scoring_unique})
    write_json(artifacts / "profiles.json", profiles)
    write_json(artifacts / "unresolved_crosstab.json", crosstab)
    write_json(
        artifacts / "run_manifest.json",
        {
            "reconciliation_version": RECONCILIATION_VERSION,
            "profile_version": PROFILE_VERSION,
            "run_id": run_id,
            "ok": interface_ok,
            "elapsed_seconds": payload["elapsed_seconds"],
            "generated_at_utc": payload["generated_at_utc"],
            "files": {
                "reconciliation": str((artifacts / "reconciliation.json").relative_to(root)),
                "profiles": str((artifacts / "profiles.json").relative_to(root)),
            },
        },
    )
    if not interface_ok:
        write_json(artifacts / "rejected.json", {"accepted": False, "reference_checks": reference_checks})
        raise M14RunError("reconciliation failed; outputs were not accepted")
    return payload
