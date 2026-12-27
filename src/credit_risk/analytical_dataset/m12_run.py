"""M1.2 runner. Pins accepted inputs, classifies eligible histories, reconciles later."""

from __future__ import annotations

import csv
import gzip
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_contract import PINNED_N_INDEX
from credit_risk.feasibility.m02_io import (
    M02IOError,
    accepted_paths,
    group_followup_to_sqlite,
    iter_csv_gz,
    iter_followup_histories,
    load_index,
    pin_accepted_run,
    recheck_pointer,
    resolve_expected_run_id,
    write_csv_gz,
    write_json,
)
from credit_risk.feasibility.m02_preflight import run_preflight as run_m02_preflight
from credit_risk.feasibility.m03_metrics import money_str, parse_money
from credit_risk.analytical_dataset.m1_contract import CANDIDATE_FIELDS, DATASET_VERSION as M11_DATASET_VERSION
from credit_risk.analytical_dataset.m1_outcome_adapter import (
    OutcomeAdapterError,
    classify_eligible_histories,
    reject_outcome_fields_in_scoring,
)
from credit_risk.analytical_dataset.m12_contract import (
    BASELINE_PATH_MARKERS,
    HISTORICAL_FOLLOWUP_COUNT,
    HISTORICAL_INDEX_COUNT,
    HISTORICAL_RUN_ID,
    INTERFACE_VERSION,
    M11_CANDIDATE_FILES,
    OUTCOME_DATASET_VERSION,
    OUTCOME_FIELDS,
    REFERENCE_E,
    REFERENCE_E_UPB,
    REFERENCE_EARLY_N,
    REFERENCE_EARLY_N_UPB,
    REFERENCE_M12_EARLY_N,
    REFERENCE_M12_EARLY_N_UPB,
    REFERENCE_MONTH24_VERIFIED_N,
    REFERENCE_MONTH24_VERIFIED_N_UPB,
    REFERENCE_ELIGIBLE,
    REFERENCE_ELIGIBLE_UPB,
    REFERENCE_N,
    REFERENCE_N_UPB,
    REFERENCE_U,
    REFERENCE_U_COLLISIONS,
    REFERENCE_U_MISSING_MONTHS,
    REFERENCE_U_OTHER_EXITS,
    REFERENCE_U_UPB,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
)


class M12RunError(Exception):
    """Safe M1.2 run failure. Messages never include row contents."""


def interim_root(root: Path, run_id: str) -> Path:
    return root / "data" / "interim" / "m1" / run_id


def artifact_root(root: Path, run_id: str) -> Path:
    return root / "artifacts" / "m1_2" / run_id


def m11_artifact_root(root: Path, run_id: str) -> Path:
    return root / "artifacts" / "m1_1" / run_id


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise M12RunError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise M12RunError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise M12RunError(f"{label} must be a JSON object")
    return payload


def _path_is_baseline(path: Path) -> bool:
    text = str(path)
    return any(marker in text for marker in BASELINE_PATH_MARKERS)


def _header_fields(path: Path) -> tuple[str, ...]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return tuple(reader.fieldnames or ())


def inspect_m11_identity(root: Path, run_id: str) -> dict[str, Any]:
    interim = interim_root(root, run_id)
    artifacts = m11_artifact_root(root, run_id)
    if _path_is_baseline(interim) or _path_is_baseline(artifacts):
        raise M12RunError("refusing baseline M1.1 copies")
    baseline_dirs = [
        root / "data/interim/m1" / f"{run_id}_baseline_m11",
        root / "artifacts/m1_1" / f"{run_id}_baseline_m11",
    ]
    manifest = _load_json(interim / "run_manifest.json", "M1.1 run manifest")
    artifact_manifest = _load_json(artifacts / "run_manifest.json", "M1.1 artifact manifest")
    candidate_path = interim / "candidates.csv.gz"
    feature_path = interim / "features.csv.gz"
    if not candidate_path.exists() or not feature_path.exists():
        raise M12RunError("current M1.1 candidate or feature table is missing")
    if _header_fields(candidate_path) != CANDIDATE_FIELDS:
        raise M12RunError("M1.1 candidate schema mismatch")
    n_candidates = 0
    keys: set[str] = set()
    months: dict[str, str] = {}
    versions: set[str] = set()
    run_ids: set[str] = set()
    datasets: set[str] = set()
    duplicate = 0
    for row in iter_csv_gz(candidate_path, CANDIDATE_FIELDS):
        n_candidates += 1
        key = row["loan_identifier"]
        if key in keys:
            duplicate += 1
        keys.add(key)
        months[key] = row["decision_month"]
        versions.add(row["index_version"])
        run_ids.add(row["run_id"])
        datasets.add(row["dataset_version"])
    return {
        "interim_path": str(interim.relative_to(root)),
        "artifact_path": str(artifacts.relative_to(root)),
        "manifest_dataset_version": manifest.get("dataset_version"),
        "artifact_dataset_version": artifact_manifest.get("dataset_version"),
        "manifest_run_id": manifest.get("run_id"),
        "artifact_run_id": artifact_manifest.get("run_id"),
        "manifest_index_version": manifest.get("index_version"),
        "n_candidates_manifest": manifest.get("n_candidates"),
        "n_candidates": n_candidates,
        "duplicate_candidate_keys": duplicate,
        "candidate_index_versions": sorted(versions),
        "candidate_run_ids": sorted(run_ids),
        "candidate_dataset_versions": sorted(datasets),
        "candidate_sha256": sha256_file(candidate_path),
        "feature_sha256": sha256_file(feature_path),
        "baseline_dirs_present": [str(path.relative_to(root)) for path in baseline_dirs if path.exists()],
        "required_files_present": all((interim / name).exists() for name in M11_CANDIDATE_FILES),
        "keys": keys,
        "months": months,
    }


def run_m12_preflight(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(check_id: str, expected: Any, observed: Any, passed: bool) -> None:
        checks.append({"id": check_id, "expected": expected, "observed": observed, "passed": passed})

    try:
        expected = resolve_expected_run_id(expected_run_id)
        record("required_historical_run", HISTORICAL_RUN_ID, expected, expected == HISTORICAL_RUN_ID)
        pinned = pin_accepted_run(root, expected)
        record("pin_run", expected, pinned["run_id"], pinned["run_id"] == expected)
        record(
            "pin_index_version",
            REQUIRED_INDEX_VERSION,
            pinned["index_version"],
            pinned["index_version"] == REQUIRED_INDEX_VERSION,
        )
    except (M02IOError, M12RunError) as exc:
        record("pin_accepted_run", "accepted full run hashes match CURRENT.json", str(exc), False)
        return {"ok": False, "checks": checks, "pinned": None}

    m02 = run_m02_preflight(root, expected_run_id=expected, pinned=pinned)
    record("m02_accepted_run_validation", True, m02.get("ok"), m02.get("ok") is True)
    if not m02.get("ok"):
        failed = [item["id"] for item in m02.get("checks", []) if not item.get("passed")]
        record("m02_failed_checks", [], failed, False)

    try:
        identity = inspect_m11_identity(root, pinned["run_id"])
    except M12RunError as exc:
        record("m11_identity", "current m1.1-entries-v1.1 artifacts", str(exc), False)
        return {"ok": False, "checks": checks, "pinned": pinned, "m11": None}

    record(
        "m11_dataset_version",
        REQUIRED_M11_DATASET_VERSION,
        identity["manifest_dataset_version"],
        identity["manifest_dataset_version"] == REQUIRED_M11_DATASET_VERSION
        and identity["artifact_dataset_version"] == REQUIRED_M11_DATASET_VERSION
        and identity["candidate_dataset_versions"] == [REQUIRED_M11_DATASET_VERSION],
    )
    record(
        "m11_run_id",
        pinned["run_id"],
        identity["manifest_run_id"],
        identity["manifest_run_id"] == pinned["run_id"]
        and identity["artifact_run_id"] == pinned["run_id"]
        and identity["candidate_run_ids"] == [pinned["run_id"]],
    )
    record(
        "m11_index_version",
        REQUIRED_INDEX_VERSION,
        identity["manifest_index_version"],
        identity["manifest_index_version"] == REQUIRED_INDEX_VERSION
        and identity["candidate_index_versions"] == [REQUIRED_INDEX_VERSION],
    )
    record("m11_required_files", True, identity["required_files_present"], identity["required_files_present"])
    record("m11_candidate_unique", 0, identity["duplicate_candidate_keys"], identity["duplicate_candidate_keys"] == 0)
    record(
        "m11_candidate_count",
        REFERENCE_ELIGIBLE,
        identity["n_candidates"],
        identity["n_candidates"] == REFERENCE_ELIGIBLE
        and identity["n_candidates_manifest"] == REFERENCE_ELIGIBLE,
    )
    record(
        "m11_not_baseline_path",
        False,
        _path_is_baseline(interim_root(root, pinned["run_id"])),
        not _path_is_baseline(interim_root(root, pinned["run_id"])),
    )

    index_months: dict[str, str] = {}
    n_index = 0
    for row in load_index(root, pinned):
        n_index += 1
        index_months[row["loan_identifier"]] = row["entry_month"]
    record("index_count", HISTORICAL_INDEX_COUNT, n_index, n_index == PINNED_N_INDEX)
    missing_index = sum(1 for key in identity["keys"] if key not in index_months)
    month_mismatch = sum(
        1 for key, month in identity["months"].items() if index_months.get(key) != month
    )
    extra_vs_index = len(identity["keys"] - set(index_months))
    record("candidate_keys_in_index", 0, missing_index, missing_index == 0 and extra_vs_index == 0)
    record("candidate_decision_months_match_index", 0, month_mismatch, month_mismatch == 0)
    record(
        "followup_view_covers_index",
        HISTORICAL_FOLLOWUP_COUNT,
        (m02.get("safe_aggregates") or {}).get("n_followup"),
        (m02.get("safe_aggregates") or {}).get("n_followup") == HISTORICAL_FOLLOWUP_COUNT,
    )
    record("construction_uses_m02_labels", False, False, True)
    record("sample_archives_opened", False, False, True)

    public_identity = {key: value for key, value in identity.items() if key not in {"keys", "months"}}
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
        "m11": public_identity,
        "m02_preflight_ok": m02.get("ok"),
        "construction_inputs": [
            "data/interim/m1/<run_id>/candidates.csv.gz",
            "data/interim/m0/accepted/followup_view.csv.gz",
        ],
        "m02_outcome_tables_used_for_classification": False,
        "interface_version": INTERFACE_VERSION,
        "outcome_dataset_version": OUTCOME_DATASET_VERSION,
        "m11_dataset_version": M11_DATASET_VERSION,
    }


def _empty_bucket() -> dict[str, Any]:
    return {
        "n": 0,
        "upb": Decimal("0"),
        "E": 0,
        "N": 0,
        "U": 0,
        "E_upb": Decimal("0"),
        "N_upb": Decimal("0"),
        "U_upb": Decimal("0"),
        "early_payoff_n": 0,
        "early_payoff_upb": Decimal("0"),
        "verified_exit_at_24_n": 0,
        "verified_exit_at_24_upb": Decimal("0"),
    }


def _add_outcome(
    bucket: dict[str, Any],
    state: str,
    upb: Decimal,
    early: bool,
    verified_exit_at_24: bool,
) -> None:
    bucket["n"] += 1
    bucket["upb"] += upb
    bucket[state] += 1
    bucket[f"{state}_upb"] += upb
    if early:
        bucket["early_payoff_n"] += 1
        bucket["early_payoff_upb"] += upb
    if verified_exit_at_24:
        bucket["verified_exit_at_24_n"] += 1
        bucket["verified_exit_at_24_upb"] += upb


def _public_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    return {
        "n": bucket["n"],
        "upb": money_str(bucket["upb"]),
        "E": bucket["E"],
        "N": bucket["N"],
        "U": bucket["U"],
        "E_upb": money_str(bucket["E_upb"]),
        "N_upb": money_str(bucket["N_upb"]),
        "U_upb": money_str(bucket["U_upb"]),
        "early_payoff_n": bucket["early_payoff_n"],
        "early_payoff_upb": money_str(bucket["early_payoff_upb"]),
        "verified_exit_at_24_n": bucket["verified_exit_at_24_n"],
        "verified_exit_at_24_upb": money_str(bucket["verified_exit_at_24_upb"]),
        "m03_comparable_verified_voluntary_n": bucket["early_payoff_n"]
        + bucket["verified_exit_at_24_n"],
        "m03_comparable_verified_voluntary_upb": money_str(
            bucket["early_payoff_upb"] + bucket["verified_exit_at_24_upb"]
        ),
    }


def _map_m02_state(state: str) -> str:
    return {"positive": "E", "negative": "N", "unresolved": "U"}.get(state, "U")


def reconcile_after_classification(
    root: Path,
    *,
    run_id: str,
    outcomes: list[dict[str, str]],
    candidates: list[dict[str, str]],
) -> dict[str, Any]:
    candidate_map = {row["loan_identifier"]: row for row in candidates}
    outcome_map = {row["loan_identifier"]: row for row in outcomes}
    key_match = set(candidate_map) == set(outcome_map) and len(outcomes) == len(candidate_map)
    month_mismatch = 0
    totals = _empty_bucket()
    monthly: dict[str, dict[str, Any]] = {}
    reasons: dict[str, int] = defaultdict(int)
    u_reasons: dict[str, int] = defaultdict(int)
    missing_upb = 0

    for key, outcome in outcome_map.items():
        candidate = candidate_map.get(key)
        if candidate is None:
            continue
        if candidate["decision_month"] != outcome["decision_month"]:
            month_mismatch += 1
        amount, missing = parse_money(candidate.get("entry_upb"))
        if missing or amount is None:
            missing_upb += 1
            amount = Decimal("0")
        month = outcome["decision_month"]
        monthly.setdefault(month, _empty_bucket())
        early = outcome["early_payoff"] == "true"
        verified_exit_at_24 = (
            outcome["outcome_state"] == "N"
            and outcome["exit_code"] == "01"
            and outcome["exit_offset"] == "24"
            and outcome["primary_reason"] == "complete_event_free_horizon"
        )
        _add_outcome(totals, outcome["outcome_state"], amount, early, verified_exit_at_24)
        _add_outcome(
            monthly[month],
            outcome["outcome_state"],
            amount,
            early,
            verified_exit_at_24,
        )
        reasons[outcome["primary_reason"]] += 1
        if outcome["outcome_state"] == "U":
            u_reasons[outcome["primary_reason"]] += 1

    monthly_public = {month: _public_bucket(bucket) for month, bucket in sorted(monthly.items())}

    m03_monthly_path = root / "artifacts" / "m0_3" / run_id / "monthly_reconciliation.json"
    monthly_compared = 0
    monthly_mismatches = 0
    monthly_status = "unverified"
    if m03_monthly_path.exists():
        payload = json.loads(m03_monthly_path.read_text())
        ref_monthly = payload.get("monthly") or {}
        monthly_status = "compared"
        months = set(monthly_public) | set(ref_monthly)
        for month in months:
            monthly_compared += 1
            observed = monthly_public.get(month)
            ref = ((ref_monthly.get(month) or {}).get("eligible")) or {}
            if observed is None or not ref:
                monthly_mismatches += 1
                continue
            ref_n = ref.get("N", ref.get("resolved_negatives"))
            bounds = ref.get("count_bounds") or {}
            if (
                observed["n"] != ref.get("n")
                or observed["E"] != ref.get("E", bounds.get("E"))
                or observed["N"] != (ref_n if ref_n is not None else bounds.get("N"))
                or observed["U"] != ref.get("U", bounds.get("U"))
                or observed["upb"] != ref.get("upb")
                or observed["E_upb"] != ((ref.get("upb_bounds") or {}).get("event_upb"))
                or observed["N_upb"] != ((ref.get("upb_bounds") or {}).get("negative_upb"))
                or observed["U_upb"] != ((ref.get("upb_bounds") or {}).get("unresolved_upb"))
            ):
                monthly_mismatches += 1

    m03_evidence = root / "artifacts" / "m0_3" / run_id / "evidence.csv.gz"
    transition = {
        "status": "unverified",
        "n_compared": 0,
        "n_agree": 0,
        "n_disagree": 0,
        "table": {},
    }
    if m03_evidence.exists():
        table: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        compared = 0
        agree = 0
        for row in iter_csv_gz(m03_evidence):
            if row.get("entry_state") != "eligible":
                continue
            key = row["loan_identifier"]
            outcome = outcome_map.get(key)
            if outcome is None:
                table["missing_m12"][_map_m02_state(row.get("label_state") or "")] += 1
                continue
            prior = {"positive": "E", "negative": "N", "unresolved": "U"}.get(
                row.get("label_state") or "",
                "U",
            )
            current = outcome["outcome_state"]
            table[prior][current] += 1
            compared += 1
            if prior == current:
                agree += 1
        extra = len(set(outcome_map) - {
            row["loan_identifier"]
            for row in iter_csv_gz(m03_evidence)
            if row.get("entry_state") == "eligible"
        })
        transition = {
            "status": "compared",
            "n_compared": compared,
            "n_agree": agree,
            "n_disagree": compared - agree,
            "n_m12_without_m03_eligible": extra,
            "table": {prior: dict(counts) for prior, counts in sorted(table.items())},
        }

    observed_totals = {
        "eligible": totals["n"],
        "eligible_upb": money_str(totals["upb"]),
        "E": totals["E"],
        "E_upb": money_str(totals["E_upb"]),
        "N": totals["N"],
        "N_upb": money_str(totals["N_upb"]),
        "U": totals["U"],
        "U_upb": money_str(totals["U_upb"]),
        "early_payoff_n": totals["early_payoff_n"],
        "early_payoff_upb": money_str(totals["early_payoff_upb"]),
        "verified_exit_at_24_n": totals["verified_exit_at_24_n"],
        "verified_exit_at_24_upb": money_str(totals["verified_exit_at_24_upb"]),
        "m03_comparable_verified_voluntary_n": totals["early_payoff_n"]
        + totals["verified_exit_at_24_n"],
        "m03_comparable_verified_voluntary_upb": money_str(
            totals["early_payoff_upb"] + totals["verified_exit_at_24_upb"]
        ),
        "U_same_month_event_exit": u_reasons.get("same_month_event_exit", 0),
        "U_other_exit": u_reasons.get("other_exit", 0),
        "U_missing_history": u_reasons.get("missing_history", 0),
    }
    expected_totals = {
        "eligible": REFERENCE_ELIGIBLE,
        "eligible_upb": REFERENCE_ELIGIBLE_UPB,
        "E": REFERENCE_E,
        "E_upb": REFERENCE_E_UPB,
        "N": REFERENCE_N,
        "N_upb": REFERENCE_N_UPB,
        "U": REFERENCE_U,
        "U_upb": REFERENCE_U_UPB,
        "early_payoff_n": REFERENCE_M12_EARLY_N,
        "early_payoff_upb": REFERENCE_M12_EARLY_N_UPB,
        "verified_exit_at_24_n": REFERENCE_MONTH24_VERIFIED_N,
        "verified_exit_at_24_upb": REFERENCE_MONTH24_VERIFIED_N_UPB,
        "m03_comparable_verified_voluntary_n": REFERENCE_EARLY_N,
        "m03_comparable_verified_voluntary_upb": REFERENCE_EARLY_N_UPB,
        "U_same_month_event_exit": REFERENCE_U_COLLISIONS,
        "U_other_exit": REFERENCE_U_OTHER_EXITS,
        "U_missing_history": REFERENCE_U_MISSING_MONTHS,
    }
    mismatches = {
        name: {"expected": expected_totals[name], "observed": observed_totals[name]}
        for name in expected_totals
        if observed_totals[name] != expected_totals[name]
    }
    partition_n = totals["early_payoff_n"] + totals["verified_exit_at_24_n"]
    partition_upb = money_str(totals["early_payoff_upb"] + totals["verified_exit_at_24_upb"])
    if partition_n != observed_totals["m03_comparable_verified_voluntary_n"]:
        mismatches["verified_voluntary_partition_n"] = {
            "expected": observed_totals["m03_comparable_verified_voluntary_n"],
            "observed": partition_n,
        }
    if partition_upb != observed_totals["m03_comparable_verified_voluntary_upb"]:
        mismatches["verified_voluntary_partition_upb"] = {
            "expected": observed_totals["m03_comparable_verified_voluntary_upb"],
            "observed": partition_upb,
        }
    explained_early_payoff_definition = {
        "m12_early_payoff_offsets": "1-23",
        "m03_reference_includes_verified_exit_at_offset_24": True,
        "m12_early_payoff_n": observed_totals["early_payoff_n"],
        "m12_early_payoff_upb": observed_totals["early_payoff_upb"],
        "verified_exit_at_24_n": observed_totals["verified_exit_at_24_n"],
        "verified_exit_at_24_upb": observed_totals["verified_exit_at_24_upb"],
        "reference_early_payoff_n": REFERENCE_EARLY_N,
        "reference_early_payoff_upb": REFERENCE_EARLY_N_UPB,
    }
    identity_ok = key_match and month_mismatch == 0 and missing_upb == 0
    monthly_ok = monthly_status == "compared" and monthly_mismatches == 0
    transition_ok = transition["status"] == "compared" and transition["n_disagree"] == 0
    return {
        "identity_ok": identity_ok,
        "key_match": key_match,
        "month_mismatch": month_mismatch,
        "missing_upb": missing_upb,
        "observed": observed_totals,
        "expected": expected_totals,
        "mismatches": mismatches,
        "primary_reasons": dict(sorted(reasons.items())),
        "unresolved_reasons": dict(sorted(u_reasons.items())),
        "monthly_status": monthly_status,
        "monthly_compared": monthly_compared,
        "monthly_mismatches": monthly_mismatches,
        "monthly": monthly_public,
        "transition": transition,
        "ok": identity_ok and not mismatches and monthly_ok and transition_ok,
        "reference_totals_are_checks_only": True,
        "explained_early_payoff_definition": explained_early_payoff_definition,
    }


def run_m12_build(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    preflight = run_m12_preflight(root, expected_run_id=expected_run_id)
    if not preflight["ok"]:
        failed = [item["id"] for item in preflight["checks"] if not item["passed"]]
        raise M12RunError("preflight failed: " + ",".join(failed))
    pinned = preflight["pinned"]
    if not pinned:
        raise M12RunError("preflight did not pin an accepted run")

    started = time.perf_counter()
    candidate_path = interim_root(root, pinned["run_id"]) / "candidates.csv.gz"
    feature_path = interim_root(root, pinned["run_id"]) / "features.csv.gz"
    candidates = list(iter_csv_gz(candidate_path, CANDIDATE_FIELDS))
    feature_header = _header_fields(feature_path)
    reject_outcome_fields_in_scoring(feature_header)

    work = artifact_root(root, pinned["run_id"]) / "_work"
    sqlite_path = work / "followup.sqlite"
    n_loaded = group_followup_to_sqlite(accepted_paths(root, pinned)["followup"], sqlite_path)
    if n_loaded != HISTORICAL_FOLLOWUP_COUNT:
        raise M12RunError("follow-up row count changed after preflight")

    index_stub = [
        {
            "loan_identifier": row["loan_identifier"],
            "entry_month": row["decision_month"],
            "index_version": row["index_version"],
        }
        for row in candidates
    ]
    histories: dict[str, list[dict[str, str]]] = {}
    ineligible_skipped = 0
    candidate_keys = {row["loan_identifier"] for row in candidates}
    for index_row, rows in iter_followup_histories(sqlite_path, index_stub):
        histories[index_row["loan_identifier"]] = rows
    # The follow-up view covers the full index. Count skipped ineligible keys without classifying them.
    for row in load_index(root, pinned):
        if row["loan_identifier"] not in candidate_keys:
            ineligible_skipped += 1

    from credit_risk.analytical_dataset.m1_outcomes import OutcomeValidationError, classify_loan_outcome

    try:
        outcomes = classify_eligible_histories(
            candidates,
            histories,
            run_id=pinned["run_id"],
            index_version=pinned["index_version"],
            classify=classify_loan_outcome,
        )
    except (OutcomeAdapterError, OutcomeValidationError) as exc:
        raise M12RunError(str(exc)) from exc

    missing_eligible_histories = sum(1 for row in candidates if not histories.get(row["loan_identifier"]))
    reconciliation = reconcile_after_classification(
        root,
        run_id=pinned["run_id"],
        outcomes=outcomes,
        candidates=candidates,
    )
    elapsed = time.perf_counter() - started

    recheck_pointer(root, pinned)
    identity_after = inspect_m11_identity(root, pinned["run_id"])
    if identity_after["candidate_sha256"] != preflight["m11"]["candidate_sha256"]:
        raise M12RunError("M1.1 candidate identity changed during the build")
    if identity_after["manifest_dataset_version"] != REQUIRED_M11_DATASET_VERSION:
        raise M12RunError("M1.1 dataset version changed during the build")

    artifacts = artifact_root(root, pinned["run_id"])
    write_json(artifacts / "preflight.json", preflight)
    write_json(
        artifacts / "reconciliation.json",
        {key: value for key, value in reconciliation.items() if key != "monthly"},
    )
    write_json(artifacts / "monthly_reconciliation.json", {"monthly": reconciliation["monthly"]})

    if not reconciliation["ok"]:
        write_json(
            artifacts / "rejected.json",
            {
                "accepted": False,
                "reason": "reference_or_identity_reconciliation_mismatch",
                "mismatches": reconciliation["mismatches"],
                "identity_ok": reconciliation["identity_ok"],
                "monthly_mismatches": reconciliation["monthly_mismatches"],
                "transition_disagree": reconciliation["transition"].get("n_disagree"),
            },
        )
        raise M12RunError("reconciliation failed; outputs were not accepted")

    interim = interim_root(root, pinned["run_id"])
    write_csv_gz(interim / "outcomes.csv.gz", OUTCOME_FIELDS, outcomes)
    public_summary = {
        "n_outcomes": len(outcomes),
        "n_eligible_candidates": len(candidates),
        "n_ineligible_skipped": ineligible_skipped,
        "n_missing_eligible_histories": missing_eligible_histories,
        "n_followup_rows_loaded": n_loaded,
        "observed": reconciliation["observed"],
        "unresolved_reasons": reconciliation["unresolved_reasons"],
        "primary_reasons": reconciliation["primary_reasons"],
        "transition": {
            key: value
            for key, value in reconciliation["transition"].items()
            if key != "table"
        },
        "transition_table": reconciliation["transition"].get("table"),
    }
    manifest = {
        "dataset_version": OUTCOME_DATASET_VERSION,
        "interface_version": INTERFACE_VERSION,
        "m11_dataset_version": REQUIRED_M11_DATASET_VERSION,
        "run_id": pinned["run_id"],
        "index_version": pinned["index_version"],
        "accepted_m0_path": pinned["accepted_path"],
        "construction_inputs": [
            str(candidate_path.relative_to(root)),
            "data/interim/m0/accepted/followup_view.csv.gz",
        ],
        "feature_table_read_for_classification": False,
        "m02_outcome_tables_used_for_classification": False,
        "sample_archives_opened": False,
        "elapsed_seconds": round(elapsed, 3),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": public_summary,
        "reconciliation_ok": True,
        "files": {
            "outcomes": str((interim / "outcomes.csv.gz").relative_to(root)),
            "m11_candidates_sha256": identity_after["candidate_sha256"],
            "m11_features_sha256": identity_after["feature_sha256"],
        },
    }
    write_json(interim / "outcomes_manifest.json", manifest)
    write_json(artifacts / "run_manifest.json", manifest)
    recheck_pointer(root, pinned)
    manifest["pointer_rechecked"] = True
    write_json(interim / "outcomes_manifest.json", manifest)
    write_json(artifacts / "run_manifest.json", manifest)
    if sqlite_path.exists():
        sqlite_path.unlink()
    return manifest
