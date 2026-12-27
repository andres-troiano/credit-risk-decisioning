"""M1.1 entry audit, candidates and features. Follow-up is not an input."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from typing import Any

from credit_risk.feasibility.m03_eligibility import classify_entry
from credit_risk.feasibility.m03_metrics import money_str, parse_money
from credit_risk.analytical_dataset.m1_contract import (
    CANDIDATE_FIELDS,
    DATASET_VERSION,
    DEVELOPMENT_ENTRY_MAX,
    ENTRY_AUDIT_FIELDS,
    ENTRY_STATES,
    ESTIMATOR_FIELDS,
    FEATURE_FIELDS,
    WATERFALL_STEPS,
)
from credit_risk.analytical_dataset.m1_features import (
    build_feature_values,
    contractual_age_from_maturity,
    estimator_matrix,
    feature_is_missing,
)
from credit_risk.core.months import parse_iso_month


class M1EntryError(Exception):
    """Safe construction failure. Messages never include row contents."""


AUDIT_FLAG_FIELDS = tuple(name for name in ENTRY_AUDIT_FIELDS if name.startswith("flag_"))


def _bool_token(value: bool) -> str:
    return "true" if value else "false"


def _unique_map(rows: list[dict[str, str]], label: str) -> dict[str, dict[str, str]]:
    mapped: dict[str, dict[str, str]] = {}
    for row in rows:
        key = str(row.get("loan_identifier") or "").strip()
        if not key:
            raise M1EntryError(f"{label} contains a blank key")
        if key in mapped:
            raise M1EntryError(f"{label} contains duplicate keys")
        mapped[key] = row
    return mapped


def _entry_month_in_development(month: str) -> bool:
    try:
        parsed = parse_iso_month(month)
    except (ValueError, AttributeError):
        return False
    try:
        latest = parse_iso_month(DEVELOPMENT_ENTRY_MAX)
    except (ValueError, AttributeError):
        return False
    return parsed <= latest and parsed.year < 2019


def build_entry_objects(
    index_rows: list[dict[str, str]],
    population_rows: list[dict[str, str]],
    *,
    run_id: str,
    index_version: str,
) -> dict[str, Any]:
    """Build the three M1.1 objects from index and population views only."""
    index_map = _unique_map(index_rows, "index")
    population_map = _unique_map(population_rows, "population view")
    extra_population = set(population_map) - set(index_map)
    if extra_population:
        raise M1EntryError("population view contains keys absent from the index")

    audit_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []

    for key in sorted(index_map):
        index_row = index_map[key]
        population_row = population_map.get(key, {})
        month = str(index_row.get("entry_month") or "")
        if not _entry_month_in_development(month):
            raise M1EntryError("index contains a decision month outside the development boundary")
        classified = classify_entry(index_row, population_row)
        vintage = str(index_row.get("source_vintage") or "")
        features = build_feature_values(population_row, vintage, key) if population_row else {
            "flag_ltv_outside_vintage_range": False,
            "flag_ltv_outside_documented_domain": False,
            "flag_disclosure_regime_unknown": True,
            "flag_borrower_count_unexpected_encoding": False,
        }
        entry_month = None
        try:
            entry_month = parse_iso_month(classified["entry_month"])
        except (ValueError, AttributeError):
            entry_month = None
        contractual_age = contractual_age_from_maturity(
            entry_month,
            population_row.get("maturity_date") if population_row else "",
            population_row.get("original_loan_term") if population_row else "",
        )
        unmodified = not classified["flag_modified_current"] and not classified["flag_modified_prior"]
        contractual_mismatch = (
            unmodified
            and classified["reported_age"] is not None
            and contractual_age is not None
            and classified["reported_age"] != contractual_age
        )
        audit = {
            "index_version": index_version,
            "run_id": run_id,
            "dataset_version": DATASET_VERSION,
            "loan_identifier": key,
            "entry_month": classified["entry_month"],
            "disposition": classified["entry_state"],
            "exclusive_reason": classified["exclusive_reason"],
            "source_vintage": vintage,
            **{name: classified.get(name, False) for name in classified if name.startswith("flag_")},
            "flag_contractual_age_mismatch": contractual_mismatch,
            "flag_ltv_outside_vintage_range": bool(features.get("flag_ltv_outside_vintage_range")),
            "flag_ltv_outside_documented_domain": bool(features.get("flag_ltv_outside_documented_domain")),
            "flag_disclosure_regime_unknown": bool(features.get("flag_disclosure_regime_unknown")),
            "flag_borrower_count_unexpected_encoding": bool(
                features.get("flag_borrower_count_unexpected_encoding")
            ),
            "entry_upb": classified["entry_upb"],
            "entry_upb_missing": classified["entry_upb_missing"],
            "reported_age": classified["reported_age"],
            "first_payment_gap": classified["first_payment_gap"],
            "contractual_age": contractual_age,
        }
        audit_rows.append(audit)

        if classified["entry_state"] != "eligible":
            continue
        raw_upb = "" if not population_row else str(population_row.get("entry_current_actual_upb") or "").strip()
        candidate_rows.append(
            {
                "index_version": index_version,
                "run_id": run_id,
                "dataset_version": DATASET_VERSION,
                "loan_identifier": key,
                "decision_month": classified["entry_month"],
                "entry_upb": raw_upb,
                "age_at_most_six": _bool_token(bool(classified["flag_age_le_6"])),
            }
        )
        feature_row = {
            "index_version": index_version,
            "run_id": run_id,
            "dataset_version": DATASET_VERSION,
            "loan_identifier": key,
            "decision_month": classified["entry_month"],
        }
        for name in ESTIMATOR_FIELDS:
            feature_row[name] = features.get(name)
        feature_rows.append(feature_row)

    matrix = estimator_matrix(
        [{name: row.get(name) for name in (*FEATURE_FIELDS,)} for row in feature_rows]
    )
    summary = summarize_entries(audit_rows, candidate_rows, feature_rows)
    return {
        "audit_rows": audit_rows,
        "candidate_rows": candidate_rows,
        "feature_rows": feature_rows,
        "estimator_matrix": matrix,
        "summary": summary,
    }


def _add_upb(total: Decimal, amount: Decimal | None, missing: bool) -> Decimal:
    if missing or amount is None:
        return total
    return total + amount


def summarize_entries(
    audit_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    indexed_n = len(audit_rows)
    exclusive = Counter()
    overlapping = Counter()
    by_state = {state: {"n": 0, "upb": Decimal("0"), "n_missing_upb": 0} for state in ENTRY_STATES}
    monthly: dict[str, dict[str, Any]] = {}
    missing_features = {name: 0 for name in ESTIMATOR_FIELDS}
    age_le_6 = 0
    eligible_upb = Decimal("0")
    indexed_upb = Decimal("0")
    contractual_mismatches = 0
    ltv_range_flags = 0
    borrower_encoding_flags = 0
    unmodified_contractual_checked = 0

    for row in audit_rows:
        exclusive[row["exclusive_reason"]] += 1
        month = row["entry_month"]
        monthly.setdefault(
            month,
            {
                "indexed_n": 0,
                "eligible_n": 0,
                "excluded_n": 0,
                "pending_n": 0,
                "indexed_upb": Decimal("0"),
                "eligible_upb": Decimal("0"),
            },
        )
        monthly[month]["indexed_n"] += 1
        monthly[month][f"{row['disposition']}_n"] += 1
        amount = row.get("entry_upb")
        missing = bool(row.get("entry_upb_missing"))
        if missing or amount is None:
            by_state[row["disposition"]]["n_missing_upb"] += 1
        else:
            indexed_upb += amount
            monthly[month]["indexed_upb"] += amount
            by_state[row["disposition"]]["upb"] += amount
            if row["disposition"] == "eligible":
                monthly[month]["eligible_upb"] += amount
        by_state[row["disposition"]]["n"] += 1
        for name in AUDIT_FLAG_FIELDS:
            if row.get(name):
                overlapping[name] += 1
        if row.get("flag_contractual_age_mismatch"):
            contractual_mismatches += 1
        if row.get("flag_ltv_outside_vintage_range"):
            ltv_range_flags += 1
        if row.get("flag_borrower_count_unexpected_encoding"):
            borrower_encoding_flags += 1
        if (
            not row.get("flag_modified_current")
            and not row.get("flag_modified_prior")
            and row.get("contractual_age") is not None
            and row.get("reported_age") is not None
        ):
            unmodified_contractual_checked += 1

    if len(candidate_rows) != by_state["eligible"]["n"] or len(feature_rows) != by_state["eligible"]["n"]:
        raise M1EntryError("eligible audit rows do not match candidates and features")

    candidate_keys = [(row["loan_identifier"], row["decision_month"]) for row in candidate_rows]
    feature_keys = [(row["loan_identifier"], row["decision_month"]) for row in feature_rows]
    if candidate_keys != feature_keys:
        raise M1EntryError("candidate and feature keys or months do not match")
    if len(set(candidate_keys)) != len(candidate_keys):
        raise M1EntryError("candidate keys are not unique")

    for feature_row, candidate in zip(feature_rows, candidate_rows, strict=True):
        amount, missing = parse_money(candidate["entry_upb"])
        if not missing and amount is not None:
            eligible_upb += amount
        if candidate["age_at_most_six"] == "true":
            age_le_6 += 1
        for name in ESTIMATOR_FIELDS:
            if feature_is_missing(name, feature_row.get(name)):
                missing_features[name] += 1

    if indexed_n != by_state["eligible"]["n"] + by_state["excluded"]["n"] + by_state["pending"]["n"]:
        raise M1EntryError("indexed loans do not equal eligible + excluded + pending")

    monthly_ok = True
    monthly_serialized = {}
    for month in sorted(monthly):
        block = monthly[month]
        if block["indexed_n"] != block["eligible_n"] + block["excluded_n"] + block["pending_n"]:
            monthly_ok = False
        monthly_serialized[month] = {
            "indexed_n": block["indexed_n"],
            "eligible_n": block["eligible_n"],
            "excluded_n": block["excluded_n"],
            "pending_n": block["pending_n"],
            "indexed_upb": money_str(block["indexed_upb"]),
            "eligible_upb": money_str(block["eligible_upb"]),
        }

    remaining_n = indexed_n
    waterfall = [{"step": "indexed", "removed_n": 0, "remaining_n": remaining_n}]
    waterfall_removed = {
        "inconsistent_key_or_month": exclusive["inconsistent_key_or_month"],
        "inactive_at_entry": exclusive["inactive_at_entry"],
        "nonpositive_or_missing_upb": exclusive["nonpositive_entry_upb"],
        "status_not_00": exclusive["status_not_00"],
        "modified_at_entry": exclusive["modified_at_entry"],
        "pending_indeterminate": by_state["pending"]["n"],
    }
    for step in WATERFALL_STEPS[1:]:
        if step == "eligible":
            waterfall.append({"step": step, "removed_n": 0, "remaining_n": by_state["eligible"]["n"]})
            continue
        removed = waterfall_removed[step]
        remaining_n -= removed
        waterfall.append({"step": step, "removed_n": removed, "remaining_n": remaining_n})

    return {
        "dataset_version": DATASET_VERSION,
        "n_index": indexed_n,
        "n_eligible": by_state["eligible"]["n"],
        "n_excluded": by_state["excluded"]["n"],
        "n_pending": by_state["pending"]["n"],
        "index_upb": money_str(indexed_upb),
        "eligible_upb": money_str(by_state["eligible"]["upb"]),
        "eligible_candidate_upb": money_str(eligible_upb),
        "n_age_le_6": age_le_6,
        "exclusive_reasons": dict(sorted(exclusive.items())),
        "overlapping_flags": dict(sorted(overlapping.items())),
        "waterfall": waterfall,
        "feature_missing": missing_features,
        "n_contractual_age_mismatch": contractual_mismatches,
        "n_unmodified_contractual_age_checked": unmodified_contractual_checked,
        "n_ltv_outside_vintage_range": ltv_range_flags,
        "n_ltv_outside_documented_domain": sum(
            1 for row in audit_rows if row.get("flag_ltv_outside_documented_domain")
        ),
        "n_disclosure_regime_unknown": sum(1 for row in audit_rows if row.get("flag_disclosure_regime_unknown")),
        "n_borrower_count_unexpected_encoding": borrower_encoding_flags,
        "monthly": monthly_serialized,
        "monthly_reconciliation_ok": monthly_ok,
        "candidate_feature_keys_match": True,
        "one_entry_per_key": True,
    }


def storage_audit_row(row: dict[str, Any]) -> dict[str, str]:
    stored = {}
    for name in ENTRY_AUDIT_FIELDS:
        value = row.get(name, "")
        if isinstance(value, bool):
            stored[name] = _bool_token(value)
        else:
            stored[name] = "" if value is None else str(value)
    return stored


def storage_candidate_row(row: dict[str, Any]) -> dict[str, str]:
    return {name: "" if row.get(name) is None else str(row.get(name)) for name in CANDIDATE_FIELDS}


def storage_feature_row(row: dict[str, Any]) -> dict[str, str]:
    stored = {}
    for name in FEATURE_FIELDS:
        value = row.get(name)
        stored[name] = "" if value is None else str(value)
    return stored


def substantive_payload(
    audit_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Stable comparison payload. Run metadata is excluded."""
    return {
        "audit": [
            {
                "loan_identifier": row["loan_identifier"],
                "entry_month": row["entry_month"],
                "disposition": row["disposition"],
                "exclusive_reason": row["exclusive_reason"],
                "flags": {name: bool(row.get(name)) for name in AUDIT_FLAG_FIELDS},
            }
            for row in audit_rows
        ],
        "candidates": [
            {
                "loan_identifier": row["loan_identifier"],
                "decision_month": row["decision_month"],
                "entry_upb": row["entry_upb"],
                "age_at_most_six": row["age_at_most_six"],
            }
            for row in candidate_rows
        ],
        "features": [
            {
                "loan_identifier": row["loan_identifier"],
                "decision_month": row["decision_month"],
                **{name: row.get(name) for name in ESTIMATOR_FIELDS},
            }
            for row in feature_rows
        ],
    }
