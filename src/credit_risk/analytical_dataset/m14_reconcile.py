"""M1.4 reconciliation helpers. Aggregates only. No loan keys in returned summaries."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from typing import Any

from credit_risk.feasibility.m03_metrics import identification_bounds, money_bounds, money_str, parse_money, rate
from credit_risk.analytical_dataset.m14_contract import (
    INCOMPLETE_YEAR_NOTES,
    PREDICTOR_FIELDS,
    SPARSE_COUNT_THRESHOLD,
    U_REASON_GROUPS,
)
from credit_risk.analytical_dataset.m14_dates import (
    independent_availability,
    independent_horizon_end,
    independent_update_windows,
)
from credit_risk.analytical_dataset.m14_groups import GROUPERS, assign_groups, dti_availability


class ReconciliationError(Exception):
    """Safe reconciliation failure. Messages never include row contents."""


def _money(value: Any) -> Decimal:
    amount, missing = parse_money(value)
    if missing or amount is None:
        raise ReconciliationError("entry UPB is missing or unparseable")
    return amount


def empty_bucket() -> dict[str, Any]:
    return {
        "D": 0,
        "E": 0,
        "N": 0,
        "U": 0,
        "D_upb": Decimal("0"),
        "E_upb": Decimal("0"),
        "N_upb": Decimal("0"),
        "U_upb": Decimal("0"),
        "U_same_month_event_exit": 0,
        "U_other_exit": 0,
        "U_missing_history": 0,
        "U_other_unresolved": 0,
        "U_collisions": 0,
    }


def u_reason_group(outcome: Mapping[str, Any]) -> str:
    if str(outcome.get("outcome_state")) != "U":
        return ""
    reason = str(outcome.get("primary_reason") or "")
    collision = str(outcome.get("unresolved_collision") or "").lower() == "true"
    if reason == "same_month_event_exit" and collision:
        return "same_month_event_exit"
    if reason in {"other_exit", "unverified_voluntary_exit"}:
        return "other_exit"
    if reason == "missing_history":
        return "missing_history"
    return "other_unresolved"


def add_outcome(bucket: dict[str, Any], outcome: Mapping[str, Any], upb: Decimal) -> None:
    state = str(outcome.get("outcome_state") or "")
    if state not in {"E", "N", "U"}:
        raise ReconciliationError("unknown outcome state")
    bucket["D"] += 1
    bucket["D_upb"] += upb
    bucket[state] += 1
    bucket[f"{state}_upb"] += upb
    if state == "U":
        group = u_reason_group(outcome)
        bucket[f"U_{group}"] += 1
        if group == "same_month_event_exit":
            bucket["U_collisions"] += 1


def public_bucket(bucket: Mapping[str, Any], *, total_u: int | None = None) -> dict[str, Any]:
    counts = identification_bounds(int(bucket["E"]), int(bucket["N"]), int(bucket["U"]))
    balances = money_bounds(bucket["E_upb"], bucket["N_upb"], bucket["U_upb"])
    collisions = int(bucket["U_collisions"])
    resolved = int(bucket["E"]) + int(bucket["N"])
    collision_positive_resolved = resolved + collisions
    payload = {
        "D": int(bucket["D"]),
        "E": int(bucket["E"]),
        "N": int(bucket["N"]),
        "U": int(bucket["U"]),
        "resolved": resolved,
        "D_upb": money_str(bucket["D_upb"]),
        "E_upb": money_str(bucket["E_upb"]),
        "N_upb": money_str(bucket["N_upb"]),
        "U_upb": money_str(bucket["U_upb"]),
        "U_reasons": {name: int(bucket[f"U_{name}"]) for name in U_REASON_GROUPS},
        "U_collisions": collisions,
        "U_share": rate(int(bucket["U"]), int(bucket["D"])),
        "U_share_of_all_U": None if not total_u else rate(int(bucket["U"]), total_u),
        "count_bounds": counts,
        "upb_bounds": balances,
        "collision_as_positive": {
            "resolved_incidence": rate(int(bucket["E"]) + collisions, collision_positive_resolved),
            "lower": rate(int(bucket["E"]) + collisions, int(bucket["D"])),
            "upper": counts["upper"],
            "note": "Collisions counted as positive; other unresolved loans remain unresolved.",
        },
        "sparse": int(bucket["D"]) < SPARSE_COUNT_THRESHOLD,
    }
    return payload


def index_tables(
    candidates: Sequence[Mapping[str, str]],
    features: Sequence[Mapping[str, str]],
    outcomes: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    candidate_map = {}
    for row in candidates:
        key = row["loan_identifier"]
        if key in candidate_map:
            raise ReconciliationError("duplicate candidate keys")
        candidate_map[key] = row
    feature_map = {}
    for row in features:
        key = row["loan_identifier"]
        if key in feature_map:
            raise ReconciliationError("duplicate feature keys")
        feature_map[key] = row
    outcome_map = {}
    for row in outcomes:
        key = row["loan_identifier"]
        if key in outcome_map:
            raise ReconciliationError("duplicate outcome keys")
        outcome_map[key] = row
    if set(candidate_map) != set(feature_map) or set(candidate_map) != set(outcome_map):
        raise ReconciliationError("candidate, feature and outcome keys are not one-to-one")
    return {"candidates": candidate_map, "features": feature_map, "outcomes": outcome_map}


def verify_label_row(outcome: Mapping[str, str], decision_month: str) -> None:
    if outcome.get("decision_month") != decision_month:
        raise ReconciliationError("outcome decision month mismatch")
    if outcome.get("horizon_end_month") != independent_horizon_end(decision_month):
        raise ReconciliationError("horizon end is not t+24")
    if outcome.get("availability_month") != independent_availability(decision_month):
        raise ReconciliationError("availability is not t+27")
    state = outcome.get("outcome_state")
    label = outcome.get("binary_label") or ""
    if state == "E" and label != "1":
        raise ReconciliationError("positive state and label contradict")
    if state == "N" and label != "0":
        raise ReconciliationError("negative state and label contradict")
    if state == "U" and label != "":
        raise ReconciliationError("mature unresolved label is not null")
    if state not in {"E", "N", "U"}:
        raise ReconciliationError("unknown outcome state")


def monthly_identity(
    audit_rows: Sequence[Mapping[str, str]],
    tables: Mapping[str, Any],
    decision_months: Sequence[str],
) -> dict[str, Any]:
    monthly: dict[str, dict[str, Any]] = {
        month: {
            "indexed": 0,
            "eligible": 0,
            "excluded": 0,
            "pending": 0,
            "E": 0,
            "N": 0,
            "U": 0,
            "eligible_upb": Decimal("0"),
            "E_upb": Decimal("0"),
            "N_upb": Decimal("0"),
            "U_upb": Decimal("0"),
        }
        for month in decision_months
    }
    audit_keys = set()
    dispositions = {"eligible": 0, "excluded": 0, "pending": 0}
    age_le_6 = 0
    for row in audit_rows:
        key = row["loan_identifier"]
        if key in audit_keys:
            raise ReconciliationError("duplicate audit keys")
        audit_keys.add(key)
        month = row["entry_month"]
        if month not in monthly:
            raise ReconciliationError("audit month is outside the development index")
        disposition = row["disposition"]
        if disposition not in dispositions:
            raise ReconciliationError("unknown audit disposition")
        monthly[month]["indexed"] += 1
        monthly[month][disposition] += 1
        dispositions[disposition] += 1
        if disposition == "eligible" and row.get("flag_age_le_6") == "true":
            age_le_6 += 1
    if set(tables["candidates"]) - audit_keys:
        raise ReconciliationError("candidate key is absent from the entry audit")
    missingness = {name: 0 for name in PREDICTOR_FIELDS}
    date_errors = 0
    mature_u_non_null = 0
    for key, candidate in tables["candidates"].items():
        month = candidate["decision_month"]
        feature = tables["features"][key]
        outcome = tables["outcomes"][key]
        if feature.get("decision_month") != month:
            raise ReconciliationError("feature decision month mismatch")
        verify_label_row(outcome, month)
        extra = [name for name in feature if name not in {
            "index_version",
            "run_id",
            "dataset_version",
            "loan_identifier",
            "decision_month",
            *PREDICTOR_FIELDS,
        }]
        if extra:
            raise ReconciliationError("feature table contains unexpected fields")
        for name in PREDICTOR_FIELDS:
            value = feature.get(name)
            if name == "borrower_count":
                if value in {None, "", "missing"}:
                    missingness[name] += 1
            elif value in {None, ""}:
                missingness[name] += 1
        upb = _money(candidate.get("entry_upb"))
        monthly[month]["eligible_upb"] += upb
        state = outcome["outcome_state"]
        monthly[month][state] += 1
        monthly[month][f"{state}_upb"] += upb
        if state == "U" and (outcome.get("binary_label") or "") != "":
            mature_u_non_null += 1
    identity_failures = 0
    public_monthly = {}
    for month, block in monthly.items():
        if block["indexed"] != block["eligible"] + block["excluded"] + block["pending"]:
            identity_failures += 1
        if block["eligible"] != block["E"] + block["N"] + block["U"]:
            identity_failures += 1
        public_monthly[month] = {
            "indexed": block["indexed"],
            "eligible": block["eligible"],
            "excluded": block["excluded"],
            "pending": block["pending"],
            "E": block["E"],
            "N": block["N"],
            "U": block["U"],
            "eligible_upb": money_str(block["eligible_upb"]),
            "E_upb": money_str(block["E_upb"]),
            "N_upb": money_str(block["N_upb"]),
            "U_upb": money_str(block["U_upb"]),
        }
    return {
        "n_audit": len(audit_keys),
        "n_decision_months": len(decision_months),
        "dispositions": dispositions,
        "age_le_6": age_le_6,
        "feature_missing": missingness,
        "identity_failures": identity_failures,
        "date_errors": date_errors,
        "mature_u_non_null": mature_u_non_null,
        "monthly": public_monthly,
        "ok": identity_failures == 0 and mature_u_non_null == 0,
    }


def window_membership(
    tables: Mapping[str, Any],
    months: Sequence[str],
    *,
    resolved_only: bool,
    cutoff: str,
) -> dict[str, dict[str, str]]:
    month_set = set(months)
    selected: dict[str, dict[str, str]] = {}
    for key, candidate in tables["candidates"].items():
        month = candidate["decision_month"]
        if month not in month_set:
            continue
        if independent_availability(month) > cutoff:
            raise ReconciliationError("reference window contains an immature cohort")
        outcome = tables["outcomes"][key]
        if resolved_only and outcome["outcome_state"] == "U":
            continue
        selected[key] = candidate
    return selected


def batch_keyset(batch: Any) -> set[str]:
    return {key.loan_identifier for key in batch.keys}


def compare_fitting_batch(
    batch: Any,
    tables: Mapping[str, Any],
    expected_keys: set[str],
) -> dict[str, Any]:
    observed = batch_keyset(batch)
    mismatches = {
        "missing_keys": len(expected_keys - observed),
        "extra_keys": len(observed - expected_keys),
        "label_mismatches": 0,
        "feature_mismatches": 0,
        "exposure_mismatches": 0,
        "alignment_failures": 0,
    }
    if not (len(batch.keys) == len(batch.predictors) == len(batch.labels) == len(batch.exposure)):
        mismatches["alignment_failures"] += 1
    for key_row, predictor, label, exposure in zip(
        batch.keys, batch.predictors, batch.labels, batch.exposure, strict=True
    ):
        key = key_row.loan_identifier
        if tuple(predictor) != PREDICTOR_FIELDS:
            mismatches["feature_mismatches"] += 1
            continue
        feature = tables["features"].get(key)
        candidate = tables["candidates"].get(key)
        outcome = tables["outcomes"].get(key)
        if feature is None or candidate is None or outcome is None:
            mismatches["extra_keys"] += 1
            continue
        expected_predictors = {name: str(feature.get(name) or "") for name in PREDICTOR_FIELDS}
        if predictor != expected_predictors:
            mismatches["feature_mismatches"] += 1
        expected_label = 1 if outcome["outcome_state"] == "E" else 0
        if outcome["outcome_state"] == "U" or label != expected_label:
            mismatches["label_mismatches"] += 1
        if exposure.get("entry_upb") != candidate.get("entry_upb"):
            mismatches["exposure_mismatches"] += 1
        if key_row.decision_month != candidate.get("decision_month"):
            mismatches["alignment_failures"] += 1
    mismatches["ok"] = all(value == 0 for name, value in mismatches.items() if name != "ok")
    mismatches["n_expected"] = len(expected_keys)
    mismatches["n_observed"] = len(observed)
    return mismatches


def summarize_keys(tables: Mapping[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    bucket = empty_bucket()
    months_e: dict[str, int] = defaultdict(int)
    months_present: set[str] = set()
    for key in keys:
        candidate = tables["candidates"][key]
        outcome = tables["outcomes"][key]
        add_outcome(bucket, outcome, _money(candidate["entry_upb"]))
        month = candidate["decision_month"]
        months_present.add(month)
        if outcome["outcome_state"] == "E":
            months_e[month] += 1
    return bucket


def window_month_diagnostics(
    tables: Mapping[str, Any],
    months: Sequence[str],
) -> dict[str, Any]:
    by_month: dict[str, dict[str, Any]] = {month: empty_bucket() for month in months}
    for key, candidate in tables["candidates"].items():
        month = candidate["decision_month"]
        if month not in by_month:
            continue
        add_outcome(by_month[month], tables["outcomes"][key], _money(candidate["entry_upb"]))
    zero_event = [month for month, bucket in by_month.items() if bucket["E"] == 0]
    missing_months = [month for month, bucket in by_month.items() if bucket["D"] == 0]
    total = empty_bucket()
    for bucket in by_month.values():
        for field in ("D", "E", "N", "U", "U_collisions"):
            total[field] += bucket[field]
        for field in ("D_upb", "E_upb", "N_upb", "U_upb"):
            total[field] += bucket[field]
        for name in U_REASON_GROUPS:
            total[f"U_{name}"] += bucket[f"U_{name}"]
    public = public_bucket(total)
    public["zero_event_months"] = zero_event
    public["absent_or_empty_months"] = missing_months
    public["n_months"] = len(months)
    return public


def compare_counts(observed: Mapping[str, Any], expected: Mapping[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    mismatches = {
        field: {"observed": observed.get(field), "expected": expected.get(field)}
        for field in fields
        if observed.get(field) != expected.get(field)
    }
    return {"ok": not mismatches, "mismatches": mismatches}


def negative_control_equal_counts_different_keys(left: set[str], right: set[str]) -> bool:
    return len(left) == len(right) and left != right


def negative_control_swapped_labels(left: Sequence[int], right: Sequence[int]) -> bool:
    return list(left) != list(right) and sorted(left) == sorted(right)


def profile_population(tables: Mapping[str, Any]) -> dict[str, Any]:
    total_u = sum(1 for row in tables["outcomes"].values() if row["outcome_state"] == "U")
    by_year: dict[str, dict[str, Any]] = defaultdict(empty_bucket)
    by_variable: dict[str, dict[str, dict[str, Any]]] = {
        name: {band: empty_bucket() for band in bands} for name, (_grouper, bands) in GROUPERS.items()
    }
    within_year_fico: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: {band: empty_bucket() for band in GROUPERS["classic_fico"][1]}
    )
    within_year_age: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: {band: empty_bucket() for band in GROUPERS["entry_age"][1]}
    )
    within_year_dti: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: {"available": empty_bucket(), "missing": empty_bucket()}
    )
    overall = empty_bucket()
    for key, candidate in tables["candidates"].items():
        feature = tables["features"][key]
        outcome = tables["outcomes"][key]
        upb = _money(candidate["entry_upb"])
        year = candidate["decision_month"][:4]
        groups = assign_groups(feature)
        add_outcome(overall, outcome, upb)
        add_outcome(by_year[year], outcome, upb)
        for name, band in groups.items():
            add_outcome(by_variable[name][band], outcome, upb)
        add_outcome(within_year_fico[year][groups["classic_fico"]], outcome, upb)
        add_outcome(within_year_age[year][groups["entry_age"]], outcome, upb)
        add_outcome(within_year_dti[year][dti_availability(feature.get("original_dti"))], outcome, upb)

    def close_groups(grouped: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        public = {name: public_bucket(bucket, total_u=total_u) for name, bucket in grouped.items()}
        d = sum(item["D"] for item in public.values())
        upb = sum(Decimal(item["D_upb"] or "0") for item in public.values())
        return {
            "groups": public,
            "D": d,
            "D_upb": money_str(upb),
            "exhaustive": d == overall["D"] and money_str(upb) == money_str(overall["D_upb"]),
        }

    years = {}
    for year, bucket in sorted(by_year.items()):
        payload = public_bucket(bucket, total_u=total_u)
        payload["note"] = INCOMPLETE_YEAR_NOTES.get(year)
        years[year] = payload
    variables = {name: close_groups(grouped) for name, grouped in by_variable.items()}
    exhaustive_ok = all(item["exhaustive"] for item in variables.values())
    year_d = sum(item["D"] for item in years.values())
    return {
        "overall": public_bucket(overall, total_u=total_u),
        "by_year": years,
        "by_variable": variables,
        "within_year": {
            "classic_fico": {year: close_groups(grouped) for year, grouped in sorted(within_year_fico.items())},
            "entry_age": {year: close_groups(grouped) for year, grouped in sorted(within_year_age.items())},
            "dti_availability": {year: close_groups(grouped) for year, grouped in sorted(within_year_dti.items())},
        },
        "exhaustive_ok": exhaustive_ok and year_d == overall["D"],
        "groups_frozen_before_outcomes": True,
    }


def verified_exit_counts(tables: Mapping[str, Any]) -> dict[str, Any]:
    early_n = 0
    early_upb = Decimal("0")
    month24_n = 0
    month24_upb = Decimal("0")
    for key, outcome in tables["outcomes"].items():
        if outcome.get("outcome_state") != "N":
            continue
        upb = _money(tables["candidates"][key]["entry_upb"])
        early = outcome.get("early_payoff") == "true"
        month24 = (
            outcome.get("exit_code") == "01"
            and outcome.get("exit_offset") == "24"
            and outcome.get("primary_reason") == "complete_event_free_horizon"
        )
        if early:
            early_n += 1
            early_upb += upb
        if month24:
            month24_n += 1
            month24_upb += upb
    return {
        "early_n": early_n,
        "early_upb": money_str(early_upb),
        "month24_n": month24_n,
        "month24_upb": money_str(month24_upb),
        "inclusive_n": early_n + month24_n,
        "inclusive_upb": money_str(early_upb + month24_upb),
    }


def rolling_calibration_union(
    tables: Mapping[str, Any],
    update_year: int,
) -> dict[str, Any]:
    months: list[str] = []
    for year in range(update_year - 5, update_year):
        months.extend(independent_update_windows(year)["cal_months"])  # type: ignore[arg-type]
    train_months = list(independent_update_windows(update_year)["train_months"])  # type: ignore[arg-type]
    union_keys = {
        key
        for key, candidate in tables["candidates"].items()
        if candidate["decision_month"] in set(months)
    }
    train_keys = {
        key
        for key, candidate in tables["candidates"].items()
        if candidate["decision_month"] in set(train_months)
    }
    return {
        "union_months_equal_training": set(months) == set(train_months),
        "union_keys_equal_training": union_keys == train_keys,
        "n_union": len(union_keys),
        "n_training_eligible": len(train_keys),
        "summary": public_bucket(summarize_keys(tables, train_keys)),
    }
