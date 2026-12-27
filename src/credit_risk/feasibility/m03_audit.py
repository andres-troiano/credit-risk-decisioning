"""Development-only feasibility summaries. Outputs contain aggregates, never keys."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
from typing import Any, Iterable

from credit_risk.feasibility.m03_calendar import (
    iso_range,
    original_2007_history_note,
    scoring_months,
    update_windows,
)
from credit_risk.feasibility.m03_contract import (
    AGE_BINS,
    AUDIT_VERSION,
    CANDIDATE_PREDICTORS,
    DEVELOPMENT_UPDATE_YEARS,
    ENTRY_STATES,
    EXPECTED_BASIC_FAILURES,
    EXPECTED_COLLISIONS,
    EXPECTED_ELIGIBLE,
    EXPECTED_ENTRY_UPB,
    EXPECTED_FURTHER_MODIFIED,
    EXPECTED_INDEXED_LOANS,
    EXPECTED_NEGATIVE,
    EXPECTED_POSITIVE,
    EXPECTED_UNRESOLVED,
    EXPECTED_ZERO_HISTORY,
    LAUNCHES,
    STRUCTURAL_UPDATE_YEARS,
    WATERFALL_STEPS,
)
from credit_risk.feasibility.m03_eligibility import classify_entry, harmonize_borrower_count
from credit_risk.feasibility.m03_labels import (
    collision_without_earlier_positive,
    early_payoff_negative,
    primary_label,
    sensitivity_label,
    unresolved_reason,
)
from credit_risk.feasibility.m03_metrics import (
    identification_bounds,
    money_bounds,
    money_str,
    parse_money,
    truthy,
)

class M03AuditError(Exception):
    """Safe audit failure. Messages never include row contents."""


def _empty_counts() -> dict[str, Any]:
    return {
        "n": 0,
        "n_missing_upb": 0,
        "upb": Decimal("0"),
        "E": 0,
        "N": 0,
        "U": 0,
        "event_upb": Decimal("0"),
        "negative_upb": Decimal("0"),
        "unresolved_upb": Decimal("0"),
        "early_payoff_n": 0,
        "early_payoff_upb": Decimal("0"),
    }


def _add_loan(bucket: dict[str, Any], row: dict[str, Any], *, label: str | None = None) -> None:
    bucket["n"] += 1
    missing = bool(row["entry_upb_missing"])
    amount = row["entry_upb"]
    if missing or amount is None:
        bucket["n_missing_upb"] += 1
        amount = None
    else:
        bucket["upb"] += amount
    if label is None:
        return
    if label == "positive":
        bucket["E"] += 1
        if amount is not None:
            bucket["event_upb"] += amount
    elif label == "negative":
        bucket["N"] += 1
        if amount is not None:
            bucket["negative_upb"] += amount
        if row.get("early_payoff_negative"):
            bucket["early_payoff_n"] += 1
            if amount is not None:
                bucket["early_payoff_upb"] += amount
    else:
        bucket["U"] += 1
        if amount is not None:
            bucket["unresolved_upb"] += amount


def _serialize_bucket(bucket: dict[str, Any], *, with_labels: bool = False) -> dict[str, Any]:
    payload = {
        "n": bucket["n"],
        "n_missing_upb": bucket["n_missing_upb"],
        "upb": money_str(bucket["upb"]),
    }
    if with_labels:
        payload.update(
            {
                "E": bucket["E"],
                "resolved_negatives": bucket["N"],
                "U": bucket["U"],
                "early_payoff_negatives": bucket["early_payoff_n"],
                "early_payoff_upb": money_str(bucket["early_payoff_upb"]),
                "count_bounds": identification_bounds(bucket["E"], bucket["N"], bucket["U"]),
                "upb_bounds": money_bounds(
                    bucket["event_upb"],
                    bucket["negative_upb"],
                    bucket["unresolved_upb"],
                    missing_upb=bucket["n_missing_upb"],
                ),
            }
        )
    return payload


def _index_unique(rows: list[dict[str, str]], label: str) -> dict[str, dict[str, str]]:
    mapped: dict[str, dict[str, str]] = {}
    for row in rows:
        key = row["loan_identifier"]
        if key in mapped:
            raise M03AuditError(f"{label} contains duplicate keys")
        mapped[key] = row
    return mapped


def verify_join(
    *,
    index_rows: list[dict[str, str]],
    population_view: list[dict[str, str]],
    population_evidence: list[dict[str, str]],
    followup_evidence: list[dict[str, str]],
    run_id: str,
    index_version: str,
) -> None:
    index_map = _index_unique(index_rows, "index")
    view_map = _index_unique(population_view, "population view")
    pop_map = _index_unique(population_evidence, "population evidence")
    fu_map = _index_unique(followup_evidence, "follow-up evidence")
    keys = set(index_map)
    if set(view_map) != keys:
        raise M03AuditError("population view keys do not match the index")
    if set(pop_map) != keys:
        raise M03AuditError("population evidence keys do not match the index")
    if set(fu_map) != keys:
        raise M03AuditError("follow-up evidence keys do not match the index")
    for key, index_row in index_map.items():
        month = index_row["entry_month"]
        for mapped, name in (
            (view_map, "population view"),
            (pop_map, "population evidence"),
            (fu_map, "follow-up evidence"),
        ):
            if mapped[key].get("entry_month") != month:
                raise M03AuditError(f"{name} entry months do not match the index")
        if pop_map[key].get("run_id") != run_id or fu_map[key].get("run_id") != run_id:
            raise M03AuditError("evidence run identities are inconsistent")
        if (
            pop_map[key].get("index_version") != index_version
            or fu_map[key].get("index_version") != index_version
        ):
            raise M03AuditError("evidence index versions are inconsistent")


def reconcile_index_totals(
    index_rows: list[dict[str, str]],
    population_view: list[dict[str, str]],
    followup_evidence: list[dict[str, str]],
) -> dict[str, Any]:
    view_map = _index_unique(population_view, "population view")
    fu_map = _index_unique(followup_evidence, "follow-up evidence")
    total_upb = Decimal("0")
    missing_upb = 0
    n_pos = n_neg = n_unr = 0
    n_zero = 0
    n_zero_inactive = 0
    n_collisions = 0
    for index_row in index_rows:
        key = index_row["loan_identifier"]
        view = view_map[key]
        fu = fu_map[key]
        amount, missing = parse_money(view.get("entry_current_actual_upb"))
        if missing or amount is None:
            missing_upb += 1
        else:
            total_upb += amount
        state = fu.get("provisional_state")
        if state == "positive":
            n_pos += 1
        elif state == "negative":
            n_neg += 1
        else:
            n_unr += 1
        if truthy(fu.get("flag_zero_history")):
            n_zero += 1
            if str(view.get("entry_zero_balance_code") or "").strip():
                n_zero_inactive += 1
        if collision_without_earlier_positive(fu):
            n_collisions += 1
    observed = {
        "n_index": len(index_rows),
        "sum_entry_upb": money_str(total_upb),
        "n_missing_upb": missing_upb,
        "positive": n_pos,
        "negative": n_neg,
        "unresolved": n_unr,
        "zero_history": n_zero,
        "zero_history_inactive": n_zero_inactive,
        "collisions": n_collisions,
    }
    expected = {
        "n_index": EXPECTED_INDEXED_LOANS,
        "sum_entry_upb": EXPECTED_ENTRY_UPB,
        "positive": EXPECTED_POSITIVE,
        "negative": EXPECTED_NEGATIVE,
        "unresolved": EXPECTED_UNRESOLVED,
        "zero_history": EXPECTED_ZERO_HISTORY,
        "collisions": EXPECTED_COLLISIONS,
    }
    mismatches = {
        name: {"expected": expected[name], "observed": observed[name]}
        for name in expected
        if observed[name] != expected[name]
    }
    return {
        "observed": observed,
        "expected": expected,
        "ok": not mismatches and missing_upb == 0 and n_zero == n_zero_inactive,
        "mismatches": mismatches,
    }


def assemble_loan_rows(
    *,
    index_rows: list[dict[str, str]],
    population_view: list[dict[str, str]],
    followup_evidence: list[dict[str, str]],
    run_id: str,
    index_version: str,
) -> list[dict[str, Any]]:
    view_map = _index_unique(population_view, "population view")
    fu_map = _index_unique(followup_evidence, "follow-up evidence")
    rows: list[dict[str, Any]] = []
    for index_row in index_rows:
        key = index_row["loan_identifier"]
        entry = classify_entry(index_row, view_map[key])
        followup = fu_map[key]
        eligible = entry["entry_state"] == "eligible"
        label = primary_label(followup)
        rows.append(
            {
                **entry,
                "index_version": index_version,
                "run_id": run_id,
                "audit_version": AUDIT_VERSION,
                "label_state": label,
                "sensitivity_label": sensitivity_label(followup, eligible=eligible),
                "provisional_followup_state": followup.get("provisional_state"),
                "unresolved_reason": unresolved_reason(followup),
                "exit_code": str(followup.get("exit_code") or "").strip(),
                "collision_unresolved": collision_without_earlier_positive(followup),
                "early_payoff_negative": early_payoff_negative(followup),
                "zero_history": truthy(followup.get("flag_zero_history")),
                "classic_fico": view_map[key].get("classic_fico", ""),
                "original_ltv": view_map[key].get("original_ltv", ""),
                "original_dti": view_map[key].get("original_dti", ""),
                "original_upb": view_map[key].get("original_upb", ""),
                "original_interest_rate": view_map[key].get("original_interest_rate", ""),
                "original_loan_term": view_map[key].get("original_loan_term", ""),
                "loan_purpose": view_map[key].get("loan_purpose", ""),
                "occupancy_status": view_map[key].get("occupancy_status", ""),
                "number_of_borrowers": view_map[key].get("number_of_borrowers", ""),
                "vantagescore_4_0": view_map[key].get("vantagescore_4_0", ""),
                "entry_loan_age": view_map[key].get("entry_loan_age", ""),
                "borrower_count_harmonized": harmonize_borrower_count(
                    view_map[key].get("number_of_borrowers")
                ),
            }
        )
    return rows


def _feature_missing(name: str, token: str) -> bool:
    value = (token or "").strip()
    if value == "":
        return True
    if name in {"classic_fico", "vantagescore_4_0"} and value == "9999":
        return True
    if name in {"original_ltv", "original_dti"} and value == "999":
        return True
    if name == "loan_purpose" and value == "9":
        return True
    if name == "occupancy_status" and value == "9":
        return True
    if name == "number_of_borrowers" and value == "99":
        return True
    if name == "entry_loan_age":
        token = value.strip()
        return token == "" or not token.isdigit()
    return False


def summarize_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    indexed = _empty_counts()
    by_state = {state: _empty_counts() for state in ENTRY_STATES}
    overlapping = Counter()
    exclusive = Counter()
    exclusive_upb: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    monthly: dict[str, dict[str, Any]] = {}
    yearly: dict[str, dict[str, Any]] = {}
    age_before: dict[str, dict[str, Any]] = {bin_name: _empty_counts() for bin_name in AGE_BINS}
    age_after: dict[str, dict[str, Any]] = {bin_name: _empty_counts() for bin_name in AGE_BINS}
    age_year_before: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: {bin_name: _empty_counts() for bin_name in AGE_BINS}
    )
    age_year_after: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: {bin_name: _empty_counts() for bin_name in AGE_BINS}
    )
    unresolved_xtab: dict[str, Any] = defaultdict(lambda: defaultdict(lambda: Counter()))
    collisions = {
        "full_index": 0,
        "eligible": 0,
        "excluded": 0,
        "pending": 0,
    }
    age_exceptions = 0
    unmodified_age_checked = 0
    eligible_rows: list[dict[str, Any]] = []
    sensitivity_counts = _empty_counts()
    feature_eligible: dict[str, dict[str, int]] = {
        name: {"n": 0, "n_missing": 0} for name in (*CANDIDATE_PREDICTORS, "vantagescore_4_0")
    }
    borrower_harm = Counter()
    dti_missing_by_vintage: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "n_missing": 0})
    ltv_missing_by_vintage: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "n_missing": 0})
    fico_missing_by_vintage: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "n_missing": 0})
    zero_history = {"n": 0, "eligible": 0, "excluded": 0, "pending": 0, "inactive": 0}

    flag_names = [name for name in rows[0] if name.startswith("flag_")] if rows else []

    for row in rows:
        month = row["entry_month"]
        year = month[:4] if len(month) >= 4 else "unknown"
        monthly.setdefault(
            month,
            {
                "indexed": _empty_counts(),
                "eligible": _empty_counts(),
                "excluded": _empty_counts(),
                "pending": _empty_counts(),
            },
        )
        yearly.setdefault(
            year,
            {
                "indexed": _empty_counts(),
                "eligible": _empty_counts(),
                "excluded": _empty_counts(),
                "pending": _empty_counts(),
            },
        )
        _add_loan(indexed, row)
        _add_loan(by_state[row["entry_state"]], row)
        _add_loan(monthly[month]["indexed"], row)
        _add_loan(yearly[year]["indexed"], row)
        _add_loan(monthly[month][row["entry_state"]], row, label=row["label_state"] if row["entry_state"] == "eligible" else None)
        _add_loan(yearly[year][row["entry_state"]], row, label=row["label_state"] if row["entry_state"] == "eligible" else None)
        exclusive[row["exclusive_reason"]] += 1
        if not row["entry_upb_missing"] and row["entry_upb"] is not None:
            exclusive_upb[row["exclusive_reason"]] += row["entry_upb"]
        for name in flag_names:
            if row.get(name):
                overlapping[name] += 1
        _add_loan(age_before[row["age_bin"]], row)
        _add_loan(age_year_before[year][row["age_bin"]], row)
        if row.get("flag_age_exception"):
            age_exceptions += 1
        if (
            not row.get("flag_modified_current")
            and not row.get("flag_modified_prior")
            and row.get("expected_unmodified_age") is not None
            and row.get("reported_age") is not None
        ):
            unmodified_age_checked += 1
        if row["collision_unresolved"]:
            collisions["full_index"] += 1
            collisions[row["entry_state"]] += 1
        if row["zero_history"]:
            zero_history["n"] += 1
            zero_history[row["entry_state"]] += 1
            if row.get("flag_inactive_at_entry"):
                zero_history["inactive"] += 1
        if row["entry_state"] == "eligible":
            eligible_rows.append(row)
            _add_loan(age_after[row["age_bin"]], row, label=row["label_state"])
            _add_loan(age_year_after[year][row["age_bin"]], row, label=row["label_state"])
            _add_loan(sensitivity_counts, row, label=row["sensitivity_label"])
            if row["label_state"] == "unresolved":
                unresolved_xtab[row["unresolved_reason"] or "other"][year][row["exit_code"] or "none"] += 1
            for name in feature_eligible:
                feature_eligible[name]["n"] += 1
                if _feature_missing(name, str(row.get(name, ""))):
                    feature_eligible[name]["n_missing"] += 1
            borrower_harm[row["borrower_count_harmonized"]] += 1
            vintage = row.get("source_vintage") or "unknown"
            dti_missing_by_vintage[vintage]["n"] += 1
            ltv_missing_by_vintage[vintage]["n"] += 1
            fico_missing_by_vintage[vintage]["n"] += 1
            if _feature_missing("original_dti", str(row.get("original_dti", ""))):
                dti_missing_by_vintage[vintage]["n_missing"] += 1
            if _feature_missing("original_ltv", str(row.get("original_ltv", ""))):
                ltv_missing_by_vintage[vintage]["n_missing"] += 1
            if _feature_missing("classic_fico", str(row.get("classic_fico", ""))):
                fico_missing_by_vintage[vintage]["n_missing"] += 1

    eligible_labeled = _empty_counts()
    for row in eligible_rows:
        _add_loan(eligible_labeled, row, label=row["label_state"])

    age_le_6 = _empty_counts()
    for row in eligible_rows:
        if row.get("flag_age_le_6"):
            _add_loan(age_le_6, row, label=row["label_state"])

    n_index = indexed["n"]
    n_eligible = by_state["eligible"]["n"]
    n_excluded = by_state["excluded"]["n"]
    n_pending = by_state["pending"]["n"]
    if n_index != n_eligible + n_excluded + n_pending:
        raise M03AuditError("indexed loans do not equal eligible + excluded + pending")
    if n_eligible != eligible_labeled["E"] + eligible_labeled["N"] + eligible_labeled["U"]:
        raise M03AuditError("eligible loans do not equal E + N + U")

    monthly_ok = True
    monthly_serialized = {}
    for month in sorted(monthly):
        block = monthly[month]
        indexed_n = block["indexed"]["n"]
        parts = block["eligible"]["n"] + block["excluded"]["n"] + block["pending"]["n"]
        labels = block["eligible"]["E"] + block["eligible"]["N"] + block["eligible"]["U"]
        if indexed_n != parts or block["eligible"]["n"] != labels:
            monthly_ok = False
        monthly_serialized[month] = {
            "indexed": _serialize_bucket(block["indexed"]),
            "eligible": _serialize_bucket(block["eligible"], with_labels=True),
            "excluded": _serialize_bucket(block["excluded"]),
            "pending": _serialize_bucket(block["pending"]),
        }

    yearly_serialized = {}
    for year in sorted(yearly):
        block = yearly[year]
        yearly_serialized[year] = {
            "indexed": _serialize_bucket(block["indexed"]),
            "eligible": _serialize_bucket(block["eligible"], with_labels=True),
            "excluded": _serialize_bucket(block["excluded"]),
            "pending": _serialize_bucket(block["pending"]),
            "eligible_share_of_index": None
            if n_index == 0
            else round(block["eligible"]["n"] / block["indexed"]["n"], 6)
            if block["indexed"]["n"]
            else None,
        }

    basic_failures = (
        exclusive["inconsistent_key_or_month"]
        + exclusive["inactive_at_entry"]
        + exclusive["nonpositive_entry_upb"]
        + exclusive["status_not_00"]
    )
    further_modified = exclusive["modified_at_entry"]

    waterfall = []
    remaining_n = n_index
    remaining_upb = indexed["upb"]
    waterfall.append({"step": "indexed", "remaining_n": remaining_n, "remaining_upb": money_str(remaining_upb)})
    for step in WATERFALL_STEPS[1:]:
        if step == "eligible":
            waterfall.append(
                {
                    "step": step,
                    "removed_n": 0,
                    "remaining_n": n_eligible,
                    "remaining_upb": money_str(by_state["eligible"]["upb"]),
                }
            )
            continue
        if step == "nonpositive_or_missing_upb":
            removed = exclusive["nonpositive_entry_upb"]
            removed_upb = exclusive_upb["nonpositive_entry_upb"]
        elif step == "pending_indeterminate":
            removed = n_pending
            removed_upb = by_state["pending"]["upb"]
        else:
            removed = exclusive[step]
            removed_upb = exclusive_upb[step]
        remaining_n -= removed
        remaining_upb -= removed_upb
        waterfall.append(
            {
                "step": step,
                "removed_n": removed,
                "removed_upb": money_str(removed_upb),
                "remaining_n": remaining_n,
                "remaining_upb": money_str(remaining_upb),
            }
        )

    month_stats = {
        month: monthly[month]["eligible"]
        for month in monthly
    }
    calendar = build_calendar_support(month_stats, eligible_rows)

    unique_launch_months: dict[str, set[str]] = {}
    launch_maps = []
    for launch in LAUNCHES:
        months = scoring_months(launch["scoring_start"], launch["scoring_end"])
        unique_launch_months[str(launch["launch"])] = set(months)
        scoring_diag = score_month_diagnostics(month_stats, months) if launch["empirical"] else {
            "empirical_support": "unverified",
            "scoring_months": months,
        }
        launch_maps.append(
            {
                "launch": launch["launch"],
                "role": launch["role"],
                "scoring_start": launch["scoring_start"],
                "scoring_end": launch["scoring_end"],
                "update_years": list(launch["updates"]),
                "n_scoring_months": len(months),
                "scoring": scoring_diag,
            }
        )

    overlap_pairs = []
    launch_ids = [str(item["launch"]) for item in LAUNCHES if item["empirical"]]
    for i, left in enumerate(launch_ids):
        for right in launch_ids[i + 1 :]:
            shared = sorted(unique_launch_months[left] & unique_launch_months[right])
            overlap_pairs.append(
                {
                    "launches": [int(left), int(right)],
                    "n_shared_scoring_months": len(shared),
                    "shared_months": shared,
                    "note": "Shared months are listed once. Do not pool duplicate decisions.",
                }
            )

    age_share_by_year = {}
    for year, block in yearly.items():
        eligible_n = block["eligible"]["n"]
        shares = {}
        for bin_name in AGE_BINS:
            n_bin = age_year_after[year][bin_name]["n"]
            shares[bin_name] = {
                "n": n_bin,
                "share": None if eligible_n == 0 else round(n_bin / eligible_n, 6),
            }
        age_share_by_year[year] = shares

    return {
        "audit_version": AUDIT_VERSION,
        "n_index": n_index,
        "n_eligible": n_eligible,
        "n_excluded": n_excluded,
        "n_pending": n_pending,
        "index_upb": money_str(indexed["upb"]),
        "eligible_upb": money_str(by_state["eligible"]["upb"]),
        "excluded_upb": money_str(by_state["excluded"]["upb"]),
        "pending_upb": money_str(by_state["pending"]["upb"]),
        "missing_upb": indexed["n_missing_upb"],
        "expectation": {
            "basic_failures": EXPECTED_BASIC_FAILURES,
            "further_modified": EXPECTED_FURTHER_MODIFIED,
            "eligible": EXPECTED_ELIGIBLE,
            "observed_basic_failures": basic_failures,
            "observed_further_modified": further_modified,
            "observed_eligible": n_eligible,
            "observed_pending": n_pending,
            "matches": (
                basic_failures == EXPECTED_BASIC_FAILURES
                and further_modified == EXPECTED_FURTHER_MODIFIED
                and n_eligible == EXPECTED_ELIGIBLE
                and n_pending == 0
            ),
        },
        "waterfall": waterfall,
        "exclusive_reasons": {
            reason: {"n": exclusive[reason], "upb": money_str(exclusive_upb[reason])}
            for reason in sorted(exclusive)
        },
        "overlapping_flags": dict(sorted(overlapping.items())),
        "eligible_labels": _serialize_bucket(eligible_labeled, with_labels=True),
        "collision_sensitivity": {
            "primary": _serialize_bucket(eligible_labeled, with_labels=True),
            "eligible_collisions_as_positive": _serialize_bucket(sensitivity_counts, with_labels=True),
            "collisions": collisions,
        },
        "zero_history": zero_history,
        "monthly": monthly_serialized,
        "monthly_reconciliation_ok": monthly_ok,
        "yearly": yearly_serialized,
        "age": {
            "before_eligibility": {
                name: _serialize_bucket(age_before[name]) for name in AGE_BINS
            },
            "after_eligibility": {
                name: _serialize_bucket(age_after[name], with_labels=True) for name in AGE_BINS
            },
            "after_by_year": {
                year: {name: _serialize_bucket(age_year_after[year][name], with_labels=True) for name in AGE_BINS}
                for year in sorted(age_year_after)
            },
            "before_by_year": {
                year: {name: _serialize_bucket(age_year_before[year][name]) for name in AGE_BINS}
                for year in sorted(age_year_before)
            },
            "eligible_share_by_year": age_share_by_year,
            "unmodified_age_checked": unmodified_age_checked,
            "age_exceptions": age_exceptions,
            "sensitivity_age_le_6": _serialize_bucket(age_le_6, with_labels=True),
            "primary_no_age_cap": True,
        },
        "unresolved_crosstab": {
            reason: {
                year: dict(codes)
                for year, codes in sorted(years.items())
            }
            for reason, years in sorted(unresolved_xtab.items())
        },
        "features": {
            "eligible_coverage": feature_eligible,
            "borrower_count_harmonized": dict(borrower_harm),
            "dti_missing_by_vintage": {k: dti_missing_by_vintage[k] for k in sorted(dti_missing_by_vintage)},
            "ltv_missing_by_vintage": {k: ltv_missing_by_vintage[k] for k in sorted(ltv_missing_by_vintage)},
            "classic_fico_missing_by_vintage": {
                k: fico_missing_by_vintage[k] for k in sorted(fico_missing_by_vintage)
            },
            "candidate_predictors": list(CANDIDATE_PREDICTORS),
            "excluded_from_predictors": [
                "vantagescore_4_0",
                "entry_current_actual_upb",
                "entry_delinquency_status",
                "loan_identifier",
            ],
            "notes": [
                "Classic FICO is the origination score. VantageScore 4.0 is excluded on this extract.",
                "Original LTV disclosed range changed for 2018Q2 originations.",
                "DTI missingness stays explicit. HARP is not claimed as the cause without a released indicator.",
                "Borrower count is harmonized to one, multiple or missing across the 2018Q2 encoding change.",
                "Entry UPB is reserved for exposure. Entry status is reserved for eligibility.",
                "Entry loan age is a candidate predictor known at selection. No primary age cap is applied.",
            ],
        },
        "calendar": calendar,
        "launches": launch_maps,
        "launch_overlap": overlap_pairs,
        "original_2007": original_2007_history_note(),
    }


def _window_stats(month_stats: dict[str, dict[str, Any]], months: Iterable[str]) -> dict[str, Any]:
    bucket = _empty_counts()
    present = 0
    absent = []
    zero_event_months = []
    single_class_months = []
    incomplete = []
    for month in months:
        stats = month_stats.get(month)
        if stats is None or stats["n"] == 0:
            absent.append(month)
            continue
        present += 1
        bucket["n"] += stats["n"]
        bucket["n_missing_upb"] += stats["n_missing_upb"]
        bucket["upb"] += stats["upb"]
        bucket["E"] += stats["E"]
        bucket["N"] += stats["N"]
        bucket["U"] += stats["U"]
        bucket["event_upb"] += stats["event_upb"]
        bucket["negative_upb"] += stats["negative_upb"]
        bucket["unresolved_upb"] += stats["unresolved_upb"]
        bucket["early_payoff_n"] += stats["early_payoff_n"]
        bucket["early_payoff_upb"] += stats["early_payoff_upb"]
        if stats["E"] == 0:
            zero_event_months.append(month)
        resolved = stats["E"] + stats["N"]
        if resolved == 0 or stats["E"] == 0 or stats["N"] == 0:
            single_class_months.append(month)
        if stats["n"] < 100:
            incomplete.append(month)
    expected = list(months)
    serialized = _serialize_bucket(bucket, with_labels=True)
    resolved = bucket["E"] + bucket["N"]
    unresolved_share = None if bucket["n"] == 0 else round(bucket["U"] / bucket["n"], 6)
    single_class_window = resolved == 0 or bucket["E"] == 0 or bucket["N"] == 0
    return {
        "expected_months": len(expected),
        "present_months": present,
        "absent_months": absent,
        "incomplete_months_lt_100_eligible": incomplete,
        "coverage_complete": present == len(expected) and not absent,
        "eligible": serialized["n"],
        "resolved": resolved,
        "E": bucket["E"],
        "N": bucket["N"],
        "U": bucket["U"],
        "unresolved_share": unresolved_share,
        "upb": serialized["upb"],
        "count_bounds": serialized["count_bounds"],
        "upb_bounds": serialized["upb_bounds"],
        "months_with_zero_events": zero_event_months,
        "single_class_or_empty_months": single_class_months,
        "single_class_window": single_class_window,
        "n_missing_upb": bucket["n_missing_upb"],
        "early_payoff_negatives": bucket["early_payoff_n"],
    }


def score_month_diagnostics(month_stats: dict[str, dict[str, Any]], months: list[str]) -> dict[str, Any]:
    missing = []
    single_class = []
    zero_event = []
    for month in months:
        stats = month_stats.get(month)
        if stats is None or stats["n"] == 0:
            missing.append(month)
            continue
        if stats["E"] == 0:
            zero_event.append(month)
        resolved = stats["E"] + stats["N"]
        if resolved == 0 or stats["E"] == 0 or stats["N"] == 0:
            single_class.append(month)
    return {
        "n_scoring_months": len(months),
        "missing_or_empty_months": missing,
        "single_class_months": single_class,
        "months_with_zero_events": zero_event,
    }


def build_calendar_support(
    month_stats: dict[str, dict[str, Any]],
    eligible_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    development_rows = []
    weakest = None
    for year in DEVELOPMENT_UPDATE_YEARS:
        windows = update_windows(year)
        train = _window_stats(month_stats, windows["train_months"])
        cal = _window_stats(month_stats, windows["cal_months"])
        row = {
            "update_year": year,
            "T": windows["T"],
            "m": windows["m"],
            "train_start": windows["train_start"],
            "train_end": windows["train_end"],
            "cal_start": windows["cal_start"],
            "cal_end": windows["cal_end"],
            "windows_disjoint": True,
            "training": train,
            "calibration": cal,
        }
        development_rows.append(row)
        key = (cal["E"], cal["resolved"], year)
        if weakest is None or key < (weakest["calibration"]["E"], weakest["calibration"]["resolved"], weakest["update_year"]):
            weakest = row

    structural = []
    for year in (2007, *STRUCTURAL_UPDATE_YEARS):
        windows = update_windows(year)
        structural.append(
            {
                "update_year": year,
                "T": windows["T"],
                "m": windows["m"],
                "train_start": windows["train_start"],
                "train_end": windows["train_end"],
                "cal_start": windows["cal_start"],
                "cal_end": windows["cal_end"],
                "empirical_support": "unverified",
                "reason": (
                    "insufficient_history"
                    if year == 2007
                    else "reserved_period_calendar_and_metadata_only"
                ),
            }
        )

    age_sensitivity_windows = []
    eligible_by_month: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible_rows:
        eligible_by_month[row["entry_month"]].append(row)
    for year in DEVELOPMENT_UPDATE_YEARS:
        windows = update_windows(year)
        for role, months in (("training", windows["train_months"]), ("calibration", windows["cal_months"])):
            main = _empty_counts()
            young = _empty_counts()
            for month in months:
                for row in eligible_by_month.get(month, []):
                    _add_loan(main, row, label=row["label_state"])
                    if row.get("flag_age_le_6"):
                        _add_loan(young, row, label=row["label_state"])
            age_sensitivity_windows.append(
                {
                    "update_year": year,
                    "window": role,
                    "start": months[0],
                    "end": months[-1],
                    "main": _serialize_bucket(main, with_labels=True),
                    "age_le_6": _serialize_bucket(young, with_labels=True),
                }
            )

    january_2008 = update_windows(2008)
    january_2021 = update_windows(2021)
    return {
        "development_updates": development_rows,
        "structural_updates": structural,
        "weakest_calibration_window": {
            "update_year": None if weakest is None else weakest["update_year"],
            "cal_start": None if weakest is None else weakest["cal_start"],
            "cal_end": None if weakest is None else weakest["cal_end"],
            "E": None if weakest is None else weakest["calibration"]["E"],
            "N": None if weakest is None else weakest["calibration"]["N"],
            "U": None if weakest is None else weakest["calibration"]["U"],
            "resolved": None if weakest is None else weakest["calibration"]["resolved"],
            "single_class_window": None if weakest is None else weakest["calibration"]["single_class_window"],
        },
        "january_2008_check": {
            "train_start": january_2008["train_start"],
            "train_end": january_2008["train_end"],
            "cal_start": january_2008["cal_start"],
            "cal_end": january_2008["cal_end"],
            "matches_protocol": (
                january_2008["train_start"] == "1999-10"
                and january_2008["train_end"] == "2004-09"
                and january_2008["cal_start"] == "2004-10"
                and january_2008["cal_end"] == "2005-09"
            ),
        },
        "january_2021_check": {
            "m": january_2021["m"],
            "matches_protocol": january_2021["m"] == "2018-09",
            "empirical_support": "unverified",
        },
        "age_sensitivity_identical_periods": age_sensitivity_windows,
        "support_rule": {
            "hard_rule": (
                "A calibration window with only one resolved class cannot support "
                "the proposed two-parameter calibration. Training and calibration "
                "windows are never silently extended."
            ),
            "numerical_event_threshold": "deferred_to_m2",
            "m2_required_diagnostics": [
                "calibration slope and intercept on the development window",
                "log loss versus an intercept-only mapping",
                "sensitivity of the mapping when unresolved loans are treated as all negative versus all positive",
                "month-level class counts inside the 12-month calibration window",
            ],
            "common_fallback": (
                "If a calibration window is single-class, or if M2 later declares "
                "the fit unstable, both recalibration and retraining keep the "
                "previous mapping for that update. Neither strategy receives a "
                "longer window."
            ),
            "larger_sample": (
                "Recommend a larger development sample only for a specific sparse-"
                "event window that more loans could fill. Additional loans cannot "
                "recover unavailable 1998 history."
            ),
        },
    }


def evidence_row_for_storage(row: dict[str, Any]) -> dict[str, str]:
    return {
        "index_version": row["index_version"],
        "run_id": row["run_id"],
        "audit_version": row["audit_version"],
        "loan_identifier": row["loan_identifier"],
        "entry_month": row["entry_month"],
        "entry_state": row["entry_state"],
        "exclusive_reason": row["exclusive_reason"],
        "label_state": row["label_state"],
        "provisional_followup_state": str(row["provisional_followup_state"]),
        "unresolved_reason": row["unresolved_reason"],
        "entry_upb": "" if row["entry_upb"] is None else format(row["entry_upb"], "f"),
        "entry_upb_missing": "true" if row["entry_upb_missing"] else "false",
        "age_bin": row["age_bin"],
        "reported_age": "" if row["reported_age"] is None else str(row["reported_age"]),
        "first_payment_gap": "" if row["first_payment_gap"] is None else str(row["first_payment_gap"]),
        "collision_unresolved": "true" if row["collision_unresolved"] else "false",
        "early_payoff_negative": "true" if row["early_payoff_negative"] else "false",
        "zero_history": "true" if row["zero_history"] else "false",
    }


def public_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Drop bulky monthly tables from the CLI-facing payload; they stay in artifacts."""
    compact = dict(summary)
    compact.pop("monthly", None)
    compact["n_decision_months"] = len(summary.get("monthly") or {})
    return compact
