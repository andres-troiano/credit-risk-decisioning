"""Invented M5.1 fixtures. No real paths or live readers."""

from __future__ import annotations

from credit_risk.held_out_evaluation.m51_access import SyntheticTables
from credit_risk.held_out_evaluation.m51_calendar import month_range, require_iso_month
from credit_risk.core.months import Month


INDEX_VERSION = "synthetic-m51"


def followup_rows(
    loan_identifier: str,
    entry_month: str,
    *,
    event_offset: int | None = None,
    payoff_offset: int | None = None,
    collision_offset: int | None = None,
    gap_offset: int | None = None,
    cure_after_event: bool = False,
    ambiguous_exit_offset: int | None = None,
    include_month_0: bool = False,
    include_month_25: bool = False,
    truncate_after: int | None = None,
) -> list[dict[str, str]]:
    entry = require_iso_month(entry_month)
    rows: list[dict[str, str]] = []
    offsets = list(range(1, 25))
    if include_month_0:
        offsets = [0] + offsets
    if include_month_25:
        offsets = offsets + [25]
    if truncate_after is not None:
        offsets = [offset for offset in offsets if offset <= truncate_after]
    for offset in offsets:
        if gap_offset is not None and offset == gap_offset:
            continue
        status = "00"
        zb = ""
        zb_date = ""
        if event_offset is not None and offset == event_offset:
            status = "03"
        if cure_after_event and event_offset is not None and offset > event_offset:
            status = "00"
        if payoff_offset is not None and offset == payoff_offset:
            zb = "01"
            zb_date = entry.add(offset).yyyymm()
        if collision_offset is not None and offset == collision_offset:
            status = "03"
            zb = "01"
            zb_date = entry.add(offset).yyyymm()
        if ambiguous_exit_offset is not None and offset == ambiguous_exit_offset:
            zb = "16"
            zb_date = entry.add(offset).yyyymm()
        period = entry.add(offset)
        rows.append(
            {
                "index_version": INDEX_VERSION,
                "loan_identifier": loan_identifier,
                "entry_month": entry_month,
                "period": period.iso(),
                "months_since_entry": str(offset),
                "current_loan_delinquency_status": status,
                "current_actual_upb": "100.00",
                "zero_balance_code": zb,
                "zero_balance_effective_date": zb_date,
            }
        )
    return rows


def feature_row(loan_identifier: str, month: str, *, fico: str = "720") -> dict[str, str]:
    return {
        "loan_identifier": loan_identifier,
        "decision_month": month,
        "classic_fico": fico,
        "original_ltv": "80",
        "original_dti": "35",
        "original_principal": "200000",
        "contractual_rate": "4.5",
        "original_term": "360",
        "loan_purpose": "P",
        "occupancy_status": "P",
        "borrower_count": "1",
        "entry_age": "3",
    }


def candidate_row(loan_identifier: str, month: str, upb: str = "100000.00") -> dict[str, object]:
    return {
        "loan_identifier": loan_identifier,
        "decision_month": month,
        "entry_upb": upb,
        "status": "00",
        "active": True,
        "modified_current": False,
        "modified_prior": False,
        "consistent_key_month": True,
    }


def build_tables(
    *,
    start: str = "2010-10",
    end: str = "2023-12",
    loans_per_month: int = 2,
    observed_cutoff: str = "2026-03",
    assessment_cutoff: str = "2026-03",
) -> SyntheticTables:
    candidates: dict[str, dict[str, object]] = {}
    features: dict[str, dict[str, str]] = {}
    followup: dict[str, list[dict[str, str]]] = {}
    for month in month_range(start, end):
        for index in range(loans_per_month):
            loan_id = f"SYN-{month.replace('-', '')}-{index}"
            candidates[loan_id] = candidate_row(loan_id, month)
            features[loan_id] = feature_row(loan_id, month, fico="700" if index == 0 else "740")
            event = 2 if index == 0 else None
            followup[loan_id] = followup_rows(loan_id, month, event_offset=event)
    return SyntheticTables(
        candidates=candidates,
        features=features,
        followup=followup,
        observed_cutoff=observed_cutoff,
        assessment_cutoff=assessment_cutoff,
    )


REPORTING_EVIDENCE = {
    "fields_checked": True,
    "codes_checked": True,
    "calendar_continuity": True,
    "ascertainment_preserved_through": "2025-12",
    "outcomes_profiled": False,
}


def tiny_metric_row(
    key: str,
    *,
    p_a: float,
    p_b: float,
    a_a: bool,
    a_b: bool,
    state: str,
    upb: str = "100.00",
    collision: bool = False,
) -> dict[str, object]:
    label = 1 if state == "E" else 0 if state == "N" else None
    return {
        "loan_identifier": key,
        "entry_upb": upb,
        "p_A": p_a,
        "p_B": p_b,
        "a_A": a_a,
        "a_B": a_b,
        "outcome_state": state,
        "binary_label": label,
        "unresolved_collision": collision,
    }


_ = Month
