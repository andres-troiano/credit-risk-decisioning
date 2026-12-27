"""M5 entry adapter. Reuses M1 rules without lifting the development cutoff."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from credit_risk.feasibility.m03_eligibility import classify_entry, harmonize_borrower_count
from credit_risk.analytical_dataset.m1_features import disclosure_regime
from credit_risk.held_out_evaluation.m51_calendar import month_range
from credit_risk.held_out_evaluation.m52_contract import (
    FITTING_HISTORY_END,
    FITTING_HISTORY_START,
    INDEX_VERSION,
    SCORING_END,
    SCORING_START,
    StructuralStop,
)
from credit_risk.held_out_evaluation.m52_reader import KeyLookback
from credit_risk.core.months import parse_yyyymm


TARGET_ENTRY_MONTHS = frozenset(
    month_range(FITTING_HISTORY_START, SCORING_END)
)
FITTING_MONTHS = frozenset(month_range(FITTING_HISTORY_START, FITTING_HISTORY_END))
SCORING_MONTHS = frozenset(month_range(SCORING_START, SCORING_END))


def exact_upb_from_text(raw: Any) -> str:
    if isinstance(raw, float):
        raise StructuralStop("entry UPB must come from source text")
    text = "" if raw is None else str(raw).strip()
    if not text:
        raise StructuralStop("entry UPB text is missing")
    try:
        amount = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise StructuralStop("entry UPB text is not an exact decimal") from exc
    if not amount.is_finite() or amount <= 0:
        raise StructuralStop("entry UPB text is not strictly positive")
    return text


def _index_row(key: str, state: KeyLookback) -> dict[str, str]:
    month = parse_yyyymm(state.first_period)
    if month is None:
        raise StructuralStop("first period is malformed")
    vintage = "" if state.origination is None else str(state.origination.get("source_vintage") or "")
    return {
        "index_version": INDEX_VERSION,
        "loan_identifier": key,
        "entry_month": month.iso(),
        "source_vintage": vintage,
        "origination_linked": "true" if state.origination is not None else "false",
        "conflicting_first_records": "true" if state.conflicting_first_records else "false",
        "duplicate_first_month_rows": "true" if state.duplicate_first_month_rows else "false",
    }


def _population_row(key: str, state: KeyLookback) -> dict[str, str]:
    month = parse_yyyymm(state.first_period)
    if month is None or state.entry is None:
        raise StructuralStop("entry evidence is missing")
    orig = state.origination or {}
    return {
        "loan_identifier": key,
        "entry_month": month.iso(),
        "origination_linked": "true" if state.origination is not None else "false",
        "conflicting_first_records": "true" if state.conflicting_first_records else "false",
        "duplicate_first_month_rows": "true" if state.duplicate_first_month_rows else "false",
        "entry_current_actual_upb": state.entry.get("current_actual_upb", ""),
        "entry_delinquency_status": state.entry.get("current_loan_delinquency_status", ""),
        "entry_loan_age": state.entry.get("loan_age", ""),
        "entry_modification_flag": state.entry.get("modification_flag", ""),
        "entry_zero_balance_code": state.entry.get("zero_balance_code", ""),
        "entry_zero_balance_effective_date": state.entry.get("zero_balance_effective_date", ""),
        "first_payment_date": orig.get("first_payment_date", ""),
        "maturity_date": orig.get("maturity_date", ""),
        "number_of_borrowers": orig.get("number_of_borrowers", ""),
        "classic_fico": orig.get("classic_fico", ""),
        "original_dti": orig.get("original_dti", ""),
        "original_ltv": orig.get("original_ltv", ""),
        "original_interest_rate": orig.get("original_interest_rate", ""),
        "loan_purpose": orig.get("loan_purpose", ""),
        "original_loan_term": orig.get("original_loan_term", ""),
        "occupancy_status": orig.get("occupancy_status", ""),
        "original_upb": orig.get("original_upb", ""),
        "source_vintage": orig.get("source_vintage", ""),
    }


def build_structural_index(keys: dict[str, KeyLookback]) -> dict[str, Any]:
    eligible: list[dict[str, str]] = []
    excluded_early = 0
    excluded_other = 0
    pending = 0
    lookback_only = 0
    borrower_regimes = {"pre_2018q2": 0, "from_2018q2": 0, "unknown": 0}
    monthly: dict[str, dict[str, Any]] = {}
    for key in sorted(keys):
        state = keys[key]
        index_row = _index_row(key, state)
        month = index_row["entry_month"]
        if month < FITTING_HISTORY_START:
            excluded_early += 1
            lookback_only += 1
            continue
        if month not in TARGET_ENTRY_MONTHS:
            excluded_other += 1
            continue
        population = _population_row(key, state)
        classified = classify_entry(index_row, population)
        monthly.setdefault(
            month,
            {
                "entry_n": 0,
                "entry_upb": Decimal("0"),
                "eligible_n": 0,
                "eligible_upb": Decimal("0"),
                "excluded_n": 0,
                "excluded_upb": Decimal("0"),
                "pending_n": 0,
            },
        )
        monthly[month]["entry_n"] += 1
        upb_text = None
        raw_upb = population["entry_current_actual_upb"]
        try:
            upb_text = exact_upb_from_text(raw_upb)
            monthly[month]["entry_upb"] += Decimal(upb_text)
        except StructuralStop:
            upb_text = None
        if classified["entry_state"] == "pending":
            pending += 1
            monthly[month]["pending_n"] += 1
            continue
        if classified["entry_state"] != "eligible":
            excluded_other += 1
            monthly[month]["excluded_n"] += 1
            if upb_text is not None:
                monthly[month]["excluded_upb"] += Decimal(upb_text)
            continue
        if upb_text is None:
            raise StructuralStop("entry UPB text is missing")
        regime = disclosure_regime(key, population.get("source_vintage", ""))
        borrower_regimes[regime if regime in borrower_regimes else "unknown"] += 1
        uses = []
        if month in FITTING_MONTHS:
            uses.append("fitting_history")
        if month in SCORING_MONTHS:
            uses.append("scoring_eligibility")
        eligible.append(
            {
                "loan_identifier": key,
                "decision_month": month,
                "entry_upb": upb_text,
                "uses": ",".join(uses),
                "borrower_count": harmonize_borrower_count(population.get("number_of_borrowers")),
                "borrower_regime": regime,
            }
        )
        monthly[month]["eligible_n"] += 1
        monthly[month]["eligible_upb"] += Decimal(upb_text)
    overlap = [
        row
        for row in eligible
        if "fitting_history" in row["uses"] and "scoring_eligibility" in row["uses"]
    ]
    return {
        "n_keys_seen": len(keys),
        "n_eligible": len(eligible),
        "n_excluded_early": excluded_early,
        "n_excluded_other": excluded_other,
        "n_pending": pending,
        "n_lookback_only": lookback_only,
        "n_overlap_fitting_and_scoring": len(overlap),
        "borrower_regimes": borrower_regimes,
        "eligible": eligible,
        "monthly": {
            month: {
                "entry_n": block["entry_n"],
                "entry_upb": format(block["entry_upb"], "f"),
                "eligible_n": block["eligible_n"],
                "eligible_upb": format(block["eligible_upb"], "f"),
                "excluded_n": block["excluded_n"],
                "excluded_upb": format(block["excluded_upb"], "f"),
                "pending_n": block["pending_n"],
            }
            for month, block in sorted(monthly.items())
        },
        "one_entry_per_key": True,
        "development_cutoff_lifted": False,
    }
