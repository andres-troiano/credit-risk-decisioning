"""Synthetic checks that M1.2 and M0.3 verified-exit definitions stay distinct."""

from __future__ import annotations

from decimal import Decimal

from credit_risk.analytical_dataset.m1_outcomes import classify_loan_outcome
from credit_risk.analytical_dataset.m12_contract import (
    REFERENCE_EARLY_N,
    REFERENCE_EARLY_N_UPB,
    REFERENCE_M12_EARLY_N,
    REFERENCE_M12_EARLY_N_UPB,
    REFERENCE_MONTH24_VERIFIED_N,
    REFERENCE_MONTH24_VERIFIED_N_UPB,
    REFERENCE_N,
)


def _row(
    loan_id: str,
    *,
    period: str,
    offset: int,
    status: str = "00",
    zb: str = "",
    zb_date: str = "",
) -> dict[str, str]:
    return {
        "index_version": "synthetic",
        "loan_identifier": loan_id,
        "entry_month": "2015-01",
        "period": period,
        "months_since_entry": str(offset),
        "current_loan_delinquency_status": status,
        "current_actual_upb": "100000.00",
        "zero_balance_code": zb,
        "zero_balance_effective_date": zb_date,
    }


def _complete_history(loan_id: str) -> list[dict[str, str]]:
    periods = [
        ("2015-02", 1),
        ("2015-03", 2),
        ("2015-04", 3),
        ("2015-05", 4),
        ("2015-06", 5),
        ("2015-07", 6),
        ("2015-08", 7),
        ("2015-09", 8),
        ("2015-10", 9),
        ("2015-11", 10),
        ("2015-12", 11),
        ("2016-01", 12),
        ("2016-02", 13),
        ("2016-03", 14),
        ("2016-04", 15),
        ("2016-05", 16),
        ("2016-06", 17),
        ("2016-07", 18),
        ("2016-08", 19),
        ("2016-09", 20),
        ("2016-10", 21),
        ("2016-11", 22),
        ("2016-12", 23),
        ("2017-01", 24),
    ]
    return [_row(loan_id, period=period, offset=offset) for period, offset in periods]


def _classify(loan_id: str, rows: list[dict[str, str]]) -> dict:
    return classify_loan_outcome(
        loan_identifier=loan_id,
        decision_month="2015-01",
        followup_rows=rows,
    )


def _count_definitions(outcomes: list[dict]) -> dict[str, int]:
    early = 0
    month24 = 0
    comparable = 0
    negatives = 0
    for outcome in outcomes:
        if outcome["outcome_state"] == "N":
            negatives += 1
        if outcome["early_payoff"] == "true":
            early += 1
        if (
            outcome["outcome_state"] == "N"
            and outcome["exit_code"] == "01"
            and outcome["exit_offset"] == "24"
            and outcome["primary_reason"] == "complete_event_free_horizon"
        ):
            month24 += 1
        if outcome["outcome_state"] == "N" and outcome["exit_code"] == "01":
            comparable += 1
    return {
        "early": early,
        "month24": month24,
        "comparable": comparable,
        "negatives": negatives,
    }


def test_reference_partition_sums_exactly() -> None:
    assert REFERENCE_M12_EARLY_N + REFERENCE_MONTH24_VERIFIED_N == REFERENCE_EARLY_N
    assert (
        Decimal(REFERENCE_M12_EARLY_N_UPB) + Decimal(REFERENCE_MONTH24_VERIFIED_N_UPB)
        == Decimal(REFERENCE_EARLY_N_UPB)
    )
    assert REFERENCE_EARLY_N < REFERENCE_N
    assert REFERENCE_M12_EARLY_N < REFERENCE_N
    assert REFERENCE_MONTH24_VERIFIED_N < REFERENCE_N


def test_definitions_are_counted_independently_on_synthetic_loans() -> None:
    early_rows = _complete_history("SYN-REC-EARLY")[:6]
    early_rows[-1] = _row(
        "SYN-REC-EARLY",
        period="2015-07",
        offset=6,
        zb="01",
        zb_date="201507",
    )
    month24_rows = _complete_history("SYN-REC-M24")
    month24_rows[-1] = _row(
        "SYN-REC-M24",
        period="2017-01",
        offset=24,
        zb="01",
        zb_date="201701",
    )
    month24_only = [
        _row(
            "SYN-REC-ONLY24",
            period="2017-01",
            offset=24,
            zb="01",
            zb_date="201701",
        )
    ]
    outcomes = [
        _classify("SYN-REC-EARLY", early_rows),
        _classify("SYN-REC-M24", month24_rows),
        _classify("SYN-REC-ONLY24", month24_only),
    ]
    counts = _count_definitions(outcomes)
    assert outcomes[0]["outcome_state"] == "N"
    assert outcomes[0]["early_payoff"] == "true"
    assert outcomes[1]["outcome_state"] == "N"
    assert outcomes[1]["early_payoff"] == "false"
    assert outcomes[1]["primary_reason"] == "complete_event_free_horizon"
    assert outcomes[2]["outcome_state"] == "U"
    assert outcomes[2]["binary_label"] is None
    assert outcomes[2]["early_payoff"] == "false"
    assert counts["early"] == 1
    assert counts["month24"] == 1
    assert counts["comparable"] == 2
    assert counts["early"] + counts["month24"] == counts["comparable"]
    assert counts["negatives"] == 2
