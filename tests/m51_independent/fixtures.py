"""Invented SYN- fixtures for M5.1 independent verification.

All identifiers use the SYN- prefix. UPB values are decimal strings.
"""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
from typing import Any

from oracle import (
    absolute_selected,
    h6_band,
    metric_pool_endpoints,
    parse_upb,
    select_pool,
)

FEATURES = {
    "classic_fico": 720,
    "original_ltv": 80,
    "original_dti": 35,
    "original_principal": "180000.00",
    "contractual_rate": 4.5,
    "original_term": 360,
    "loan_purpose": "P",
    "occupancy_status": "P",
    "borrower_count": 1,
}


def loan_row(
    loan_identifier: str,
    decision_month: str,
    *,
    entry_upb: str,
    p_f: float,
    p_c: float,
    p_r: float,
    m_f: float,
    m_c: float,
    m_r: float,
    outcome_state: str,
    entry_age: int = 3,
    mature: bool = True,
    unresolved_collision: bool = False,
) -> dict[str, Any]:
    binary = 1 if outcome_state == "E" else 0 if outcome_state == "N" else None
    row = {
        "loan_identifier": loan_identifier,
        "decision_month": decision_month,
        "entry_upb": entry_upb,
        "entry_age": entry_age,
        **FEATURES,
        "predicted_probability_F": p_f,
        "predicted_probability_C": p_c,
        "predicted_probability_R": p_r,
        "oriented_margin_F": m_f,
        "oriented_margin_C": m_c,
        "oriented_margin_R": m_r,
        "outcome_state": outcome_state,
        "binary_label": binary,
        "mature": mature,
        "unresolved_collision": unresolved_collision,
    }
    return row


def scoring_view(row: dict[str, Any]) -> dict[str, Any]:
    omit = {
        "outcome_state",
        "binary_label",
        "mature",
        "unresolved_collision",
    }
    return {k: v for k, v in row.items() if k not in omit}


def metric_loan(
    loan_identifier: str,
    *,
    a_A: int,
    a_B: int,
    p_A: float,
    p_B: float,
    upb: str,
    outcome_state: str,
    collision: bool = False,
    entry_age: int = 4,
) -> dict[str, Any]:
    return {
        "loan_identifier": loan_identifier,
        "a_A": a_A,
        "a_B": a_B,
        "p_A": p_A,
        "p_B": p_B,
        "upb": upb,
        "entry_upb": upb,
        "outcome_state": outcome_state,
        "unresolved_collision": collision,
        "entry_age": entry_age,
    }


# ----- Case 3 selection pools -----

P_EQ = 0.0093
P_BELOW = 0.009299999999999998
P_ABOVE = 0.009300000000000001

SELECTION_EQUALITY = [
    loan_row(
        "SYN-SEL-EQ",
        "2021-03",
        entry_upb="100000.00",
        p_f=P_EQ,
        p_c=P_EQ,
        p_r=P_EQ,
        m_f=0.10,
        m_c=0.10,
        m_r=0.11,
        outcome_state="N",
    ),
    loan_row(
        "SYN-SEL-BELOW",
        "2021-03",
        entry_upb="110000.00",
        p_f=P_BELOW,
        p_c=P_BELOW,
        p_r=P_BELOW,
        m_f=0.09,
        m_c=0.09,
        m_r=0.08,
        outcome_state="N",
    ),
    loan_row(
        "SYN-SEL-ABOVE",
        "2021-03",
        entry_upb="120000.00",
        p_f=P_ABOVE,
        p_c=P_ABOVE,
        p_r=P_ABOVE,
        m_f=0.12,
        m_c=0.12,
        m_r=0.13,
        outcome_state="E",
    ),
    loan_row(
        "SYN-SEL-EDGE-LOW",
        "2021-03",
        entry_upb="130000.00",
        p_f=0.00744,
        p_c=0.00744,
        p_r=0.00744,
        m_f=0.07,
        m_c=0.07,
        m_r=0.06,
        outcome_state="N",
    ),
    loan_row(
        "SYN-SEL-EDGE-HIGH",
        "2021-03",
        entry_upb="140000.00",
        p_f=0.01116,
        p_c=0.01116,
        p_r=0.01116,
        m_f=0.14,
        m_c=0.14,
        m_r=0.15,
        outcome_state="N",
    ),
]

# N=6, quota=(4*6)//5=4. Two-way margin tie broken by string key.
SELECTION_QUOTA_TIES = [
    loan_row(
        "SYN-Q-C",
        "2021-04",
        entry_upb="101000.00",
        p_f=0.004,
        p_c=0.004,
        p_r=0.020,
        m_f=0.50,
        m_c=0.50,
        m_r=0.90,
        outcome_state="N",
    ),
    loan_row(
        "SYN-Q-A",
        "2021-04",
        entry_upb="102000.00",
        p_f=0.004,
        p_c=0.004,
        p_r=0.003,
        m_f=0.10,
        m_c=0.10,
        m_r=0.20,
        outcome_state="N",
    ),
    loan_row(
        "SYN-Q-B",
        "2021-04",
        entry_upb="103000.00",
        p_f=0.004,
        p_c=0.004,
        p_r=0.003,
        m_f=0.10,
        m_c=0.10,
        m_r=0.20,
        outcome_state="E",
    ),
    loan_row(
        "SYN-Q-D",
        "2021-04",
        entry_upb="104000.00",
        p_f=0.020,
        p_c=0.020,
        p_r=0.004,
        m_f=0.30,
        m_c=0.30,
        m_r=0.10,
        outcome_state="N",
    ),
    loan_row(
        "SYN-Q-E",
        "2021-04",
        entry_upb="105000.00",
        p_f=0.020,
        p_c=0.020,
        p_r=0.004,
        m_f=0.40,
        m_c=0.40,
        m_r=0.40,
        outcome_state="N",
    ),
    loan_row(
        "SYN-Q-F",
        "2021-04",
        entry_upb="106000.00",
        p_f=0.020,
        p_c=0.020,
        p_r=0.004,
        m_f=0.60,
        m_c=0.60,
        m_r=0.50,
        outcome_state="U",
    ),
]

SELECTION_QUOTA_TIES_SHUFFLED = list(reversed(SELECTION_QUOTA_TIES))

# Probability ties with distinct margins: quota follows margins, not probabilities.
SELECTION_PROB_TIES = [
    loan_row(
        "SYN-PT-2",
        "2021-05",
        entry_upb="100000.00",
        p_f=0.008,
        p_c=0.008,
        p_r=0.008,
        m_f=0.40,
        m_c=0.40,
        m_r=0.10,
        outcome_state="N",
    ),
    loan_row(
        "SYN-PT-1",
        "2021-05",
        entry_upb="100000.00",
        p_f=0.008,
        p_c=0.008,
        p_r=0.008,
        m_f=0.20,
        m_c=0.20,
        m_r=0.30,
        outcome_state="N",
    ),
    loan_row(
        "SYN-PT-3",
        "2021-05",
        entry_upb="100000.00",
        p_f=0.008,
        p_c=0.008,
        p_r=0.008,
        m_f=0.10,
        m_c=0.10,
        m_r=0.20,
        outcome_state="E",
    ),
    loan_row(
        "SYN-PT-4",
        "2021-05",
        entry_upb="100000.00",
        p_f=0.008,
        p_c=0.008,
        p_r=0.008,
        m_f=0.30,
        m_c=0.30,
        m_r=0.40,
        outcome_state="N",
    ),
    loan_row(
        "SYN-PT-5",
        "2021-05",
        entry_upb="100000.00",
        p_f=0.008,
        p_c=0.008,
        p_r=0.008,
        m_f=0.50,
        m_c=0.50,
        m_r=0.50,
        outcome_state="N",
    ),
]


# ----- Metric pools cases 4-17 -----

POOL_NO_U = [
    metric_loan("SYN-M4-1", a_A=1, a_B=1, p_A=0.02, p_B=0.03, upb="100.00", outcome_state="E"),
    metric_loan("SYN-M4-2", a_A=1, a_B=0, p_A=0.01, p_B=0.04, upb="200.00", outcome_state="N"),
    metric_loan("SYN-M4-3", a_A=0, a_B=1, p_A=0.05, p_B=0.02, upb="150.00", outcome_state="N"),
    metric_loan("SYN-M4-4", a_A=0, a_B=0, p_A=0.08, p_B=0.07, upb="180.00", outcome_state="E"),
]

POOL_ALL_U = [
    metric_loan("SYN-M5-1", a_A=1, a_B=0, p_A=0.02, p_B=0.05, upb="100.00", outcome_state="U"),
    metric_loan("SYN-M5-2", a_A=0, a_B=1, p_A=0.04, p_B=0.01, upb="250.00", outcome_state="U"),
    metric_loan("SYN-M5-3", a_A=1, a_B=1, p_A=0.03, p_B=0.03, upb="175.00", outcome_state="U"),
]

POOL_NO_SELECTION = [
    metric_loan("SYN-M6-1", a_A=0, a_B=0, p_A=0.02, p_B=0.03, upb="100.00", outcome_state="E"),
    metric_loan("SYN-M6-2", a_A=0, a_B=0, p_A=0.04, p_B=0.01, upb="200.00", outcome_state="N"),
    metric_loan("SYN-M6-3", a_A=0, a_B=0, p_A=0.05, p_B=0.06, upb="150.00", outcome_state="U"),
]

POOL_COMMON_ONLY = [
    metric_loan("SYN-M7-1", a_A=1, a_B=1, p_A=0.02, p_B=0.025, upb="100.00", outcome_state="E"),
    metric_loan("SYN-M7-2", a_A=1, a_B=1, p_A=0.01, p_B=0.015, upb="200.00", outcome_state="N"),
    metric_loan("SYN-M7-3", a_A=0, a_B=0, p_A=0.08, p_B=0.07, upb="150.00", outcome_state="N"),
    metric_loan("SYN-M7-4", a_A=1, a_B=1, p_A=0.03, p_B=0.02, upb="120.00", outcome_state="U"),
]

POOL_OPPOSITE_SWITCHES = [
    metric_loan("SYN-M8-1", a_A=1, a_B=0, p_A=0.02, p_B=0.04, upb="100.00", outcome_state="E"),
    metric_loan("SYN-M8-2", a_A=0, a_B=1, p_A=0.05, p_B=0.01, upb="300.00", outcome_state="N"),
    metric_loan("SYN-M8-3", a_A=1, a_B=1, p_A=0.03, p_B=0.03, upb="150.00", outcome_state="N"),
    metric_loan("SYN-M8-4", a_A=0, a_B=0, p_A=0.09, p_B=0.08, upb="80.00", outcome_state="E"),
]

POOL_UNEQUAL_DENOMS = [
    metric_loan("SYN-M9-1", a_A=1, a_B=1, p_A=0.02, p_B=0.02, upb="100.00", outcome_state="E"),
    metric_loan("SYN-M9-2", a_A=1, a_B=0, p_A=0.01, p_B=0.04, upb="200.00", outcome_state="N"),
    metric_loan("SYN-M9-3", a_A=1, a_B=0, p_A=0.015, p_B=0.05, upb="180.00", outcome_state="E"),
    metric_loan("SYN-M9-4", a_A=0, a_B=1, p_A=0.06, p_B=0.02, upb="90.00", outcome_state="N"),
    metric_loan("SYN-M9-5", a_A=0, a_B=0, p_A=0.07, p_B=0.07, upb="70.00", outcome_state="N"),
]

# Shared U selected by both; full denominators differ because of a dropped resolved loan.
POOL_SHARED_U_UNEQUAL = [
    metric_loan("SYN-M10-1", a_A=1, a_B=1, p_A=0.02, p_B=0.03, upb="100.00", outcome_state="U"),
    metric_loan("SYN-M10-2", a_A=1, a_B=1, p_A=0.01, p_B=0.01, upb="200.00", outcome_state="N"),
    metric_loan("SYN-M10-3", a_A=1, a_B=0, p_A=0.015, p_B=0.04, upb="150.00", outcome_state="E"),
    metric_loan("SYN-M10-4", a_A=0, a_B=0, p_A=0.08, p_B=0.08, upb="80.00", outcome_state="N"),
]

POOL_TIES = [
    metric_loan("SYN-M12-1", a_A=1, a_B=1, p_A=0.02, p_B=0.02, upb="100.00", outcome_state="E"),
    metric_loan("SYN-M12-2", a_A=1, a_B=0, p_A=0.02, p_B=0.02, upb="100.00", outcome_state="N"),
    metric_loan("SYN-M12-3", a_A=0, a_B=1, p_A=0.02, p_B=0.02, upb="100.00", outcome_state="N"),
]

POOL_ZERO_DENOMS = [
    metric_loan("SYN-M13-1", a_A=0, a_B=1, p_A=0.02, p_B=0.01, upb="100.00", outcome_state="E"),
    metric_loan("SYN-M13-2", a_A=0, a_B=1, p_A=0.03, p_B=0.02, upb="120.00", outcome_state="N"),
    metric_loan("SYN-M13-3", a_A=0, a_B=0, p_A=0.04, p_B=0.04, upb="90.00", outcome_state="U"),
]

# Opposite switches of U loans: uniform all-zero / all-one miss mixed extrema.
POOL_UNIFORM_MISS = [
    metric_loan("SYN-M14-1", a_A=1, a_B=0, p_A=0.02, p_B=0.05, upb="100.00", outcome_state="U"),
    metric_loan("SYN-M14-2", a_A=0, a_B=1, p_A=0.05, p_B=0.02, upb="100.00", outcome_state="U"),
    metric_loan("SYN-M14-3", a_A=1, a_B=1, p_A=0.03, p_B=0.03, upb="100.00", outcome_state="N"),
    metric_loan("SYN-M14-4", a_A=0, a_B=0, p_A=0.08, p_B=0.08, upb="100.00", outcome_state="E"),
]

POOL_WIDTH = [
    metric_loan("SYN-M15-1", a_A=1, a_B=0, p_A=0.02, p_B=0.08, upb="250.00", outcome_state="U"),
    metric_loan("SYN-M15-2", a_A=1, a_B=1, p_A=0.03, p_B=0.01, upb="400.00", outcome_state="U"),
    metric_loan("SYN-M15-3", a_A=0, a_B=1, p_A=0.04, p_B=0.015, upb="125.50", outcome_state="E"),
    metric_loan("SYN-M15-4", a_A=0, a_B=0, p_A=0.06, p_B=0.07, upb="80.00", outcome_state="N"),
]

# Quota F/C: identical membership. F/R and C/R therefore agree.
POOL_QUOTA_FC = [
    metric_loan("SYN-M16-1", a_A=1, a_B=1, p_A=0.004, p_B=0.004, upb="100.00", outcome_state="N"),
    metric_loan("SYN-M16-2", a_A=1, a_B=1, p_A=0.005, p_B=0.006, upb="200.00", outcome_state="E"),
    metric_loan("SYN-M16-3", a_A=1, a_B=1, p_A=0.007, p_B=0.003, upb="150.00", outcome_state="N"),
    metric_loan("SYN-M16-4", a_A=0, a_B=0, p_A=0.020, p_B=0.010, upb="180.00", outcome_state="E"),
    metric_loan("SYN-M16-5", a_A=0, a_B=0, p_A=0.030, p_B=0.025, upb="90.00", outcome_state="U"),
]

POOL_QUOTA_FR = [
    metric_loan("SYN-M16-1", a_A=1, a_B=1, p_A=0.004, p_B=0.003, upb="100.00", outcome_state="N"),
    metric_loan("SYN-M16-2", a_A=1, a_B=0, p_A=0.005, p_B=0.020, upb="200.00", outcome_state="E"),
    metric_loan("SYN-M16-3", a_A=1, a_B=1, p_A=0.007, p_B=0.004, upb="150.00", outcome_state="N"),
    metric_loan("SYN-M16-4", a_A=0, a_B=1, p_A=0.020, p_B=0.005, upb="180.00", outcome_state="E"),
    metric_loan("SYN-M16-5", a_A=0, a_B=0, p_A=0.030, p_B=0.040, upb="90.00", outcome_state="U"),
]

# C/R quota uses the same F/C membership on the A side as F/R because F and C share quota.
POOL_QUOTA_CR = [
    metric_loan("SYN-M16-1", a_A=1, a_B=1, p_A=0.004, p_B=0.003, upb="100.00", outcome_state="N"),
    metric_loan("SYN-M16-2", a_A=1, a_B=0, p_A=0.006, p_B=0.020, upb="200.00", outcome_state="E"),
    metric_loan("SYN-M16-3", a_A=1, a_B=1, p_A=0.003, p_B=0.004, upb="150.00", outcome_state="N"),
    metric_loan("SYN-M16-4", a_A=0, a_B=1, p_A=0.010, p_B=0.005, upb="180.00", outcome_state="E"),
    metric_loan("SYN-M16-5", a_A=0, a_B=0, p_A=0.025, p_B=0.040, upb="90.00", outcome_state="U"),
]

POOL_BASE_DECOMP = [
    metric_loan("SYN-M17-1", a_A=1, a_B=0, p_A=0.004, p_B=0.020, upb="1000.00", outcome_state="N"),
    metric_loan("SYN-M17-2", a_A=0, a_B=1, p_A=0.020, p_B=0.004, upb="400.00", outcome_state="E"),
    metric_loan("SYN-M17-3", a_A=1, a_B=1, p_A=0.005, p_B=0.006, upb="250.00", outcome_state="N"),
    metric_loan("SYN-M17-4", a_A=0, a_B=0, p_A=0.030, p_B=0.030, upb="100.00", outcome_state="E"),
    metric_loan("SYN-M17-5", a_A=1, a_B=0, p_A=0.003, p_B=0.010, upb="50.00", outcome_state="U"),
]


# Sparse months: some months have no resolved selections.
SPARSE_MONTHS = {
    "2021-01": [
        metric_loan("SYN-S-0101-1", a_A=1, a_B=1, p_A=0.02, p_B=0.03, upb="100.00", outcome_state="E"),
        metric_loan("SYN-S-0101-2", a_A=1, a_B=0, p_A=0.01, p_B=0.04, upb="80.00", outcome_state="N"),
    ],
    "2021-02": [
        metric_loan("SYN-S-0102-1", a_A=0, a_B=0, p_A=0.02, p_B=0.02, upb="100.00", outcome_state="U"),
        metric_loan("SYN-S-0102-2", a_A=1, a_B=1, p_A=0.03, p_B=0.03, upb="90.00", outcome_state="U"),
    ],
    "2021-03": [
        metric_loan("SYN-S-0103-1", a_A=1, a_B=1, p_A=0.02, p_B=0.01, upb="110.00", outcome_state="N"),
        metric_loan("SYN-S-0103-2", a_A=0, a_B=1, p_A=0.05, p_B=0.02, upb="70.00", outcome_state="E"),
    ],
}


def follow_up_row(
    loan_identifier: str,
    entry_month: str,
    months_since_entry: int,
    status: str,
    zb: str | None = None,
) -> dict[str, Any]:
    period_year = int(entry_month[:4])
    period_month = int(entry_month[5:7]) + months_since_entry
    while period_month > 12:
        period_month -= 12
        period_year += 1
    return {
        "loan_identifier": loan_identifier,
        "entry_month": entry_month,
        "period": f"{period_year:04d}-{period_month:02d}",
        "months_since_entry": months_since_entry,
        "current_loan_delinquency_status": status,
        "zero_balance_code": zb,
        "zero_balance_effective_date": None if zb is None else f"{period_year:04d}-{period_month:02d}-15",
    }


def _history(loan_id: str, entry: str, statuses: list[str], exit_at: int | None = None, exit_code: str | None = None):
    rows = []
    last = exit_at if exit_at is not None else len(statuses)
    for m in range(1, last + 1):
        zb = exit_code if exit_at is not None and m == exit_at else None
        status = statuses[m - 1]
        rows.append(follow_up_row(loan_id, entry, m, status, zb))
        if zb is not None:
            break
    return rows


LABEL_HISTORIES = {
    "SYN-LAB-EVENT-CURE": {
        "entry_month": "2021-01",
        "as_of": "2023-04",
        "history": _history(
            "SYN-LAB-EVENT-CURE",
            "2021-01",
            ["00", "01", "03", "02"] + ["00"] * 20,
        ),
        "expected_state": "E",
    },
    "SYN-LAB-COMPLETE-N": {
        "entry_month": "2021-01",
        "as_of": "2023-04",
        "history": _history("SYN-LAB-COMPLETE-N", "2021-01", ["00"] * 24),
        "expected_state": "N",
    },
    "SYN-LAB-PAYOFF-N": {
        "entry_month": "2021-01",
        "as_of": "2023-04",
        "history": _history(
            "SYN-LAB-PAYOFF-N",
            "2021-01",
            ["00"] * 10,
            exit_at=10,
            exit_code="01",
        ),
        "expected_state": "N",
    },
    "SYN-LAB-SAME-MONTH-U": {
        "entry_month": "2021-01",
        "as_of": "2023-04",
        "history": _history(
            "SYN-LAB-SAME-MONTH-U",
            "2021-01",
            ["00", "00", "03"],
            exit_at=3,
            exit_code="01",
        ),
        "expected_state": "U",
    },
    "SYN-LAB-GAP-U": {
        "entry_month": "2021-01",
        "as_of": "2023-04",
        "history": [
            follow_up_row("SYN-LAB-GAP-U", "2021-01", m, "00")
            for m in list(range(1, 10)) + list(range(11, 25))
        ],
        "expected_state": "U",
    },
    "SYN-LAB-OTHER-EXIT-U": {
        "entry_month": "2021-01",
        "as_of": "2023-04",
        "history": _history(
            "SYN-LAB-OTHER-EXIT-U",
            "2021-01",
            ["00"] * 6,
            exit_at=6,
            exit_code="09",
        ),
        "expected_state": "U",
    },
    "SYN-LAB-MONTH0-NOT-EVENT": {
        "entry_month": "2021-01",
        "as_of": "2023-04",
        "history": [follow_up_row("SYN-LAB-MONTH0-NOT-EVENT", "2021-01", 0, "03")]
        + _history("SYN-LAB-MONTH0-NOT-EVENT", "2021-01", ["00"] * 24),
        "expected_state": "N",
    },
    "SYN-LAB-MONTH25-NOT-EVENT": {
        "entry_month": "2021-01",
        "as_of": "2023-04",
        "history": _history("SYN-LAB-MONTH25-NOT-EVENT", "2021-01", ["00"] * 24)
        + [follow_up_row("SYN-LAB-MONTH25-NOT-EVENT", "2021-01", 25, "06")],
        "expected_state": "N",
    },
    "SYN-LAB-EARLY-EVENT-IMMATURE": {
        "entry_month": "2023-12",
        "as_of": "2024-03",
        "history": _history("SYN-LAB-EARLY-EVENT-IMMATURE", "2023-12", ["00", "04"]),
        "expected_state": "E",
        "expected_mature": False,
    },
}


def _empty_h6_outcome() -> dict[str, Any]:
    return {
        "w_count": 0,
        "w_upb": "0",
        "sum_w_pA": 0.0,
        "sum_w_pB": 0.0,
        "sum_w_abs_p_diff": 0.0,
        "sum_w_upb_pA": "0",
        "sum_w_upb_pB": "0",
        "sum_w_upb_abs_p_diff": "0",
    }


def _add_h6(dst: dict[str, Any], upb: Decimal, p_a: float, p_b: float) -> None:
    dst["w_count"] += 1
    dst["w_upb"] = str(Decimal(dst["w_upb"]) + upb)
    dst["sum_w_pA"] += p_a
    dst["sum_w_pB"] += p_b
    dst["sum_w_abs_p_diff"] += abs(p_b - p_a)
    dst["sum_w_upb_pA"] = str(Decimal(dst["sum_w_upb_pA"]) + upb * Decimal(str(p_a)))
    dst["sum_w_upb_pB"] = str(Decimal(dst["sum_w_upb_pB"]) + upb * Decimal(str(p_b)))
    dst["sum_w_upb_abs_p_diff"] = str(
        Decimal(dst["sum_w_upb_abs_p_diff"]) + upb * Decimal(str(abs(p_b - p_a)))
    )


def h6_loans_month(month: str, tag: str) -> list[dict[str, Any]]:
    """Invented H6 loans covering every band, joint decision, and outcome including U."""
    # p_A values sit in each band; p_B differs so movement is nonzero.
    specs = [
        # far_below
        ("FB-BOTH-E", 0.0040, 0.0045, 1, 1, "E", "100.00"),
        ("FB-BOTH-N", 0.0030, 0.0025, 1, 1, "N", "110.00"),
        ("FB-BOTH-U", 0.0050, 0.0060, 1, 1, "U", "120.00"),
        ("FB-ADD-E", 0.0060, 0.0040, 0, 1, "E", "130.00"),
        ("FB-ADD-U", 0.0065, 0.0055, 0, 1, "U", "140.00"),
        ("FB-DROP-N", 0.0020, 0.0035, 1, 0, "N", "150.00"),
        ("FB-DROP-U", 0.0022, 0.0044, 1, 0, "U", "160.00"),
        ("FB-NEI-U", 0.0070, 0.0071, 0, 0, "U", "170.00"),
        # near_below inclusive low edge
        ("NB-BOTH-E", 0.00744, 0.00800, 1, 1, "E", "180.00"),
        ("NB-ADD-N", 0.00850, 0.00790, 0, 1, "N", "190.00"),
        ("NB-DROP-U", 0.00900, 0.00920, 1, 0, "U", "200.00"),
        ("NB-NEI-E", 0.00910, 0.00880, 0, 0, "E", "210.00"),
        # near_at_or_above inclusive edges 0.0093 and 0.01116
        ("NA-BOTH-N", 0.0093, 0.0094, 1, 1, "N", "220.00"),
        ("NA-ADD-U", 0.01000, 0.00950, 0, 1, "U", "230.00"),
        ("NA-DROP-E", 0.01116, 0.01050, 1, 0, "E", "240.00"),
        ("NA-NEI-U", 0.01050, 0.01100, 0, 0, "U", "250.00"),
        # far_above
        ("FA-BOTH-U", 0.02000, 0.01800, 1, 1, "U", "260.00"),
        ("FA-ADD-E", 0.01500, 0.01600, 0, 1, "E", "270.00"),
        ("FA-DROP-N", 0.03000, 0.02500, 1, 0, "N", "280.00"),
        ("FA-NEI-U", 0.04000, 0.04100, 0, 0, "U", "290.00"),
    ]
    loans = []
    for suffix, p_a, p_b, a_a, a_b, state, upb in specs:
        loans.append(
            {
                "loan_identifier": f"SYN-H6-{tag}-{suffix}",
                "decision_month": month,
                "p_A": p_a,
                "p_B": p_b,
                "a_A": a_a,
                "a_B": a_b,
                "outcome_state": state,
                "upb": upb,
            }
        )
    return loans


H6_MONTHS = {
    "2021-01": h6_loans_month("2021-01", "2101"),
    "2021-02": h6_loans_month("2021-02", "2102"),
}


def build_h6_cell(
    loans: list[dict[str, Any]],
    *,
    month: str,
    policy: str = "absolute_risk_limit",
    pair: tuple[str, str] = ("F", "R"),
    recipe: str = "RCS-01",
) -> dict[str, Any]:
    bands = {}
    for band in ("far_below", "near_below", "near_at_or_above", "far_above"):
        bands[band] = {}
        for joint in ("both", "added", "dropped", "neither"):
            rec = _empty_h6_outcome()
            rec["by_outcome"] = {o: _empty_h6_outcome() for o in ("E", "N", "U")}
            bands[band][joint] = rec
    for loan in loans:
        band = h6_band(loan["p_A"])
        if loan["a_A"] and loan["a_B"]:
            joint = "both"
        elif (not loan["a_A"]) and loan["a_B"]:
            joint = "added"
        elif loan["a_A"] and (not loan["a_B"]):
            joint = "dropped"
        else:
            joint = "neither"
        upb = parse_upb(loan["upb"])
        rec = bands[band][joint]
        _add_h6(rec, upb, float(loan["p_A"]), float(loan["p_B"]))
        _add_h6(rec["by_outcome"][loan["outcome_state"]], upb, float(loan["p_A"]), float(loan["p_B"]))
    return {
        "launch": "2019",
        "recipe": recipe,
        "pair": list(pair),
        "policy": policy,
        "decision_month": month,
        "bands": bands,
    }


def _group_template() -> dict[str, Any]:
    return {
        "n_E": 0,
        "n_N": 0,
        "n_U": 0,
        "upb_E": "0",
        "upb_N": "0",
        "upb_U": "0",
        "n_collision_U": 0,
        "upb_collision_U": "0",
    }


def build_decision_cell(loans: list[dict[str, Any]], *, month: str, scenario: str = "base") -> dict[str, Any]:
    endpoints = metric_pool_endpoints(loans, scenario=scenario)
    groups = {name: _group_template() for name in ("both", "added", "dropped", "neither")}
    joint = {
        arm: {side: {o: {"n": 0, "upb": "0"} for o in ("E", "N", "U")} for side in ("selected", "skipped")}
        for arm in ("A", "B")
    }
    selected_count = {"A": 0, "B": 0}
    skipped_count = {"A": 0, "B": 0}
    selected_upb = {"A": Decimal("0"), "B": Decimal("0")}
    skipped_upb = {"A": Decimal("0"), "B": Decimal("0")}
    res_sel_n = {"A": 0, "B": 0}
    full_sel_n = {"A": 0, "B": 0}
    res_sel_upb = {"A": Decimal("0"), "B": Decimal("0")}
    full_sel_upb = {"A": Decimal("0"), "B": Decimal("0")}
    res_ev_n = {"A": 0, "B": 0}
    res_ev_upb = {"A": Decimal("0"), "B": Decimal("0")}
    res_val = {"A": Decimal("0"), "B": Decimal("0")}
    g = Decimal("0.00093")
    ell = Decimal("0.09907")
    upb_res = Decimal("0")
    upb_full = Decimal("0")
    for loan in loans:
        upb = parse_upb(loan["upb"])
        upb_full += upb
        state = loan["outcome_state"]
        if state != "U":
            upb_res += upb
        if loan["a_A"] and loan["a_B"]:
            gname = "both"
        elif (not loan["a_A"]) and loan["a_B"]:
            gname = "added"
        elif loan["a_A"] and (not loan["a_B"]):
            gname = "dropped"
        else:
            gname = "neither"
        groups[gname][f"n_{state}"] += 1
        groups[gname][f"upb_{state}"] = str(Decimal(groups[gname][f"upb_{state}"]) + upb)
        if state == "U" and loan.get("unresolved_collision"):
            groups[gname]["n_collision_U"] += 1
            groups[gname]["upb_collision_U"] = str(
                Decimal(groups[gname]["upb_collision_U"]) + upb
            )
        for arm, flag in (("A", loan["a_A"]), ("B", loan["a_B"])):
            side = "selected" if flag else "skipped"
            joint[arm][side][state]["n"] += 1
            joint[arm][side][state]["upb"] = str(Decimal(joint[arm][side][state]["upb"]) + upb)
            if flag:
                selected_count[arm] += 1
                selected_upb[arm] += upb
                full_sel_n[arm] += 1
                full_sel_upb[arm] += upb
                if state != "U":
                    res_sel_n[arm] += 1
                    res_sel_upb[arm] += upb
                    y = 1 if state == "E" else 0
                    if y == 1:
                        res_ev_n[arm] += 1
                        res_ev_upb[arm] += upb
                    res_val[arm] += upb * ((1 - y) * g - y * ell)
            else:
                skipped_count[arm] += 1
                skipped_upb[arm] += upb

    # Store U contribution extrema to the full rate contrast.
    def u_rate_extrema(weighted: bool) -> tuple[float, float]:
        if full_sel_n["A"] == 0 or full_sel_n["B"] == 0:
            return 0.0, 0.0
        contribs_min = 0.0
        contribs_max = 0.0
        for loan in loans:
            if loan["outcome_state"] != "U":
                continue
            upb = float(parse_upb(loan["upb"]))
            if weighted:
                da = float(full_sel_upb["A"])
                db = float(full_sel_upb["B"])
                ca = (upb / da) if loan["a_A"] else 0.0
                cb = (upb / db) if loan["a_B"] else 0.0
            else:
                da = full_sel_n["A"]
                db = full_sel_n["B"]
                ca = (1.0 / da) if loan["a_A"] else 0.0
                cb = (1.0 / db) if loan["a_B"] else 0.0
            c = ca - cb  # contribution if y=1; y=0 contributes 0
            contribs_min += min(0.0, c)
            contribs_max += max(0.0, c)
        return contribs_min, contribs_max

    rc_min, rc_max = u_rate_extrema(False)
    ru_min, ru_max = u_rate_extrema(True)

    return {
        "launch": "2019",
        "recipe": "RCS-01",
        "pair": ["F", "R"],
        "policy": "absolute_risk_limit",
        "scenario": scenario,
        "decision_month": month,
        "groups": groups,
        "joint_selection_outcome": joint,
        "selected_count_A": selected_count["A"],
        "selected_count_B": selected_count["B"],
        "skipped_count_A": skipped_count["A"],
        "skipped_count_B": skipped_count["B"],
        "selected_upb_A": str(selected_upb["A"]),
        "selected_upb_B": str(selected_upb["B"]),
        "skipped_upb_A": str(skipped_upb["A"]),
        "skipped_upb_B": str(skipped_upb["B"]),
        "resolved_selected_count_A": res_sel_n["A"],
        "resolved_selected_count_B": res_sel_n["B"],
        "full_selected_count_A": full_sel_n["A"],
        "full_selected_count_B": full_sel_n["B"],
        "resolved_selected_upb_A": str(res_sel_upb["A"]),
        "resolved_selected_upb_B": str(res_sel_upb["B"]),
        "full_selected_upb_A": str(full_sel_upb["A"]),
        "full_selected_upb_B": str(full_sel_upb["B"]),
        "resolved_event_count_A": res_ev_n["A"],
        "resolved_event_count_B": res_ev_n["B"],
        "resolved_event_upb_A": str(res_ev_upb["A"]),
        "resolved_event_upb_B": str(res_ev_upb["B"]),
        "resolved_value_A": str(res_val["A"]),
        "resolved_value_B": str(res_val["B"]),
        "value_U_min": endpoints["value_U_min"],
        "value_U_max": endpoints["value_U_max"],
        "rate_count_U_min": rc_min,
        "rate_count_U_max": rc_max,
        "rate_upb_U_min": ru_min,
        "rate_upb_U_max": ru_max,
        "eligible_upb_resolved": str(upb_res),
        "eligible_upb_full": str(upb_full),
    }


def build_predictive_cell(loans: list[dict[str, Any]], *, month: str) -> dict[str, Any]:
    ep = metric_pool_endpoints(loans)
    return {
        "launch": "2019",
        "recipe": "RCS-01",
        "pair": ["F", "R"],
        "decision_month": month,
        "n_eligible": ep["n_eligible"],
        "n_resolved": ep["n_resolved"],
        "n_unresolved": ep["n_unresolved"],
        "n_event": ep["n_event"],
        "n_negative": ep["n_negative"],
        "upb_eligible": ep["upb_eligible"],
        "upb_resolved": ep["upb_resolved"],
        "upb_unresolved": ep["upb_unresolved"],
        "upb_event": ep["upb_event"],
        "upb_negative": ep["upb_negative"],
        "loss_sum_A_resolved": ep["loss_sum_A_resolved"],
        "loss_sum_B_resolved": ep["loss_sum_B_resolved"],
        "loss_sum_U_min": ep["loss_sum_U_min"],
        "loss_sum_U_max": ep["loss_sum_U_max"],
        "logit_abs_diff_sum_U": ep["logit_abs_diff_sum_U"],
    }


RECON_PRED_CELLS = [
    build_predictive_cell(POOL_WIDTH, month="2021-01"),
    build_predictive_cell(POOL_NO_U, month="2021-02"),
]
RECON_DEC_CELLS = [
    build_decision_cell(POOL_OPPOSITE_SWITCHES, month="2021-01"),
    build_decision_cell(POOL_SHARED_U_UNEQUAL, month="2021-02"),
]
RECON_H6_CELLS = [
    build_h6_cell(H6_MONTHS["2021-01"], month="2021-01"),
    build_h6_cell(H6_MONTHS["2021-02"], month="2021-02"),
]

PREJOIN_PRED = {
    "n_eligible": sum(c["n_eligible"] for c in RECON_PRED_CELLS),
    "upb_eligible": str(
        sum((Decimal(c["upb_eligible"]) for c in RECON_PRED_CELLS), Decimal("0"))
    ),
}
PREJOIN_DEC = {
    "n_eligible": sum(
        sum(c["groups"][g][f"n_{o}"] for g in ("both", "added", "dropped", "neither") for o in ("E", "N", "U"))
        for c in RECON_DEC_CELLS
    ),
    "upb_eligible": str(
        sum((Decimal(c["eligible_upb_full"]) for c in RECON_DEC_CELLS), Decimal("0"))
    ),
    "selected_count_A": sum(c["selected_count_A"] for c in RECON_DEC_CELLS),
    "selected_count_B": sum(c["selected_count_B"] for c in RECON_DEC_CELLS),
}


def _h6_exposure(cells: list[dict[str, Any]]) -> tuple[int, str]:
    n = 0
    upb = Decimal("0")
    for cell in cells:
        for band in cell["bands"].values():
            for joint in band.values():
                n += joint["w_count"]
                upb += Decimal(joint["w_upb"])
    return n, str(upb)


_h6_n, _h6_upb = _h6_exposure(RECON_H6_CELLS)
PREJOIN_H6 = {"h6_exposure_count": _h6_n, "h6_exposure_upb": _h6_upb}


def h6_missing_u_side() -> dict[str, Any]:
    cell = deepcopy(RECON_H6_CELLS[0])
    del cell["bands"]["far_below"]["both"]["by_outcome"]["U"]
    return cell


def h6_altered_sum() -> dict[str, Any]:
    cell = deepcopy(RECON_H6_CELLS[0])
    cell["bands"]["near_below"]["added"]["sum_w_pA"] = (
        cell["bands"]["near_below"]["added"]["sum_w_pA"] + 0.01
    )
    return cell


def decision_missing_group() -> dict[str, Any]:
    cell = deepcopy(RECON_DEC_CELLS[0])
    del cell["groups"]["dropped"]
    return cell


INVALID_PLANS = {}


def _valid_plan():
    from oracle import evaluation_requests

    return evaluation_requests()


def plan_cases() -> dict[str, Any]:
    valid = _valid_plan()
    missing_last = valid[:-1]
    bad_last = deepcopy(valid)
    bad_last[-1] = {**bad_last[-1], "recipe": "LIN"}
    run_in = deepcopy(valid)
    run_in[0] = {**run_in[0], "month": "2020-06"}
    extra_launch = deepcopy(valid)
    extra_launch[0] = {**extra_launch[0], "launch": "2020"}
    duplicate = deepcopy(valid)
    duplicate[-1] = deepcopy(duplicate[0])
    extra_arm = deepcopy(valid)
    extra_arm[3] = {**extra_arm[3], "strategies": ["F", "C"]}
    return {
        "valid": {"purpose": "assessment", "requests": valid, "cutoff": "2026-03"},
        "missing_last": {"purpose": "assessment", "requests": missing_last, "cutoff": "2026-03"},
        "bad_last_lin": {"purpose": "assessment", "requests": bad_last, "cutoff": "2026-03"},
        "wrong_purpose": {"purpose": "scoring", "requests": valid, "cutoff": "2026-03"},
        "run_in_substitution": {"purpose": "assessment", "requests": run_in, "cutoff": "2026-03"},
        "extra_launch": {"purpose": "assessment", "requests": extra_launch, "cutoff": "2026-03"},
        "wrong_cutoff": {"purpose": "assessment", "requests": valid, "cutoff": "2026-02"},
        "duplicate_replacing": {
            "purpose": "assessment",
            "requests": duplicate,
            "cutoff": "2026-03",
        },
        "missing_arm": {"purpose": "assessment", "requests": extra_arm, "cutoff": "2026-03"},
    }


METRIC_POOLS = {
    "case4_no_u": POOL_NO_U,
    "case5_all_u": POOL_ALL_U,
    "case6_no_selection": POOL_NO_SELECTION,
    "case7_common_only": POOL_COMMON_ONLY,
    "case8_opposite_switches": POOL_OPPOSITE_SWITCHES,
    "case9_unequal_denoms": POOL_UNEQUAL_DENOMS,
    "case10_shared_u_unequal": POOL_SHARED_U_UNEQUAL,
    "case12_ties": POOL_TIES,
    "case13_zero_denoms": POOL_ZERO_DENOMS,
    "case14_uniform_miss": POOL_UNIFORM_MISS,
    "case15_width": POOL_WIDTH,
    "case16_quota_fc": POOL_QUOTA_FC,
    "case16_quota_fr": POOL_QUOTA_FR,
    "case16_quota_cr": POOL_QUOTA_CR,
    "case17_base_decomp": POOL_BASE_DECOMP,
}


def fixture_loan_catalog() -> list[dict[str, Any]]:
    return SELECTION_EQUALITY + SELECTION_QUOTA_TIES + SELECTION_PROB_TIES
