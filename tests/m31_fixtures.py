"""Synthetic M3.1 fixtures. Expected dates stay in the test modules."""

from __future__ import annotations

from credit_risk.analytical_dataset.m12_contract import OUTCOME_FIELDS
from credit_risk.analytical_dataset.m13_access import TemporalTables

INDEX = "m0.1-entry-v2"
RUN = "synthetic-m31"
DATASET_M11 = "m1.1-entries-v1.1"
DATASET_M12 = "m1.2-outcomes-v1"
INTERFACE = "m1.2-outcome-fn-v1"


def add_months(month: str, delta: int) -> str:
    year = int(month[:4])
    mon = int(month[5:7])
    total = year * 12 + (mon - 1) + delta
    year, mon0 = divmod(total, 12)
    return f"{year:04d}-{mon0 + 1:02d}"


def candidate(loan_id: str, month: str, upb: str = "100000.00") -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": DATASET_M11,
        "loan_identifier": loan_id,
        "decision_month": month,
        "entry_upb": upb,
        "age_at_most_six": "true",
    }


def feature(loan_id: str, month: str, fico: str = "720") -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": DATASET_M11,
        "loan_identifier": loan_id,
        "decision_month": month,
        "classic_fico": fico,
        "original_ltv": "80",
        "original_dti": "35",
        "original_principal": "200000",
        "contractual_rate": "4.25",
        "original_term": "360",
        "loan_purpose": "P",
        "occupancy_status": "P",
        "borrower_count": "one",
        "entry_age": "2",
    }


def outcome(loan_id: str, month: str, *, state: str = "N") -> dict[str, str]:
    row = {name: "" for name in OUTCOME_FIELDS}
    row.update(
        {
            "index_version": INDEX,
            "run_id": RUN,
            "dataset_version": DATASET_M12,
            "interface_version": INTERFACE,
            "loan_identifier": loan_id,
            "decision_month": month,
            "horizon_end_month": add_months(month, 24),
            "availability_month": add_months(month, 27),
            "outcome_state": state,
            "binary_label": {"E": "1", "N": "0", "U": ""}[state],
            "primary_reason": {
                "E": "confirmed_event",
                "N": "complete_event_free_horizon",
                "U": "missing_history",
            }[state],
            "early_payoff": "false",
            "onset_uncertain": "false",
            "unresolved_collision": "false",
        }
    )
    for name in OUTCOME_FIELDS:
        if name.startswith("flag_") and row[name] == "":
            row[name] = "false"
    return row


def scoring_months() -> tuple[str, ...]:
    months = []
    year, month = 2008, 1
    while (year, month) <= (2018, 9):
        months.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            month = 1
            year += 1
    return tuple(months)


def tables_from_loans(loans: list[tuple[str, str, str, str]]) -> TemporalTables:
    return TemporalTables(
        candidates=[candidate(loan_id, month, upb) for loan_id, month, _state, upb in loans],
        features=[feature(loan_id, month) for loan_id, month, _state, _upb in loans],
        outcomes=[outcome(loan_id, month, state=state) for loan_id, month, state, _upb in loans],
        run_id=RUN,
    )


def replay_fixture() -> TemporalTables:
    loans: list[tuple[str, str, str, str]] = [
        ("T08S", "1999-10", "N", "11.00"),
        ("T08E", "2004-09", "E", "12.00"),
        ("T08AFTER", "2004-10", "N", "13.00"),
        ("C08S", "2004-10", "N", "14.00"),
        ("C08E", "2005-09", "E", "15.00"),
        ("EARLY08", "2005-10", "E", "16.00"),
        ("PAY08", "2005-10", "N", "17.00"),
        ("T18S", "2009-10", "N", "18.00"),
        ("T18E", "2014-09", "E", "19.00"),
        ("C18S", "2014-10", "N", "20.00"),
        ("C18E", "2015-09", "E", "21.00"),
        ("EARLY18", "2015-10", "E", "22.00"),
    ]
    for month in scoring_months():
        if month == "2016-01":
            loans.extend(
                [
                    ("E16", "2016-01", "E", "31.00"),
                    ("N16", "2016-01", "N", "32.00"),
                    ("U16", "2016-01", "U", "33.00"),
                ]
            )
        else:
            loans.append((f"S{month}", month, "N", "40.00"))
    return tables_from_loans(loans)
