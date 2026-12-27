"""Synthetic M3.2 fixtures. Expected dates stay in the test modules."""

from __future__ import annotations

from credit_risk.analytical_dataset.m12_contract import OUTCOME_FIELDS
from credit_risk.analytical_dataset.m13_access import TemporalTables

INDEX = "m0.1-entry-v2"
RUN = "synthetic-m32"
DATASET_M11 = "m1.1-entries-v1.1"
DATASET_M12 = "m1.2-outcomes-v1"
INTERFACE = "m1.2-outcome-fn-v1"
FIT_LOANS_PER_MONTH = 40
SCORE_LOANS_PER_MONTH = 6


def add_months(month: str, delta: int) -> str:
    year = int(month[:4])
    mon = int(month[5:7])
    total = year * 12 + (mon - 1) + delta
    year, mon0 = divmod(total, 12)
    return f"{year:04d}-{mon0 + 1:02d}"


def month_span(start: str, end: str) -> list[str]:
    months = []
    current = start
    while current <= end:
        months.append(current)
        current = add_months(current, 1)
    return months


def scoring_months() -> tuple[str, ...]:
    return tuple(month_span("2008-01", "2018-09"))


def candidate(loan_id: str, month: str, upb: str) -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": DATASET_M11,
        "loan_identifier": loan_id,
        "decision_month": month,
        "entry_upb": upb,
        "age_at_most_six": "true",
    }


def feature(loan_id: str, month: str, index: int) -> dict[str, str]:
    fico = 620 + (index * 7) % 180
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": DATASET_M11,
        "loan_identifier": loan_id,
        "decision_month": month,
        "classic_fico": str(fico),
        "original_ltv": str(60 + (index % 35)),
        "original_dti": "" if index % 17 == 0 else str(20 + (index % 30)),
        "original_principal": str(120000 + (index % 80) * 1000),
        "contractual_rate": f"{3.25 + (index % 25) * 0.05:.2f}",
        "original_term": ("180", "240", "360")[index % 3],
        "loan_purpose": ("P", "C", "N", "R")[index % 4],
        "occupancy_status": ("P", "I", "S")[index % 3],
        "borrower_count": "multiple" if index % 5 == 0 else "one",
        "entry_age": str(index % 14),
    }


def outcome(loan_id: str, month: str, *, state: str) -> dict[str, str]:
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


def _state_for(index: int, fico: int) -> str:
    event = (index % 11 == 0) if fico >= 720 else (index % 3 != 0)
    return "E" if event else "N"


def _append_month(
    tables: dict[str, list],
    month: str,
    *,
    n_loans: int,
    start_index: int,
    prefix: str,
    unresolved_last: bool = False,
) -> int:
    index = start_index
    for item in range(n_loans):
        loan_id = f"{prefix}-{month}-{item:02d}"
        row = feature(loan_id, month, index)
        fico = int(row["classic_fico"])
        state = "U" if unresolved_last and item == n_loans - 1 else _state_for(index, fico)
        upb = f"{100000 + index}.00"
        tables["candidates"].append(candidate(loan_id, month, upb))
        tables["features"].append(row)
        tables["outcomes"].append(outcome(loan_id, month, state=state))
        index += 1
    return index


def estimator_tables(*, end_scoring: str = "2010-12") -> TemporalTables:
    tables: dict[str, list] = {"candidates": [], "features": [], "outcomes": []}
    index = 0
    for month in month_span("1999-10", "2007-12"):
        index = _append_month(tables, month, n_loans=FIT_LOANS_PER_MONTH, start_index=index, prefix="FIT")
    # Early event and payoff that must not enter the January 2008 calibration window.
    tables["candidates"].append(candidate("EARLY08", "2005-10", "16.00"))
    tables["features"].append(feature("EARLY08", "2005-10", index))
    early = outcome("EARLY08", "2005-10", state="E")
    tables["outcomes"].append(early)
    index += 1
    tables["candidates"].append(candidate("PAY08", "2005-10", "17.00"))
    tables["features"].append(feature("PAY08", "2005-10", index))
    payoff = outcome("PAY08", "2005-10", state="N")
    payoff["early_payoff"] = "true"
    tables["outcomes"].append(payoff)
    index += 1
    for month in month_span("2008-01", end_scoring):
        n_loans = SCORE_LOANS_PER_MONTH
        index = _append_month(
            tables,
            month,
            n_loans=n_loans,
            start_index=index,
            prefix="SC",
            unresolved_last=(month == "2008-01"),
        )
        if month >= "2008-01":
            # Keep later fitting windows populated after scoring starts.
            extra = FIT_LOANS_PER_MONTH - n_loans
            if extra > 0 and month <= "2007-12":
                pass
    # Fitting support for 2009/2010 updates uses months through 2007-09 calibration
    # already present. Add dense loans on 2008-01..2008-09 so January 2010 training
    # still has both classes if scoring months enter later windows.
    for month in month_span("2008-01", "2008-09"):
        index = _append_month(
            tables,
            month,
            n_loans=FIT_LOANS_PER_MONTH,
            start_index=index,
            prefix="WIN",
        )
    return TemporalTables(
        candidates=tables["candidates"],
        features=tables["features"],
        outcomes=tables["outcomes"],
        run_id=RUN,
    )


def calendar_tables() -> TemporalTables:
    tables: dict[str, list] = {"candidates": [], "features": [], "outcomes": []}
    index = 0
    for month in month_span("1999-10", "2018-09"):
        n_loans = 2 if month >= "2008-01" else 1
        if month == "2016-01":
            for loan_id, state, upb in (("E16", "E", "31.00"), ("N16", "N", "32.00"), ("U16", "U", "33.00")):
                tables["candidates"].append(candidate(loan_id, month, upb))
                tables["features"].append(feature(loan_id, month, index))
                tables["outcomes"].append(outcome(loan_id, month, state=state))
                index += 1
            continue
        index = _append_month(tables, month, n_loans=n_loans, start_index=index, prefix="CAL")
    return TemporalTables(
        candidates=tables["candidates"],
        features=tables["features"],
        outcomes=tables["outcomes"],
        run_id=RUN,
    )


def one_class_training_tables() -> TemporalTables:
    tables = estimator_tables(end_scoring="2008-12")
    outcomes = []
    for row in tables.outcomes or []:
        month = row["decision_month"]
        if "1999-10" <= month <= "2004-09":
            updated = dict(row)
            updated["outcome_state"] = "N"
            updated["binary_label"] = "0"
            updated["primary_reason"] = "complete_event_free_horizon"
            outcomes.append(updated)
        else:
            outcomes.append(row)
    return TemporalTables(
        candidates=tables.candidates,
        features=tables.features,
        outcomes=outcomes,
        run_id=RUN,
    )
