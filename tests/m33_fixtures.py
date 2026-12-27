"""Synthetic M3.3 fixtures. Loan counts are invented."""

from __future__ import annotations

from credit_risk.analytical_dataset.m13_access import TemporalTables
from m32_fixtures import (
    FIT_LOANS_PER_MONTH,
    RUN,
    _append_month,
    add_months,
    candidate,
    estimator_tables,
    feature,
    month_span,
    outcome,
)


SCORE_LOANS = 4


def mixed_calendar_tables() -> TemporalTables:
    """Full scoring calendar plus fitting support for the 2008 RCS-01 path."""
    base = estimator_tables(end_scoring="2012-12")
    tables = {
        "candidates": list(base.candidates),
        "features": list(base.features),
        "outcomes": list(base.outcomes or []),
    }
    existing = {(row["loan_identifier"], row["decision_month"]) for row in tables["candidates"]}
    index = 10_000
    for month in month_span("2008-01", "2018-09"):
        present = [row for row in tables["candidates"] if row["decision_month"] == month]
        if present:
            # Guarantee one unresolved loan in January 2009 for delayed assessment.
            if month == "2009-01":
                loan_id = f"U-{month}"
                if (loan_id, month) not in existing:
                    tables["candidates"].append(candidate(loan_id, month, "41.25"))
                    tables["features"].append(feature(loan_id, month, index))
                    tables["outcomes"].append(outcome(loan_id, month, state="U"))
                    existing.add((loan_id, month))
                    index += 1
            continue
        index = _append_month(
            tables,
            month,
            n_loans=SCORE_LOANS,
            start_index=index,
            prefix="MX",
            unresolved_last=(month in {"2009-01", "2016-01"}),
        )
    return TemporalTables(
        candidates=tables["candidates"],
        features=tables["features"],
        outcomes=tables["outcomes"],
        run_id=RUN,
    )


def compact_record(
    loan_id: str,
    month: str,
    *,
    launch: int = 2008,
    probs: dict[str, float],
    state: str,
    upb: str = "100.00",
    age_le_6: bool = True,
    dti_missing: bool = False,
    mature: bool = True,
) -> dict:
    label = {"E": 1, "N": 0, "U": None}[state]
    margins = {strategy: 0.0 for strategy in ("F", "C", "R")}
    return {
        "loan_identifier": loan_id,
        "decision_month": month,
        "launch": launch,
        "specification": "spline",
        "recipe": "RCS-01",
        "strategy_probs": probs,
        "strategy_margins": margins,
        "outcome_state": state,
        "binary_label": label,
        "entry_upb": upb,
        "age_at_most_six": age_le_6,
        "dti_missing": dti_missing,
        "mature": mature,
    }
