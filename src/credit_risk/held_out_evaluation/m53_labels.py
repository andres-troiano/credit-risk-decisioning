"""Fitting-only M1 label derivation. Evaluation outcomes stay closed."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.analytical_dataset.m1_outcomes import OutcomeValidationError, classify_loan_outcome
from credit_risk.held_out_evaluation.m51_calendar import is_mature_at, update_schedule
from credit_risk.held_out_evaluation.m53_contract import LAST_FITTING_COHORT, IntegrityFailure, PermissionDenied, ScientificStop
from credit_risk.held_out_evaluation.m53_entries import EligibleLoan


def candidate_keys_for_window(
    loans: Sequence[EligibleLoan],
    *,
    start: str,
    end: str,
) -> tuple[EligibleLoan, ...]:
    rows = [
        loan
        for loan in loans
        if start <= loan.decision_month <= end and "fitting_history" in loan.uses
    ]
    rows.sort(key=lambda item: (item.decision_month, item.loan_identifier))
    return tuple(rows)


def validate_candidate_window(
    candidates: Sequence[EligibleLoan],
    *,
    start: str,
    end: str,
    cutoff: str,
    update_year: int,
) -> None:
    if not candidates:
        raise ScientificStop("fitting candidate window is empty")
    schedule = update_schedule(update_year)
    allowed = set(schedule.train_months) | set(schedule.cal_months)
    seen: set[str] = set()
    for loan in candidates:
        if loan.loan_identifier in seen:
            raise IntegrityFailure("fitting candidate key is duplicated")
        seen.add(loan.loan_identifier)
        if loan.decision_month < start or loan.decision_month > end:
            raise IntegrityFailure("fitting candidate is outside the authorized window")
        if loan.decision_month not in allowed:
            raise IntegrityFailure("fitting candidate month is outside the locked windows")
        if loan.decision_month > LAST_FITTING_COHORT:
            raise PermissionDenied("fitting labels after September 2020 are closed")
        if not is_mature_at(loan.decision_month, cutoff):
            raise IntegrityFailure("fitting candidate is immature at the authorized cutoff")


def classify_fitting_candidates(
    candidates: Sequence[EligibleLoan],
    followup: Mapping[str, Sequence[Mapping[str, str]]],
    *,
    cutoff: str,
) -> dict[str, Any]:
    resolved_keys: list[KeyRow] = []
    resolved_predictors: list[dict[str, str]] = []
    resolved_labels: list[int] = []
    resolved_loans: list[EligibleLoan] = []
    n_unresolved = 0
    n_positive = 0
    n_negative = 0
    for loan in candidates:
        if loan.decision_month > LAST_FITTING_COHORT:
            raise PermissionDenied("fitting labels after September 2020 are closed")
        if not is_mature_at(loan.decision_month, cutoff):
            raise IntegrityFailure("fitting label requested before maturity")
        rows = list(followup.get(loan.loan_identifier) or [])
        try:
            outcome = classify_loan_outcome(
                loan_identifier=loan.loan_identifier,
                decision_month=loan.decision_month,
                followup_rows=rows,
            )
        except OutcomeValidationError as exc:
            raise IntegrityFailure("fitting follow-up failed M1 validation") from exc
        state = str(outcome.get("outcome_state"))
        label = outcome.get("binary_label")
        if state == "U" or label is None:
            n_unresolved += 1
            continue
        if label not in {0, 1}:
            raise IntegrityFailure("fitting label is not resolved binary")
        resolved_keys.append(KeyRow(loan.loan_identifier, loan.decision_month))
        resolved_predictors.append(dict(loan.predictors))
        resolved_labels.append(int(label))
        resolved_loans.append(loan)
        if int(label) == 1:
            n_positive += 1
        else:
            n_negative += 1
    if not resolved_keys:
        raise ScientificStop("resolved fitting support is empty")
    return {
        "keys": tuple(resolved_keys),
        "predictors": tuple(resolved_predictors),
        "labels": tuple(resolved_labels),
        "loans": tuple(resolved_loans),
        "n_candidates": len(candidates),
        "n_resolved": len(resolved_keys),
        "n_unresolved": n_unresolved,
        "n_events": n_positive,
        "n_negatives": n_negative,
        "class_support": "both_classes" if n_positive and n_negative else "single_class",
    }
