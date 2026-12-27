"""Reserved-loan M1 classification. Uses the canonical classifier unchanged."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from credit_risk.analytical_dataset.m1_flag_decode import M1FlagError, decode_m1_wire_flags
from credit_risk.analytical_dataset.m1_outcomes import OutcomeValidationError, classify_loan_outcome
from credit_risk.held_out_evaluation.m51_calendar import availability_month, followup_end_month, is_mature_at
from credit_risk.held_out_evaluation.m54_contract import EVALUATION_CUTOFF, EvaluationError, IntegrityFailure


def classify_reserved_loan(
    *,
    loan_identifier: str,
    decision_month: str,
    followup_rows: Sequence[Mapping[str, str]],
    assessment_cutoff: str = EVALUATION_CUTOFF,
) -> dict[str, Any]:
    if assessment_cutoff != EVALUATION_CUTOFF:
        raise IntegrityFailure("assessment cutoff is not March 2026")
    if not is_mature_at(decision_month, assessment_cutoff):
        raise IntegrityFailure("reserved loan is immature at the assessment cutoff")
    try:
        classified = classify_loan_outcome(
            loan_identifier=loan_identifier,
            decision_month=decision_month,
            followup_rows=followup_rows,
        )
    except OutcomeValidationError as exc:
        raise EvaluationError("reserved follow-up failed M1 validation") from exc
    state = classified["outcome_state"]
    label = classified["binary_label"]
    if state == "U" and label is not None:
        raise EvaluationError("unresolved outcome must keep a null label")
    if state not in {"E", "N", "U"}:
        raise EvaluationError("outcome state is not declared")
    try:
        flags = decode_m1_wire_flags(classified)
    except M1FlagError as exc:
        raise EvaluationError("M1 outcome flag is malformed or missing") from exc
    return {
        "decision_month": decision_month,
        "horizon_end_month": followup_end_month(decision_month),
        "availability_month": availability_month(decision_month),
        "outcome_state": state,
        "binary_label": label,
        "unresolved_collision": flags["unresolved_collision"],
        "primary_reason": classified.get("primary_reason"),
        "flag_cure_after_event": flags["flag_cure_after_event"],
        "flag_missing_history": flags["flag_missing_history"],
        "flag_same_month_event_and_exit": flags["flag_same_month_event_and_exit"],
        "status": "mature",
    }


def classify_reserved_population(
    reserved: Mapping[str, str],
    followup: Mapping[str, Sequence[Mapping[str, str]]],
    *,
    assessment_cutoff: str = EVALUATION_CUTOFF,
) -> dict[str, dict[str, Any]]:
    outcomes: dict[str, dict[str, Any]] = {}
    for loan_id, month in reserved.items():
        if loan_id in outcomes:
            raise IntegrityFailure("reserved key is duplicated")
        outcomes[loan_id] = classify_reserved_loan(
            loan_identifier=loan_id,
            decision_month=month,
            followup_rows=list(followup.get(loan_id) or []),
            assessment_cutoff=assessment_cutoff,
        )
    if len(outcomes) != len(reserved):
        raise IntegrityFailure("reserved classification coverage is incomplete")
    return outcomes
