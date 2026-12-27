"""M5.1 synthetic outcome and maturity handling.

Uses invented follow-up rows. Structural truncation is immaturity, never U.
Early events and payoffs do not accelerate availability.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from credit_risk.analytical_dataset.m1_flag_decode import M1FlagError, decode_m1_wire_flags
from credit_risk.analytical_dataset.m1_outcomes import OutcomeValidationError, classify_loan_outcome
from credit_risk.held_out_evaluation.m51_calendar import (
    availability_month,
    followup_end_month,
    is_mature_at,
    require_iso_month,
)
from credit_risk.held_out_evaluation.m51_contract import EVALUATION_CUTOFF, LabelError, canonical_loan_key


class ReportingChangeError(LabelError):
    """October 2025 reporting-change evidence is insufficient."""


def require_reporting_change_evidence(evidence: Mapping[str, Any] | None) -> None:
    if not evidence:
        raise ReportingChangeError("reporting-change evidence is missing")
    required = (
        "fields_checked",
        "codes_checked",
        "calendar_continuity",
        "ascertainment_preserved_through",
        "outcomes_profiled",
    )
    missing = [name for name in required if name not in evidence]
    if missing:
        raise ReportingChangeError("reporting-change evidence is incomplete")
    if evidence.get("outcomes_profiled") is True:
        raise ReportingChangeError("reporting-change evidence must not profile outcomes")
    if evidence.get("calendar_continuity") is not True:
        raise ReportingChangeError("reporting-change calendar continuity is not established")
    if str(evidence.get("ascertainment_preserved_through") or "") < "2025-12":
        raise ReportingChangeError("ascertainment is not preserved through December 2025")
    if evidence.get("fields_checked") is not True or evidence.get("codes_checked") is not True:
        raise ReportingChangeError("affected fields or codes were not checked")


def observed_through(followup_rows: Sequence[Mapping[str, Any]]) -> str | None:
    latest: str | None = None
    for row in followup_rows:
        period = str(row.get("period") or "").strip()
        if not period:
            continue
        if latest is None or period > latest:
            latest = period
    return latest


def is_structurally_truncated(
    *,
    decision_month: str,
    followup_rows: Sequence[Mapping[str, Any]],
    observed_cutoff: str,
) -> bool:
    horizon = followup_end_month(decision_month)
    cutoff = require_iso_month(observed_cutoff, "observed cutoff").iso()
    if cutoff < horizon:
        return True
    latest = observed_through(followup_rows)
    if latest is None:
        return cutoff < horizon
    return latest < horizon and cutoff < horizon


def classify_invented_history(
    *,
    loan_identifier: str,
    decision_month: str,
    followup_rows: Sequence[Mapping[str, str]],
    observed_cutoff: str,
    assessment_cutoff: str = EVALUATION_CUTOFF,
) -> dict[str, Any]:
    loan_id = canonical_loan_key(loan_identifier)
    month = require_iso_month(decision_month, "decision month").iso()
    available = availability_month(month)
    horizon = followup_end_month(month)
    mature = is_mature_at(month, assessment_cutoff)
    truncated = is_structurally_truncated(
        decision_month=month,
        followup_rows=followup_rows,
        observed_cutoff=observed_cutoff,
    )
    if truncated or not mature:
        return {
            "loan_identifier": loan_id,
            "decision_month": month,
            "horizon_end_month": horizon,
            "availability_month": available,
            "mature": False,
            "structurally_truncated": truncated,
            "outcome_state": None,
            "binary_label": None,
            "unresolved_collision": False,
            "status": "immature",
        }
    try:
        classified = classify_loan_outcome(
            loan_identifier=loan_id,
            decision_month=month,
            followup_rows=followup_rows,
        )
    except OutcomeValidationError as exc:
        raise LabelError("invented follow-up history is structurally invalid") from exc
    state = classified["outcome_state"]
    label = classified["binary_label"]
    if state == "U" and label is not None:
        raise LabelError("unresolved outcome must keep a null label")
    try:
        flags = decode_m1_wire_flags(classified)
    except M1FlagError as exc:
        raise LabelError("M1 outcome flag is malformed or missing") from exc
    return {
        "loan_identifier": loan_id,
        "decision_month": month,
        "horizon_end_month": horizon,
        "availability_month": available,
        "mature": True,
        "structurally_truncated": False,
        "outcome_state": state,
        "binary_label": label,
        "unresolved_collision": flags["unresolved_collision"],
        "primary_reason": classified.get("primary_reason"),
        "flag_cure_after_event": flags["flag_cure_after_event"],
        "flag_missing_history": flags["flag_missing_history"],
        "flag_same_month_event_and_exit": flags["flag_same_month_event_and_exit"],
        "status": "mature",
    }


def eligible_entry(
    *,
    loan_identifier: str,
    decision_month: str,
    entry_upb: Any,
    status: str,
    active: bool,
    modified_current: bool,
    modified_prior: bool,
    consistent_key_month: bool,
) -> dict[str, Any]:
    from credit_risk.held_out_evaluation.m51_contract import parse_upb

    if not consistent_key_month:
        raise LabelError("entry key or month is inconsistent")
    if not active:
        raise LabelError("entry is not active")
    if str(status) != "00":
        raise LabelError("entry status is not 00")
    if modified_current or modified_prior:
        raise LabelError("entry has an evident modification")
    upb = parse_upb(entry_upb)
    return {
        "loan_identifier": canonical_loan_key(loan_identifier),
        "decision_month": require_iso_month(decision_month, "decision month").iso(),
        "entry_upb": format(upb, "f"),
        "eligible": True,
    }
