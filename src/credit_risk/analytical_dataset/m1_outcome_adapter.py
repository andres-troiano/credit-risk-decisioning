"""Join eligible keys to permitted follow-up and store classifier results.

This adapter does not decide E/N/U. It validates inputs, calls the pure
classifier, and writes a distinct outcome table.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from credit_risk.analytical_dataset.m12_contract import (
    CLASSIFIER_RETURN_FIELDS,
    DEVELOPMENT_ENTRY_MAX,
    DEVELOPMENT_ENTRY_MIN,
    HORIZON_MONTHS,
    INTERFACE_VERSION,
    LATEST_FOLLOWUP_MONTH,
    MATURITY_OFFSET,
    OUTCOME_DATASET_VERSION,
    OUTCOME_FIELDS,
    OUTCOME_STATES,
    PRIMARY_REASONS,
)
from credit_risk.core.months import parse_iso_month
from credit_risk.core.schema import FOLLOWUP_VIEW_FIELDS


class OutcomeAdapterError(Exception):
    """Safe adapter or boundary failure. Messages never include row contents."""


def horizon_end_month(decision_month: str) -> str:
    return parse_iso_month(decision_month).add(HORIZON_MONTHS).iso()


def availability_month(decision_month: str) -> str:
    return parse_iso_month(decision_month).add(MATURITY_OFFSET).iso()


def _require_iso_month(value: str, label: str) -> str:
    try:
        parsed = parse_iso_month(value)
    except (ValueError, AttributeError) as exc:
        raise OutcomeAdapterError(f"{label} is not a valid ISO month") from exc
    return parsed.iso()


def decision_in_development(decision_month: str) -> bool:
    month = _require_iso_month(decision_month, "decision month")
    return DEVELOPMENT_ENTRY_MIN <= month <= DEVELOPMENT_ENTRY_MAX and month < "2019-01"


def followup_offset(decision_month: str, period: str) -> int:
    decision = parse_iso_month(decision_month)
    observed = parse_iso_month(period)
    return (observed.year - decision.year) * 12 + (observed.month - decision.month)


def assert_candidate_in_scope(candidate: Mapping[str, str]) -> None:
    key = str(candidate.get("loan_identifier") or "").strip()
    if not key:
        raise OutcomeAdapterError("candidate key is blank")
    month = str(candidate.get("decision_month") or "")
    if not decision_in_development(month):
        raise OutcomeAdapterError("candidate decision month is outside the development boundary")


def assert_followup_row_in_scope(
    row: Mapping[str, str],
    *,
    decision_month: str,
    loan_identifier: str,
) -> None:
    missing = [name for name in FOLLOWUP_VIEW_FIELDS if name not in row]
    if missing:
        raise OutcomeAdapterError("follow-up row is missing permitted fields")
    if str(row.get("loan_identifier") or "") != loan_identifier:
        raise OutcomeAdapterError("follow-up key does not match the candidate")
    if str(row.get("entry_month") or "") != decision_month:
        raise OutcomeAdapterError("follow-up entry month does not match the candidate")
    period = str(row.get("period") or "")
    try:
        offset = followup_offset(decision_month, period)
    except (ValueError, AttributeError) as exc:
        raise OutcomeAdapterError("follow-up period is not a valid ISO month") from exc
    claimed = str(row.get("months_since_entry") or "").strip()
    if claimed == "":
        raise OutcomeAdapterError("follow-up offset is missing")
    try:
        claimed_offset = int(claimed)
    except ValueError as exc:
        raise OutcomeAdapterError("follow-up offset is not an integer") from exc
    if claimed_offset != offset:
        raise OutcomeAdapterError("follow-up offset disagrees with the reporting month")
    if offset < 1 or offset > HORIZON_MONTHS:
        raise OutcomeAdapterError("follow-up offset is outside the permitted 1-24 window")
    if period > LATEST_FOLLOWUP_MONTH:
        raise OutcomeAdapterError("follow-up period exceeds the development follow-up limit")
    if period >= "2021-01" or decision_month >= "2019-01":
        raise OutcomeAdapterError("reserved cohort evidence is outside the development boundary")
    extra = [name for name in row if name not in FOLLOWUP_VIEW_FIELDS]
    if extra:
        raise OutcomeAdapterError("follow-up row contains fields outside the permitted view")


def classifier_input_rows(rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Copy only permitted follow-up fields. Feature values never enter this path."""
    copied: list[dict[str, str]] = []
    for row in rows:
        copied.append({name: str(row.get(name, "") or "") for name in FOLLOWUP_VIEW_FIELDS})
    return copied


def storage_outcome_row(
    classified: Mapping[str, Any],
    *,
    run_id: str,
    index_version: str,
) -> dict[str, str]:
    missing = [name for name in CLASSIFIER_RETURN_FIELDS if name not in classified]
    if missing:
        raise OutcomeAdapterError("classifier result is missing required fields")
    extra = [name for name in classified if name not in CLASSIFIER_RETURN_FIELDS]
    if extra:
        raise OutcomeAdapterError("classifier result contains unexpected fields")
    state = str(classified["outcome_state"])
    if state not in OUTCOME_STATES:
        raise OutcomeAdapterError("classifier returned an unknown outcome state")
    reason = str(classified["primary_reason"])
    if reason not in PRIMARY_REASONS:
        raise OutcomeAdapterError("classifier returned an unknown primary reason")
    label = classified["binary_label"]
    if state == "E" and label != 1:
        raise OutcomeAdapterError("positive state must carry binary label 1")
    if state == "N" and label != 0:
        raise OutcomeAdapterError("negative state must carry binary label 0")
    if state == "U" and label is not None:
        raise OutcomeAdapterError("unresolved state must carry a null binary label")
    decision = str(classified["decision_month"])
    if str(classified["horizon_end_month"]) != horizon_end_month(decision):
        raise OutcomeAdapterError("horizon end does not equal decision month plus 24")
    if str(classified["availability_month"]) != availability_month(decision):
        raise OutcomeAdapterError("availability month does not equal decision month plus 27")

    stored: dict[str, str] = {
        "index_version": index_version,
        "run_id": run_id,
        "dataset_version": OUTCOME_DATASET_VERSION,
        "interface_version": INTERFACE_VERSION,
    }
    for name in CLASSIFIER_RETURN_FIELDS:
        value = classified[name]
        if name == "binary_label":
            stored[name] = "" if value is None else str(value)
        elif value is None:
            stored[name] = ""
        else:
            stored[name] = str(value)
    return stored


def classify_eligible_histories(
    candidates: Sequence[Mapping[str, str]],
    histories: Mapping[str, Sequence[Mapping[str, str]]],
    *,
    run_id: str,
    index_version: str,
    classify,
) -> list[dict[str, str]]:
    """Classify one row per eligible candidate. Ineligible keys are not accepted here."""
    seen: set[str] = set()
    outcomes: list[dict[str, str]] = []
    for candidate in candidates:
        assert_candidate_in_scope(candidate)
        key = str(candidate["loan_identifier"])
        month = str(candidate["decision_month"])
        if key in seen:
            raise OutcomeAdapterError("candidate keys are not unique")
        seen.add(key)
        raw_rows = list(histories.get(key, ()))
        scoped: list[dict[str, str]] = []
        for row in raw_rows:
            assert_followup_row_in_scope(row, decision_month=month, loan_identifier=key)
            scoped.append(row)
        classified = classify(
            loan_identifier=key,
            decision_month=month,
            followup_rows=classifier_input_rows(scoped),
        )
        if str(classified.get("loan_identifier")) != key:
            raise OutcomeAdapterError("classifier key does not match the candidate")
        if str(classified.get("decision_month")) != month:
            raise OutcomeAdapterError("classifier decision month does not match the candidate")
        outcomes.append(
            storage_outcome_row(classified, run_id=run_id, index_version=index_version)
        )
    extra_histories = set(histories) - seen
    if extra_histories:
        raise OutcomeAdapterError("follow-up histories include keys outside the eligible candidate set")
    if tuple(outcomes[0].keys()) != OUTCOME_FIELDS if outcomes else False:
        raise OutcomeAdapterError("stored outcome field order mismatch")
    return outcomes


_SCORING_IDENTITY_FIELDS = frozenset({"loan_identifier", "decision_month"})


def reject_outcome_fields_in_scoring(columns: Iterable[str]) -> None:
    forbidden = {
        name
        for name in CLASSIFIER_RETURN_FIELDS
        if name not in _SCORING_IDENTITY_FIELDS
    } | {
        "outcome_state",
        "binary_label",
        "primary_reason",
        "label_state",
        "resolution",
        "early_payoff",
        "unresolved_collision",
        "availability_month",
        "horizon_end_month",
    }
    leaked = [name for name in columns if name in forbidden]
    if leaked:
        raise OutcomeAdapterError("scoring input contains outcome state or evidence")
