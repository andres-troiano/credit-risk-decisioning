"""Synthetic M1.2 adapter and boundary checks. No real archives or private reports."""

from __future__ import annotations

from credit_risk.analytical_dataset.m1_contract import ESTIMATOR_FIELDS, FEATURE_FIELDS
from credit_risk.analytical_dataset.m1_outcome_adapter import (
    OutcomeAdapterError,
    availability_month,
    classify_eligible_histories,
    horizon_end_month,
    reject_outcome_fields_in_scoring,
)
from credit_risk.analytical_dataset.m12_contract import CLASSIFIER_RETURN_FIELDS, OUTCOME_FIELDS
from credit_risk.core.schema import FOLLOWUP_VIEW_FIELDS

INDEX = "m0.1-entry-v2"
RUN = "synthetic-run"


def _candidate(loan_id: str, month: str = "2015-01", upb: str = "100000.00") -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": "m1.1-entries-v1.1",
        "loan_identifier": loan_id,
        "decision_month": month,
        "entry_upb": upb,
        "age_at_most_six": "true",
    }


def _followup(
    loan_id: str,
    *,
    entry: str = "2015-01",
    period: str = "2015-02",
    offset: int = 1,
    status: str = "00",
    zb: str = "",
    zb_date: str = "",
) -> dict[str, str]:
    return {
        "index_version": INDEX,
        "loan_identifier": loan_id,
        "entry_month": entry,
        "period": period,
        "months_since_entry": str(offset),
        "current_loan_delinquency_status": status,
        "current_actual_upb": "100000.00",
        "zero_balance_code": zb,
        "zero_balance_effective_date": zb_date,
    }


def _blank_classified(loan_id: str, month: str, state: str = "U") -> dict:
    label = {"E": 1, "N": 0, "U": None}[state]
    reason = {
        "E": "confirmed_event",
        "N": "complete_event_free_horizon",
        "U": "missing_history",
    }[state]
    payload = {name: "false" for name in CLASSIFIER_RETURN_FIELDS if name.startswith("flag_")}
    payload.update(
        {
            "loan_identifier": loan_id,
            "decision_month": month,
            "horizon_end_month": horizon_end_month(month),
            "availability_month": availability_month(month),
            "outcome_state": state,
            "binary_label": label,
            "primary_reason": reason,
            "first_event_month": "",
            "first_event_offset": "",
            "first_event_status": "",
            "exit_month": "",
            "exit_offset": "",
            "exit_code": "",
            "exit_effective_date": "",
            "early_payoff": "false",
            "onset_uncertain": "false",
            "unresolved_collision": "false",
        }
    )
    if state == "U":
        payload["flag_missing_history"] = "true"
    return payload


def _stub_classify(*, loan_identifier: str, decision_month: str, followup_rows):
    leaked = []
    for row in followup_rows:
        leaked.extend(name for name in row if name not in FOLLOWUP_VIEW_FIELDS)
        if "classic_fico" in row or "entry_upb" in row or "label_state" in row:
            leaked.append("forbidden")
    if leaked:
        raise AssertionError("classifier received non-follow-up fields")
    state = "U" if not followup_rows else "N"
    return _blank_classified(loan_identifier, decision_month, state=state)


def test_adapter_keeps_one_row_per_eligible_key_and_skips_absent_ineligible_histories() -> None:
    candidates = [_candidate("SYN-A"), _candidate("SYN-B")]
    histories = {
        "SYN-A": [_followup("SYN-A")],
        "SYN-B": [],
    }
    outcomes = classify_eligible_histories(
        candidates,
        histories,
        run_id=RUN,
        index_version=INDEX,
        classify=_stub_classify,
    )
    assert [row["loan_identifier"] for row in outcomes] == ["SYN-A", "SYN-B"]
    assert outcomes[0]["outcome_state"] == "N"
    assert outcomes[1]["outcome_state"] == "U"
    assert outcomes[1]["primary_reason"] == "missing_history"
    assert tuple(outcomes[0]) == OUTCOME_FIELDS


def test_ineligible_history_is_rejected_rather_than_classified() -> None:
    candidates = [_candidate("SYN-A")]
    histories = {
        "SYN-A": [_followup("SYN-A")],
        "SYN-INELIGIBLE": [_followup("SYN-INELIGIBLE")],
    }
    try:
        classify_eligible_histories(
            candidates,
            histories,
            run_id=RUN,
            index_version=INDEX,
            classify=_stub_classify,
        )
    except OutcomeAdapterError as exc:
        assert "outside the eligible candidate set" in str(exc)
    else:
        raise AssertionError("ineligible history was accepted")


def test_out_of_scope_offset_and_future_period_are_rejected() -> None:
    candidates = [_candidate("SYN-A")]
    for row in (
        _followup("SYN-A", period="2015-01", offset=0),
        _followup("SYN-A", period="2017-02", offset=25),
        _followup("SYN-A", period="2020-10", offset=69),
    ):
        try:
            classify_eligible_histories(
                candidates,
                {"SYN-A": [row]},
                run_id=RUN,
                index_version=INDEX,
                classify=_stub_classify,
            )
        except OutcomeAdapterError:
            continue
        raise AssertionError("out-of-scope follow-up was accepted")


def test_reserved_decision_month_is_rejected() -> None:
    try:
        classify_eligible_histories(
            [_candidate("SYN-A", month="2019-01")],
            {"SYN-A": []},
            run_id=RUN,
            index_version=INDEX,
            classify=_stub_classify,
        )
    except OutcomeAdapterError as exc:
        assert "development boundary" in str(exc)
    else:
        raise AssertionError("reserved decision month was accepted")


def test_early_event_does_not_change_horizon_or_availability() -> None:
    month = "2015-01"
    assert horizon_end_month(month) == "2017-01"
    assert availability_month(month) == "2017-04"
    before_availability = "2017-03"
    on_availability = "2017-04"
    assert before_availability < availability_month(month) <= on_availability


def test_scoring_inputs_cannot_contain_outcome_fields() -> None:
    reject_outcome_fields_in_scoring(FEATURE_FIELDS)
    reject_outcome_fields_in_scoring(ESTIMATOR_FIELDS)
    try:
        reject_outcome_fields_in_scoring(list(ESTIMATOR_FIELDS) + ["outcome_state"])
    except OutcomeAdapterError:
        return
    raise AssertionError("outcome field was allowed into scoring input")


def test_masked_effective_date_is_passed_through_unchanged() -> None:
    seen = {}

    def classify(*, loan_identifier: str, decision_month: str, followup_rows):
        seen["date"] = followup_rows[0]["zero_balance_effective_date"]
        payload = _blank_classified(loan_identifier, decision_month, state="U")
        payload["primary_reason"] = "unverified_voluntary_exit"
        payload["flag_missing_history"] = "false"
        payload["exit_effective_date"] = followup_rows[0]["zero_balance_effective_date"]
        payload["exit_code"] = "01"
        return payload

    outcomes = classify_eligible_histories(
        [_candidate("SYN-A")],
        {"SYN-A": [_followup("SYN-A", zb="01", zb_date="")]},
        run_id=RUN,
        index_version=INDEX,
        classify=classify,
    )
    assert seen["date"] == ""
    assert outcomes[0]["exit_effective_date"] == ""
