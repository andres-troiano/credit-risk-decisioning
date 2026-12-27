"""Named synthetic checks for strict M1 flag decoding after the post-study fix."""

from __future__ import annotations

import pytest

from credit_risk.analytical_dataset.m1_flag_decode import M1FlagError, decode_m1_wire_flag, decode_m1_wire_flags
from credit_risk.analytical_dataset.m1_outcomes import classify_loan_outcome
from credit_risk.held_out_evaluation.m51_contract import LabelError
from credit_risk.held_out_evaluation.m51_labels import classify_invented_history
from credit_risk.held_out_evaluation.m51_metrics import binary_loss, collision_as_event_rows, evaluate_pool
from credit_risk.held_out_evaluation.m54_contract import EvaluationError
from credit_risk.held_out_evaluation.m54_labels import classify_reserved_loan
from m51_support import followup_rows


def _invented(loan_id: str, **kwargs):
    return followup_rows(loan_id, "2021-03", **kwargs)


def _m51(loan_id: str, rows):
    return classify_invented_history(
        loan_identifier=loan_id,
        decision_month="2021-03",
        followup_rows=rows,
        observed_cutoff="2026-03",
        assessment_cutoff="2026-03",
    )


def test_decoder_accepts_only_canonical_lowercase_strings() -> None:
    assert decode_m1_wire_flag("true", field="unresolved_collision") is True
    assert decode_m1_wire_flag("false", field="unresolved_collision") is False
    with pytest.raises(M1FlagError, match="malformed|canonical|missing"):
        decode_m1_wire_flag("TRUE", field="unresolved_collision")
    with pytest.raises(M1FlagError):
        decode_m1_wire_flag("False", field="unresolved_collision")
    with pytest.raises(M1FlagError):
        decode_m1_wire_flag(True, field="unresolved_collision")
    with pytest.raises(M1FlagError):
        decode_m1_wire_flag(False, field="unresolved_collision")
    with pytest.raises(M1FlagError):
        decode_m1_wire_flag(None, field="unresolved_collision")
    with pytest.raises(M1FlagError):
        decode_m1_wire_flags({"unresolved_collision": "false"})


def test_m1_serializer_still_emits_lowercase_strings() -> None:
    classified = classify_loan_outcome(
        loan_identifier="SYN-WIRE",
        decision_month="2021-03",
        followup_rows=_invented("SYN-WIRE"),
    )
    assert classified["unresolved_collision"] == "false"
    assert classified["flag_cure_after_event"] == "false"
    assert classified["outcome_state"] == "N"
    assert classified["binary_label"] == 0


def test_both_consumers_decode_mixed_flags_on_m1_shaped_output() -> None:
    fixtures = {
        "SYN-NEG": (_invented("SYN-NEG"), "N", 0, False, False, False, False),
        "SYN-EVT": (
            _invented("SYN-EVT", event_offset=4, cure_after_event=True),
            "E",
            1,
            False,
            True,
            False,
            False,
        ),
        "SYN-COL": (
            _invented("SYN-COL", collision_offset=7),
            "U",
            None,
            True,
            False,
            False,
            True,
        ),
        "SYN-GAP": (
            _invented("SYN-GAP", gap_offset=4),
            "U",
            None,
            False,
            False,
            True,
            False,
        ),
        "SYN-EMPTY": ([], "U", None, False, False, True, False),
    }
    for loan_id, (rows, state, label, collision, cure, missing, same_month) in fixtures.items():
        wire = classify_loan_outcome(
            loan_identifier=loan_id,
            decision_month="2021-03",
            followup_rows=rows,
        )
        left = _m51(loan_id, rows)
        right = classify_reserved_loan(
            loan_identifier=loan_id,
            decision_month="2021-03",
            followup_rows=rows,
        )
        for consumed in (left, right):
            assert consumed["outcome_state"] == state == wire["outcome_state"]
            assert consumed["binary_label"] == label == wire["binary_label"]
            assert consumed["unresolved_collision"] is collision
            assert consumed["flag_cure_after_event"] is cure
            assert consumed["flag_missing_history"] is missing
            assert consumed["flag_same_month_event_and_exit"] is same_month
            assert wire["unresolved_collision"] == ("true" if collision else "false")


def test_consumers_reject_invalid_or_missing_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _invented("SYN-BAD")
    honest = classify_loan_outcome(
        loan_identifier="SYN-BAD",
        decision_month="2021-03",
        followup_rows=rows,
    )

    def malformed(**_kwargs):
        payload = dict(honest)
        payload["unresolved_collision"] = "TRUE"
        return payload

    def missing(**_kwargs):
        payload = dict(honest)
        del payload["flag_same_month_event_and_exit"]
        return payload

    monkeypatch.setattr("credit_risk.held_out_evaluation.m51_labels.classify_loan_outcome", malformed)
    with pytest.raises(LabelError, match="malformed or missing"):
        _m51("SYN-BAD", rows)
    monkeypatch.setattr("credit_risk.held_out_evaluation.m54_labels.classify_loan_outcome", malformed)
    with pytest.raises(EvaluationError, match="malformed or missing"):
        classify_reserved_loan(
            loan_identifier="SYN-BAD",
            decision_month="2021-03",
            followup_rows=rows,
        )
    monkeypatch.setattr("credit_risk.held_out_evaluation.m51_labels.classify_loan_outcome", missing)
    with pytest.raises(LabelError, match="malformed or missing"):
        _m51("SYN-BAD", rows)
    monkeypatch.setattr("credit_risk.held_out_evaluation.m54_labels.classify_loan_outcome", missing)
    with pytest.raises(EvaluationError, match="malformed or missing"):
        classify_reserved_loan(
            loan_identifier="SYN-BAD",
            decision_month="2021-03",
            followup_rows=rows,
        )


def test_collision_sensitivity_marks_only_genuine_unresolved_collisions() -> None:
    loans = [
        ("SYN-NEG", _invented("SYN-NEG"), "N", 0, False, 0.02, True, False),
        ("SYN-EVT", _invented("SYN-EVT", event_offset=4), "E", 1, False, 0.04, False, True),
        ("SYN-COL", _invented("SYN-COL", collision_offset=7), "U", None, True, 0.03, True, False),
        ("SYN-GAP", _invented("SYN-GAP", gap_offset=4), "U", None, False, 0.01, False, True),
    ]
    pool = []
    for loan_id, rows, state, label, collision, probability, selected_a, selected_b in loans:
        consumed = classify_reserved_loan(
            loan_identifier=loan_id,
            decision_month="2021-03",
            followup_rows=rows,
        )
        assert consumed["outcome_state"] == state
        assert consumed["binary_label"] == label
        assert consumed["unresolved_collision"] is collision
        pool.append(
            {
                "loan_identifier": loan_id,
                "entry_upb": "100000.00",
                "p_A": probability,
                "p_B": probability + 0.01,
                "a_A": selected_a,
                "a_B": selected_b,
                "outcome_state": consumed["outcome_state"],
                "binary_label": consumed["binary_label"],
                "unresolved_collision": consumed["unresolved_collision"],
            }
        )
    converted = collision_as_event_rows(pool)
    by_id = {row["loan_identifier"]: row for row in converted}
    assert by_id["SYN-COL"]["outcome_state"] == "E"
    assert by_id["SYN-COL"]["binary_label"] == 1
    assert by_id["SYN-GAP"]["outcome_state"] == "U"
    assert by_id["SYN-NEG"]["outcome_state"] == "N"
    assert by_id["SYN-EVT"]["outcome_state"] == "E"
    primary = evaluate_pool(pool, scenario="base")
    assert primary["n_event"] == 1
    assert primary["n_negative"] == 1
    assert primary["n_unresolved"] == 2
    resolved_loss = binary_loss(0.02, 0) + binary_loss(0.04, 1)
    assert primary["loss_sum_A_resolved"] == pytest.approx(resolved_loss, abs=1e-12)
    sensitivity = evaluate_pool(converted, scenario="base")
    assert sensitivity["n_event"] == 2
    assert sensitivity["n_unresolved"] == 1
    assert primary["primitives"]["value_resolved"] == evaluate_pool(pool, scenario="base")[
        "primitives"
    ]["value_resolved"]
