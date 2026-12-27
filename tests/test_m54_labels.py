"""Named isolated M5.4 label checks on invented histories."""

from __future__ import annotations

from credit_risk.held_out_evaluation.m54_labels import classify_reserved_loan
from m51_support import followup_rows


def test_offsets_0_1_24_25_do_not_infer_event_order() -> None:
    month0 = classify_reserved_loan(
        loan_identifier="SYN-M0",
        decision_month="2021-01",
        followup_rows=followup_rows("SYN-M0", "2021-01", include_month_0=True, event_offset=0),
    )
    month25 = classify_reserved_loan(
        loan_identifier="SYN-M25",
        decision_month="2021-01",
        followup_rows=followup_rows("SYN-M25", "2021-01", include_month_25=True, event_offset=25),
    )
    month1 = classify_reserved_loan(
        loan_identifier="SYN-M1",
        decision_month="2021-01",
        followup_rows=followup_rows("SYN-M1", "2021-01", event_offset=1),
    )
    month24 = classify_reserved_loan(
        loan_identifier="SYN-M24",
        decision_month="2021-01",
        followup_rows=followup_rows("SYN-M24", "2021-01", event_offset=24),
    )
    assert month0["outcome_state"] != "E" or month0["primary_reason"]
    assert month1["outcome_state"] == "E"
    assert month24["outcome_state"] == "E"
    assert month25["outcome_state"] != "E"


def test_unsorted_histories_gaps_cures_payoff_duplicates_and_collisions() -> None:
    rows = followup_rows("SYN-UNS", "2021-03", event_offset=3, cure_after_event=True)
    unsorted = list(reversed(rows))
    cured = classify_reserved_loan(loan_identifier="SYN-UNS", decision_month="2021-03", followup_rows=unsorted)
    assert cured["outcome_state"] == "E"
    payoff = classify_reserved_loan(
        loan_identifier="SYN-PAY",
        decision_month="2021-03",
        followup_rows=followup_rows("SYN-PAY", "2021-03", payoff_offset=5),
    )
    assert payoff["outcome_state"] == "N"
    gap = classify_reserved_loan(
        loan_identifier="SYN-GAP",
        decision_month="2021-03",
        followup_rows=followup_rows("SYN-GAP", "2021-03", gap_offset=4),
    )
    assert gap["outcome_state"] == "U"
    collision = classify_reserved_loan(
        loan_identifier="SYN-COL",
        decision_month="2021-03",
        followup_rows=followup_rows("SYN-COL", "2021-03", collision_offset=7),
    )
    assert collision["outcome_state"] == "U"
    assert collision["unresolved_collision"] is True
    dup = followup_rows("SYN-DUP", "2021-03")
    dup.append(dict(dup[0]))
    duplicated = classify_reserved_loan(loan_identifier="SYN-DUP", decision_month="2021-03", followup_rows=dup)
    assert duplicated["outcome_state"] == "N"


def test_special_codes_early_exit_and_mature_null_u() -> None:
    special = followup_rows("SYN-RA", "2021-06")
    special[2]["current_loan_delinquency_status"] = "RA"
    result = classify_reserved_loan(loan_identifier="SYN-RA", decision_month="2021-06", followup_rows=special)
    assert result["outcome_state"] in {"N", "U"}
    early = classify_reserved_loan(
        loan_identifier="SYN-EARLY",
        decision_month="2023-12",
        followup_rows=followup_rows("SYN-EARLY", "2023-12", payoff_offset=1),
    )
    assert early["status"] == "mature"
    empty = classify_reserved_loan(loan_identifier="SYN-EMPTY", decision_month="2021-01", followup_rows=[])
    assert empty["outcome_state"] == "U"
    assert empty["binary_label"] is None
