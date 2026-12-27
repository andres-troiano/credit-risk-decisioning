"""Named synthetic M5.1 label and maturity checks."""

from __future__ import annotations

import pytest

from credit_risk.held_out_evaluation.m51_contract import LabelError
from credit_risk.held_out_evaluation.m51_labels import (
    ReportingChangeError,
    classify_invented_history,
    eligible_entry,
    require_reporting_change_evidence,
)
from m51_support import REPORTING_EVIDENCE, followup_rows


def test_early_event_and_payoff_do_not_accelerate_maturity() -> None:
    event = classify_invented_history(
        loan_identifier="SYN-EARLY-E",
        decision_month="2023-12",
        followup_rows=followup_rows("SYN-EARLY-E", "2023-12", event_offset=1),
        observed_cutoff="2024-02",
        assessment_cutoff="2024-02",
    )
    payoff = classify_invented_history(
        loan_identifier="SYN-EARLY-P",
        decision_month="2023-12",
        followup_rows=followup_rows("SYN-EARLY-P", "2023-12", payoff_offset=1),
        observed_cutoff="2024-02",
        assessment_cutoff="2024-02",
    )
    assert event["status"] == "immature"
    assert event["outcome_state"] is None
    assert payoff["status"] == "immature"
    assert payoff["outcome_state"] is None


def test_structural_truncation_is_not_u() -> None:
    result = classify_invented_history(
        loan_identifier="SYN-TRUNC",
        decision_month="2023-12",
        followup_rows=followup_rows("SYN-TRUNC", "2023-12", truncate_after=6),
        observed_cutoff="2024-06",
        assessment_cutoff="2024-06",
    )
    assert result["structurally_truncated"] is True
    assert result["outcome_state"] is None
    assert result["status"] == "immature"


def test_month_boundaries_cure_collision_gap_and_ambiguous_exit() -> None:
    mature_cutoff = "2022-04"
    observed = "2022-01"
    month0 = classify_invented_history(
        loan_identifier="SYN-M0",
        decision_month="2020-01",
        followup_rows=followup_rows("SYN-M0", "2020-01", include_month_0=True),
        observed_cutoff=observed,
        assessment_cutoff=mature_cutoff,
    )
    month25 = classify_invented_history(
        loan_identifier="SYN-M25",
        decision_month="2020-01",
        followup_rows=followup_rows("SYN-M25", "2020-01", include_month_25=True, event_offset=25),
        observed_cutoff="2022-02",
        assessment_cutoff=mature_cutoff,
    )
    month1 = classify_invented_history(
        loan_identifier="SYN-M1",
        decision_month="2020-01",
        followup_rows=followup_rows("SYN-M1", "2020-01", event_offset=1),
        observed_cutoff=observed,
        assessment_cutoff=mature_cutoff,
    )
    month24 = classify_invented_history(
        loan_identifier="SYN-M24",
        decision_month="2020-01",
        followup_rows=followup_rows("SYN-M24", "2020-01", event_offset=24),
        observed_cutoff=observed,
        assessment_cutoff=mature_cutoff,
    )
    cure = classify_invented_history(
        loan_identifier="SYN-CURE",
        decision_month="2020-01",
        followup_rows=followup_rows("SYN-CURE", "2020-01", event_offset=3, cure_after_event=True),
        observed_cutoff=observed,
        assessment_cutoff=mature_cutoff,
    )
    collision = classify_invented_history(
        loan_identifier="SYN-COL",
        decision_month="2020-01",
        followup_rows=followup_rows("SYN-COL", "2020-01", collision_offset=4),
        observed_cutoff=observed,
        assessment_cutoff=mature_cutoff,
    )
    gap = classify_invented_history(
        loan_identifier="SYN-GAP",
        decision_month="2020-01",
        followup_rows=followup_rows("SYN-GAP", "2020-01", gap_offset=5),
        observed_cutoff=observed,
        assessment_cutoff=mature_cutoff,
    )
    ambiguous = classify_invented_history(
        loan_identifier="SYN-AMB",
        decision_month="2020-01",
        followup_rows=followup_rows("SYN-AMB", "2020-01", ambiguous_exit_offset=6),
        observed_cutoff=observed,
        assessment_cutoff=mature_cutoff,
    )
    negative = classify_invented_history(
        loan_identifier="SYN-N",
        decision_month="2020-01",
        followup_rows=followup_rows("SYN-N", "2020-01"),
        observed_cutoff=observed,
        assessment_cutoff=mature_cutoff,
    )
    payoff = classify_invented_history(
        loan_identifier="SYN-PAY",
        decision_month="2020-01",
        followup_rows=followup_rows("SYN-PAY", "2020-01", payoff_offset=8),
        observed_cutoff=observed,
        assessment_cutoff=mature_cutoff,
    )
    assert month0["outcome_state"] == "N"
    assert month25["outcome_state"] == "N"
    assert month1["outcome_state"] == "E"
    assert month24["outcome_state"] == "E"
    assert cure["outcome_state"] == "E"
    assert collision["outcome_state"] == "U"
    assert collision["binary_label"] is None
    assert gap["outcome_state"] == "U"
    assert ambiguous["outcome_state"] == "U"
    assert negative["outcome_state"] == "N"
    assert payoff["outcome_state"] == "N"


def test_reporting_change_and_eligibility() -> None:
    require_reporting_change_evidence(REPORTING_EVIDENCE)
    with pytest.raises(ReportingChangeError):
        require_reporting_change_evidence(None)
    with pytest.raises(ReportingChangeError):
        require_reporting_change_evidence({**REPORTING_EVIDENCE, "outcomes_profiled": True})
    eligible_entry(
        loan_identifier="SYN-OK",
        decision_month="2021-01",
        entry_upb="100000.00",
        status="00",
        active=True,
        modified_current=False,
        modified_prior=False,
        consistent_key_month=True,
    )
    with pytest.raises(LabelError):
        eligible_entry(
            loan_identifier="SYN-BAD",
            decision_month="2021-01",
            entry_upb="100000.00",
            status="01",
            active=True,
            modified_current=False,
            modified_prior=False,
            consistent_key_month=True,
        )
