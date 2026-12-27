"""Named M5.3 policy, skip, tie, H6 and seal checks."""

from __future__ import annotations

from decimal import Decimal

import pytest

from credit_risk.held_out_evaluation.m51_select import absolute_selects, h6_band, quota_size, select_pool
from credit_risk.held_out_evaluation.m53_contract import IntegrityFailure, a1_period_flags
from credit_risk.held_out_evaluation.m53_seal import build_partition
from credit_risk.held_out_evaluation.m53_verify import verify_partition_payload


def test_threshold_equality_skips_and_quota_uses_unrounded_margin() -> None:
    assert absolute_selects(0.0093) is False
    assert absolute_selects(0.0092) is True
    assert quota_size(10) == 8
    rows = [
        {
            "loan_identifier": "B",
            "oriented_margin": -1.0,
            "predicted_probability": 0.01,
            "entry_upb": "100.00",
        },
        {
            "loan_identifier": "A",
            "oriented_margin": -1.0,
            "predicted_probability": 0.02,
            "entry_upb": "100.00",
        },
        {
            "loan_identifier": "C",
            "oriented_margin": 0.5,
            "predicted_probability": 0.03,
            "entry_upb": "100.00",
        },
        {
            "loan_identifier": "D",
            "oriented_margin": 0.6,
            "predicted_probability": 0.04,
            "entry_upb": "100.00",
        },
        {
            "loan_identifier": "E",
            "oriented_margin": 0.7,
            "predicted_probability": 0.05,
            "entry_upb": "100.00",
        },
    ]
    chosen = select_pool(rows, policy_id="fixed_share")
    selected = [item["loan_identifier"] for item in chosen if item["selected"]]
    assert selected == ["A", "B", "C", "D"]
    assert all(item["skipped"] is (not item["selected"]) for item in chosen)


def test_h6_bands_use_declared_edges_including_upper_equality() -> None:
    assert h6_band(0.00744) == "near_below"
    assert h6_band(0.0093) == "near_at_or_above"
    assert h6_band(0.01116) == "near_at_or_above"
    assert h6_band(0.011160000000000002) == "far_above"


def test_seal_records_skips_h6_and_a1_flags_without_outcomes() -> None:
    keys = ["A", "B", "C", "D", "E"]
    scores = {
        arm: [(-2.0 + i * 0.4, 0.004 + i * 0.002) for i in range(5)]
        for arm in ("F", "C", "R")
    }
    exposure = [
        {"entry_upb": "1000.00", "entry_age": "1", "dti_missing": i == 0}
        for i in range(5)
    ]
    partition = build_partition(
        month="2023-11",
        recipe="RCS-01",
        keys=keys,
        scores=scores,
        exposure=exposure,
        state_digest="synthetic-state",
        update_year=2023,
    )
    assert partition["outcomes_included"] is False
    assert partition["a1_periods"] == a1_period_flags("2023-11")
    assert partition["a1_periods"]["reserved_final_quarter"] is True
    assert partition["a1_periods"]["reserved_first_33"] is False
    for policy in partition["decisions"].values():
        for arm_rows in policy.values():
            assert all("skipped" in row and "selected" in row for row in arm_rows)
    checked = verify_partition_payload(partition, expected_keys=keys)
    assert checked["n"] == 5
    poisoned = dict(partition)
    poisoned["rows"] = [dict(partition["rows"][0], outcome_state="E")] + partition["rows"][1:]
    with pytest.raises(IntegrityFailure):
        verify_partition_payload(poisoned, expected_keys=keys)
    _ = Decimal
