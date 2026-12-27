"""Named synthetic M5.1 numeric and selection checks."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest

from credit_risk.held_out_evaluation.m51_contract import TAU, ContractError, parse_upb
from credit_risk.held_out_evaluation.m51_select import (
    absolute_selects,
    assert_fc_quota_identity,
    h6_band,
    quota_size,
    scenario_selects,
    select_pool,
)
from credit_risk.held_out_evaluation.m51_contract import payoff_terms


def _row(key: str, margin: float, probability: float, upb: str = "100.00") -> dict:
    return {
        "loan_identifier": key,
        "oriented_margin": margin,
        "predicted_probability": probability,
        "entry_upb": upb,
    }


def test_equality_skips_and_adjacent_floats() -> None:
    tau = float(TAU)
    below = math.nextafter(tau, 0.0)
    above = math.nextafter(tau, 1.0)
    assert absolute_selects(below) is True
    assert absolute_selects(tau) is False
    assert absolute_selects(above) is False
    assert absolute_selects(0.0093) is False


def test_inclusive_band_edges() -> None:
    assert h6_band(0.00744) == "near_below"
    assert h6_band(0.0093) == "near_at_or_above"
    assert h6_band(0.01116) == "near_at_or_above"
    assert h6_band(math.nextafter(0.00744, 0.0)) == "far_below"
    assert h6_band(math.nextafter(0.01116, 1.0)) == "far_above"


def test_quota_floor_ties_and_order_invariance() -> None:
    assert quota_size(5) == 4
    assert quota_size(6) == 4
    assert quota_size(1) == 0
    rows = [
        _row("SYN-B", 0.2, 0.02),
        _row("SYN-A", 0.1, 0.02),
        _row("SYN-C", 0.1, 0.03),
        _row("SYN-D", 0.3, 0.04),
        _row("SYN-E", 0.4, 0.05),
    ]
    first = select_pool(rows, policy_id="fixed_share")
    second = select_pool(list(reversed(rows)), policy_id="fixed_share")
    selected = [item["loan_identifier"] for item in first if item["selected"]]
    assert selected == ["SYN-A", "SYN-B", "SYN-C", "SYN-D"]
    assert [item["loan_identifier"] for item in second if item["selected"]] == selected
    tied = [item for item in first if item["loan_identifier"] in {"SYN-A", "SYN-C"}]
    assert all(item["boundary_tie"] or item["oriented_margin"] == 0.1 for item in tied)
    prob_ties = [item["loan_identifier"] for item in first if item["probability_tie"]]
    assert set(prob_ties) == {"SYN-A", "SYN-B"}


def test_fc_quota_identity_and_float_upb_rejected() -> None:
    f_rows = [_row(f"SYN-{i}", float(i), 0.2) for i in range(5)]
    c_rows = [_row(f"SYN-{i}", float(i), 0.4) for i in range(5)]
    f_dec = select_pool(f_rows, policy_id="fixed_share")
    c_dec = select_pool(c_rows, policy_id="fixed_share")
    assert_fc_quota_identity(f_dec, c_dec)
    with pytest.raises(ContractError):
        parse_upb(100.0)


def test_base_break_even_matches_limit() -> None:
    gain, loss = payoff_terms(Decimal("100.00"), "base")
    assert gain / (gain + loss) == TAU
    assert scenario_selects(0.0092, gain, loss) is True
    assert scenario_selects(0.0093, gain, loss) is False
