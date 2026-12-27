"""M4.1 outcome-free selection rules."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest

from credit_risk.portfolio_decisioning.m41_contract import ContractError, IntegrityError, build_policy_config, illustrative_schedule
from credit_risk.portfolio_decisioning.m41_select import (
    parse_candidate,
    quota_size,
    scenario_selects,
    select_pool,
    validate_candidate_coverage,
)
from m41_fixtures import parse_rows, tiny_pool_rows


def _policy(tau: float = 0.25, q: float = 0.5):
    return build_policy_config(tau=tau, q=q, payoff_scale="0.10")


def _loans():
    return [
        {"loan_identifier": "SYN-B", "oriented_margin": -0.4, "predicted_probability": 0.10, "entry_upb": "100.00"},
        {"loan_identifier": "SYN-A", "oriented_margin": -0.4, "predicted_probability": 0.10, "entry_upb": "250.50"},
        {"loan_identifier": "SYN-C", "oriented_margin": 0.2, "predicted_probability": 0.25, "entry_upb": "80.00"},
        {"loan_identifier": "SYN-D", "oriented_margin": 0.8, "predicted_probability": 0.40, "entry_upb": "90.01"},
        {"loan_identifier": "SYN-E", "oriented_margin": 1.1, "predicted_probability": 0.55, "entry_upb": "70.00"},
    ]


def test_absolute_limit_is_strict_and_adjacent_values() -> None:
    tau = 0.25
    policy = _policy(tau=tau, q=0.4)
    loans = _loans()
    loans[2]["predicted_probability"] = tau
    loans[1]["predicted_probability"] = math.nextafter(tau, 0.0)
    loans[3]["predicted_probability"] = math.nextafter(tau, 1.0)
    rows = parse_rows(tiny_pool_rows(loans=loans))
    selected = {
        item.candidate.loan_identifier: item.selected
        for item in select_pool(rows, policy=policy, policy_id="absolute_risk_limit")
    }
    assert selected["SYN-A"] is True
    assert selected["SYN-C"] is False
    assert selected["SYN-D"] is False
    assert selected["SYN-B"] is True


def test_fixed_share_quota_ties_and_reordered_input() -> None:
    policy = _policy(tau=0.3, q=0.2)
    loans = _loans()
    rows = parse_rows(tiny_pool_rows(loans=loans))
    reversed_rows = tuple(reversed(rows))
    first = select_pool(rows, policy=policy, policy_id="fixed_share")
    second = select_pool(reversed_rows, policy=policy, policy_id="fixed_share")
    selected_first = [item.candidate.loan_identifier for item in first if item.selected]
    selected_second = [item.candidate.loan_identifier for item in second if item.selected]
    assert quota_size(0.2, 5) == 1
    assert selected_first == ["SYN-A"]
    assert selected_second == selected_first
    boundary = {item.candidate.loan_identifier for item in first if item.boundary_tie}
    assert boundary == {"SYN-A", "SYN-B"}
    safeguard = {item.candidate.loan_identifier for item in first if item.safeguard_probability_tie}
    assert "SYN-A" in safeguard and "SYN-B" in safeguard
    assert all(item.candidate.entry_upb > 0 for item in first)


def test_qn_near_integers() -> None:
    assert quota_size(0.5, 5) == 2
    assert quota_size(0.2, 5) == 1
    assert quota_size(0.199999999999, 5) == 0
    assert quota_size(0.8, 5) == 4
    assert quota_size(0.3, 3) == 0
    assert quota_size(0.34, 3) == 1


def test_scenario_value_matches_break_even_including_varying_upb() -> None:
    tau = 0.2
    schedule = illustrative_schedule(tau=tau, scale="0.10")
    for upb in (Decimal("100.00"), Decimal("250.555"), Decimal("0.01")):
        gain, loss = schedule.terms(upb)
        assert gain / (gain + loss) == Decimal("0.2")
        assert scenario_selects(0.199999, gain, loss) is True
        assert scenario_selects(0.2, gain, loss) is False
        modeled_positive = (Decimal("0.19") * (gain + loss)) < gain
        assert modeled_positive is True
    assert scenario_selects(0.01, Decimal("0"), Decimal("0")) is False


def test_scenario_policy_selects_on_modeled_value() -> None:
    policy = _policy(tau=0.2, q=0.5)
    rows = parse_rows(tiny_pool_rows(loans=_loans()))
    chosen = select_pool(rows, policy=policy, policy_id="scenario_value")
    by_key = {item.candidate.loan_identifier: item for item in chosen}
    assert by_key["SYN-B"].selected is True
    assert by_key["SYN-C"].selected is False
    assert by_key["SYN-A"].gain == policy.schedule().gain_per_upb * Decimal("250.50")


def test_coverage_rejects_missing_duplicate_extra_and_future_fields() -> None:
    rows = parse_rows(tiny_pool_rows(loans=_loans()[:3]))
    keys = tuple(row.key() for row in rows)
    validate_candidate_coverage(
        rows,
        eligible_keys=keys,
        month="2009-03",
        launch=2008,
        recipe="RCS-01",
        strategy="F",
    )
    with pytest.raises(IntegrityError):
        validate_candidate_coverage(
            rows[:-1],
            eligible_keys=keys,
            month="2009-03",
            launch=2008,
            recipe="RCS-01",
            strategy="F",
        )
    with pytest.raises(IntegrityError):
        validate_candidate_coverage(
            rows + rows[:1],
            eligible_keys=keys,
            month="2009-03",
            launch=2008,
            recipe="RCS-01",
            strategy="F",
        )
    extra = parse_rows(
        tiny_pool_rows(
            loans=_loans()[:3]
            + [{"loan_identifier": "SYN-Z", "oriented_margin": 0.0, "predicted_probability": 0.2, "entry_upb": "10"}]
        )
    )
    with pytest.raises(IntegrityError):
        validate_candidate_coverage(
            extra,
            eligible_keys=keys,
            month="2009-03",
            launch=2008,
            recipe="RCS-01",
            strategy="F",
        )
    bad = tiny_pool_rows(loans=_loans()[:1])[0]
    bad["outcome_state"] = "E"
    with pytest.raises(IntegrityError):
        parse_candidate(bad)
    nonfinite = tiny_pool_rows(loans=_loans()[:1])[0]
    nonfinite["oriented_margin"] = float("nan")
    with pytest.raises(IntegrityError):
        parse_candidate(nonfinite)


def test_tau_and_q_must_be_open_unit_interval() -> None:
    with pytest.raises(ContractError):
        build_policy_config(tau=0.0, q=0.5)
    with pytest.raises(ContractError):
        build_policy_config(tau=0.2, q=1.0)
