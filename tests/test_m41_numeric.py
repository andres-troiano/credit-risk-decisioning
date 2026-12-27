"""Exact decimal quota, threshold, payoff and H6 boundary regressions."""

from __future__ import annotations

import json
import math
from decimal import Decimal

from credit_risk.portfolio_decisioning.m41_contract import (
    NUMERIC_SEMANTICS_VERSION,
    build_policy_config,
    illustrative_schedule,
    shortest_roundtrip_decimal,
)
from credit_risk.portfolio_decisioning.m41_select import (
    absolute_selects,
    near_band_flag,
    quota_size,
    scenario_selects,
    select_pool,
)
from credit_risk.portfolio_decisioning.m41_eval import _decision_from_row
from m41_fixtures import parse_rows, tiny_pool_rows


def _pool(n: int, *, tie_at: int | None = None, strategy: str = "F") -> list[dict]:
    loans = []
    for index in range(n):
        margin = float(index)
        if tie_at is not None and index in {tie_at - 1, tie_at}:
            margin = float(tie_at - 1)
        loans.append(
            {
                "loan_identifier": f"SYN-Q-{index:04d}",
                "oriented_margin": margin,
                "predicted_probability": 0.20,
                "entry_upb": "100.00",
            }
        )
    return tiny_pool_rows(strategy=strategy, loans=loans)


def test_exact_decimal_quota_counts() -> None:
    assert quota_size(0.82, 150) == 123
    assert quota_size(0.82, 4800) == 3936
    assert quota_size(0.29, 100) == 29
    assert quota_size(0.3, 3) == 0
    # Immediately below and above an integer boundary for declared q = 0.82.
    assert quota_size(0.82, 149) == 122
    assert quota_size(0.82, 151) == 123
    assert quota_size("0.82", 150) == 123


def test_fixed_share_selects_exact_key_sets_and_fc_boundary_tie() -> None:
    policy = build_policy_config(tau=0.25, q=0.29)
    f_rows = parse_rows(_pool(100, tie_at=29, strategy="F"))
    c_source = _pool(100, tie_at=29, strategy="C")
    for row in c_source:
        row["predicted_probability"] = 0.27
    c_rows = parse_rows(c_source)
    f_dec = select_pool(f_rows, policy=policy, policy_id="fixed_share")
    c_dec = select_pool(c_rows, policy=policy, policy_id="fixed_share")
    f_keys = [item.candidate.loan_identifier for item in f_dec if item.selected]
    c_keys = [item.candidate.loan_identifier for item in c_dec if item.selected]
    expected = [f"SYN-Q-{index:04d}" for index in range(29)]
    assert f_dec[0].quota_k == 29
    assert f_keys == expected
    assert c_keys == expected
    boundary = {item.candidate.loan_identifier for item in f_dec if item.boundary_tie}
    assert "SYN-Q-0028" in boundary and "SYN-Q-0029" in boundary


def _equality_fixture(tau: float, upb: str):
    schedule = illustrative_schedule(tau=tau, scale="0.10")
    gain, loss = schedule.terms(Decimal(upb))
    below = math.nextafter(tau, 0.0)
    above = math.nextafter(tau, 1.0)
    return schedule, gain, loss, below, tau, above


def test_base_payoff_equality_and_adjacent_floats() -> None:
    schedule, gain, loss, below, equal, above = _equality_fixture(0.015, "100000.00")
    assert gain == Decimal("150")
    assert loss == Decimal("9850")
    assert schedule.gain_per_upb == Decimal("0.00150")
    decisions = [
        absolute_selects(below, 0.015),
        absolute_selects(equal, 0.015),
        absolute_selects(above, 0.015),
    ]
    scenario = [
        scenario_selects(below, gain, loss),
        scenario_selects(equal, gain, loss),
        scenario_selects(above, gain, loss),
    ]
    assert decisions == [True, False, False]
    assert scenario == [True, False, False]
    mixed = Decimal.from_float(0.015) * (gain + loss)
    assert mixed < gain
    assert shortest_roundtrip_decimal(0.015) * (gain + loss) == gain


def test_threshold_and_payoff_repeat_for_other_tau_and_balances() -> None:
    for tau in (0.009, 0.01):
        for upb in ("100000.00", "250.50", "1.00"):
            _, gain, loss, below, equal, above = _equality_fixture(tau, upb)
            assert [absolute_selects(value, tau) for value in (below, equal, above)] == [True, False, False]
            assert [scenario_selects(value, gain, loss) for value in (below, equal, above)] == [True, False, False]


def test_arbitrary_and_both_zero_payoffs() -> None:
    gain, loss = Decimal("2.00"), Decimal("8.00")
    assert scenario_selects(0.199999, gain, loss) is True
    assert scenario_selects(0.2, gain, loss) is False
    assert scenario_selects(0.200001, gain, loss) is False
    assert scenario_selects(0.01, Decimal("0"), Decimal("0")) is False
    policy = build_policy_config(tau=0.2, q=0.5)
    rows = parse_rows(
        tiny_pool_rows(
            loans=[
                {
                    "loan_identifier": "SYN-Z",
                    "oriented_margin": 0.0,
                    "predicted_probability": 0.01,
                    "entry_upb": "10.00",
                }
            ]
        )
    )
    chosen = select_pool(
        rows,
        policy=policy,
        policy_id="scenario_value",
        explicit_payoffs={"SYN-Z": (Decimal("0"), Decimal("0"))},
    )
    assert chosen[0].selected is False


def test_h6_inclusive_edges_and_adjacent_values() -> None:
    assert near_band_flag(0.0108, 0.009, 0.8, 1.2) is True
    assert near_band_flag(math.nextafter(0.0108, 1.0), 0.009, 0.8, 1.2) is False
    assert near_band_flag(0.0200, 0.025, 0.8, 1.2) is True
    assert near_band_flag(math.nextafter(0.0200, 0.0), 0.025, 0.8, 1.2) is False
    policy = build_policy_config(tau=0.009, q=0.5)
    rows = parse_rows(
        tiny_pool_rows(
            loans=[
                {
                    "loan_identifier": "SYN-H6",
                    "oriented_margin": 0.0,
                    "predicted_probability": 0.0108,
                    "entry_upb": "10.00",
                }
            ]
        )
    )
    chosen = select_pool(rows, policy=policy, policy_id="absolute_risk_limit")
    assert chosen[0].near_band is True
    assert policy.to_dict()["numeric_semantics"]["version"] == NUMERIC_SEMANTICS_VERSION


def test_same_numeric_convention_after_json_round_trip() -> None:
    payload = {
        "p": 0.015,
        "tau": 0.015,
        "q": 0.82,
        "h6_p": 0.0108,
        "h6_tau": 0.009,
    }
    loaded = json.loads(json.dumps(payload))
    assert loaded["p"] == 0.015
    schedule = illustrative_schedule(tau=loaded["tau"], scale="0.10")
    gain, loss = schedule.terms(Decimal("100000.00"))
    assert absolute_selects(loaded["p"], loaded["tau"]) is False
    assert scenario_selects(loaded["p"], gain, loss) is False
    assert quota_size(loaded["q"], 150) == 123
    assert near_band_flag(loaded["h6_p"], loaded["h6_tau"], 0.8, 1.2) is True
    policy = build_policy_config(tau=loaded["tau"], q=loaded["q"])
    restored = json.loads(json.dumps(policy.to_dict()))
    assert restored["tau_declared"] == "0.015"
    assert restored["q_declared"] == "0.82"
    assert restored["numeric_semantics"]["version"] == NUMERIC_SEMANTICS_VERSION
    assert quota_size(restored["q_declared"], 150) == 123
    rows = parse_rows(
        tiny_pool_rows(
            loans=[
                {
                    "loan_identifier": "SYN-SEAL",
                    "oriented_margin": 0.0,
                    "predicted_probability": 0.015,
                    "entry_upb": "100000.00",
                }
            ]
        )
    )
    chosen = select_pool(rows, policy=policy, policy_id="scenario_value")
    restored_row = json.loads(json.dumps(chosen[0].to_row()))
    reloaded = _decision_from_row(restored_row)
    assert reloaded.candidate.predicted_probability == 0.015
    assert reloaded.selected is False
    assert absolute_selects(reloaded.candidate.predicted_probability, restored["tau_declared"]) is False
    assert scenario_selects(reloaded.candidate.predicted_probability, reloaded.gain, reloaded.loss) is False
    assert shortest_roundtrip_decimal(reloaded.candidate.predicted_probability) == Decimal("0.015")
