"""Compare production numeric decisions with the independent supplement.

Membership, keys, counts and definedness are compared exactly. Continuous
metric summaries are not used to validate selection.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from credit_risk.portfolio_decisioning.m41_contract import build_policy_config, illustrative_schedule
from credit_risk.portfolio_decisioning.m41_select import (
    absolute_selects,
    near_band_flag,
    quota_size,
    scenario_selects,
    select_pool,
)
from m41_fixtures import candidate_row, parse_rows

SUPPLEMENT = json.loads(
    (Path(__file__).resolve().parent / "m41_independent" / "SUPPLEMENT.json").read_text(encoding="utf-8")
)


def _decision(flag: bool) -> str:
    return "select" if flag else "skip"


def test_supplement_quota_counts_match_exactly() -> None:
    for row in SUPPLEMENT["required_quota_table"]:
        assert quota_size(row["q"], row["N"]) == row["k"]
    for row in SUPPLEMENT["quota_integer_boundary_neighbors"]:
        assert quota_size(row["q"], row["n_below"]) == row["k_below"]
        assert quota_size(row["q"], row["n_at"]) == row["k_at"]
        assert quota_size(row["q"], row["n_above"]) == row["k_above"]


def test_supplement_threshold_and_payoff_decisions_match_exactly() -> None:
    for case in SUPPLEMENT["threshold_and_scenario_cases"]:
        schedule = illustrative_schedule(tau=case["tau"], scale=case["scale"])
        gain, loss = schedule.terms(Decimal(case["x"]))
        assert gain == Decimal(case["G"])
        assert loss == Decimal(case["L"])
        observed = []
        for item in case["adjacent_ascending"]:
            p = float(item["stored_p_str"])
            assert _decision(absolute_selects(p, case["tau"])) == item["absolute_limit"]
            assert _decision(scenario_selects(p, gain, loss)) == item["scenario_value"]
            observed.append(_decision(absolute_selects(p, case["tau"])))
        assert observed == case["adjacent_decisions"]


def test_supplement_arbitrary_and_zero_payoffs_match_exactly() -> None:
    for case in SUPPLEMENT["arbitrary_payoff_cases"]:
        gain = Decimal(case["G"])
        loss = Decimal(case["L"])
        for item in case["adjacent_ascending"]:
            p = float(item["stored_p_str"])
            assert _decision(scenario_selects(p, gain, loss)) == item["scenario_value"]
    zero = SUPPLEMENT["zero_payoff_skip"]
    assert _decision(scenario_selects(float(zero["p"]), Decimal(zero["G"]), Decimal(zero["L"]))) == zero["scenario_value"]


def test_supplement_h6_edges_match_exactly() -> None:
    for case in SUPPLEMENT["h6_cases"]:
        tau = case["tau"]
        assert near_band_flag(float(case["required_p"]), tau, 0.8, 1.2) is case["required_p_inside"]
        for edge in case["edges"]:
            assert near_band_flag(float(edge["below"]["stored_p_str"]), tau, 0.8, 1.2) is edge["below"]["inside"]
            assert near_band_flag(float(edge["edge"]["stored_p_str"]), tau, 0.8, 1.2) is edge["edge"]["inside"]
            assert near_band_flag(float(edge["above"]["stored_p_str"]), tau, 0.8, 1.2) is edge["above"]["inside"]


def test_supplement_fc_boundary_tie_keys_match_exactly() -> None:
    case = SUPPLEMENT["fc_quota_tie_at_boundary"]
    policy = build_policy_config(tau=0.25, q=case["q"])
    selected = {}
    for strategy, rows in (("F", case["f_candidates"]), ("C", case["c_candidates"])):
        parsed = parse_rows(
            [
                candidate_row(
                    loan_identifier=row["loan_identifier"],
                    decision_month=row["decision_month"],
                    launch=int(row["launch"]),
                    recipe=row["recipe"],
                    strategy=row["strategy"],
                    oriented_margin=float(row["oriented_margin"]),
                    predicted_probability=float(row["predicted_probability"]),
                    entry_upb=str(row["entry_upb"]),
                )
                for row in rows
            ]
        )
        chosen = select_pool(parsed, policy=policy, policy_id="fixed_share")
        selected[strategy] = [item.candidate.loan_identifier for item in chosen if item.selected]
        assert chosen[0].quota_k == case["k"]
    assert selected["F"] == case["f_selected_keys"]
    assert selected["C"] == case["c_selected_keys"]
    assert selected["F"] == selected["C"]
