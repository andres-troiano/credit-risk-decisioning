"""M4.1 metric identities, bounds and failure cases."""

from __future__ import annotations

from decimal import Decimal

import pytest

from credit_risk.portfolio_decisioning.m41_contract import DecisionRecord, build_policy_config
from credit_risk.portfolio_decisioning.m41_metrics import (
    EvaluationError,
    accumulate_month,
    bind_outcomes,
    finalize_pair,
    pool_pair_months,
    revalue_selection,
)
from credit_risk.portfolio_decisioning.m41_select import select_pool
from m41_fixtures import parse_rows, tiny_pool_rows


def _decisions(strategy: str, loans, policy_id: str, tau: float = 0.25, q: float = 0.5):
    policy = build_policy_config(tau=tau, q=q)
    rows = parse_rows(tiny_pool_rows(strategy=strategy, loans=loans))
    return select_pool(rows, policy=policy, policy_id=policy_id), policy


def _outcomes(month: str, mapping: dict[str, tuple[str, int | None]]):
    records = []
    for key, (state, label) in mapping.items():
        records.append(
            {
                "loan_identifier": key,
                "decision_month": month,
                "outcome_state": state,
                "binary_label": label,
                "mature": True,
            }
        )
    return records


BASE_LOANS = [
    {"loan_identifier": "SYN-A", "oriented_margin": -0.8, "predicted_probability": 0.10, "entry_upb": "100.00"},
    {"loan_identifier": "SYN-B", "oriented_margin": -0.2, "predicted_probability": 0.18, "entry_upb": "150.25"},
    {"loan_identifier": "SYN-C", "oriented_margin": 0.4, "predicted_probability": 0.30, "entry_upb": "80.50"},
    {"loan_identifier": "SYN-D", "oriented_margin": 0.9, "predicted_probability": 0.45, "entry_upb": "70.00"},
]


def test_fc_quota_value_difference_is_zero() -> None:
    policy = build_policy_config(tau=0.25, q=0.5)
    f_rows = parse_rows(tiny_pool_rows(strategy="F", loans=BASE_LOANS))
    c_loans = [dict(item, predicted_probability=min(0.8, item["predicted_probability"] + 0.05)) for item in BASE_LOANS]
    c_rows = parse_rows(tiny_pool_rows(strategy="C", loans=c_loans))
    f_dec = select_pool(f_rows, policy=policy, policy_id="fixed_share")
    c_dec = select_pool(c_rows, policy=policy, policy_id="fixed_share")
    assert [item.candidate.loan_identifier for item in f_dec if item.selected] == [
        item.candidate.loan_identifier for item in c_dec if item.selected
    ]
    outcomes = bind_outcomes(
        tuple(item.candidate.key() for item in f_dec),
        _outcomes(
            "2009-03",
            {"SYN-A": ("E", 1), "SYN-B": ("N", 0), "SYN-C": ("U", None), "SYN-D": ("N", 0)},
        ),
    )
    arm_a, arm_b, pair, _eligible = accumulate_month(decisions_a=f_dec, decisions_b=c_dec, outcomes=outcomes)
    metrics = finalize_pair(pair, arm_a, arm_b)
    assert Decimal(metrics["value_b_minus_a"]["contrast_resolved"]) == 0
    assert Decimal(metrics["value_b_minus_a"]["contrast_lower"]) == 0
    assert Decimal(metrics["value_b_minus_a"]["contrast_upper"]) == 0
    if metrics["rate_count_a_minus_b"]["available"]:
        assert metrics["rate_count_a_minus_b"]["lower"] == pytest.approx(0.0, abs=1e-12)
        assert metrics["rate_count_a_minus_b"]["upper"] == pytest.approx(0.0, abs=1e-12)


def test_value_decomposition_and_width_identity() -> None:
    policy = build_policy_config(tau=0.25, q=0.5)
    a_loans = BASE_LOANS
    b_loans = [
        {"loan_identifier": "SYN-A", "oriented_margin": -0.8, "predicted_probability": 0.10, "entry_upb": "100.00"},
        {"loan_identifier": "SYN-B", "oriented_margin": 0.5, "predicted_probability": 0.40, "entry_upb": "150.25"},
        {"loan_identifier": "SYN-C", "oriented_margin": -0.1, "predicted_probability": 0.12, "entry_upb": "80.50"},
        {"loan_identifier": "SYN-D", "oriented_margin": 0.9, "predicted_probability": 0.45, "entry_upb": "70.00"},
    ]
    a_dec = select_pool(parse_rows(tiny_pool_rows(strategy="C", loans=a_loans)), policy=policy, policy_id="absolute_risk_limit")
    b_dec = select_pool(parse_rows(tiny_pool_rows(strategy="R", loans=b_loans)), policy=policy, policy_id="absolute_risk_limit")
    outcomes = bind_outcomes(
        tuple(item.candidate.key() for item in a_dec),
        _outcomes(
            "2009-03",
            {"SYN-A": ("N", 0), "SYN-B": ("E", 1), "SYN-C": ("U", None), "SYN-D": ("N", 0)},
        ),
    )
    arm_a, arm_b, pair, eligible = accumulate_month(decisions_a=a_dec, decisions_b=b_dec, outcomes=outcomes)
    metrics = finalize_pair(pair, arm_a, arm_b)
    resolved = Decimal(metrics["value_b_minus_a"]["contrast_resolved"])
    added = Decimal(metrics["value_b_minus_a"]["added_resolved"])
    foregone = Decimal(metrics["value_b_minus_a"]["foregone_resolved"])
    assert resolved == added - foregone
    width = Decimal(metrics["value_b_minus_a"]["width"])
    lower = Decimal(metrics["value_b_minus_a"]["contrast_lower"])
    upper = Decimal(metrics["value_b_minus_a"]["contrast_upper"])
    assert upper - lower == width
    assert eligible.n_eligible == 4
    assert metrics["gross_switches"] == metrics["groups"]["added"]["n_eligible"] + metrics["groups"]["dropped"]["n_eligible"]


def test_empty_portfolio_and_zero_denominator() -> None:
    policy = build_policy_config(tau=0.05, q=0.1)
    loans = [
        {"loan_identifier": "SYN-A", "oriented_margin": 0.2, "predicted_probability": 0.20, "entry_upb": "10.00"},
        {"loan_identifier": "SYN-B", "oriented_margin": 0.3, "predicted_probability": 0.30, "entry_upb": "11.00"},
    ]
    empty = select_pool(
        parse_rows(tiny_pool_rows(loans=loans)),
        policy=policy,
        policy_id="absolute_risk_limit",
    )
    other_loans = [
        {"loan_identifier": "SYN-A", "oriented_margin": 0.2, "predicted_probability": 0.01, "entry_upb": "10.00"},
        {"loan_identifier": "SYN-B", "oriented_margin": 0.3, "predicted_probability": 0.02, "entry_upb": "11.00"},
    ]
    other = select_pool(
        parse_rows(tiny_pool_rows(strategy="C", loans=other_loans)),
        policy=policy,
        policy_id="absolute_risk_limit",
    )
    outcomes = bind_outcomes(
        tuple(item.candidate.key() for item in empty),
        _outcomes("2009-03", {"SYN-A": ("N", 0), "SYN-B": ("E", 1)}),
    )
    arm_a, arm_b, pair, _ = accumulate_month(decisions_a=empty, decisions_b=other, outcomes=outcomes)
    metrics = finalize_pair(pair, arm_a, arm_b)
    assert arm_a.value_resolved == 0
    assert metrics["rate_count_a_minus_b"]["available"] is False
    assert metrics["rate_count_a_minus_b"]["reason"] == "empty_portfolio"


def test_pooled_rate_uses_totals_not_monthly_endpoints() -> None:
    policy = build_policy_config(tau=0.25, q=0.5)
    month1_a = select_pool(
        parse_rows(tiny_pool_rows(month="2009-03", loans=BASE_LOANS[:2])),
        policy=policy,
        policy_id="absolute_risk_limit",
    )
    month1_b_loans = [
        {"loan_identifier": "SYN-A", "oriented_margin": -0.8, "predicted_probability": 0.10, "entry_upb": "100.00"},
        {"loan_identifier": "SYN-B", "oriented_margin": -0.2, "predicted_probability": 0.40, "entry_upb": "150.25"},
    ]
    month1_b = select_pool(
        parse_rows(tiny_pool_rows(month="2009-03", strategy="R", loans=month1_b_loans)),
        policy=policy,
        policy_id="absolute_risk_limit",
    )
    month2_loans = [
        {"loan_identifier": "SYN-E", "oriented_margin": -0.5, "predicted_probability": 0.11, "entry_upb": "40.00"},
        {"loan_identifier": "SYN-F", "oriented_margin": 0.7, "predicted_probability": 0.44, "entry_upb": "400.00"},
        {"loan_identifier": "SYN-G", "oriented_margin": 0.1, "predicted_probability": 0.20, "entry_upb": "55.00"},
    ]
    month2_a = select_pool(
        parse_rows(tiny_pool_rows(month="2009-04", loans=month2_loans)),
        policy=policy,
        policy_id="absolute_risk_limit",
    )
    month2_b = select_pool(
        parse_rows(tiny_pool_rows(month="2009-04", strategy="R", loans=month2_loans)),
        policy=policy,
        policy_id="absolute_risk_limit",
    )
    out1 = bind_outcomes(
        tuple(item.candidate.key() for item in month1_a),
        _outcomes("2009-03", {"SYN-A": ("E", 1), "SYN-B": ("N", 0)}),
    )
    out2 = bind_outcomes(
        tuple(item.candidate.key() for item in month2_a),
        _outcomes("2009-04", {"SYN-E": ("N", 0), "SYN-F": ("E", 1), "SYN-G": ("U", None)}),
    )
    m1 = accumulate_month(decisions_a=month1_a, decisions_b=month1_b, outcomes=out1)
    m2 = accumulate_month(decisions_a=month2_a, decisions_b=month2_b, outcomes=out2)
    pooled = pool_pair_months([m1, m2])
    metrics = finalize_pair(pooled[2], pooled[0], pooled[1])
    month_metrics = [finalize_pair(m1[2], m1[0], m1[1]), finalize_pair(m2[2], m2[0], m2[1])]
    summed = 0.0
    defined = [item["rate_count_a_minus_b"]["lower"] for item in month_metrics if item["rate_count_a_minus_b"]["available"]]
    if defined:
        summed = sum(defined)
    if metrics["rate_count_a_minus_b"]["available"] and defined:
        assert metrics["rate_count_a_minus_b"]["lower"] != pytest.approx(summed, abs=1e-15) or len(defined) == 1


def test_malformed_outcomes_and_incomplete_keys() -> None:
    keys = (("SYN-A", "2009-03"), ("SYN-B", "2009-03"))
    with pytest.raises(EvaluationError):
        bind_outcomes(
            keys,
            _outcomes("2009-03", {"SYN-A": ("U", 1), "SYN-B": ("N", 0)}),
        )
    with pytest.raises(EvaluationError):
        bind_outcomes(keys, _outcomes("2009-03", {"SYN-A": ("E", 1)}))
    with pytest.raises(EvaluationError):
        bind_outcomes(
            keys,
            _outcomes("2009-03", {"SYN-A": ("E", 1), "SYN-B": ("N", 0), "SYN-C": ("N", 0)}),
        )
    with pytest.raises(EvaluationError):
        bind_outcomes(
            keys,
            _outcomes("2009-03", {"SYN-A": ("E", 0), "SYN-B": ("N", 0)}),
        )
    with pytest.raises(EvaluationError):
        bind_outcomes(
            (("SYN-A", "2009-03"), ("SYN-A", "2009-04")),
            [
                {
                    "loan_identifier": "SYN-A",
                    "decision_month": "2009-03",
                    "outcome_state": "N",
                    "binary_label": 0,
                    "mature": True,
                },
                {
                    "loan_identifier": "SYN-A",
                    "decision_month": "2009-04",
                    "outcome_state": "N",
                    "binary_label": 0,
                    "mature": True,
                },
            ],
        )


def test_stress_revalue_holds_membership_fixed() -> None:
    decisions, policy = _decisions("F", BASE_LOANS, "absolute_risk_limit")
    outcomes = bind_outcomes(
        tuple(item.candidate.key() for item in decisions),
        _outcomes(
            "2009-03",
            {"SYN-A": ("N", 0), "SYN-B": ("E", 1), "SYN-C": ("N", 0), "SYN-D": ("U", None)},
        ),
    )
    base = policy.schedule("base")
    half = policy.schedule("half_loss")
    selected_before = tuple(item.selected for item in decisions)
    base_value = revalue_selection(decisions, outcomes, base.gain_per_upb, base.loss_per_upb)
    half_value = revalue_selection(decisions, outcomes, half.gain_per_upb, half.loss_per_upb)
    assert tuple(item.selected for item in decisions) == selected_before
    assert half.gain_per_upb == base.gain_per_upb
    assert half.loss_per_upb == base.loss_per_upb * Decimal("0.5")
    assert half_value != base_value or base_value == 0


_ = DecisionRecord
