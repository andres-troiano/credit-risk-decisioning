"""Compare production M4.1 selection and metrics with the frozen independent oracle."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from credit_risk.portfolio_decisioning.m41_contract import (
    CONTRACT_VERSION,
    CandidateRecord,
    DecisionRecord,
    build_policy_config,
    parse_payoff,
    parse_upb,
)
from credit_risk.portfolio_decisioning.m41_metrics import accumulate_month, bind_outcomes, finalize_pair, pool_pair_months
from credit_risk.portfolio_decisioning.m41_select import select_pool
from m41_fixtures import candidate_row, parse_rows

INDEPENDENT = Path(__file__).resolve().parent / "m41_independent"
if str(INDEPENDENT) not in sys.path:
    sys.path.insert(0, str(INDEPENDENT))

import fixtures as independent_fixtures  # noqa: E402

FREEZE = json.loads((INDEPENDENT / "FREEZE.json").read_text(encoding="utf-8"))
FREEZE_BY_ID = {case["case_id"]: case for case in FREEZE["cases"]}
ATOL = 1e-12


def _close(observed, expected) -> None:
    if expected is None:
        assert observed is None
        return
    assert observed == pytest.approx(expected, abs=ATOL, rel=0.0)


def _enrich(row: dict) -> dict:
    return candidate_row(
        loan_identifier=row["loan_identifier"],
        decision_month=row["decision_month"],
        launch=int(row["launch"]),
        recipe=row["recipe"],
        strategy=row["strategy"],
        oriented_margin=float(row["oriented_margin"]),
        predicted_probability=float(row["predicted_probability"]),
        entry_upb=str(row["entry_upb"]),
    )


def _policy(case: dict):
    tau = 0.5 if case.get("tau") is None else float(case["tau"])
    q = 0.5 if case.get("q") is None else float(case["q"])
    return build_policy_config(tau=tau, q=q)


def _decision_from_loan(loan: dict, *, arm: str, selected: bool) -> DecisionRecord:
    month = str(loan["decision_month"])
    launch = int(loan.get("launch") or 2008)
    candidate = CandidateRecord(
        loan_identifier=str(loan["key"]),
        decision_month=month,
        launch=launch,
        family="logistic",
        specification="spline",
        recipe="RCS-01",
        strategy="C" if arm == "A" else "R",
        scheduled_update=int(month[:4]),
        effective_base_update=int(month[:4]),
        effective_mapping_update=int(month[:4]),
        oriented_margin=0.0,
        predicted_probability=0.2,
        entry_upb=parse_upb(loan["upb"]),
        safeguard_version="m2.4-probability-safeguard-v1",
    )
    return DecisionRecord(
        candidate=candidate,
        policy_id="absolute_risk_limit",
        selected=selected,
        quota_k=None,
        boundary_tie=False,
        safeguard_probability_tie=False,
        scenario_id="explicit",
        gain=parse_payoff(loan["G"], "gain"),
        loss=parse_payoff(loan["L"], "loss"),
        near_band=False,
        below_tau=False,
        control_month=False,
        carry_forward=False,
        contract_version=CONTRACT_VERSION,
        policy_tau=0.25,
        policy_q=0.5,
    )


def _outcomes(loans: list[dict]) -> list[dict]:
    records = []
    seen = set()
    for loan in loans:
        key = (loan["key"], loan["decision_month"])
        if key in seen:
            continue
        seen.add(key)
        records.append(
            {
                "loan_identifier": loan["key"],
                "decision_month": loan["decision_month"],
                "outcome_state": loan["state"],
                "binary_label": loan["y"],
                "mature": True,
            }
        )
    return records


def _month_stats(loans: list[dict]):
    decisions_a = [_decision_from_loan(loan, arm="A", selected=bool(loan["a_A"])) for loan in loans]
    decisions_b = [_decision_from_loan(loan, arm="B", selected=bool(loan["a_B"])) for loan in loans]
    keys = tuple(item.candidate.key() for item in decisions_a)
    outcomes = bind_outcomes(keys, _outcomes(loans))
    return accumulate_month(decisions_a=decisions_a, decisions_b=decisions_b, outcomes=outcomes)


def _assert_metric_freeze(metrics: dict, freeze: dict) -> None:
    value = freeze["value_B_minus_A"]
    observed = metrics["value_b_minus_a"]
    if value["resolved"] is None:
        assert Decimal(observed["contrast_resolved"]) == 0 or value.get("no_resolved_support")
        if value.get("no_resolved_support"):
            assert observed["normalized_resolved"] is None
    else:
        _close(float(observed["contrast_resolved"]), value["resolved"])
        _close(observed["normalized_resolved"], value["normalized_resolved"])
    _close(float(observed["contrast_lower"]), value["lower"])
    _close(float(observed["contrast_upper"]), value["upper"])
    _close(float(observed["width"]), value["width"])
    _close(observed["normalized_lower"], value["normalized_lower"])
    _close(observed["normalized_upper"], value["normalized_upper"])
    for weighting, key in (("count", "rate_count_a_minus_b"), ("upb", "rate_upb_a_minus_b")):
        expected = freeze[f"rate_{weighting}_A_minus_B"]
        got = metrics[key]
        assert got["available"] is expected["defined"]
        if expected["defined"]:
            _close(got["lower"], expected["lower"])
            _close(got["upper"], expected["upper"])
            if expected["resolved"] is None:
                assert got["resolved_contrast_own_denominators"]["available"] is False
            else:
                _close(got["resolved_contrast_own_denominators"]["value"], expected["resolved"])
        else:
            assert got["reason"]


@pytest.mark.parametrize("case", independent_fixtures.METRIC_CASES, ids=lambda case: case["case_id"])
def test_metrics_match_frozen_enumeration(case: dict) -> None:
    freeze = FREEZE_BY_ID[case["case_id"]]
    if case.get("overlapping_launches"):
        primary = case["pools_by_launch"][case["primary_launch"]]
        stats = _month_stats(primary)
        metrics = finalize_pair(stats[2], stats[0], stats[1])
        _assert_metric_freeze(metrics, freeze)
        other = case["pools_by_launch"][2010]
        other_stats = _month_stats(other)
        other_metrics = finalize_pair(other_stats[2], other_stats[0], other_stats[1])
        other_freeze = freeze["by_launch"]["2010"]
        _close(float(other_metrics["value_b_minus_a"]["contrast_lower"]), other_freeze["value_B_minus_A"]["lower"])
        _close(float(other_metrics["value_b_minus_a"]["contrast_upper"]), other_freeze["value_B_minus_A"]["upper"])
        return
    if case.get("months"):
        month_stats = []
        for block in case["months"]:
            loans = []
            for loan in block["loans"]:
                row = dict(loan)
                row["decision_month"] = block["decision_month"]
                loans.append(row)
            month_stats.append(_month_stats(loans))
        pooled = pool_pair_months(month_stats)
        metrics = finalize_pair(pooled[2], pooled[0], pooled[1])
        _assert_metric_freeze(metrics, freeze)
        return
    stats = _month_stats(case["loans"])
    metrics = finalize_pair(stats[2], stats[0], stats[1])
    _assert_metric_freeze(metrics, freeze)


@pytest.mark.parametrize("case", independent_fixtures.SELECTION_CASES, ids=lambda case: case["case_id"])
def test_selection_matches_frozen_membership(case: dict) -> None:
    freeze = FREEZE_BY_ID[case["case_id"]]
    policy = _policy(case)
    if case["case_id"] == "SEL_FC_QUOTA_IDENTITY":
        selected = {}
        for strategy, rows in case["strategies"].items():
            parsed = parse_rows([_enrich(row) for row in rows])
            chosen = select_pool(parsed, policy=policy, policy_id="fixed_share")
            selected[strategy] = sorted(item.candidate.loan_identifier for item in chosen if item.selected)
            assert selected[strategy] == freeze["by_strategy"][strategy]["selected"]
        assert selected["F"] == selected["C"]
        return
    orders = case.get("candidate_orders") or {"original": case["candidates"]}
    memberships = []
    for rows in orders.values():
        parsed = parse_rows([_enrich(row) for row in rows])
        explicit = None
        if case.get("payoffs"):
            explicit = {
                key: (parse_payoff(item["G"], "gain"), parse_payoff(item["L"], "loss"))
                for key, item in case["payoffs"].items()
            }
        chosen = select_pool(
            parsed,
            policy=policy,
            policy_id=case["policy"],
            explicit_payoffs=explicit,
        )
        memberships.append(
            {item.candidate.loan_identifier: int(item.selected) for item in chosen}
        )
    for membership in memberships:
        assert membership == freeze["membership"]
    if freeze.get("quota") is not None:
        parsed = parse_rows([_enrich(row) for row in case["candidates"]])
        chosen = select_pool(parsed, policy=policy, policy_id="fixed_share")
        assert chosen[0].quota_k == freeze["quota"]
        boundary = sorted(item.candidate.loan_identifier for item in chosen if item.boundary_tie)
        assert boundary == freeze.get("boundary_tie_keys", [])
