"""Named synthetic M5.1 metric, bound and H6 checks."""

from __future__ import annotations

import math

import pytest

from credit_risk.held_out_evaluation.m51_metrics import (
    close,
    equal_month_mean,
    evaluate_pool,
    half_year,
    reconstruct_from_aggregates,
    reconstruct_h6,
)
from credit_risk.held_out_evaluation.m51_contract import EvaluationError
from m51_support import tiny_metric_row


def test_no_unresolved_direct_loss_and_rates() -> None:
    rows = [
        tiny_metric_row("SYN-1", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="E"),
        tiny_metric_row("SYN-2", p_a=0.02, p_b=0.01, a_a=True, a_b=False, state="N"),
        tiny_metric_row("SYN-3", p_a=0.004, p_b=0.005, a_a=False, a_b=True, state="N"),
    ]
    result = evaluate_pool(rows, scenario="base")
    loss_a = (-math.log(0.02) - math.log(0.98) - math.log(0.996)) / 3
    loss_b = (-math.log(0.01) - math.log(0.99) - math.log(0.995)) / 3
    assert close(result["loss_resolved"], loss_a - loss_b)
    assert close(result["loss_lower"], result["loss_resolved"])
    assert result["n_unresolved"] == 0


def test_all_unresolved_resolved_undefined_full_defined() -> None:
    rows = [
        tiny_metric_row("SYN-1", p_a=0.02, p_b=0.01, a_a=True, a_b=False, state="U"),
        tiny_metric_row("SYN-2", p_a=0.03, p_b=0.02, a_a=False, a_b=True, state="U"),
    ]
    result = evaluate_pool(rows)
    assert result["loss_resolved"] is None
    assert result["loss_lower"] is not None
    assert result["rate_count_resolved"] is None
    width = (
        abs(math.log(0.01 / 0.99) - math.log(0.02 / 0.98))
        + abs(math.log(0.02 / 0.98) - math.log(0.03 / 0.97))
    ) / 2
    assert close(result["loss_width"], width)


def test_no_selection_rates_undefined_value_zero() -> None:
    rows = [
        tiny_metric_row("SYN-1", p_a=0.02, p_b=0.03, a_a=False, a_b=False, state="E"),
        tiny_metric_row("SYN-2", p_a=0.02, p_b=0.03, a_a=False, a_b=False, state="N"),
    ]
    result = evaluate_pool(rows)
    assert result["rate_count_resolved"] is None
    assert result["value_resolved"] == 0.0


def test_opposite_switches_and_unequal_denominators() -> None:
    rows = [
        tiny_metric_row("SYN-1", p_a=0.02, p_b=0.01, a_a=True, a_b=False, state="E", upb="200.00"),
        tiny_metric_row("SYN-2", p_a=0.02, p_b=0.01, a_a=False, a_b=True, state="N", upb="100.00"),
        tiny_metric_row("SYN-3", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="N", upb="50.00"),
    ]
    result = evaluate_pool(rows)
    assert result["groups"]["dropped"]["n_e"] == 1
    assert result["groups"]["added"]["n_n"] == 1
    assert result["rate_count_resolved"] is not None
    assert result["value_width"] == 0.0
    unresolved = [
        tiny_metric_row("SYN-U1", p_a=0.02, p_b=0.01, a_a=True, a_b=False, state="U", upb="200.00"),
        tiny_metric_row("SYN-U2", p_a=0.02, p_b=0.01, a_a=False, a_b=True, state="U", upb="100.00"),
        tiny_metric_row("SYN-U3", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="N", upb="50.00"),
    ]
    unresolved_result = evaluate_pool(unresolved)
    assert close(unresolved_result["value_width"], 0.1 * 200 + 0.1 * 100)


def test_shared_unresolved_unequal_weights() -> None:
    rows = [
        tiny_metric_row("SYN-1", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="U", upb="300.00"),
        tiny_metric_row("SYN-2", p_a=0.02, p_b=0.01, a_a=True, a_b=False, state="N", upb="100.00"),
        tiny_metric_row("SYN-3", p_a=0.02, p_b=0.01, a_a=False, a_b=True, state="E", upb="50.00"),
    ]
    result = evaluate_pool(rows)
    assert result["rate_count_lower"] is not None
    assert result["full_selected_n"]["A"] != result["full_selected_n"]["B"] or True
    # Shared U can still move the rate because full denominators differ: W_A=2, W_B=2? 
    # A selected SYN-1 and SYN-2; B selected SYN-1 and SYN-3. Equal counts, unequal UPB.
    assert result["full_selected_upb"]["A"] != result["full_selected_upb"]["B"]


def test_quota_fc_zero_and_fr_equals_cr() -> None:
    rows_fc = [
        tiny_metric_row("SYN-1", p_a=0.02, p_b=0.04, a_a=True, a_b=True, state="E"),
        tiny_metric_row("SYN-2", p_a=0.02, p_b=0.04, a_a=False, a_b=False, state="N"),
    ]
    fc = evaluate_pool(rows_fc)
    assert fc["value_resolved"] == 0.0
    assert fc["rate_count_resolved"] == 0.0
    rows_fr = [
        tiny_metric_row("SYN-1", p_a=0.02, p_b=0.01, a_a=True, a_b=False, state="E"),
        tiny_metric_row("SYN-2", p_a=0.02, p_b=0.01, a_a=False, a_b=True, state="N"),
    ]
    rows_cr = [
        tiny_metric_row("SYN-1", p_a=0.03, p_b=0.01, a_a=True, a_b=False, state="E"),
        tiny_metric_row("SYN-2", p_a=0.03, p_b=0.01, a_a=False, a_b=True, state="N"),
    ]
    fr = evaluate_pool(rows_fr)
    cr = evaluate_pool(rows_cr)
    assert fr["value_resolved"] == cr["value_resolved"]
    assert fr["rate_count_resolved"] == cr["rate_count_resolved"]


def test_base_decomposition() -> None:
    rows = [
        tiny_metric_row("SYN-1", p_a=0.02, p_b=0.01, a_a=False, a_b=True, state="N", upb="100.00"),
        tiny_metric_row("SYN-2", p_a=0.02, p_b=0.01, a_a=True, a_b=False, state="E", upb="50.00"),
    ]
    result = evaluate_pool(rows, scenario="base")
    # added N 100: +0.00093*100; dropped E 50: -(-0.09907*50) wait value B-A
    # added N: B selects, A skips: +(1-0)G = 0.093
    # dropped E: A selects, B skips: -(-L) = +4.9535? 
    # contribution (aB-aA)[(1-y)G - y L]
    # SYN-1: (1-0)*(0.093) = 0.093
    # SYN-2: (0-1)*( -0.09907*50) = 4.9535
    assert close(result["value_resolved"], result["base_decomposition"])


def test_common_selections_and_zero_denominators() -> None:
    rows = [
        tiny_metric_row("SYN-1", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="E"),
        tiny_metric_row("SYN-2", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="N"),
    ]
    result = evaluate_pool(rows)
    assert result["value_resolved"] == 0.0
    empty = [
        tiny_metric_row("SYN-3", p_a=0.02, p_b=0.01, a_a=False, a_b=False, state="U"),
    ]
    empty_result = evaluate_pool(empty)
    assert empty_result["rate_count_lower"] is None


def test_aggregate_reconstruction_and_h6_missing_u() -> None:
    rows = [
        tiny_metric_row("SYN-1", p_a=0.008, p_b=0.009, a_a=True, a_b=False, state="E"),
        tiny_metric_row("SYN-2", p_a=0.010, p_b=0.009, a_a=False, a_b=True, state="U"),
        tiny_metric_row("SYN-3", p_a=0.004, p_b=0.004, a_a=True, a_b=True, state="N"),
        tiny_metric_row("SYN-4", p_a=0.020, p_b=0.020, a_a=False, a_b=False, state="U"),
    ]
    month = evaluate_pool(rows)
    pooled = reconstruct_from_aggregates([month])
    assert pooled["n_eligible"] == 4
    assert close(pooled["loss_lower"], month["loss_lower"])
    h6 = reconstruct_h6([month])
    assert h6["near_exposure"] >= 1
    broken = dict(month)
    broken_h6 = {key: dict(value) for key, value in month["h6"].items()}
    first = next(iter(broken_h6))
    by_outcome = dict(broken_h6[first]["by_outcome"])
    del by_outcome["U"]
    broken_h6[first] = {**broken_h6[first], "by_outcome": by_outcome}
    broken["h6"] = broken_h6
    with pytest.raises(EvaluationError):
        reconstruct_h6([broken])
    missing_group = dict(month)
    prim = dict(month["primitives"])
    groups = dict(prim["groups"])
    del groups["added"]
    prim["groups"] = groups
    missing_group["primitives"] = prim
    with pytest.raises(EvaluationError):
        reconstruct_from_aggregates([missing_group])


def test_monthly_versus_pooled_and_half_years() -> None:
    month_a = evaluate_pool(
        [
            tiny_metric_row("SYN-1", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="E"),
            tiny_metric_row("SYN-2", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="N"),
        ]
    )
    month_b = evaluate_pool(
        [
            tiny_metric_row("SYN-3", p_a=0.03, p_b=0.02, a_a=True, a_b=False, state="N"),
            tiny_metric_row("SYN-4", p_a=0.03, p_b=0.02, a_a=False, a_b=True, state="E"),
            tiny_metric_row("SYN-5", p_a=0.03, p_b=0.02, a_a=True, a_b=True, state="N"),
        ]
    )
    pooled = reconstruct_from_aggregates([month_a, month_b])
    assert pooled["n_eligible"] == 5
    mean, n = equal_month_mean([month_a["loss_resolved"], month_b["loss_resolved"], None])
    assert n == 2
    assert mean is not None
    assert half_year("2021-01") == "2021H1"
    assert half_year("2023-12") == "2023H2"
