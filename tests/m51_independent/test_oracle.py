"""Self-checks for the independent M5.1 oracle and aggregate reconstruction."""

from __future__ import annotations

import json
import math
import sys
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fixtures import (  # noqa: E402
    METRIC_POOLS,
    POOL_QUOTA_CR,
    POOL_QUOTA_FC,
    POOL_QUOTA_FR,
    PREJOIN_DEC,
    PREJOIN_H6,
    PREJOIN_PRED,
    RECON_DEC_CELLS,
    RECON_H6_CELLS,
    RECON_PRED_CELLS,
    SELECTION_EQUALITY,
    SELECTION_PROB_TIES,
    SELECTION_QUOTA_TIES,
    SELECTION_QUOTA_TIES_SHUFFLED,
    SPARSE_MONTHS,
    decision_missing_group,
    h6_altered_sum,
    h6_missing_u_side,
    plan_cases,
)
from oracle import (  # noqa: E402
    ABS_TOL,
    absolute_selected,
    add_months,
    calendar_table,
    derive_label,
    equal_month_support,
    evaluation_requests,
    fc_quota_identity,
    first_january_containing,
    follow_up_end,
    availability_month,
    h6_band,
    january_windows,
    last_fitting_cohort,
    metric_pool_endpoints,
    order_invariant_selection,
    quota_k,
    reserved_months,
    select_pool,
    validate_evaluation_plan,
    validate_january_plan,
)
from reconstruct import (  # noqa: E402
    ReconstructionError,
    reconstruct_decision,
    reconstruct_h6,
    reconstruct_predictive,
)

FREEZE = json.loads((HERE / "FREEZE.json").read_text())


def _close(a, b, tol=ABS_TOL):
    if a is None or b is None:
        assert a is None and b is None
        return
    if isinstance(a, str) or isinstance(b, str):
        assert Decimal(str(a)) == Decimal(str(b)) or abs(float(a) - float(b)) <= tol
        return
    assert abs(float(a) - float(b)) <= tol


def test_freeze_declares_independence():
    assert FREEZE["production_code_consulted"] is False
    assert FREEZE["case_ids"] == [f"C{i:02d}" for i in range(1, 20)]
    text = (HERE / "oracle.py").read_text() + (HERE / "reconstruct.py").read_text()
    assert "import credit_risk" not in text
    assert "from credit_risk" not in text


def test_c01_calendar_and_plan():
    expected = FREEZE["cases"]["C01"]
    table = calendar_table()
    assert table == expected["calendar_table"]
    assert table[0] == {
        "january": 2019,
        "T": "2018-12",
        "m": "2016-09",
        "training": ["2010-10", "2015-09"],
        "calibration": ["2015-10", "2016-09"],
        "scoring_role": "launch and run-in",
    }
    assert table[-1]["m"] == "2020-09"
    assert table[-1]["calibration"] == ["2019-10", "2020-09"]
    for row in expected["independent_month_arithmetic"]:
        assert add_months(row["start"], row["delta"]) == row["expected"]
    assert first_january_containing("2018-10", "calibration") == 2022
    assert first_january_containing("2018-11", "calibration") == 2022
    assert first_january_containing("2018-12", "calibration") == 2022
    assert first_january_containing("2018-10", "training") == 2023
    assert first_january_containing("2018-12", "training") == 2023
    assert first_january_containing("2018-09", "training") == 2022
    assert last_fitting_cohort() == "2020-09"
    assert follow_up_end("2023-12") == "2025-12"
    assert availability_month("2023-12") == "2026-03"
    win = january_windows(2023)
    assert not (win["calibration"][0] <= "2020-10" <= win["calibration"][1])
    reqs = evaluation_requests()
    assert len(reqs) == 108
    keys = [[r["launch"], r["month"], r["recipe"]] for r in reqs]
    assert keys == expected["request_keys"]
    months = reserved_months()
    assert months[0] == "2021-01" and months[-1] == "2023-12" and len(months) == 36
    plan = plan_cases()["valid"]
    auth = validate_evaluation_plan(plan["purpose"], plan["requests"], cutoff=plan["cutoff"])
    assert auth["authorized"] is True
    assert auth["label_calls"] == 0


def test_c02_one_month_errors_and_invalid_plans():
    for year in (2019, 2020, 2021, 2022, 2023):
        good = january_windows(year)
        base = {
            "january": year,
            "T": good["T"],
            "m": good["m"],
            "training": list(good["training"]),
            "calibration": list(good["calibration"]),
        }
        assert validate_january_plan(base)
        bad_t = dict(base, T=add_months(good["T"], -1))
        bad_m = dict(base, m=add_months(good["m"], 1))
        bad_tr = dict(base, training=[good["training"][0], add_months(good["training"][1], 1)])
        bad_cal = dict(
            base, calibration=[add_months(good["calibration"][0], 1), good["calibration"][1]]
        )
        assert not validate_january_plan(bad_t)
        assert not validate_january_plan(bad_m)
        assert not validate_january_plan(bad_tr)
        assert not validate_january_plan(bad_cal)
    for name, case in plan_cases().items():
        auth = validate_evaluation_plan(case["purpose"], case["requests"], cutoff=case["cutoff"])
        frozen = (
            FREEZE["cases"]["C01"]["valid_plan"]
            if name == "valid"
            else FREEZE["cases"]["C02"]["invalid_plans"][name]
        )
        assert auth["authorized"] is frozen["authorized"]
        assert auth["label_calls"] == 0
        if name != "valid":
            assert auth["authorized"] is False


def test_c03_selection_rules():
    frozen = FREEZE["cases"]["C03"]
    assert absolute_selected(0.0093) is False
    assert Decimal(str(0.0093)) == Decimal("0.0093")
    below = math.nextafter(0.0093, 0.0)
    above = math.nextafter(0.0093, 1.0)
    assert absolute_selected(below) is True
    assert absolute_selected(above) is False
    assert h6_band(0.00744) == "near_below"
    assert h6_band(math.nextafter(0.00744, 0.0)) == "far_below"
    assert h6_band(0.01116) == "near_at_or_above"
    assert h6_band(math.nextafter(0.01116, 1.0)) == "far_above"
    assert h6_band(0.0093) == "near_at_or_above"
    got = select_pool(SELECTION_EQUALITY, policy="absolute_risk_limit", strategy="F")
    assert got["selected_keys"] == frozen["equality_and_edges"]["F_absolute"]["selected_keys"]
    assert "SYN-SEL-EQ" not in got["selected_keys"]
    assert "SYN-SEL-BELOW" in got["selected_keys"]
    assert "SYN-SEL-EDGE-LOW" in got["selected_keys"]
    assert "SYN-SEL-EDGE-HIGH" not in got["selected_keys"]
    assert quota_k(6) == 4
    assert quota_k(5) == 4
    assert quota_k(1) == 0
    f = select_pool(SELECTION_QUOTA_TIES, policy="fixed_share", strategy="F")
    c = select_pool(SELECTION_QUOTA_TIES, policy="fixed_share", strategy="C")
    assert f["selected_keys"] == ["SYN-Q-A", "SYN-Q-B", "SYN-Q-D", "SYN-Q-E"]
    assert f["selected_keys"] == frozen["quota_ties"]["F"]["selected_keys"]
    assert fc_quota_identity(SELECTION_QUOTA_TIES)
    assert f["selected_keys"] == c["selected_keys"]
    assert order_invariant_selection(
        SELECTION_QUOTA_TIES,
        policy="fixed_share",
        strategy="F",
        shuffled=SELECTION_QUOTA_TIES_SHUFFLED,
    )
    # Probability ties do not decide quota; margins do.
    q = select_pool(SELECTION_PROB_TIES, policy="fixed_share", strategy="F")
    assert q["quota"] == 4
    assert q["selected_keys"] == frozen["probability_ties"]["quota_F"]["selected_keys"]
    abs_keys = select_pool(SELECTION_PROB_TIES, policy="absolute_risk_limit", strategy="F")
    assert set(abs_keys["selected_keys"]) == {row["loan_identifier"] for row in SELECTION_PROB_TIES}


def _assert_metric_case(case_id: str, pool_name: str):
    pool = METRIC_POOLS[pool_name]
    got = metric_pool_endpoints(pool)
    exp = FREEZE["cases"][case_id]["expected"]
    assert got["n_eligible"] == exp["n_eligible"]
    assert got["n_unresolved"] == exp["n_unresolved"]
    assert got["n_completions"] == 2 ** got["n_unresolved"]
    for key in (
        "resolved_loss_contrast",
        "full_loss_min",
        "full_loss_max",
        "loss_width",
        "resolved_rate_count_contrast",
        "full_rate_count_min",
        "full_rate_count_max",
        "full_rate_upb_min",
        "full_rate_upb_max",
    ):
        _close(got[key], exp[key])
    assert got["full_loss_class"] == exp["full_loss_class"]
    assert got["full_rate_count_class"] == exp["full_rate_count_class"]
    _close(got["direct_full_loss_min"], got["full_loss_min"])
    _close(got["direct_full_loss_max"], got["full_loss_max"])
    return got


def test_c04_no_unresolved():
    got = _assert_metric_case("C04", "case4_no_u")
    assert got["n_unresolved"] == 0
    _close(got["loss_width"], 0.0)
    _close(got["full_loss_min"], got["full_loss_max"])


def test_c05_all_unresolved():
    got = _assert_metric_case("C05", "case5_all_u")
    assert got["n_resolved"] == 0
    assert got["resolved_loss_contrast"] is None
    assert got["resolved_rate_count_contrast"] is None
    assert got["full_loss_min"] is not None
    assert got["full_rate_count_min"] is not None


def test_c06_no_selection():
    got = _assert_metric_case("C06", "case6_no_selection")
    assert got["resolved_rate_count_contrast"] is None
    assert got["full_rate_count_min"] is None
    assert Decimal(got["full_value_min"]) == 0
    assert Decimal(got["full_value_max"]) == 0
    assert got["empty_selection"] is True


def test_c07_common_selections():
    got = _assert_metric_case("C07", "case7_common_only")
    assert got["groups"]["added"]["E"] == 0
    assert got["groups"]["dropped"]["E"] == 0
    _close(got["resolved_rate_count_contrast"], 0.0)


def test_c08_opposite_switches():
    got = _assert_metric_case("C08", "case8_opposite_switches")
    assert got["groups"]["added"]["N"] + got["groups"]["added"]["E"] >= 1
    assert got["groups"]["dropped"]["N"] + got["groups"]["dropped"]["E"] >= 1


def test_c09_unequal_denominators():
    got = _assert_metric_case("C09", "case9_unequal_denoms")
    assert got["full_den_A_count"] != got["full_den_B_count"]
    assert got["resolved_rate_count_contrast"] is not None


def test_c10_shared_u_unequal_weights():
    got = _assert_metric_case("C10", "case10_shared_u_unequal")
    assert got["groups"]["both"]["U"] == 1
    assert got["full_den_A_count"] != got["full_den_B_count"]
    assert got["full_rate_count_min"] != got["full_rate_count_max"]


def test_c11_sparse_months_equal_month_support():
    frozen = FREEZE["cases"]["C11"]
    rows = []
    for month, pool in SPARSE_MONTHS.items():
        ep = metric_pool_endpoints(pool)
        rows.append(
            {
                "month": month,
                "resolved_rate_count_contrast": ep["resolved_rate_count_contrast"],
                "defined": ep["resolved_rate_count_contrast"] is not None,
            }
        )
    support = equal_month_support(rows, "resolved_rate_count_contrast", "defined")
    assert support["months"] == frozen["equal_month_support"]["months"]
    _close(support["mean"], frozen["equal_month_support"]["mean"])
    assert frozen["reconciliation"]["six_half_years"] == [
        "2021H1",
        "2021H2",
        "2022H1",
        "2022H2",
        "2023H1",
        "2023H2",
    ]
    assert frozen["reconciliation"]["month_total"] == frozen["reconciliation"]["half_total"]


def test_c12_ties():
    got = _assert_metric_case("C12", "case12_ties")
    _close(got["resolved_loss_contrast"], 0.0)
    assert FREEZE["cases"]["C12"]["quota_string_ties"] == ["SYN-Q-A", "SYN-Q-B", "SYN-Q-D", "SYN-Q-E"]


def test_c13_zero_denominators():
    got = _assert_metric_case("C13", "case13_zero_denoms")
    assert got["full_den_A_count"] == 0
    assert got["resolved_rate_count_A"] is None
    assert got["full_rate_count_min"] is None


def test_c14_uniform_assignment_misses_extremum():
    got = _assert_metric_case("C14", "case14_uniform_miss")
    assert got["uniform_misses_rate_extremum"] is True
    uni = [
        got["uniform_zero_rate_count_contrast"],
        got["uniform_one_rate_count_contrast"],
    ]
    assert (got["full_rate_count_min"] < min(uni) - ABS_TOL) or (
        got["full_rate_count_max"] > max(uni) + ABS_TOL
    )


def test_c15_width_identities():
    got = _assert_metric_case("C15", "case15_width")
    pool = METRIC_POOLS["case15_width"]
    logit_sum = 0.0
    usd = Decimal("0")
    g = Decimal("0.00093")
    ell = Decimal("0.09907")
    for row in pool:
        if row["outcome_state"] != "U":
            continue
        pa = min(max(row["p_A"], 1e-12), 1 - 1e-12)
        pb = min(max(row["p_B"], 1e-12), 1 - 1e-12)
        logit_sum += abs(math.log(pb / (1 - pb)) - math.log(pa / (1 - pa)))
        usd += Decimal(row["upb"]) * abs(row["a_B"] - row["a_A"]) * (g + ell)
    _close(got["loss_width"], logit_sum / got["n_eligible"])
    assert Decimal(got["usd_width"]) == usd
    _close(got["loss_width"], got["logit_abs_diff_sum_U"] / got["n_eligible"])


def test_c16_quota_identities():
    fc = metric_pool_endpoints(POOL_QUOTA_FC)
    fr = metric_pool_endpoints(POOL_QUOTA_FR)
    cr = metric_pool_endpoints(POOL_QUOTA_CR)
    _close(fc["resolved_rate_count_contrast"], 0.0)
    _close(fc["full_rate_count_min"], 0.0)
    _close(fc["full_rate_count_max"], 0.0)
    _close(fr["resolved_rate_count_contrast"], cr["resolved_rate_count_contrast"])
    _close(fr["full_rate_count_min"], cr["full_rate_count_min"])
    _close(fr["full_rate_count_max"], cr["full_rate_count_max"])
    frozen = FREEZE["cases"]["C16"]
    assert frozen["fr_equals_cr_resolved"] is True
    assert frozen["fr_equals_cr_full"] is True


def test_c17_base_decomposition():
    got = metric_pool_endpoints(METRIC_POOLS["case17_base_decomp"])
    decomp = Decimal(got["base_decomposition"])
    resolved = Decimal(got["resolved_value"])
    assert decomp == resolved
    g = Decimal("0.00093")
    net_sel = Decimal(got["net_selected_upb_resolved"])
    net_ev = Decimal(got["net_event_upb_resolved"])
    assert decomp == g * net_sel - Decimal("0.10") * net_ev
    assert got["base_decomposition"] == FREEZE["cases"]["C17"]["decomposition"]


def test_c18_h6_and_pooled_reconstruction():
    pred = reconstruct_predictive(RECON_PRED_CELLS, PREJOIN_PRED)
    dec = reconstruct_decision(RECON_DEC_CELLS, PREJOIN_DEC)
    h6 = reconstruct_h6(RECON_H6_CELLS, PREJOIN_H6)
    frozen = FREEZE["cases"]["C18"]
    assert pred["n_eligible"] == frozen["reconstructed_predictive"]["n_eligible"]
    _close(pred["full_loss_min"], frozen["reconstructed_predictive"]["full_loss_min"])
    _close(pred["loss_width"], frozen["reconstructed_predictive"]["loss_width"])
    assert pred["prejoin_match"] is True
    assert dec["n_eligible"] == frozen["reconstructed_decision"]["n_eligible"]
    _close(dec["full_rate_count_min"], frozen["reconstructed_decision"]["full_rate_count_min"])
    _close(dec["full_rate_count_max"], frozen["reconstructed_decision"]["full_rate_count_max"])
    assert h6["both_weights"] == frozen["reconstructed_h6"]["both_weights"]
    _close(
        h6["both_probability_sums"]["sum_w_pA"],
        frozen["reconstructed_h6"]["both_probability_sums"]["sum_w_pA"],
    )
    _close(
        h6["both_probability_sums"]["sum_w_pB"],
        frozen["reconstructed_h6"]["both_probability_sums"]["sum_w_pB"],
    )
    _close(
        h6["absolute_movement"]["sum_w_abs_p_diff"],
        frozen["reconstructed_h6"]["absolute_movement"]["sum_w_abs_p_diff"],
    )
    assert h6["near_exposure"] == frozen["reconstructed_h6"]["near_exposure"]
    assert h6["far_exposure"] == frozen["reconstructed_h6"]["far_exposure"]
    # U on both sides is present, including added and dropped.
    u_added = 0
    u_dropped = 0
    for band in h6["u_on_both_sides"].values():
        u_added += band["added"]["w_count"]
        u_dropped += band["dropped"]["w_count"]
        assert "w_count" in band["both"]
    assert u_added > 0 and u_dropped > 0
    switch_u = [
        s
        for s in h6["switches"]
        if s["by_outcome"]["U"]["w_count"] > 0
    ]
    assert switch_u
    # Reconstruction used aggregates only: cells contain no loan identifiers.
    blob = json.dumps(RECON_H6_CELLS)
    assert "SYN-H6" not in blob
    assert "outcome_state" not in blob


def test_c19_missing_u_or_altered_sum():
    try:
        reconstruct_h6([h6_missing_u_side()])
        raise AssertionError("missing U side must fail")
    except ReconstructionError as exc:
        assert "missing U side" in str(exc)
    try:
        reconstruct_h6([h6_altered_sum()])
        raise AssertionError("altered sum must fail")
    except ReconstructionError as exc:
        assert "altered" in str(exc)
    try:
        reconstruct_decision([decision_missing_group()])
        raise AssertionError("missing group must fail")
    except ReconstructionError as exc:
        assert "missing membership group" in str(exc)
    # Omitting U must not be treated as zero: totals would otherwise still look populated.
    cell = deepcopy(RECON_H6_CELLS[0])
    del cell["bands"]["near_at_or_above"]["neither"]["by_outcome"]["U"]
    try:
        reconstruct_h6([cell])
        raise AssertionError("omitted U must fail")
    except ReconstructionError:
        pass
    assert FREEZE["cases"]["C19"]["missing_u_side"]["failed"] is True
    assert FREEZE["cases"]["C19"]["altered_sum"]["failed"] is True


def test_labels_from_invented_histories():
    from fixtures import LABEL_HISTORIES

    for lid, rec in LABEL_HISTORIES.items():
        lab = derive_label(rec["history"], entry_month=rec["entry_month"], as_of=rec["as_of"])
        assert lab["outcome_state"] == rec["expected_state"]
        frozen = FREEZE["labels"][lid]["derived"]
        assert lab["outcome_state"] == frozen["outcome_state"]
        assert lab["mature"] == frozen["mature"]
    immature = derive_label(
        LABEL_HISTORIES["SYN-LAB-EARLY-EVENT-IMMATURE"]["history"],
        entry_month="2023-12",
        as_of="2024-03",
    )
    assert immature["outcome_state"] == "E"
    assert immature["mature"] is False
    closed = derive_label(
        LABEL_HISTORIES["SYN-LAB-COMPLETE-N"]["history"],
        entry_month="2021-01",
        as_of="2023-04",
        reporting_change_ok=False,
    )
    assert closed["fail_closed"] is True
    assert closed["outcome_state"] is None
