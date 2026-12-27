"""Compare integrator results with the frozen independent expectations."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

from credit_risk.held_out_evaluation.m51_calendar import (
    assert_plan_table,
    availability_month,
    derived_plan_table,
    evaluation_requests,
    followup_end_month,
    update_schedule,
)
from credit_risk.held_out_evaluation.m51_metrics import close, evaluate_pool, reconstruct_from_aggregates, reconstruct_h6
from credit_risk.held_out_evaluation.m51_select import absolute_selects, h6_band, quota_size, select_pool

INDEPENDENT = Path(__file__).resolve().parent / "m51_independent"
if str(INDEPENDENT) not in sys.path:
    sys.path.insert(0, str(INDEPENDENT))

from fixtures import (  # noqa: E402
    METRIC_POOLS,
    SELECTION_EQUALITY,
    SELECTION_PROB_TIES,
    SELECTION_QUOTA_TIES,
    SELECTION_QUOTA_TIES_SHUFFLED,
)

FREEZE = json.loads((INDEPENDENT / "FREEZE.json").read_text(encoding="utf-8"))
ATOL = 1e-12

CASE_MAP = {
    "C04": "case4_no_u",
    "C05": "case5_all_u",
    "C06": "case6_no_selection",
    "C07": "case7_common_only",
    "C08": "case8_opposite_switches",
    "C09": "case9_unequal_denoms",
    "C10": "case10_shared_u_unequal",
    "C12": "case12_ties",
    "C13": "case13_zero_denoms",
    "C14": "case14_uniform_miss",
    "C15": "case15_width",
    "C17": "case17_base_decomp",
}


def _as_float(value):
    if value is None:
        return None
    return float(value)


def _integrator_rows(pool):
    rows = []
    for row in pool:
        state = row["outcome_state"]
        rows.append(
            {
                "loan_identifier": row["loan_identifier"],
                "entry_upb": row["entry_upb"],
                "p_A": row["p_A"],
                "p_B": row["p_B"],
                "a_A": bool(row["a_A"]),
                "a_B": bool(row["a_B"]),
                "outcome_state": state,
                "binary_label": 1 if state == "E" else 0 if state == "N" else None,
                "unresolved_collision": row.get("unresolved_collision", False),
            }
        )
    return rows


def _selection_rows(pool, strategy: str):
    rows = []
    for row in pool:
        rows.append(
            {
                "loan_identifier": row["loan_identifier"],
                "oriented_margin": row[f"oriented_margin_{strategy}"],
                "predicted_probability": row[f"predicted_probability_{strategy}"],
                "entry_upb": row["entry_upb"],
            }
        )
    return rows


def test_freeze_declares_no_production_consultation() -> None:
    assert FREEZE["production_code_consulted"] is False
    assert_plan_table()


def test_calendar_and_plan_match_freeze() -> None:
    frozen = FREEZE["cases"]["C01"]["calendar_table"]
    derived = derived_plan_table()
    for left, right in zip(frozen, derived, strict=True):
        assert int(left["january"]) == int(right["january"])
        assert left["T"] == right["T"]
        assert left["m"] == right["m"]
        assert left["training"] == [right["training"].split("/")[0], right["training"].split("/")[1]]
        assert left["calibration"] == [right["calibration"].split("/")[0], right["calibration"].split("/")[1]]
    plan = evaluation_requests()
    frozen_plan = FREEZE["cases"]["C01"]["request_keys"]
    assert len(plan) == 108
    frozen_keys = {(int(item[0]), item[1], item[2]) for item in frozen_plan}
    assert set(plan) == frozen_keys
    assert followup_end_month("2023-12") == "2025-12"
    assert availability_month("2023-12") == "2026-03"
    assert update_schedule(2023).m == "2020-09"


def test_selection_matches_freeze() -> None:
    expected = FREEZE["cases"]["C03"]["equality_and_edges"]["absolute_flags"]
    for row in SELECTION_EQUALITY:
        key = row["loan_identifier"]
        selected = absolute_selects(row["predicted_probability_F"])
        assert selected is expected[key]
        assert h6_band(row["predicted_probability_F"]) == FREEZE["cases"]["C03"]["equality_and_edges"]["bands"][key]
    f_rows = _selection_rows(SELECTION_QUOTA_TIES, "F")
    c_rows = _selection_rows(SELECTION_QUOTA_TIES, "C")
    f_dec = select_pool(f_rows, policy_id="fixed_share")
    c_dec = select_pool(c_rows, policy_id="fixed_share")
    shuffled = select_pool(_selection_rows(SELECTION_QUOTA_TIES_SHUFFLED, "F"), policy_id="fixed_share")
    f_keys = [item["loan_identifier"] for item in f_dec if item["selected"]]
    c_keys = [item["loan_identifier"] for item in c_dec if item["selected"]]
    shuf_keys = [item["loan_identifier"] for item in shuffled if item["selected"]]
    frozen_quota = FREEZE["cases"]["C03"]["quota_ties"]["F"]["selected_keys"]
    assert f_keys == frozen_quota
    assert c_keys == frozen_quota
    assert shuf_keys == frozen_quota
    assert quota_size(len(f_rows)) == FREEZE["cases"]["C03"]["quota_ties"]["F"]["quota"]
    prob = select_pool(_selection_rows(SELECTION_PROB_TIES, "F"), policy_id="absolute_risk_limit")
    frozen_abs = FREEZE["cases"]["C03"]["probability_ties"]["absolute_F"]["selected_keys"]
    assert [item["loan_identifier"] for item in prob if item["selected"]] == frozen_abs


def test_metric_pools_match_frozen_extrema() -> None:
    discrepancies = []
    for case_id, pool_name in CASE_MAP.items():
        expected = FREEZE["cases"][case_id]["expected"]
        result = evaluate_pool(_integrator_rows(METRIC_POOLS[pool_name]), scenario="base")
        checks = {
            "n_eligible": result["n_eligible"] == expected["n_eligible"],
            "n_resolved": result["n_resolved"] == expected["n_resolved"],
            "n_unresolved": result["n_unresolved"] == expected["n_unresolved"],
            "loss_resolved": close(result["loss_resolved"], expected["resolved_loss_contrast"], atol=ATOL),
            "loss_lower": close(result["loss_lower"], expected["full_loss_min"], atol=ATOL),
            "loss_upper": close(result["loss_upper"], expected["full_loss_max"], atol=ATOL),
            "loss_width": close(result["loss_width"], expected["loss_width"], atol=ATOL),
            "value_resolved": close(result["value_resolved"], _as_float(expected["resolved_value"]), atol=ATOL),
            "value_lower": close(result["value_lower"], _as_float(expected["full_value_min"]), atol=ATOL),
            "value_upper": close(result["value_upper"], _as_float(expected["full_value_max"]), atol=ATOL),
            "value_width": close(result["value_width"], _as_float(expected["usd_width"]), atol=ATOL),
            "rate_count_resolved": close(
                result["rate_count_resolved"], expected["resolved_rate_count_contrast"], atol=ATOL
            ),
            "rate_upb_resolved": close(
                result["rate_upb_resolved"], expected["resolved_rate_upb_contrast"], atol=ATOL
            ),
            "rate_count_lower": close(result["rate_count_lower"], expected["full_rate_count_min"], atol=ATOL),
            "rate_count_upper": close(result["rate_count_upper"], expected["full_rate_count_max"], atol=ATOL),
            "rate_upb_lower": close(result["rate_upb_lower"], expected["full_rate_upb_min"], atol=ATOL),
            "rate_upb_upper": close(result["rate_upb_upper"], expected["full_rate_upb_max"], atol=ATOL),
        }
        if expected.get("base_decomposition") is not None and case_id == "C17":
            checks["base_decomposition"] = close(
                result["base_decomposition"], _as_float(expected["base_decomposition"]), atol=ATOL
            )
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            discrepancies.append((case_id, failed, {name: result.get(name) for name in failed}))
        pooled = reconstruct_from_aggregates([result])
        assert pooled["n_eligible"] == result["n_eligible"]
        reconstruct_h6([result])
    assert discrepancies == []


def test_quota_pair_identities_match_freeze() -> None:
    fc = evaluate_pool(_integrator_rows(METRIC_POOLS["case16_quota_fc"]))
    fr = evaluate_pool(_integrator_rows(METRIC_POOLS["case16_quota_fr"]))
    cr = evaluate_pool(_integrator_rows(METRIC_POOLS["case16_quota_cr"]))
    expected_fc = FREEZE["cases"]["C16"]["fc"]["expected"]
    expected_fr = FREEZE["cases"]["C16"]["fr"]["expected"]
    expected_cr = FREEZE["cases"]["C16"]["cr"]["expected"]
    assert close(fc["value_resolved"], _as_float(expected_fc["resolved_value"]))
    assert close(fc["rate_count_resolved"], expected_fc["resolved_rate_count_contrast"])
    assert close(fr["value_resolved"], cr["value_resolved"])
    assert close(fr["value_resolved"], _as_float(expected_fr["resolved_value"]))
    assert close(cr["value_resolved"], _as_float(expected_cr["resolved_value"]))
    _ = Decimal
