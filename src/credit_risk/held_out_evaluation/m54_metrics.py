"""M5.4 monthly accumulators and diagnostic summaries. Predictions stay frozen."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any, Mapping, Sequence

import numpy as np

from credit_risk.predictive_benchmark.m24_metrics import _fit_intercept_slope, _fit_offset, logit_probability
from credit_risk.temporal_robustness.m33_contract import RELIABILITY_EDGES
from credit_risk.held_out_evaluation.m51_metrics import (
    age_le_six_rows,
    classify_interval,
    collision_as_event_rows,
    equal_month_mean,
    evaluate_pool,
    half_year,
    within_month_margin_auc,
    brier_score,
    observed_expected,
)
from credit_risk.held_out_evaluation.m51_contract import format_decimal, parse_upb
from credit_risk.held_out_evaluation.m54_contract import (
    AGE_MAX,
    COMPARE_ATOL,
    H6_BANDS,
    MEMBERSHIP_GROUPS,
    ORDERED_PAIRS,
    PERIOD_BOUNDS,
    POLICIES,
    SCENARIOS,
    EvaluationError,
    pair_token,
)


def _fmt_group(group: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n_E": int(group["n_e"]),
        "n_N": int(group["n_n"]),
        "n_U": int(group["n_u"]),
        "upb_E": group["upb_e"] if isinstance(group["upb_e"], str) else format_decimal(group["upb_e"]),
        "upb_N": group["upb_n"] if isinstance(group["upb_n"], str) else format_decimal(group["upb_n"]),
        "upb_U": group["upb_u"] if isinstance(group["upb_u"], str) else format_decimal(group["upb_u"]),
        "n_collision_U": int(group.get("n_collision", group.get("n_collision_U", 0))),
        "upb_collision_U": (
            group["upb_collision"]
            if isinstance(group.get("upb_collision", group.get("upb_collision_U")), str)
            else format_decimal(group.get("upb_collision", group.get("upb_collision_U", Decimal("0"))))
        ),
    }


def _joint_schema(joint: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in ("A", "B"):
        out[arm] = {}
        for side in ("selected", "skipped"):
            out[arm][side] = {}
            for state in ("E", "N", "U"):
                rec = joint[arm][side][state]
                out[arm][side][state] = {
                    "n": int(rec["n"]),
                    "upb": rec["upb"] if isinstance(rec["upb"], str) else format_decimal(rec["upb"]),
                }
    return out


def pool_rows_for_pair(
    partition: Mapping[str, Any],
    outcomes: Mapping[str, Mapping[str, Any]],
    *,
    policy: str,
    arm_a: str,
    arm_b: str,
) -> list[dict[str, Any]]:
    sealed_rows = {row["loan_identifier"]: row for row in partition["rows"]}
    decisions_a = {item["loan_identifier"]: item for item in partition["decisions"][policy][arm_a]}
    decisions_b = {item["loan_identifier"]: item for item in partition["decisions"][policy][arm_b]}
    h6 = {item["loan_identifier"]: item for item in partition["h6"][policy][pair_token(arm_a, arm_b)]}
    rows = []
    for loan_id in partition["keys"]:
        sealed = sealed_rows[loan_id]
        outcome = outcomes[loan_id]
        assignment = h6[loan_id]
        rows.append(
            {
                "loan_identifier": loan_id,
                "entry_upb": sealed["entry_upb"],
                "p_A": sealed["arms"][arm_a]["predicted_probability"],
                "p_B": sealed["arms"][arm_b]["predicted_probability"],
                "a_A": bool(decisions_a[loan_id]["selected"]),
                "a_B": bool(decisions_b[loan_id]["selected"]),
                "outcome_state": outcome["outcome_state"],
                "binary_label": outcome["binary_label"],
                "unresolved_collision": bool(outcome.get("unresolved_collision")),
                "entry_age": sealed.get("entry_age"),
                "margin_A": sealed["arms"][arm_a]["oriented_margin"],
                "margin_B": sealed["arms"][arm_b]["oriented_margin"],
                "h6_band": assignment["band"],
                "h6_joint": assignment["joint"],
            }
        )
    return rows


def _decision_cell(metrics: Mapping[str, Any], *, month: str, recipe: str, policy: str, scenario: str, pair: tuple[str, str]) -> dict[str, Any]:
    groups = {name: _fmt_group(metrics["groups"][name]) for name in MEMBERSHIP_GROUPS}
    selected_n = {
        "A": int(metrics["full_selected_n"]["A"]),
        "B": int(metrics["full_selected_n"]["B"]),
    }
    skipped_n = {
        "A": int(metrics["n_eligible"]) - selected_n["A"],
        "B": int(metrics["n_eligible"]) - selected_n["B"],
    }
    eligible_upb = parse_upb(metrics["upb_eligible"])
    selected_upb = {
        "A": parse_upb(metrics["full_selected_upb"]["A"]) if selected_n["A"] else Decimal("0"),
        "B": parse_upb(metrics["full_selected_upb"]["B"]) if selected_n["B"] else Decimal("0"),
    }
    # Zero selection stores "0" via format_decimal of Decimal 0; parse_upb rejects non-positive.
    def _upb_or_zero(text: str, n: int) -> Decimal:
        if n == 0:
            return Decimal("0")
        return parse_upb(text)

    selected_upb = {
        "A": _upb_or_zero(str(metrics["full_selected_upb"]["A"]), selected_n["A"]),
        "B": _upb_or_zero(str(metrics["full_selected_upb"]["B"]), selected_n["B"]),
    }
    skipped_upb = {
        "A": eligible_upb - selected_upb["A"],
        "B": eligible_upb - selected_upb["B"],
    }
    resolved_selected_upb = {
        "A": _upb_or_zero(str(metrics["resolved_selected_upb"]["A"]), int(metrics["resolved_selected_n"]["A"])),
        "B": _upb_or_zero(str(metrics["resolved_selected_upb"]["B"]), int(metrics["resolved_selected_n"]["B"])),
    }
    resolved_event_upb = {
        "A": _upb_or_zero(str(metrics["resolved_event_upb"]["A"]), int(metrics["resolved_event_n"]["A"])),
        "B": _upb_or_zero(str(metrics["resolved_event_upb"]["B"]), int(metrics["resolved_event_n"]["B"])),
    }
    return {
        "month": month,
        "recipe": recipe,
        "policy": policy,
        "scenario": scenario,
        "pair": [pair[0], pair[1]],
        "n_eligible": int(metrics["n_eligible"]),
        "n_resolved": int(metrics["n_resolved"]),
        "n_unresolved": int(metrics["n_unresolved"]),
        "n_event": int(metrics["n_event"]),
        "n_negative": int(metrics["n_negative"]),
        "upb_eligible": metrics["upb_eligible"],
        "upb_resolved": metrics["upb_resolved"],
        "upb_unresolved": metrics["upb_unresolved"],
        "upb_event": metrics["upb_event"],
        "upb_negative": metrics["upb_negative"],
        "loss_sum_A_resolved": metrics["loss_sum_A_resolved"],
        "loss_sum_B_resolved": metrics["loss_sum_B_resolved"],
        "loss_sum_U_min": metrics["loss_sum_U_min"],
        "loss_sum_U_max": metrics["loss_sum_U_max"],
        "logit_abs_diff_sum_U": metrics["logit_abs_diff_sum_U"],
        "loss_resolved": metrics["loss_resolved"],
        "loss_lower": metrics["loss_lower"],
        "loss_upper": metrics["loss_upper"],
        "loss_width": metrics["loss_width"],
        "rate_count_resolved": metrics["rate_count_resolved"],
        "rate_count_lower": metrics["rate_count_lower"],
        "rate_count_upper": metrics["rate_count_upper"],
        "rate_upb_resolved": metrics["rate_upb_resolved"],
        "rate_upb_lower": metrics["rate_upb_lower"],
        "rate_upb_upper": metrics["rate_upb_upper"],
        "value_resolved": str(metrics["primitives"]["value_resolved"]),
        "value_U_min": str(metrics["primitives"]["value_U_min"]),
        "value_U_max": str(metrics["primitives"]["value_U_max"]),
        "value_bp_resolved": metrics["value_bp_resolved"],
        "value_bp_lower": metrics["value_bp_lower"],
        "value_bp_upper": metrics["value_bp_upper"],
        "base_decomposition": metrics["base_decomposition"],
        "selected_count_A": selected_n["A"],
        "selected_count_B": selected_n["B"],
        "skipped_count_A": skipped_n["A"],
        "skipped_count_B": skipped_n["B"],
        "selected_upb_A": format_decimal(selected_upb["A"]),
        "selected_upb_B": format_decimal(selected_upb["B"]),
        "skipped_upb_A": format_decimal(skipped_upb["A"]),
        "skipped_upb_B": format_decimal(skipped_upb["B"]),
        "resolved_selected_count_A": int(metrics["resolved_selected_n"]["A"]),
        "resolved_selected_count_B": int(metrics["resolved_selected_n"]["B"]),
        "full_selected_count_A": selected_n["A"],
        "full_selected_count_B": selected_n["B"],
        "resolved_selected_upb_A": format_decimal(resolved_selected_upb["A"]),
        "resolved_selected_upb_B": format_decimal(resolved_selected_upb["B"]),
        "full_selected_upb_A": format_decimal(selected_upb["A"]),
        "full_selected_upb_B": format_decimal(selected_upb["B"]),
        "resolved_event_count_A": int(metrics["resolved_event_n"]["A"]),
        "resolved_event_count_B": int(metrics["resolved_event_n"]["B"]),
        "resolved_event_upb_A": format_decimal(resolved_event_upb["A"]),
        "resolved_event_upb_B": format_decimal(resolved_event_upb["B"]),
        "resolved_value_A": "0",
        "resolved_value_B": str(metrics["primitives"]["value_resolved"]),
        "eligible_upb_resolved": metrics["upb_resolved"],
        "eligible_upb_full": metrics["upb_eligible"],
        "rate_count_U_min": None,
        "rate_count_U_max": None,
        "rate_upb_U_min": None,
        "rate_upb_U_max": None,
        "groups": groups,
        "joint_selection_outcome": _joint_schema(metrics["joint_selection_outcome"]),
        "h6": {
            key: {
                **{k: v for k, v in payload.items() if k != "by_outcome"},
                "by_outcome": payload["by_outcome"],
            }
            for key, payload in metrics["h6"].items()
        },
        "sign_loss": classify_interval(metrics["loss_lower"], metrics["loss_upper"]),
        "sign_value": classify_interval(metrics["value_lower"], metrics["value_upper"]),
        "sign_rate_count": classify_interval(metrics["rate_count_lower"], metrics["rate_count_upper"]),
        "sign_rate_upb": classify_interval(metrics["rate_upb_lower"], metrics["rate_upb_upper"]),
    }


def predictive_cell(metrics: Mapping[str, Any], *, month: str, recipe: str, pair: tuple[str, str]) -> dict[str, Any]:
    return {
        "month": month,
        "recipe": recipe,
        "pair": [pair[0], pair[1]],
        "n_eligible": int(metrics["n_eligible"]),
        "n_resolved": int(metrics["n_resolved"]),
        "n_unresolved": int(metrics["n_unresolved"]),
        "n_event": int(metrics["n_event"]),
        "n_negative": int(metrics["n_negative"]),
        "upb_eligible": metrics["upb_eligible"],
        "upb_resolved": metrics["upb_resolved"],
        "upb_unresolved": metrics["upb_unresolved"],
        "upb_event": metrics["upb_event"],
        "upb_negative": metrics["upb_negative"],
        "loss_sum_A_resolved": metrics["loss_sum_A_resolved"],
        "loss_sum_B_resolved": metrics["loss_sum_B_resolved"],
        "loss_sum_U_min": metrics["loss_sum_U_min"],
        "loss_sum_U_max": metrics["loss_sum_U_max"],
        "logit_abs_diff_sum_U": metrics["logit_abs_diff_sum_U"],
        "loss_resolved": metrics["loss_resolved"],
        "loss_lower": metrics["loss_lower"],
        "loss_upper": metrics["loss_upper"],
        "loss_width": metrics["loss_width"],
        "arm_loss_A": None if metrics["n_resolved"] == 0 else metrics["loss_sum_A_resolved"] / metrics["n_resolved"],
        "arm_loss_B": None if metrics["n_resolved"] == 0 else metrics["loss_sum_B_resolved"] / metrics["n_resolved"],
    }


def _reliability(probabilities: Sequence[float], labels: Sequence[int]) -> list[dict[str, Any]]:
    bands = []
    for left, right in zip(RELIABILITY_EDGES, RELIABILITY_EDGES[1:]):
        selected = [
            (p, y)
            for p, y in zip(probabilities, labels, strict=True)
            if (p > left or (left == 0.0 and p >= left)) and (p <= right)
        ]
        n = len(selected)
        bands.append(
            {
                "left": left,
                "right": right,
                "n": n,
                "observed": None if n == 0 else sum(y for _, y in selected) / n,
                "predicted": None if n == 0 else sum(p for p, _ in selected) / n,
                "status": "undefined_support" if n == 0 else "ok",
            }
        )
    return bands


def arm_diagnostics(
    *,
    probabilities: Sequence[float],
    margins: Sequence[float],
    states: Sequence[str],
) -> dict[str, Any]:
    labels = [1 if state == "E" else 0 if state == "N" else None for state in states]
    auc = within_month_margin_auc(margins, labels)
    brier = brier_score(probabilities, labels)
    oe = observed_expected(probabilities, labels)
    resolved = [(float(p), int(y)) for p, y, state in zip(probabilities, labels, states, strict=True) if state in {"E", "N"}]
    resolved_p = [p for p, _ in resolved]
    resolved_y = [y for _, y in resolved]
    if not resolved:
        diagnostic = {"available": False, "reason": "no_resolved_rows", "intercept": None, "slope": None}
        large = dict(diagnostic)
    else:
        logits = np.array([logit_probability(p) for p in resolved_p], dtype=np.float64)
        label_array = np.array(resolved_y, dtype=np.float64)
        large_fit = _fit_offset(logits, label_array)
        slope_fit = _fit_intercept_slope(logits, label_array)
        large = {
            "available": bool(large_fit.available),
            "reason": large_fit.reason,
            "intercept": large_fit.intercept,
            "slope": large_fit.slope,
            "n_resolved": large_fit.n_resolved,
            "n_events": large_fit.n_events,
        }
        diagnostic = {
            "available": bool(slope_fit.available),
            "reason": slope_fit.reason,
            "intercept": slope_fit.intercept,
            "slope": slope_fit.slope,
            "n_resolved": slope_fit.n_resolved,
            "n_events": slope_fit.n_events,
        }
    return {
        "auc": auc,
        "brier": brier,
        "oe": oe,
        "reliability": _reliability(resolved_p, resolved_y),
        "calibration_in_the_large": large,
        "calibration_intercept_slope": diagnostic,
        "n_resolved": sum(1 for state in states if state in {"E", "N"}),
        "n_unresolved": sum(1 for state in states if state == "U"),
        "fitted_diagnostic_only": True,
    }


def accumulate_partition(
    partition: Mapping[str, Any],
    outcomes: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    month = str(partition["month"])
    recipe = str(partition["recipe"])
    predictive = []
    decision = []
    h6_cells = []
    age_predictive = []
    collision_predictive = []
    collision_decision = []
    diagnostics = {}
    sealed_rows = {row["loan_identifier"]: row for row in partition["rows"]}
    states = [outcomes[loan_id]["outcome_state"] for loan_id in partition["keys"]]
    for arm in ("F", "C", "R"):
        diagnostics[arm] = arm_diagnostics(
            probabilities=[sealed_rows[loan_id]["arms"][arm]["predicted_probability"] for loan_id in partition["keys"]],
            margins=[sealed_rows[loan_id]["arms"][arm]["oriented_margin"] for loan_id in partition["keys"]],
            states=states,
        )
    diagnostics["fc_margins_identical"] = all(
        sealed_rows[loan_id]["arms"]["F"]["oriented_margin"] == sealed_rows[loan_id]["arms"]["C"]["oriented_margin"]
        for loan_id in partition["keys"]
    )
    diagnostics["fc_margin_auc_equal"] = diagnostics["F"]["auc"]["auc"] == diagnostics["C"]["auc"]["auc"]
    for arm_a, arm_b in ORDERED_PAIRS:
        pair = (arm_a, arm_b)
        # Predictive uses any policy's probabilities; membership is irrelevant for loss.
        base_rows = pool_rows_for_pair(partition, outcomes, policy=POLICIES[0], arm_a=arm_a, arm_b=arm_b)
        pred_metrics = evaluate_pool(base_rows, scenario="base")
        predictive.append(predictive_cell(pred_metrics, month=month, recipe=recipe, pair=pair))
        try:
            age_rows = [row for row in base_rows if row.get("entry_age") not in {None, ""} and int(row["entry_age"]) <= AGE_MAX]
        except (TypeError, ValueError) as exc:
            raise EvaluationError("age sensitivity requires entry age") from exc
        if age_rows:
            age_metrics = evaluate_pool(age_rows, scenario="base")
            age_predictive.append(predictive_cell(age_metrics, month=month, recipe=recipe, pair=pair))
        else:
            age_predictive.append(
                {
                    "month": month,
                    "recipe": recipe,
                    "pair": [arm_a, arm_b],
                    "n_eligible": 0,
                    "n_resolved": 0,
                    "n_unresolved": 0,
                    "undefined_reason": "empty_age_pool",
                }
            )
        collision_rows = collision_as_event_rows(base_rows)
        coll_metrics = evaluate_pool(collision_rows, scenario="base")
        collision_predictive.append(predictive_cell(coll_metrics, month=month, recipe=recipe, pair=pair))
        for policy in POLICIES:
            rows = pool_rows_for_pair(partition, outcomes, policy=policy, arm_a=arm_a, arm_b=arm_b)
            for scenario in SCENARIOS:
                metrics = evaluate_pool(rows, scenario=scenario)
                cell = _decision_cell(metrics, month=month, recipe=recipe, policy=policy, scenario=scenario, pair=pair)
                decision.append(cell)
                collision_metrics = evaluate_pool(collision_as_event_rows(rows), scenario=scenario)
                collision_decision.append(
                    _decision_cell(
                        collision_metrics,
                        month=month,
                        recipe=recipe,
                        policy=policy,
                        scenario=scenario,
                        pair=pair,
                    )
                )
            h6_metrics = evaluate_pool(rows, scenario="base")
            for band in H6_BANDS:
                for joint in MEMBERSHIP_GROUPS:
                    key = f"{band}|{joint}"
                    payload = h6_metrics["h6"][key]
                    h6_cells.append(
                        {
                            "month": month,
                            "recipe": recipe,
                            "policy": policy,
                            "pair": [arm_a, arm_b],
                            "band": band,
                            "joint": joint,
                            **payload,
                        }
                    )
    return {
        "month": month,
        "recipe": recipe,
        "predictive": predictive,
        "decision": decision,
        "h6": h6_cells,
        "age_predictive": age_predictive,
        "collision_predictive": collision_predictive,
        "collision_decision": collision_decision,
        "diagnostics": diagnostics,
        "n": len(partition["keys"]),
    }


def in_period(month: str, period: str) -> bool:
    start, end = PERIOD_BOUNDS[period]
    return start <= month <= end


def close(a: float | None, b: float | None, *, atol: float = COMPARE_ATOL) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= atol


_ = (age_le_six_rows, equal_month_mean, half_year, math)
