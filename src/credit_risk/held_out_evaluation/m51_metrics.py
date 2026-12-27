"""M5.1 metrics, direct unresolved bounds and aggregate reconstruction."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from credit_risk.held_out_evaluation.m51_contract import (
    COMPARE_ATOL,
    ENDPOINT_ZERO_ATOL,
    H6_BANDS,
    MEMBERSHIP_GROUPS,
    EvaluationError,
    format_decimal,
    membership_group,
    parse_upb,
    payoff_terms,
)
from credit_risk.held_out_evaluation.m51_select import h6_band


def classify_interval(lower: float | None, upper: float | None, *, atol: float = ENDPOINT_ZERO_ATOL) -> str:
    if lower is None or upper is None:
        return "undefined"
    if abs(lower) <= atol and abs(upper) <= atol:
        return "collapsed_zero"
    if lower > atol:
        return "strictly_positive"
    if upper < -atol:
        return "strictly_negative"
    if abs(lower) <= atol or abs(upper) <= atol:
        return "touching_zero"
    if lower < -atol and upper > atol:
        return "straddling_zero"
    raise EvaluationError("interval endpoints could not be classified")


def logit(probability: float) -> float:
    return math.log(probability / (1.0 - probability))


def binary_loss(probability: float, label: int) -> float:
    if label == 1:
        return -math.log(probability)
    if label == 0:
        return -math.log(1.0 - probability)
    raise EvaluationError("resolved label is not binary")


def _y(state: str, label: int | None) -> int | None:
    if state == "U":
        if label is not None:
            raise EvaluationError("unresolved outcome must keep a null label")
        return None
    if state == "E":
        if label != 1:
            raise EvaluationError("event label mismatch")
        return 1
    if state == "N":
        if label != 0:
            raise EvaluationError("negative label mismatch")
        return 0
    raise EvaluationError("outcome state is not declared")


def _empty_group() -> dict[str, Any]:
    return {
        "n_e": 0,
        "n_n": 0,
        "n_u": 0,
        "upb_e": Decimal("0"),
        "upb_n": Decimal("0"),
        "upb_u": Decimal("0"),
        "n_collision": 0,
        "upb_collision": Decimal("0"),
    }


def _add_group(group: dict[str, Any], state: str, upb: Decimal, collision: bool) -> None:
    if state == "E":
        group["n_e"] += 1
        group["upb_e"] += upb
    elif state == "N":
        group["n_n"] += 1
        group["upb_n"] += upb
    elif state == "U":
        group["n_u"] += 1
        group["upb_u"] += upb
        if collision:
            group["n_collision"] += 1
            group["upb_collision"] += upb
    else:
        raise EvaluationError("outcome state is not declared")


def evaluate_pool(
    rows: Sequence[Mapping[str, Any]],
    *,
    scenario: str = "base",
) -> dict[str, Any]:
    if not rows:
        raise EvaluationError("metric pool is empty")
    n_resolved = 0
    n_unresolved = 0
    n_event = 0
    n_negative = 0
    upb_eligible = Decimal("0")
    upb_resolved = Decimal("0")
    loss_a = 0.0
    loss_b = 0.0
    loss_u_min = 0.0
    loss_u_max = 0.0
    logit_width = 0.0
    groups = {name: _empty_group() for name in MEMBERSHIP_GROUPS}
    value_resolved = Decimal("0")
    value_u_min = Decimal("0")
    value_u_max = Decimal("0")
    selected_n = {"A": 0, "B": 0}
    selected_upb = {"A": Decimal("0"), "B": Decimal("0")}
    selected_resolved_n = {"A": 0, "B": 0}
    selected_resolved_upb = {"A": Decimal("0"), "B": Decimal("0")}
    selected_event_n = {"A": 0, "B": 0}
    selected_event_upb = {"A": Decimal("0"), "B": Decimal("0")}
    full_selected_n = {"A": 0, "B": 0}
    full_selected_upb = {"A": Decimal("0"), "B": Decimal("0")}
    rate_count_resolved_sum = 0.0
    rate_upb_resolved_sum = Decimal("0")
    rate_count_u = []
    rate_upb_u = []
    upb_unresolved = Decimal("0")
    upb_event = Decimal("0")
    upb_negative = Decimal("0")
    joint_selection = {
        arm: {
            side: {state: {"n": 0, "upb": Decimal("0")} for state in ("E", "N", "U")}
            for side in ("selected", "skipped")
        }
        for arm in ("A", "B")
    }
    h6: dict[tuple[str, str], dict[str, Any]] = {}
    for band in H6_BANDS:
        for joint in MEMBERSHIP_GROUPS:
            h6[(band, joint)] = {
                "n": 0,
                "upb": Decimal("0"),
                "sum_pA": 0.0,
                "sum_pB": 0.0,
                "sum_abs_p": 0.0,
                "sum_upb_pA": Decimal("0"),
                "sum_upb_pB": Decimal("0"),
                "sum_upb_abs_p": Decimal("0"),
                "by_outcome": {
                    state: {
                        "n": 0,
                        "upb": Decimal("0"),
                        "sum_pA": 0.0,
                        "sum_pB": 0.0,
                        "sum_abs_p": 0.0,
                        "sum_upb_pA": Decimal("0"),
                        "sum_upb_pB": Decimal("0"),
                        "sum_upb_abs_p": Decimal("0"),
                    }
                    for state in ("E", "N", "U")
                },
            }

    prepared = []
    for row in rows:
        upb = parse_upb(row["entry_upb"])
        state = str(row["outcome_state"])
        label = row.get("binary_label")
        y = _y(state, None if label in {None, "", "null"} else int(label))
        p_a = float(row["p_A"])
        p_b = float(row["p_B"])
        a_a = bool(row["a_A"])
        a_b = bool(row["a_B"])
        collision = bool(row.get("unresolved_collision", False))
        prepared.append((row, upb, state, y, p_a, p_b, a_a, a_b, collision))
        upb_eligible += upb
        if y is None:
            n_unresolved += 1
            upb_unresolved += upb
        else:
            n_resolved += 1
            upb_resolved += upb
            if y == 1:
                n_event += 1
                upb_event += upb
            else:
                n_negative += 1
                upb_negative += upb

    wa_n = sum(1 for item in prepared if item[6])
    wb_n = sum(1 for item in prepared if item[7])
    wa_x = sum((item[1] for item in prepared if item[6]), Decimal("0"))
    wb_x = sum((item[1] for item in prepared if item[7]), Decimal("0"))

    for row, upb, state, y, p_a, p_b, a_a, a_b, collision in prepared:
        gain, loss = payoff_terms(upb, scenario)
        joint = membership_group(a_a, a_b)
        _add_group(groups[joint], state, upb, collision)
        band = h6_band(p_a)
        cell = h6[(band, joint)]
        cell["n"] += 1
        cell["upb"] += upb
        cell["sum_pA"] += p_a
        cell["sum_pB"] += p_b
        cell["sum_abs_p"] += abs(p_b - p_a)
        cell["sum_upb_pA"] += upb * Decimal(str(p_a))
        cell["sum_upb_pB"] += upb * Decimal(str(p_b))
        cell["sum_upb_abs_p"] += upb * Decimal(str(abs(p_b - p_a)))
        cell["by_outcome"][state]["n"] += 1
        cell["by_outcome"][state]["upb"] += upb
        cell["by_outcome"][state]["sum_pA"] += p_a
        cell["by_outcome"][state]["sum_pB"] += p_b
        cell["by_outcome"][state]["sum_abs_p"] += abs(p_b - p_a)
        cell["by_outcome"][state]["sum_upb_pA"] += upb * Decimal(str(p_a))
        cell["by_outcome"][state]["sum_upb_pB"] += upb * Decimal(str(p_b))
        cell["by_outcome"][state]["sum_upb_abs_p"] += upb * Decimal(str(abs(p_b - p_a)))
        joint_selection["A"]["selected" if a_a else "skipped"][state]["n"] += 1
        joint_selection["A"]["selected" if a_a else "skipped"][state]["upb"] += upb
        joint_selection["B"]["selected" if a_b else "skipped"][state]["n"] += 1
        joint_selection["B"]["selected" if a_b else "skipped"][state]["upb"] += upb

        if a_a:
            full_selected_n["A"] += 1
            full_selected_upb["A"] += upb
        if a_b:
            full_selected_n["B"] += 1
            full_selected_upb["B"] += upb

        d0 = binary_loss(p_a, 0) - binary_loss(p_b, 0)
        d1 = binary_loss(p_a, 1) - binary_loss(p_b, 1)
        v0 = (int(a_b) - int(a_a)) * gain
        v1 = (int(a_b) - int(a_a)) * (-loss)

        if y is None:
            loss_u_min += min(d0, d1)
            loss_u_max += max(d0, d1)
            logit_width += abs(logit(p_b) - logit(p_a))
            value_u_min += min(v0, v1)
            value_u_max += max(v0, v1)
            rate_count_u.append((a_a, a_b))
            rate_upb_u.append((a_a, a_b, upb))
        else:
            loss_a += binary_loss(p_a, y)
            loss_b += binary_loss(p_b, y)
            value_resolved += (int(a_b) - int(a_a)) * ((gain if y == 0 else -loss))
            if a_a:
                selected_resolved_n["A"] += 1
                selected_resolved_upb["A"] += upb
                if y == 1:
                    selected_event_n["A"] += 1
                    selected_event_upb["A"] += upb
            if a_b:
                selected_resolved_n["B"] += 1
                selected_resolved_upb["B"] += upb
                if y == 1:
                    selected_event_n["B"] += 1
                    selected_event_upb["B"] += upb

    def _rate_contrib(a_a: bool, a_b: bool, weight: Decimal, wa: Decimal, wb: Decimal, y_val: int) -> Decimal:
        left = (Decimal(int(a_a)) / wa) if wa else None
        right = (Decimal(int(a_b)) / wb) if wb else None
        if left is None or right is None:
            raise EvaluationError("rate denominator is zero")
        return weight * (left - right) * Decimal(y_val)

    # Full rate bounds use full selected denominators.
    rate_count_defined = wa_n > 0 and wb_n > 0
    rate_upb_defined = wa_x > 0 and wb_x > 0
    rate_count_resolved = None
    rate_upb_resolved = None
    if selected_resolved_n["A"] > 0 and selected_resolved_n["B"] > 0:
        rate_a = selected_event_n["A"] / selected_resolved_n["A"]
        rate_b = selected_event_n["B"] / selected_resolved_n["B"]
        rate_count_resolved = rate_a - rate_b
    if selected_resolved_upb["A"] > 0 and selected_resolved_upb["B"] > 0:
        rate_upb_resolved = float(
            selected_event_upb["A"] / selected_resolved_upb["A"]
            - selected_event_upb["B"] / selected_resolved_upb["B"]
        )

    rate_count_lower = rate_count_upper = None
    rate_upb_lower = rate_upb_upper = None
    if rate_count_defined:
        resolved_count_sum = 0.0
        for row, upb, state, y, p_a, p_b, a_a, a_b, collision in prepared:
            if y is None:
                continue
            resolved_count_sum += float(
                _rate_contrib(a_a, a_b, Decimal(1), Decimal(wa_n), Decimal(wb_n), y)
            )
        lo = hi = resolved_count_sum
        for a_a, a_b in rate_count_u:
            c0 = 0.0
            c1 = float(_rate_contrib(a_a, a_b, Decimal(1), Decimal(wa_n), Decimal(wb_n), 1))
            lo += min(c0, c1)
            hi += max(c0, c1)
        n_full = len(prepared)
        rate_count_lower = lo / n_full * n_full  # keep as rate contrast on full W, not divided by D
        # Spec: rate contrast uses W denominators, not D. Endpoints are sums of contributions.
        rate_count_lower = lo
        rate_count_upper = hi
    if rate_upb_defined:
        resolved_upb_sum = Decimal("0")
        for row, upb, state, y, p_a, p_b, a_a, a_b, collision in prepared:
            if y is None:
                continue
            resolved_upb_sum += _rate_contrib(a_a, a_b, upb, wa_x, wb_x, y)
        lo_x = hi_x = resolved_upb_sum
        for a_a, a_b, upb in rate_upb_u:
            c1 = _rate_contrib(a_a, a_b, upb, wa_x, wb_x, 1)
            lo_x += min(Decimal("0"), c1)
            hi_x += max(Decimal("0"), c1)
        rate_upb_lower = float(lo_x)
        rate_upb_upper = float(hi_x)

    n_eligible = len(prepared)
    loss_resolved = None if n_resolved == 0 else (loss_a - loss_b) / n_resolved
    loss_lower = None if n_eligible == 0 else (loss_a - loss_b + loss_u_min) / n_eligible
    loss_upper = None if n_eligible == 0 else (loss_a - loss_b + loss_u_max) / n_eligible
    loss_width = None if n_eligible == 0 else logit_width / n_eligible
    value_lower = float(value_resolved + value_u_min)
    value_upper = float(value_resolved + value_u_max)
    value_width = float(value_u_max - value_u_min)
    # Width identity uses absolute switch payoffs; recompute independently.
    width_check = Decimal("0")
    for row, upb, state, y, p_a, p_b, a_a, a_b, collision in prepared:
        if y is None and a_a != a_b:
            gain, loss = payoff_terms(upb, scenario)
            width_check += gain + loss
    bp_den_resolved = upb_resolved
    bp_den_full = upb_eligible
    value_bp_resolved = None if bp_den_resolved == 0 else float(value_resolved / bp_den_resolved * Decimal(10000))
    value_bp_lower = None if bp_den_full == 0 else float((value_resolved + value_u_min) / bp_den_full * Decimal(10000))
    value_bp_upper = None if bp_den_full == 0 else float((value_resolved + value_u_max) / bp_den_full * Decimal(10000))

    net_selected_upb = groups["added"]["upb_e"] + groups["added"]["upb_n"] - groups["dropped"]["upb_e"] - groups["dropped"]["upb_n"]
    net_event_upb = groups["added"]["upb_e"] - groups["dropped"]["upb_e"]
    base_decomp = None
    if scenario == "base":
        base_decomp = float(Decimal("0.00093") * net_selected_upb - Decimal("0.10") * net_event_upb)

    return {
        "n_eligible": n_eligible,
        "n_resolved": n_resolved,
        "n_unresolved": n_unresolved,
        "n_event": n_event,
        "n_negative": n_negative,
        "upb_eligible": format_decimal(upb_eligible),
        "upb_resolved": format_decimal(upb_resolved),
        "upb_unresolved": format_decimal(upb_unresolved),
        "upb_event": format_decimal(upb_event),
        "upb_negative": format_decimal(upb_negative),
        "loss_resolved": loss_resolved,
        "loss_lower": loss_lower,
        "loss_upper": loss_upper,
        "loss_width": loss_width,
        "loss_sum_resolved": loss_a - loss_b,
        "loss_sum_A_resolved": loss_a,
        "loss_sum_B_resolved": loss_b,
        "loss_sum_U_min": loss_u_min,
        "loss_sum_U_max": loss_u_max,
        "logit_abs_diff_sum_U": logit_width,
        "rate_count_resolved": rate_count_resolved,
        "rate_count_lower": rate_count_lower,
        "rate_count_upper": rate_count_upper,
        "rate_upb_resolved": rate_upb_resolved,
        "rate_upb_lower": rate_upb_lower,
        "rate_upb_upper": rate_upb_upper,
        "value_resolved": float(value_resolved),
        "value_lower": value_lower,
        "value_upper": value_upper,
        "value_width": float(width_check),
        "value_bp_resolved": value_bp_resolved,
        "value_bp_lower": value_bp_lower,
        "value_bp_upper": value_bp_upper,
        "base_decomposition": base_decomp,
        "groups": {
            name: {
                **{k: (format_decimal(v) if isinstance(v, Decimal) else v) for k, v in groups[name].items()}
            }
            for name in MEMBERSHIP_GROUPS
        },
        "h6": {
            f"{band}|{joint}": {
                "n": cell["n"],
                "upb": format_decimal(cell["upb"]),
                "sum_pA": cell["sum_pA"],
                "sum_pB": cell["sum_pB"],
                "sum_abs_p": cell["sum_abs_p"],
                "sum_upb_pA": format_decimal(cell["sum_upb_pA"]),
                "sum_upb_pB": format_decimal(cell["sum_upb_pB"]),
                "sum_upb_abs_p": format_decimal(cell["sum_upb_abs_p"]),
                "by_outcome": {
                    state: {
                        "n": cell["by_outcome"][state]["n"],
                        "upb": format_decimal(cell["by_outcome"][state]["upb"]),
                        "sum_pA": cell["by_outcome"][state]["sum_pA"],
                        "sum_pB": cell["by_outcome"][state]["sum_pB"],
                        "sum_abs_p": cell["by_outcome"][state]["sum_abs_p"],
                        "sum_upb_pA": format_decimal(cell["by_outcome"][state]["sum_upb_pA"]),
                        "sum_upb_pB": format_decimal(cell["by_outcome"][state]["sum_upb_pB"]),
                        "sum_upb_abs_p": format_decimal(cell["by_outcome"][state]["sum_upb_abs_p"]),
                    }
                    for state in ("E", "N", "U")
                },
            }
            for (band, joint), cell in h6.items()
        },
        "full_selected_n": full_selected_n,
        "full_selected_upb": {k: format_decimal(v) for k, v in full_selected_upb.items()},
        "resolved_selected_n": selected_resolved_n,
        "resolved_selected_upb": {k: format_decimal(v) for k, v in selected_resolved_upb.items()},
        "resolved_event_n": selected_event_n,
        "resolved_event_upb": {k: format_decimal(v) for k, v in selected_event_upb.items()},
        "joint_selection_outcome": {
            arm: {
                side: {
                    state: {
                        "n": joint_selection[arm][side][state]["n"],
                        "upb": format_decimal(joint_selection[arm][side][state]["upb"]),
                    }
                    for state in ("E", "N", "U")
                }
                for side in ("selected", "skipped")
            }
            for arm in ("A", "B")
        },
        "sign_loss": classify_interval(loss_lower, loss_upper),
        "sign_value": classify_interval(value_lower, value_upper),
        "primitives": {
            "n_eligible": n_eligible,
            "n_resolved": n_resolved,
            "n_unresolved": n_unresolved,
            "n_event": n_event,
            "n_negative": n_negative,
            "upb_eligible": format_decimal(upb_eligible),
            "upb_resolved": format_decimal(upb_resolved),
            "upb_unresolved": format_decimal(upb_unresolved),
            "upb_event": format_decimal(upb_event),
            "upb_negative": format_decimal(upb_negative),
            "loss_sum_A_resolved": loss_a,
            "loss_sum_B_resolved": loss_b,
            "loss_sum_U_min": loss_u_min,
            "loss_sum_U_max": loss_u_max,
            "logit_abs_diff_sum_U": logit_width,
            "value_resolved": format_decimal(value_resolved),
            "value_U_min": format_decimal(value_u_min),
            "value_U_max": format_decimal(value_u_max),
            "groups": {
                name: {
                    **{k: (format_decimal(v) if isinstance(v, Decimal) else v) for k, v in groups[name].items()}
                }
                for name in MEMBERSHIP_GROUPS
            },
        },
    }


def reconstruct_from_aggregates(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not cells:
        raise EvaluationError("aggregate reconstruction requires monthly cells")
    required_groups = set(MEMBERSHIP_GROUPS)
    n_eligible = n_resolved = n_unresolved = n_event = n_negative = 0
    loss_a = loss_b = loss_u_min = loss_u_max = logit_width = 0.0
    value_resolved = Decimal("0")
    value_u_min = Decimal("0")
    value_u_max = Decimal("0")
    upb_eligible = Decimal("0")
    groups = {name: _empty_group() for name in MEMBERSHIP_GROUPS}
    h6_missing_u = False
    for cell in cells:
        prim = cell["primitives"] if "primitives" in cell else cell
        for name in required_groups:
            source = prim.get("groups") or cell.get("groups")
            if source is None or name not in source:
                raise EvaluationError("required membership group is missing")
        n_eligible += int(prim["n_eligible"])
        n_resolved += int(prim["n_resolved"])
        n_unresolved += int(prim["n_unresolved"])
        n_event += int(prim.get("n_event", 0))
        n_negative += int(prim.get("n_negative", 0))
        loss_a += float(prim["loss_sum_A_resolved"])
        loss_b += float(prim["loss_sum_B_resolved"])
        loss_u_min += float(prim["loss_sum_U_min"])
        loss_u_max += float(prim["loss_sum_U_max"])
        logit_width += float(prim["logit_abs_diff_sum_U"])
        value_resolved += Decimal(str(prim["value_resolved"]))
        value_u_min += Decimal(str(prim["value_U_min"]))
        value_u_max += Decimal(str(prim["value_U_max"]))
        upb_eligible += Decimal(str(prim["upb_eligible"]))
        source = prim.get("groups") or cell.get("groups")
        for name in MEMBERSHIP_GROUPS:
            item = source[name]
            groups[name]["n_e"] += int(item["n_e"])
            groups[name]["n_n"] += int(item["n_n"])
            groups[name]["n_u"] += int(item["n_u"])
            groups[name]["upb_e"] += Decimal(str(item["upb_e"]))
            groups[name]["upb_n"] += Decimal(str(item["upb_n"]))
            groups[name]["upb_u"] += Decimal(str(item["upb_u"]))
        h6 = cell.get("h6")
        if h6:
            for key, payload in h6.items():
                by_outcome = payload.get("by_outcome") or {}
                if "U" not in by_outcome:
                    h6_missing_u = True
    if h6_missing_u:
        raise EvaluationError("H6 reconstruction is missing a U side")
    loss_resolved = None if n_resolved == 0 else (loss_a - loss_b) / n_resolved
    loss_lower = None if n_eligible == 0 else (loss_a - loss_b + loss_u_min) / n_eligible
    loss_upper = None if n_eligible == 0 else (loss_a - loss_b + loss_u_max) / n_eligible
    return {
        "n_eligible": n_eligible,
        "n_resolved": n_resolved,
        "n_unresolved": n_unresolved,
        "loss_resolved": loss_resolved,
        "loss_lower": loss_lower,
        "loss_upper": loss_upper,
        "loss_width": None if n_eligible == 0 else logit_width / n_eligible,
        "value_resolved": float(value_resolved),
        "value_lower": float(value_resolved + value_u_min),
        "value_upper": float(value_resolved + value_u_max),
        "upb_eligible": format_decimal(upb_eligible),
        "groups": {
            name: {
                **{k: (format_decimal(v) if isinstance(v, Decimal) else v) for k, v in groups[name].items()}
            }
            for name in MEMBERSHIP_GROUPS
        },
    }


def reconstruct_h6(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {}
    for cell in cells:
        h6 = cell.get("h6")
        if not h6:
            raise EvaluationError("H6 aggregates are missing")
        for key, payload in h6.items():
            by_outcome = payload.get("by_outcome")
            if not by_outcome or "U" not in by_outcome or "E" not in by_outcome or "N" not in by_outcome:
                raise EvaluationError("H6 reconstruction is missing an outcome side")
            dest = totals.setdefault(
                key,
                {
                    "n": 0,
                    "upb": Decimal("0"),
                    "sum_pA": 0.0,
                    "sum_pB": 0.0,
                    "sum_abs_p": 0.0,
                    "U_n": 0,
                    "U_upb": Decimal("0"),
                },
            )
            dest["n"] += int(payload["n"])
            dest["upb"] += Decimal(str(payload["upb"]))
            dest["sum_pA"] += float(payload["sum_pA"])
            dest["sum_pB"] += float(payload["sum_pB"])
            dest["sum_abs_p"] += float(payload["sum_abs_p"])
            dest["U_n"] += int(by_outcome["U"]["n"])
            dest["U_upb"] += Decimal(str(by_outcome["U"]["upb"]))
    near_n = sum(totals[k]["n"] for k in totals if k.startswith("near_"))
    far_n = sum(totals[k]["n"] for k in totals if k.startswith("far_"))
    switch_n = sum(totals[k]["n"] for k in totals if k.endswith("|added") or k.endswith("|dropped"))
    near_switch = sum(
        totals[k]["n"]
        for k in totals
        if k.startswith("near_") and (k.endswith("|added") or k.endswith("|dropped"))
    )
    return {
        "cells": {
            key: {
                "n": value["n"],
                "upb": format_decimal(value["upb"]),
                "sum_pA": value["sum_pA"],
                "sum_pB": value["sum_pB"],
                "sum_abs_p": value["sum_abs_p"],
                "U_n": value["U_n"],
                "U_upb": format_decimal(value["U_upb"]),
            }
            for key, value in totals.items()
        },
        "near_exposure": near_n,
        "far_exposure": far_n,
        "switch_n": switch_n,
        "near_switch_n": near_switch,
        "near_share_of_switches": None if switch_n == 0 else near_switch / switch_n,
    }


def pool_months(monthly: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return reconstruct_from_aggregates(monthly)


def equal_month_mean(values: Sequence[float | None]) -> tuple[float | None, int]:
    defined = [value for value in values if value is not None]
    if not defined:
        return None, 0
    return sum(defined) / len(defined), len(defined)


def half_year(month: str) -> str:
    year = month[:4]
    half = "H1" if int(month[5:7]) <= 6 else "H2"
    return f"{year}{half}"


def close(a: float | None, b: float | None, *, atol: float = COMPARE_ATOL) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= atol


def copy_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def age_le_six_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    kept = []
    for row in rows:
        age = row.get("entry_age")
        if age in {None, ""}:
            raise EvaluationError("age sensitivity requires entry age")
        if int(age) <= 6:
            kept.append(dict(row))
    if not kept:
        raise EvaluationError("age-restricted pool is empty")
    return kept


def collision_as_event_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    for row in rows:
        item = dict(row)
        if item.get("unresolved_collision") and item["outcome_state"] == "U":
            item["outcome_state"] = "E"
            item["binary_label"] = 1
        converted.append(item)
    return converted


def period_key(month: str, kind: str) -> str:
    if kind == "monthly":
        return month
    if kind == "half_year":
        return half_year(month)
    if kind == "annual":
        return month[:4]
    if kind == "pooled":
        return "pooled"
    raise EvaluationError("unknown reconciliation period")


def reconcile_periods(
    monthly: Sequence[Mapping[str, Any]],
    *,
    kind: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for cell in monthly:
        month = str(cell["month"])
        grouped.setdefault(period_key(month, kind), []).append(cell)
    out: dict[str, dict[str, Any]] = {}
    for key, cells in grouped.items():
        pooled = reconstruct_from_aggregates(cells)
        mean, n_defined = equal_month_mean([cell.get("loss_resolved") for cell in cells])
        out[key] = {
            **pooled,
            "equal_month_loss_resolved": mean,
            "defined_months": n_defined,
            "n_months": len(cells),
        }
    return out


def within_month_margin_auc(
    margins: Sequence[float],
    labels: Sequence[int | None],
) -> dict[str, Any]:
    resolved = [(float(margin), int(label)) for margin, label in zip(margins, labels, strict=True) if label in {0, 1}]
    events = [margin for margin, label in resolved if label == 1]
    negatives = [margin for margin, label in resolved if label == 0]
    if not events or not negatives:
        return {"auc": None, "status": "single_class_or_empty", "n_resolved": len(resolved)}
    wins = 0.0
    for event in events:
        for negative in negatives:
            if event > negative:
                wins += 1.0
            elif event == negative:
                wins += 0.5
    return {
        "auc": wins / (len(events) * len(negatives)),
        "status": "ok",
        "n_resolved": len(resolved),
    }


def brier_score(probabilities: Sequence[float], labels: Sequence[int | None]) -> dict[str, Any]:
    pairs = [
        (float(probability), int(label))
        for probability, label in zip(probabilities, labels, strict=True)
        if label in {0, 1}
    ]
    if not pairs:
        return {"brier": None, "status": "undefined_support", "n_resolved": 0}
    value = sum((probability - label) ** 2 for probability, label in pairs) / len(pairs)
    return {"brier": value, "status": "ok", "n_resolved": len(pairs)}


def observed_expected(probabilities: Sequence[float], labels: Sequence[int | None]) -> dict[str, Any]:
    pairs = [
        (float(probability), int(label))
        for probability, label in zip(probabilities, labels, strict=True)
        if label in {0, 1}
    ]
    if not pairs:
        return {"oe": None, "status": "undefined_support", "n_resolved": 0}
    expected = sum(probability for probability, _ in pairs)
    if expected == 0:
        return {"oe": None, "status": "undefined_support", "n_resolved": len(pairs)}
    observed = sum(label for _, label in pairs)
    return {"oe": observed / expected, "status": "ok", "n_resolved": len(pairs)}


def reliability_table(
    probabilities: Sequence[float],
    labels: Sequence[int | None],
    *,
    n_bins: int = 4,
) -> dict[str, Any]:
    pairs = [
        (float(probability), int(label))
        for probability, label in zip(probabilities, labels, strict=True)
        if label in {0, 1}
    ]
    if not pairs:
        return {"bins": [], "status": "undefined_support"}
    bins = []
    for index in range(n_bins):
        lo = index / n_bins
        hi = (index + 1) / n_bins
        members = [
            (probability, label)
            for probability, label in pairs
            if (lo <= probability < hi) or (index == n_bins - 1 and probability == hi)
        ]
        if not members:
            bins.append({"bin": index, "n": 0, "mean_p": None, "mean_y": None, "status": "undefined_support"})
            continue
        bins.append(
            {
                "bin": index,
                "n": len(members),
                "mean_p": sum(probability for probability, _ in members) / len(members),
                "mean_y": sum(label for _, label in members) / len(members),
                "status": "ok",
            }
        )
    return {"bins": bins, "status": "ok"}


def stub_calibration_diagnostic(
    *,
    status: str,
    intercept: float | None = None,
    slope: float | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    if status not in {"ok", "failure", "unavailable"}:
        raise EvaluationError("calibration diagnostic status is not declared")
    if status != "ok":
        intercept = None
        slope = None
    return {
        "status": status,
        "intercept": intercept,
        "slope": slope,
        "reason": reason,
        "fitted": False,
    }
