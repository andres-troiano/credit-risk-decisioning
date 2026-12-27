"""Independent aggregate-only reconstruction. Does not import credit_risk."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

OUTCOMES = ("E", "N", "U")
MEMBERSHIP = ("both", "added", "dropped", "neither")
BANDS = ("far_below", "near_below", "near_at_or_above", "far_above")
NEAR_BANDS = ("near_below", "near_at_or_above")
SWITCH = ("added", "dropped")
ATOL = 1e-12
GAIN = Decimal("0.00093")
LOSS = {
    "half_loss": Decimal("0.049535"),
    "base": Decimal("0.09907"),
    "double_loss": Decimal("0.19814"),
}
PERIODS = {
    "primary": ("2021-01", "2023-12"),
    "first_33": ("2021-01", "2023-09"),
    "final_quarter": ("2023-10", "2023-12"),
}
PAIRS = (("C", "R"), ("F", "C"), ("F", "R"))
RECIPES = ("RCS-01", "WOE-01", "LGB-04")
POLICIES = ("absolute_risk_limit", "fixed_share")
SCENARIOS = ("half_loss", "base", "double_loss")


class ReconstructionError(ValueError):
    """Raised when a required aggregate group or field is missing."""


def _require(mapping: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in mapping:
        raise ReconstructionError(f"missing required field {key!r} in {ctx}")
    return mapping[key]


def _dec(value: Any) -> Decimal:
    if isinstance(value, float):
        raise ReconstructionError("float balances are rejected in reconstruction")
    return Decimal(str(value))


def classify_interval(lower: float | None, upper: float | None) -> str:
    if lower is None or upper is None:
        return "undefined"
    if abs(lower) <= ATOL and abs(upper) <= ATOL:
        return "collapsed_zero"
    if lower > ATOL:
        return "strictly_positive"
    if upper < -ATOL:
        return "strictly_negative"
    if abs(lower) <= ATOL or abs(upper) <= ATOL:
        return "touching_zero"
    if lower < -ATOL and upper > ATOL:
        return "straddling_zero"
    raise ReconstructionError("interval endpoints could not be classified")


def _in_period(month: str, period: str) -> bool:
    start, end = PERIODS[period]
    return start <= month <= end


def reconstruct_predictive(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not cells:
        raise ReconstructionError("no predictive cells")
    n_eligible = n_resolved = n_unresolved = n_event = n_negative = 0
    loss_a = loss_b = loss_u_min = loss_u_max = logit_width = 0.0
    upb_eligible = Decimal("0")
    monthly_resolved = []
    monthly_bounds = []
    contributing = []
    for i, cell in enumerate(cells):
        ctx = f"predictive cell {i}"
        for key in (
            "n_eligible",
            "n_resolved",
            "n_unresolved",
            "n_event",
            "n_negative",
            "upb_eligible",
            "loss_sum_A_resolved",
            "loss_sum_B_resolved",
            "loss_sum_U_min",
            "loss_sum_U_max",
            "logit_abs_diff_sum_U",
        ):
            _require(cell, key, ctx)
        if int(cell["n_resolved"]) + int(cell["n_unresolved"]) != int(cell["n_eligible"]):
            raise ReconstructionError(f"{ctx}: D != O + U")
        n_eligible += int(cell["n_eligible"])
        n_resolved += int(cell["n_resolved"])
        n_unresolved += int(cell["n_unresolved"])
        n_event += int(cell["n_event"])
        n_negative += int(cell["n_negative"])
        loss_a += float(cell["loss_sum_A_resolved"])
        loss_b += float(cell["loss_sum_B_resolved"])
        loss_u_min += float(cell["loss_sum_U_min"])
        loss_u_max += float(cell["loss_sum_U_max"])
        logit_width += float(cell["logit_abs_diff_sum_U"])
        upb_eligible += _dec(cell["upb_eligible"])
        if int(cell["n_resolved"]) > 0:
            monthly_resolved.append(
                (float(cell["loss_sum_A_resolved"]) - float(cell["loss_sum_B_resolved"])) / int(cell["n_resolved"])
            )
            contributing.append(str(cell.get("month")))
        if int(cell["n_eligible"]) > 0:
            monthly_bounds.append(
                (
                    (
                        float(cell["loss_sum_A_resolved"])
                        - float(cell["loss_sum_B_resolved"])
                        + float(cell["loss_sum_U_min"])
                    )
                    / int(cell["n_eligible"]),
                    (
                        float(cell["loss_sum_A_resolved"])
                        - float(cell["loss_sum_B_resolved"])
                        + float(cell["loss_sum_U_max"])
                    )
                    / int(cell["n_eligible"]),
                )
            )
    resolved = None if n_resolved == 0 else (loss_a - loss_b) / n_resolved
    lower = None if n_eligible == 0 else (loss_a - loss_b + loss_u_min) / n_eligible
    upper = None if n_eligible == 0 else (loss_a - loss_b + loss_u_max) / n_eligible
    width = None if n_eligible == 0 else logit_width / n_eligible
    if lower is not None and upper is not None and width is not None:
        if abs((upper - lower) - width) > 1e-9:
            raise ReconstructionError("full loss width identity failed")
    equal_month = None if not monthly_resolved else sum(monthly_resolved) / len(monthly_resolved)
    equal_lower = None if not monthly_bounds else sum(item[0] for item in monthly_bounds) / len(monthly_bounds)
    equal_upper = None if not monthly_bounds else sum(item[1] for item in monthly_bounds) / len(monthly_bounds)
    return {
        "n_eligible": n_eligible,
        "n_resolved": n_resolved,
        "n_unresolved": n_unresolved,
        "n_event": n_event,
        "n_negative": n_negative,
        "upb_eligible": str(upb_eligible),
        "loss_sum_A_resolved": loss_a,
        "loss_sum_B_resolved": loss_b,
        "resolved_loss_contrast": resolved,
        "full_loss_min": lower,
        "full_loss_max": upper,
        "loss_width": width,
        "sign": classify_interval(lower, upper),
        "equal_month_loss_resolved": equal_month,
        "equal_month_lower": equal_lower,
        "equal_month_upper": equal_upper,
        "contributing_months": contributing,
        "n_months": len(cells),
        "arm_loss_A": None if n_resolved == 0 else loss_a / n_resolved,
        "arm_loss_B": None if n_resolved == 0 else loss_b / n_resolved,
    }


def _groups(cell: Mapping[str, Any], ctx: str) -> dict[str, Any]:
    groups = _require(cell, "groups", ctx)
    out = {}
    for name in MEMBERSHIP:
        if name not in groups:
            raise ReconstructionError(f"missing membership group {name!r} in {ctx}")
        group = groups[name]
        parsed = {}
        for outcome in OUTCOMES:
            for prefix in ("n_", "upb_"):
                key = f"{prefix}{outcome}"
                if key not in group:
                    raise ReconstructionError(f"missing {key} for group {name!r} in {ctx}")
                parsed[key] = int(group[key]) if prefix == "n_" else _dec(group[key])
        if "n_collision_U" not in group or "upb_collision_U" not in group:
            raise ReconstructionError(f"missing collision fields for group {name!r} in {ctx}")
        parsed["n_collision_U"] = int(group["n_collision_U"])
        parsed["upb_collision_U"] = _dec(group["upb_collision_U"])
        out[name] = parsed
    return out


def reconstruct_decision(cells: Sequence[Mapping[str, Any]], *, scenario: str) -> dict[str, Any]:
    if not cells:
        raise ReconstructionError("no decision cells")
    pooled = {
        name: {
            **{f"n_{o}": 0 for o in OUTCOMES},
            **{f"upb_{o}": Decimal("0") for o in OUTCOMES},
            "n_collision_U": 0,
            "upb_collision_U": Decimal("0"),
        }
        for name in MEMBERSHIP
    }
    value_resolved = Decimal("0")
    value_u_min = Decimal("0")
    value_u_max = Decimal("0")
    loss_a = loss_b = 0.0
    n_resolved = 0
    for i, cell in enumerate(cells):
        ctx = f"decision cell {i}"
        groups = _groups(cell, ctx)
        for name in MEMBERSHIP:
            for o in OUTCOMES:
                pooled[name][f"n_{o}"] += groups[name][f"n_{o}"]
                pooled[name][f"upb_{o}"] += groups[name][f"upb_{o}"]
            pooled[name]["n_collision_U"] += groups[name]["n_collision_U"]
            pooled[name]["upb_collision_U"] += groups[name]["upb_collision_U"]
        value_resolved += _dec(_require(cell, "value_resolved", ctx))
        value_u_min += _dec(_require(cell, "value_U_min", ctx))
        value_u_max += _dec(_require(cell, "value_U_max", ctx))
        loss_a += float(_require(cell, "loss_sum_A_resolved", ctx))
        loss_b += float(_require(cell, "loss_sum_B_resolved", ctx))
        n_resolved += int(_require(cell, "n_resolved", ctx))

    def _mass(name: str, outcomes: tuple[str, ...], weighted: bool):
        if weighted:
            return sum((pooled[name][f"upb_{o}"] for o in outcomes), Decimal("0"))
        return sum(pooled[name][f"n_{o}"] for o in outcomes)

    full_den_a_n = _mass("both", OUTCOMES, False) + _mass("dropped", OUTCOMES, False)
    full_den_b_n = _mass("both", OUTCOMES, False) + _mass("added", OUTCOMES, False)
    full_den_a_upb = _mass("both", OUTCOMES, True) + _mass("dropped", OUTCOMES, True)
    full_den_b_upb = _mass("both", OUTCOMES, True) + _mass("added", OUTCOMES, True)
    res_sel_a_n = _mass("both", ("E", "N"), False) + _mass("dropped", ("E", "N"), False)
    res_sel_b_n = _mass("both", ("E", "N"), False) + _mass("added", ("E", "N"), False)
    res_sel_a_upb = _mass("both", ("E", "N"), True) + _mass("dropped", ("E", "N"), True)
    res_sel_b_upb = _mass("both", ("E", "N"), True) + _mass("added", ("E", "N"), True)
    res_ev_a_n = pooled["both"]["n_E"] + pooled["dropped"]["n_E"]
    res_ev_b_n = pooled["both"]["n_E"] + pooled["added"]["n_E"]
    res_ev_a_upb = pooled["both"]["upb_E"] + pooled["dropped"]["upb_E"]
    res_ev_b_upb = pooled["both"]["upb_E"] + pooled["added"]["upb_E"]

    resolved_count = None if res_sel_a_n == 0 or res_sel_b_n == 0 else (res_ev_a_n / res_sel_a_n) - (res_ev_b_n / res_sel_b_n)
    resolved_upb = (
        None
        if res_sel_a_upb == 0 or res_sel_b_upb == 0
        else float(res_ev_a_upb / res_sel_a_upb - res_ev_b_upb / res_sel_b_upb)
    )

    def _u_extrema(den_a, den_b, weighted: bool) -> tuple[float, float]:
        u_min = 0.0
        u_max = 0.0
        for name, a_sel, b_sel in (
            ("both", True, True),
            ("added", False, True),
            ("dropped", True, False),
            ("neither", False, False),
        ):
            mass = float(pooled[name]["upb_U"] if weighted else pooled[name]["n_U"])
            ca = (mass / float(den_a)) if a_sel and den_a else 0.0
            cb = (mass / float(den_b)) if b_sel and den_b else 0.0
            contrib = ca - cb
            u_min += min(0.0, contrib)
            u_max += max(0.0, contrib)
        return u_min, u_max

    full_count_min = full_count_max = None
    full_upb_min = full_upb_max = None
    if full_den_a_n > 0 and full_den_b_n > 0:
        base = res_ev_a_n / full_den_a_n - res_ev_b_n / full_den_b_n
        u_min, u_max = _u_extrema(full_den_a_n, full_den_b_n, False)
        full_count_min = base + u_min
        full_count_max = base + u_max
    if full_den_a_upb > 0 and full_den_b_upb > 0:
        base = float(res_ev_a_upb / full_den_a_upb) - float(res_ev_b_upb / full_den_b_upb)
        u_min, u_max = _u_extrema(full_den_a_upb, full_den_b_upb, True)
        full_upb_min = base + u_min
        full_upb_max = base + u_max

    n_eligible = sum(pooled[name][f"n_{o}"] for name in MEMBERSHIP for o in OUTCOMES)
    upb_eligible = sum((pooled[name][f"upb_{o}"] for name in MEMBERSHIP for o in OUTCOMES), Decimal("0"))
    upb_resolved = sum((pooled[name][f"upb_{o}"] for name in MEMBERSHIP for o in ("E", "N")), Decimal("0"))
    selected = {
        "A": {
            "n": int(full_den_a_n),
            "upb": str(full_den_a_upb),
        },
        "B": {
            "n": int(full_den_b_n),
            "upb": str(full_den_b_upb),
        },
    }
    switches = {
        "added": {"n": int(_mass("added", OUTCOMES, False)), "upb": str(_mass("added", OUTCOMES, True))},
        "dropped": {"n": int(_mass("dropped", OUTCOMES, False)), "upb": str(_mass("dropped", OUTCOMES, True))},
    }
    net_n = switches["added"]["n"] - switches["dropped"]["n"]
    net_upb = _dec(switches["added"]["upb"]) - _dec(switches["dropped"]["upb"])
    event_upb_added = pooled["added"]["upb_E"]
    event_upb_dropped = pooled["dropped"]["upb_E"]
    net_event_upb = event_upb_added - event_upb_dropped
    net_selected_upb_resolved = (
        pooled["added"]["upb_E"] + pooled["added"]["upb_N"] - pooled["dropped"]["upb_E"] - pooled["dropped"]["upb_N"]
    )
    base_decomp = None
    if scenario == "base":
        base_decomp = float(Decimal("0.00093") * net_selected_upb_resolved - Decimal("0.10") * net_event_upb)
        if abs(base_decomp - float(value_resolved)) > 1e-8:
            raise ReconstructionError("base decomposition identity failed")

    # USD width from unresolved switches using dollar payoffs.
    gain = GAIN
    loss = LOSS[scenario]
    width = Decimal("0")
    for name, switched in (("added", True), ("dropped", True)):
        width += pooled[name]["upb_U"] * (gain + loss)
    _ = switched
    stored_width = value_u_max - value_u_min
    if abs(stored_width - width) > Decimal("1e-8"):
        raise ReconstructionError("USD width identity failed")

    value_lower = value_resolved + value_u_min
    value_upper = value_resolved + value_u_max
    bp_resolved = None if upb_resolved == 0 else float(value_resolved / upb_resolved * Decimal(10000))
    bp_lower = None if upb_eligible == 0 else float(value_lower / upb_eligible * Decimal(10000))
    bp_upper = None if upb_eligible == 0 else float(value_upper / upb_eligible * Decimal(10000))
    loss_resolved = None if n_resolved == 0 else (loss_a - loss_b) / n_resolved
    return {
        "n_eligible": n_eligible,
        "upb_eligible": str(upb_eligible),
        "groups": {
            name: {
                **{f"n_{o}": pooled[name][f"n_{o}"] for o in OUTCOMES},
                **{f"upb_{o}": str(pooled[name][f"upb_{o}"]) for o in OUTCOMES},
                "n_collision_U": pooled[name]["n_collision_U"],
                "upb_collision_U": str(pooled[name]["upb_collision_U"]),
            }
            for name in MEMBERSHIP
        },
        "selected": selected,
        "switches": switches,
        "net_count": net_n,
        "net_upb": str(net_upb),
        "event_upb_added": str(event_upb_added),
        "event_upb_dropped": str(event_upb_dropped),
        "resolved_rate_count": resolved_count,
        "resolved_rate_upb": resolved_upb,
        "full_rate_count_min": full_count_min,
        "full_rate_count_max": full_count_max,
        "full_rate_upb_min": full_upb_min,
        "full_rate_upb_max": full_upb_max,
        "sign_rate_count": classify_interval(full_count_min, full_count_max),
        "sign_rate_upb": classify_interval(full_upb_min, full_upb_max),
        "value_resolved": str(value_resolved),
        "value_lower": str(value_lower),
        "value_upper": str(value_upper),
        "value_width": str(width),
        "value_bp_resolved": bp_resolved,
        "value_bp_lower": bp_lower,
        "value_bp_upper": bp_upper,
        "sign_value": classify_interval(float(value_lower), float(value_upper)),
        "base_decomposition": base_decomp,
        "resolved_loss_contrast": loss_resolved,
        "quota_fc_zero_switch": None,
    }


def reconstruct_h6(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not cells:
        raise ReconstructionError("H6 aggregates are missing")
    totals: dict[str, Any] = {}
    for i, cell in enumerate(cells):
        ctx = f"h6 cell {i}"
        by_outcome = _require(cell, "by_outcome", ctx)
        for state in OUTCOMES:
            if state not in by_outcome:
                raise ReconstructionError("H6 reconstruction is missing a U side")
        key = f"{cell['band']}|{cell['joint']}|{cell.get('policy')}|{cell.get('pair')}|{cell.get('recipe')}"
        dest = totals.setdefault(
            key,
            {
                "n": 0,
                "upb": Decimal("0"),
                "sum_pA": 0.0,
                "sum_pB": 0.0,
                "sum_abs_p": 0.0,
                "by_outcome": {state: {"n": 0, "upb": Decimal("0"), "sum_pA": 0.0, "sum_pB": 0.0, "sum_abs_p": 0.0} for state in OUTCOMES},
            },
        )
        dest["n"] += int(cell["n"])
        dest["upb"] += _dec(cell["upb"])
        dest["sum_pA"] += float(cell["sum_pA"])
        dest["sum_pB"] += float(cell["sum_pB"])
        dest["sum_abs_p"] += float(cell["sum_abs_p"])
        for state in OUTCOMES:
            dest["by_outcome"][state]["n"] += int(by_outcome[state]["n"])
            dest["by_outcome"][state]["upb"] += _dec(by_outcome[state]["upb"])
            dest["by_outcome"][state]["sum_pA"] += float(by_outcome[state]["sum_pA"])
            dest["by_outcome"][state]["sum_pB"] += float(by_outcome[state]["sum_pB"])
            dest["by_outcome"][state]["sum_abs_p"] += float(by_outcome[state]["sum_abs_p"])
        if dest["n"] and sum(dest["by_outcome"][state]["n"] for state in OUTCOMES) != dest["n"]:
            raise ReconstructionError("H6 outcome split does not match exposure")
    near_n = 0
    far_n = 0
    switch_n = 0
    near_switch = 0
    far_switch = 0
    near_upb = Decimal("0")
    total_upb = Decimal("0")
    # Use one policy/pair/recipe slice if mixed keys; compute shares from pooled unique structure.
    collapsed: dict[str, Any] = {}
    for key, value in totals.items():
        band, joint, *_rest = key.split("|")
        dest = collapsed.setdefault(f"{band}|{joint}", {"n": 0, "upb": Decimal("0")})
        dest["n"] += value["n"]
        dest["upb"] += value["upb"]
    # Shares are computed per reconstruction call; callers should pass one slice.
    for key, value in collapsed.items():
        band, joint = key.split("|")
        total_upb += value["upb"]
        if band in NEAR_BANDS:
            near_n += value["n"]
            near_upb += value["upb"]
        else:
            far_n += value["n"]
        if joint in SWITCH:
            switch_n += value["n"]
            if band in NEAR_BANDS:
                near_switch += value["n"]
            else:
                far_switch += value["n"]
    return {
        "cells": {
            key: {
                "n": value["n"],
                "upb": str(value["upb"]),
                "sum_pA": value["sum_pA"],
                "sum_pB": value["sum_pB"],
                "sum_abs_p": value["sum_abs_p"],
                "U_n": value["by_outcome"]["U"]["n"],
                "U_upb": str(value["by_outcome"]["U"]["upb"]),
                "E_n": value["by_outcome"]["E"]["n"],
                "N_n": value["by_outcome"]["N"]["n"],
            }
            for key, value in totals.items()
        },
        "near_exposure": near_n,
        "far_exposure": far_n,
        "near_share_of_exposure": None if (near_n + far_n) == 0 else near_n / (near_n + far_n),
        "switch_n": switch_n,
        "near_switch_n": near_switch,
        "far_switch_n": far_switch,
        "near_share_of_switches": None if switch_n == 0 else near_switch / switch_n,
        "within_near_switch": None if near_n == 0 else near_switch / near_n,
        "within_far_switch": None if far_n == 0 else far_switch / far_n,
        "near_upb": str(near_upb),
        "exposure_upb": str(total_upb),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def reconstruct_run(aggregate_dir: Path) -> dict[str, Any]:
    predictive = _load_jsonl(aggregate_dir / "monthly_predictive.jsonl")
    decision = _load_jsonl(aggregate_dir / "monthly_decision.jsonl")
    h6 = _load_jsonl(aggregate_dir / "monthly_h6.jsonl")
    age = _load_jsonl(aggregate_dir / "monthly_age_predictive.jsonl")
    collision_pred = _load_jsonl(aggregate_dir / "monthly_collision_predictive.jsonl")
    collision_dec = _load_jsonl(aggregate_dir / "monthly_collision_decision.jsonl")
    prejoin = json.loads((aggregate_dir / "prelabel_controls.json").read_text(encoding="utf-8"))
    results: dict[str, Any] = {"periods": {}, "age": {}, "collision": {}, "h6": {}, "checks": []}
    for period in PERIODS:
        block: dict[str, Any] = {"predictive": {}, "decision": {}, "value_count": 0, "policy_count": 0, "predictive_count": 0}
        months = sorted({cell["month"] for cell in predictive if _in_period(cell["month"], period)})
        expected_months = 36 if period == "primary" else 33 if period == "first_33" else 3
        if len(months) != expected_months:
            raise ReconstructionError(f"{period} month coverage is not {expected_months}")
        for recipe in RECIPES:
            for pair in PAIRS:
                cells = [
                    cell
                    for cell in predictive
                    if cell["recipe"] == recipe and tuple(cell["pair"]) == pair and _in_period(cell["month"], period)
                ]
                rec = reconstruct_predictive(cells)
                block["predictive"][f"{recipe}|{pair[0]}_{pair[1]}"] = rec
                block["predictive_count"] += 1
                additivity_fc = None
                _ = additivity_fc
            # resolved loss additivity C-R + F-C == F-R
            cr = block["predictive"][f"{recipe}|C_R"]["resolved_loss_contrast"]
            fc = block["predictive"][f"{recipe}|F_C"]["resolved_loss_contrast"]
            fr = block["predictive"][f"{recipe}|F_R"]["resolved_loss_contrast"]
            if cr is not None and fc is not None and fr is not None and abs((cr + fc) - fr) > 1e-12:
                raise ReconstructionError("resolved loss additivity failed")
            for policy in POLICIES:
                for pair in PAIRS:
                    block["policy_count"] += 1
                    for scenario in SCENARIOS:
                        cells = [
                            cell
                            for cell in decision
                            if cell["recipe"] == recipe
                            and cell["policy"] == policy
                            and cell["scenario"] == scenario
                            and tuple(cell["pair"]) == pair
                            and _in_period(cell["month"], period)
                        ]
                        rec = reconstruct_decision(cells, scenario=scenario)
                        if policy == "fixed_share" and pair == ("F", "C"):
                            if rec["switches"]["added"]["n"] != 0 or rec["switches"]["dropped"]["n"] != 0:
                                raise ReconstructionError("quota F/C identity failed")
                            if rec["value_resolved"] not in {"0", "0.0"} and abs(float(rec["value_resolved"])) > 1e-8:
                                raise ReconstructionError("quota F/C value identity failed")
                        block["decision"][f"{recipe}|{policy}|{scenario}|{pair[0]}_{pair[1]}"] = rec
                        block["value_count"] += 1
                    h6_cells = [
                        cell
                        for cell in h6
                        if cell["recipe"] == recipe
                        and cell["policy"] == policy
                        and tuple(cell["pair"]) == pair
                        and _in_period(cell["month"], period)
                    ]
                    block.setdefault("h6", {})[f"{recipe}|{policy}|{pair[0]}_{pair[1]}"] = reconstruct_h6(h6_cells)
        if block["predictive_count"] != 9:
            raise ReconstructionError("predictive comparison count is not 9")
        if block["policy_count"] != 18:
            raise ReconstructionError("policy comparison count is not 18")
        if block["value_count"] != 54:
            raise ReconstructionError("value comparison count is not 54")
        results["periods"][period] = block
    # 33+3 coverage vs primary
    if (
        results["periods"]["first_33"]["predictive"]["RCS-01|C_R"]["n_months"]
        + results["periods"]["final_quarter"]["predictive"]["RCS-01|C_R"]["n_months"]
        != results["periods"]["primary"]["predictive"]["RCS-01|C_R"]["n_months"]
    ):
        raise ReconstructionError("33+3 coverage does not reconcile")
    for recipe in RECIPES:
        for pair in PAIRS:
            cells = [cell for cell in age if cell.get("recipe") == recipe and tuple(cell.get("pair") or []) == pair and cell.get("n_eligible")]
            if cells:
                results["age"][f"{recipe}|{pair[0]}_{pair[1]}"] = reconstruct_predictive(cells)
            ccells = [
                cell
                for cell in collision_pred
                if cell["recipe"] == recipe and tuple(cell["pair"]) == pair
            ]
            results["collision"][f"{recipe}|{pair[0]}_{pair[1]}"] = reconstruct_predictive(ccells)
    results["prejoin"] = {
        "n_reserved": prejoin.get("n_reserved"),
        "upb_reserved": prejoin.get("upb_reserved"),
    }
    results["collision_decision_cells"] = len(collision_dec)
    results["labels_reopened"] = False
    results["verified"] = True
    return results


def detect_corruption(cells: Sequence[Mapping[str, Any]]) -> None:
    reconstruct_predictive(cells)
