"""Standalone M4.4 aggregate reconstructor.

Consumes additive pair cells only. Does not import production modules,
re-read outcomes, or recompute membership.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
from typing import Any, Iterable, Mapping, Sequence

TOLERANCE = Decimal("1e-12")
BPS_SCALE = Fraction(10000)
BASE_FACTOR = Fraction("0.10")
BASE_HAIRCUT = Fraction("0.0093")
DECIMAL_PRECISION = 80

GROUP_NAMES = ("both", "added", "dropped", "neither")
GROUP_REQUIRED = (
    "n_events",
    "n_negatives",
    "n_unresolved",
    "upb_events",
    "upb_negatives",
    "upb_unresolved",
)
PAIR_REQUIRED = (
    "launch",
    "recipe",
    "policy_id",
    "pair",
    "scenario_id",
    "groups",
)

SCENARIO_COEFFICIENTS = {
    "half_loss": (Fraction("0.00093"), Fraction("0.049535")),
    "base": (Fraction("0.00093"), Fraction("0.09907")),
    "double_loss": (Fraction("0.00093"), Fraction("0.19814")),
}

ZERO = Fraction(0)
ONE = Fraction(1)


class ReconstructionError(ValueError):
    """Raised when aggregate cells are missing required keys or are inconsistent."""


def F(value: Any) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Decimal):
        return Fraction(value)
    if value is None:
        raise ReconstructionError("missing numeric value")
    return Fraction(str(value))


def to_decimal(value: Fraction | None) -> Decimal | None:
    if value is None:
        return None
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        return Decimal(value.numerator) / Decimal(value.denominator)


def json_number(value: Fraction | Decimal | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        value = to_decimal(value)
        assert value is not None
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in {"", "-0"}:
        return "0"
    return text


def _require_mapping(obj: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ReconstructionError(f"{label} must be an object")
    return obj


def _require_keys(obj: Mapping[str, Any], keys: Sequence[str], label: str) -> None:
    missing = [key for key in keys if key not in obj]
    if missing:
        raise ReconstructionError(f"{label} missing required keys: {missing}")


def empty_group() -> dict[str, Any]:
    return {
        "n_events": 0,
        "n_negatives": 0,
        "n_unresolved": 0,
        "upb_events": ZERO,
        "upb_negatives": ZERO,
        "upb_unresolved": ZERO,
    }


def parse_group(raw: Any, label: str) -> dict[str, Any]:
    cell = _require_mapping(raw, label)
    _require_keys(cell, GROUP_REQUIRED, label)
    parsed = {
        "n_events": int(cell["n_events"]),
        "n_negatives": int(cell["n_negatives"]),
        "n_unresolved": int(cell["n_unresolved"]),
        "upb_events": F(cell["upb_events"]),
        "upb_negatives": F(cell["upb_negatives"]),
        "upb_unresolved": F(cell["upb_unresolved"]),
    }
    for key in ("n_events", "n_negatives", "n_unresolved"):
        if parsed[key] < 0:
            raise ReconstructionError(f"{label}.{key} must be non-negative")
    for key in ("upb_events", "upb_negatives", "upb_unresolved"):
        if parsed[key] < 0:
            raise ReconstructionError(f"{label}.{key} must be non-negative")
    return parsed


def derive_group(group: Mapping[str, Any]) -> dict[str, Any]:
    n_resolved = int(group["n_events"]) + int(group["n_negatives"])
    n_eligible = n_resolved + int(group["n_unresolved"])
    upb_resolved = F(group["upb_events"]) + F(group["upb_negatives"])
    upb_eligible = upb_resolved + F(group["upb_unresolved"])
    return {
        "n_events": int(group["n_events"]),
        "n_negatives": int(group["n_negatives"]),
        "n_unresolved": int(group["n_unresolved"]),
        "n_resolved": n_resolved,
        "n_eligible": n_eligible,
        "upb_events": F(group["upb_events"]),
        "upb_negatives": F(group["upb_negatives"]),
        "upb_unresolved": F(group["upb_unresolved"]),
        "upb_resolved": upb_resolved,
        "upb_eligible": upb_eligible,
    }


def add_groups(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n_events": int(left["n_events"]) + int(right["n_events"]),
        "n_negatives": int(left["n_negatives"]) + int(right["n_negatives"]),
        "n_unresolved": int(left["n_unresolved"]) + int(right["n_unresolved"]),
        "upb_events": F(left["upb_events"]) + F(right["upb_events"]),
        "upb_negatives": F(left["upb_negatives"]) + F(right["upb_negatives"]),
        "upb_unresolved": F(left["upb_unresolved"]) + F(right["upb_unresolved"]),
    }


def sum_groups(groups: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    total = empty_group()
    for group in groups:
        total = add_groups(total, group)
    return total


def group_to_json(group: Mapping[str, Any]) -> dict[str, Any]:
    derived = derive_group(group)
    return {
        "n_events": derived["n_events"],
        "n_negatives": derived["n_negatives"],
        "n_unresolved": derived["n_unresolved"],
        "n_resolved": derived["n_resolved"],
        "n_eligible": derived["n_eligible"],
        "upb_events": json_number(derived["upb_events"]),
        "upb_negatives": json_number(derived["upb_negatives"]),
        "upb_unresolved": json_number(derived["upb_unresolved"]),
        "upb_resolved": json_number(derived["upb_resolved"]),
        "upb_eligible": json_number(derived["upb_eligible"]),
    }


def classify_interval(lower: Fraction | None, upper: Fraction | None) -> str:
    if lower is None or upper is None:
        return "undefined"
    lo = to_decimal(lower)
    hi = to_decimal(upper)
    assert lo is not None and hi is not None
    lo_zero = abs(lo) <= TOLERANCE
    hi_zero = abs(hi) <= TOLERANCE
    if lo_zero and hi_zero:
        return "collapsed_zero"
    if lo > TOLERANCE:
        return "strictly_positive"
    if hi < -TOLERANCE:
        return "strictly_negative"
    if lo_zero != hi_zero:
        return "touching_zero"
    if lo < -TOLERANCE and hi > TOLERANCE:
        return "straddling_zero"
    if lo_zero or hi_zero:
        return "touching_zero"
    return "straddling_zero"


def within_tol(left: Fraction | Decimal | None, right: Fraction | Decimal | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    left_d = left if isinstance(left, Decimal) else to_decimal(F(left))
    right_d = right if isinstance(right, Decimal) else to_decimal(F(right))
    assert left_d is not None and right_d is not None
    return abs(left_d - right_d) <= TOLERANCE


def scenario_coefficients(cell: Mapping[str, Any]) -> tuple[Fraction, Fraction]:
    scenario_id = str(cell["scenario_id"])
    inferred = SCENARIO_COEFFICIENTS.get(scenario_id)
    has_gain = "gain_per_upb" in cell and cell["gain_per_upb"] is not None
    has_loss = "loss_per_upb" in cell and cell["loss_per_upb"] is not None
    if has_gain and has_loss:
        gain = F(cell["gain_per_upb"])
        loss = F(cell["loss_per_upb"])
        if inferred is not None:
            if not within_tol(gain, inferred[0]) or not within_tol(loss, inferred[1]):
                raise ReconstructionError(
                    "scenario coefficients disagree with scenario_id"
                )
        return gain, loss
    if inferred is None:
        raise ReconstructionError(
            "gain_per_upb and loss_per_upb required when scenario_id is unknown"
        )
    return inferred


def parse_pair_cell(raw: Any) -> dict[str, Any]:
    cell = _require_mapping(raw, "pair cell")
    _require_keys(cell, PAIR_REQUIRED, "pair cell")
    groups_raw = _require_mapping(cell["groups"], "groups")
    groups = {}
    for name in GROUP_NAMES:
        if name not in groups_raw:
            raise ReconstructionError(f"groups missing {name}")
        groups[name] = parse_group(groups_raw[name], f"groups.{name}")
    eligible = sum_groups(groups.values())
    if "eligible" in cell and cell["eligible"] is not None:
        declared = parse_group(cell["eligible"], "eligible")
        derived = derive_group(eligible)
        declared_derived = derive_group(declared)
        for key in ("n_events", "n_negatives", "n_unresolved"):
            if declared_derived[key] != derived[key]:
                raise ReconstructionError("eligible counts disagree with groups")
        for key in ("upb_events", "upb_negatives", "upb_unresolved"):
            if declared_derived[key] != derived[key]:
                raise ReconstructionError("eligible UPB disagrees with groups")
    gain, loss = scenario_coefficients(cell)
    parsed = {
        "launch": cell["launch"],
        "recipe": cell["recipe"],
        "policy_id": cell["policy_id"],
        "pair": cell["pair"],
        "scenario_id": cell["scenario_id"],
        "decision_month": cell.get("decision_month"),
        "calendar_year": cell.get("calendar_year"),
        "control": bool(cell.get("control", False)),
        "groups": groups,
        "eligible": eligible,
        "gain_per_upb": gain,
        "loss_per_upb": loss,
        "near_switch_n": int(cell.get("near_switch_n", 0) or 0),
        "far_switch_n": int(cell.get("far_switch_n", 0) or 0),
        "near_switch_upb": F(cell.get("near_switch_upb", "0") or "0"),
        "far_switch_upb": F(cell.get("far_switch_upb", "0") or "0"),
        "n_compared": int(cell.get("n_compared", 0) or 0),
        "abs_p_move_sum": F(cell.get("abs_p_move_sum", 0) or 0),
    }
    added = derive_group(groups["added"])
    dropped = derive_group(groups["dropped"])
    if "u_added_n" in cell and int(cell["u_added_n"]) != added["n_unresolved"]:
        raise ReconstructionError("u_added_n disagrees with groups.added")
    if "u_dropped_n" in cell and int(cell["u_dropped_n"]) != dropped["n_unresolved"]:
        raise ReconstructionError("u_dropped_n disagrees with groups.dropped")
    if "u_added_upb" in cell and F(cell["u_added_upb"]) != added["upb_unresolved"]:
        raise ReconstructionError("u_added_upb disagrees with groups.added")
    if "u_dropped_upb" in cell and F(cell["u_dropped_upb"]) != dropped["upb_unresolved"]:
        raise ReconstructionError("u_dropped_upb disagrees with groups.dropped")
    return parsed


def pool_identity(cell: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        cell["launch"],
        cell["recipe"],
        cell["policy_id"],
        cell["pair"],
        cell["scenario_id"],
    )


def pool_cells(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not cells:
        raise ReconstructionError("pool requires at least one cell")
    parsed = [parse_pair_cell(cell) for cell in cells]
    identity = pool_identity(parsed[0])
    gain = parsed[0]["gain_per_upb"]
    loss = parsed[0]["loss_per_upb"]
    for cell in parsed:
        if pool_identity(cell) != identity:
            raise ReconstructionError(
                "pooled cells must share launch, recipe, policy, pair and scenario"
            )
        if cell["control"]:
            raise ReconstructionError("control cells must not be pooled into maintenance")
        if cell["gain_per_upb"] != gain or cell["loss_per_upb"] != loss:
            raise ReconstructionError("pooled cells must share scenario coefficients")
    groups = {name: empty_group() for name in GROUP_NAMES}
    near_switch_n = 0
    far_switch_n = 0
    near_switch_upb = ZERO
    far_switch_upb = ZERO
    n_compared = 0
    abs_p_move_sum = ZERO
    for cell in parsed:
        for name in GROUP_NAMES:
            groups[name] = add_groups(groups[name], cell["groups"][name])
        near_switch_n += cell["near_switch_n"]
        far_switch_n += cell["far_switch_n"]
        near_switch_upb += cell["near_switch_upb"]
        far_switch_upb += cell["far_switch_upb"]
        n_compared += cell["n_compared"]
        abs_p_move_sum += cell["abs_p_move_sum"]
    first = parsed[0]
    return {
        "launch": first["launch"],
        "recipe": first["recipe"],
        "policy_id": first["policy_id"],
        "pair": first["pair"],
        "scenario_id": first["scenario_id"],
        "decision_month": None if len(parsed) > 1 else first["decision_month"],
        "calendar_year": None if len(parsed) > 1 else first["calendar_year"],
        "control": False,
        "groups": groups,
        "eligible": sum_groups(groups.values()),
        "gain_per_upb": gain,
        "loss_per_upb": loss,
        "near_switch_n": near_switch_n,
        "far_switch_n": far_switch_n,
        "near_switch_upb": near_switch_upb,
        "far_switch_upb": far_switch_upb,
        "n_compared": n_compared,
        "abs_p_move_sum": abs_p_move_sum,
        "n_cells": len(parsed),
    }


def arm_selected(groups: Mapping[str, Mapping[str, Any]], arm: str) -> dict[str, Any]:
    if arm == "A":
        return sum_groups((groups["both"], groups["dropped"]))
    if arm == "B":
        return sum_groups((groups["both"], groups["added"]))
    raise ReconstructionError(f"unknown arm {arm}")


def resolved_rate(selected: Mapping[str, Any], weight: str) -> Fraction | None:
    derived = derive_group(selected)
    if weight == "count":
        denom = derived["n_resolved"]
        numer = derived["n_events"]
    elif weight == "upb":
        denom = derived["upb_resolved"]
        numer = derived["upb_events"]
    else:
        raise ReconstructionError(f"unknown weight {weight}")
    if denom == 0:
        return None
    return F(numer) / F(denom)


def full_weight(selected: Mapping[str, Any], weight: str) -> Fraction:
    derived = derive_group(selected)
    if weight == "count":
        return F(derived["n_eligible"])
    if weight == "upb":
        return derived["upb_eligible"]
    raise ReconstructionError(f"unknown weight {weight}")


def event_weight(group: Mapping[str, Any], weight: str) -> Fraction:
    if weight == "count":
        return F(group["n_events"])
    return F(group["upb_events"])


def unresolved_weight(group: Mapping[str, Any], weight: str) -> Fraction:
    if weight == "count":
        return F(group["n_unresolved"])
    return F(group["upb_unresolved"])


def rate_reason(w_a: Fraction, w_b: Fraction, resolved_ok: bool) -> str | None:
    if w_a == 0 and w_b == 0:
        return "empty_portfolio"
    if w_a == 0 or w_b == 0:
        return "zero_selected_denominator"
    if not resolved_ok:
        return "zero_resolved_denominator"
    return None


def reconstruct_rate(
    groups: Mapping[str, Mapping[str, Any]], weight: str
) -> dict[str, Any]:
    selected_a = arm_selected(groups, "A")
    selected_b = arm_selected(groups, "B")
    w_a = full_weight(selected_a, weight)
    w_b = full_weight(selected_b, weight)
    resolved_a = resolved_rate(selected_a, weight)
    resolved_b = resolved_rate(selected_b, weight)
    resolved = None
    if resolved_a is not None and resolved_b is not None:
        resolved = resolved_a - resolved_b

    lower = None
    upper = None
    available = w_a > 0 and w_b > 0
    if available:
        # Known resolved contribution uses full denominators W, not resolved ones.
        known = event_weight(selected_a, weight) / w_a - event_weight(
            selected_b, weight
        ) / w_b
        min_u = ZERO
        max_u = ZERO
        contributions = {
            "both": (ONE / w_a) - (ONE / w_b),
            "added": ZERO - (ONE / w_b),
            "dropped": (ONE / w_a) - ZERO,
            "neither": ZERO,
        }
        for name, coeff in contributions.items():
            mass = unresolved_weight(groups[name], weight)
            if mass == 0 or coeff == 0:
                continue
            # y=0 contributes 0; y=1 contributes mass * (a_A/W_A - a_B/W_B).
            # The coefficient sign is constant inside a membership group.
            hi = mass * coeff
            lo = ZERO
            if hi < lo:
                lo, hi = hi, lo
            min_u += lo
            max_u += hi
        lower = known + min_u
        upper = known + max_u

    reason = rate_reason(w_a, w_b, resolved is not None)
    if weight == "count":
        w_a_out: Any = int(w_a)
        w_b_out: Any = int(w_b)
    else:
        w_a_out = json_number(w_a)
        w_b_out = json_number(w_b)
    return {
        "resolved": json_number(resolved),
        "lower": json_number(lower),
        "upper": json_number(upper),
        "available": available,
        "reason": reason,
        "W_a": w_a_out,
        "W_b": w_b_out,
        "interval_class": classify_interval(lower, upper),
        "_resolved": resolved,
        "_lower": lower,
        "_upper": upper,
        "_W_a": w_a,
        "_W_b": w_b,
    }


def payoff(
    upb_events: Fraction, upb_negatives: Fraction, gain: Fraction, loss: Fraction
) -> Fraction:
    return gain * upb_negatives - loss * upb_events


def bps(value: Fraction | None, denom: Fraction) -> Fraction | None:
    if value is None or denom == 0:
        return None
    return BPS_SCALE * value / denom


def reconstruct_value(
    groups: Mapping[str, Mapping[str, Any]],
    eligible: Mapping[str, Any],
    gain: Fraction,
    loss: Fraction,
    scenario_id: str,
) -> tuple[dict[str, Any], Fraction | None]:
    both = derive_group(groups["both"])
    added = derive_group(groups["added"])
    dropped = derive_group(groups["dropped"])
    eligible_d = derive_group(eligible)

    arm_a = payoff(
        both["upb_events"] + dropped["upb_events"],
        both["upb_negatives"] + dropped["upb_negatives"],
        gain,
        loss,
    )
    arm_b = payoff(
        both["upb_events"] + added["upb_events"],
        both["upb_negatives"] + added["upb_negatives"],
        gain,
        loss,
    )
    added_resolved = payoff(added["upb_events"], added["upb_negatives"], gain, loss)
    # foregone_resolved is arm A's resolved payoff on dropped loans.
    foregone_resolved = payoff(dropped["upb_events"], dropped["upb_negatives"], gain, loss)
    contrast_resolved = added_resolved - foregone_resolved

    u_added_upb = added["upb_unresolved"]
    u_dropped_upb = dropped["upb_unresolved"]
    # Unresolved added: v(0)=+G, v(1)=-L. Unresolved dropped: v(0)=-G, v(1)=+L.
    contrast_lower = contrast_resolved - loss * u_added_upb - gain * u_dropped_upb
    contrast_upper = contrast_resolved + gain * u_added_upb + loss * u_dropped_upb
    width = (gain + loss) * (u_added_upb + u_dropped_upb)

    resolved_support = eligible_d["n_resolved"] > 0
    if resolved_support:
        arm_a_out = arm_a
        arm_b_out = arm_b
        added_out = added_resolved
        foregone_out = foregone_resolved
        contrast_resolved_out = contrast_resolved
        bps_resolved = bps(contrast_resolved, eligible_d["upb_resolved"])
    else:
        arm_a_out = None
        arm_b_out = None
        added_out = None
        foregone_out = None
        contrast_resolved_out = None
        bps_resolved = None

    bps_lower = bps(contrast_lower, eligible_d["upb_eligible"])
    bps_upper = bps(contrast_upper, eligible_d["upb_eligible"])

    net_resolved_upb = added["upb_resolved"] - dropped["upb_resolved"]
    net_event_upb = added["upb_events"] - dropped["upb_events"]
    base_decomposition = None
    if scenario_id == "base" and resolved_support:
        base_decomposition = BASE_FACTOR * (
            BASE_HAIRCUT * net_resolved_upb - net_event_upb
        )

    value = {
        "arm_a_resolved": json_number(arm_a_out),
        "arm_b_resolved": json_number(arm_b_out),
        "added_resolved": json_number(added_out),
        "foregone_resolved": json_number(foregone_out),
        "contrast_resolved": json_number(contrast_resolved_out),
        "contrast_lower": json_number(contrast_lower),
        "contrast_upper": json_number(contrast_upper),
        "width": json_number(width),
        "bps_resolved": json_number(bps_resolved),
        "bps_lower": json_number(bps_lower),
        "bps_upper": json_number(bps_upper),
        "interval_class": classify_interval(contrast_lower, contrast_upper),
        "_contrast_resolved": contrast_resolved_out,
        "_contrast_lower": contrast_lower,
        "_contrast_upper": contrast_upper,
        "_width": width,
        "_base_decomposition": base_decomposition,
        "_net_resolved_upb": net_resolved_upb,
        "_net_event_upb": net_event_upb,
    }
    return value, base_decomposition


def reconstruct_h6(pooled: Mapping[str, Any]) -> dict[str, Any]:
    near_upb = F(pooled["near_switch_upb"])
    far_upb = F(pooled["far_switch_upb"])
    switched_upb = near_upb + far_upb
    share_near = None if switched_upb == 0 else near_upb / switched_upb
    n_compared = int(pooled["n_compared"])
    mean_abs_move = None if n_compared == 0 else F(pooled["abs_p_move_sum"]) / F(n_compared)
    return {
        "near_switch_n": int(pooled["near_switch_n"]),
        "far_switch_n": int(pooled["far_switch_n"]),
        "near_switch_upb": json_number(near_upb),
        "far_switch_upb": json_number(far_upb),
        "share_switched_upb_from_near": json_number(share_near),
        "n_compared": n_compared,
        "mean_abs_p_move": json_number(mean_abs_move),
    }


def public_rate(rate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "resolved": rate["resolved"],
        "lower": rate["lower"],
        "upper": rate["upper"],
        "available": rate["available"],
        "reason": rate["reason"],
        "W_a": rate["W_a"],
        "W_b": rate["W_b"],
        "interval_class": rate["interval_class"],
    }


def public_value(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "arm_a_resolved": value["arm_a_resolved"],
        "arm_b_resolved": value["arm_b_resolved"],
        "added_resolved": value["added_resolved"],
        "foregone_resolved": value["foregone_resolved"],
        "contrast_resolved": value["contrast_resolved"],
        "contrast_lower": value["contrast_lower"],
        "contrast_upper": value["contrast_upper"],
        "width": value["width"],
        "bps_resolved": value["bps_resolved"],
        "bps_lower": value["bps_lower"],
        "bps_upper": value["bps_upper"],
        "interval_class": value["interval_class"],
    }


def reconstruct_parsed(pooled: Mapping[str, Any]) -> dict[str, Any]:
    groups = pooled["groups"]
    eligible = pooled["eligible"]
    added = derive_group(groups["added"])
    dropped = derive_group(groups["dropped"])
    selected_a = derive_group(arm_selected(groups, "A"))
    selected_b = derive_group(arm_selected(groups, "B"))
    skipped_a = derive_group(sum_groups((groups["added"], groups["neither"])))
    skipped_b = derive_group(sum_groups((groups["dropped"], groups["neither"])))
    eligible_d = derive_group(eligible)

    mean_added = (
        None if added["n_eligible"] == 0 else added["upb_eligible"] / F(added["n_eligible"])
    )
    mean_dropped = (
        None
        if dropped["n_eligible"] == 0
        else dropped["upb_eligible"] / F(dropped["n_eligible"])
    )

    value, base_decomposition = reconstruct_value(
        groups,
        eligible,
        F(pooled["gain_per_upb"]),
        F(pooled["loss_per_upb"]),
        str(pooled["scenario_id"]),
    )
    rate_count = reconstruct_rate(groups, "count")
    rate_upb = reconstruct_rate(groups, "upb")

    return {
        "launch": pooled["launch"],
        "recipe": pooled["recipe"],
        "policy_id": pooled["policy_id"],
        "pair": pooled["pair"],
        "scenario_id": pooled["scenario_id"],
        "groups": {name: group_to_json(groups[name]) for name in GROUP_NAMES},
        "eligible": group_to_json(eligible),
        "selected_a": group_to_json(selected_a),
        "selected_b": group_to_json(selected_b),
        "skipped_a": group_to_json(skipped_a),
        "skipped_b": group_to_json(skipped_b),
        "gross_switches": added["n_eligible"] + dropped["n_eligible"],
        "net_count_change": added["n_eligible"] - dropped["n_eligible"],
        "added_upb": json_number(added["upb_eligible"]),
        "dropped_upb": json_number(dropped["upb_eligible"]),
        "net_upb_change": json_number(added["upb_eligible"] - dropped["upb_eligible"]),
        "mean_added_upb": json_number(mean_added),
        "mean_dropped_upb": json_number(mean_dropped),
        "n_eligible": eligible_d["n_eligible"],
        "value_b_minus_a": public_value(value),
        "rate_count_a_minus_b": public_rate(rate_count),
        "rate_upb_a_minus_b": public_rate(rate_upb),
        "base_decomposition": json_number(base_decomposition),
        "h6": reconstruct_h6(pooled),
        "_value": value,
        "_rate_count": rate_count,
        "_rate_upb": rate_upb,
    }


def reconstruct_cell(cell: Mapping[str, Any]) -> dict[str, Any]:
    return reconstruct_parsed(pool_cells([cell]))


def reconstruct_pool(
    pool: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if isinstance(pool, Mapping) and "cells" in pool:
        cells = pool["cells"]
    elif isinstance(pool, Sequence) and not isinstance(pool, (str, bytes)):
        cells = pool
    else:
        raise ReconstructionError("pool input must be a cell list or {cells: [...]}")
    return reconstruct_parsed(pool_cells(cells))


def reconstruct(payload: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if isinstance(payload, Mapping) and "groups" in payload and "cells" not in payload:
        return reconstruct_cell(payload)
    return reconstruct_pool(payload)


def public_result(result: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if not str(key).startswith("_")}


def expand_count_loans(groups: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expand unresolved counts into unit loans for 2^u enumeration."""
    membership = {
        "both": (1, 1),
        "added": (0, 1),
        "dropped": (1, 0),
        "neither": (0, 0),
    }
    loans: list[dict[str, Any]] = []
    for name, (a_a, a_b) in membership.items():
        group = groups[name]
        for _ in range(int(group["n_events"])):
            loans.append(
                {
                    "a_A": a_a,
                    "a_B": a_b,
                    "state": "E",
                    "y": 1,
                    "upb": None,
                    "group": name,
                }
            )
        for _ in range(int(group["n_negatives"])):
            loans.append(
                {
                    "a_A": a_a,
                    "a_B": a_b,
                    "state": "N",
                    "y": 0,
                    "upb": None,
                    "group": name,
                }
            )
        for _ in range(int(group["n_unresolved"])):
            loans.append(
                {
                    "a_A": a_a,
                    "a_B": a_b,
                    "state": "U",
                    "y": None,
                    "upb": None,
                    "group": name,
                }
            )
    return loans


def expand_upb_loans(
    groups: Mapping[str, Mapping[str, Any]],
    unresolved_upb: Mapping[str, Sequence[Any]] | None = None,
) -> list[dict[str, Any]]:
    """Expand resolved UPB as group totals and unresolved UPB as listed loans.

    Reconstruction itself never needs the split. Enumeration uses one loan when
    n_unresolved is 1, otherwise equal splits unless explicit parts are given.
    Equal splits preserve group totals and the constant within-group coefficient.
    """
    membership = {
        "both": (1, 1),
        "added": (0, 1),
        "dropped": (1, 0),
        "neither": (0, 0),
    }
    loans: list[dict[str, Any]] = []
    for name, (a_a, a_b) in membership.items():
        group = derive_group(groups[name])
        if group["n_events"]:
            loans.append(
                {
                    "a_A": a_a,
                    "a_B": a_b,
                    "state": "E",
                    "y": 1,
                    "upb": group["upb_events"],
                    "group": name,
                }
            )
        if group["n_negatives"]:
            loans.append(
                {
                    "a_A": a_a,
                    "a_B": a_b,
                    "state": "N",
                    "y": 0,
                    "upb": group["upb_negatives"],
                    "group": name,
                }
            )
        n_u = group["n_unresolved"]
        if n_u == 0:
            continue
        if unresolved_upb and name in unresolved_upb:
            parts = [F(x) for x in unresolved_upb[name]]
            if len(parts) != n_u:
                raise ReconstructionError(f"unresolved UPB parts disagree for {name}")
            if sum(parts, ZERO) != group["upb_unresolved"]:
                raise ReconstructionError(f"unresolved UPB parts do not sum for {name}")
        elif n_u == 1:
            parts = [group["upb_unresolved"]]
        else:
            share = group["upb_unresolved"] / F(n_u)
            parts = [share] * n_u
            parts[-1] = group["upb_unresolved"] - share * F(n_u - 1)
        for upb in parts:
            loans.append(
                {
                    "a_A": a_a,
                    "a_B": a_b,
                    "state": "U",
                    "y": None,
                    "upb": upb,
                    "group": name,
                }
            )
    return loans


def _loan_weight(loan: Mapping[str, Any], weight: str) -> Fraction:
    if weight == "count":
        return ONE
    return F(loan["upb"])


def enumerate_rate_extrema(
    loans: Sequence[Mapping[str, Any]], weight: str
) -> dict[str, Any]:
    unresolved_idx = [i for i, loan in enumerate(loans) if loan["state"] == "U"]
    u = len(unresolved_idx)
    w_a = ZERO
    w_b = ZERO
    for loan in loans:
        mass = _loan_weight(loan, weight)
        w_a += F(loan["a_A"]) * mass
        w_b += F(loan["a_B"]) * mass
    if w_a == 0 or w_b == 0:
        return {
            "u": u,
            "n_completions": 0,
            "lower": None,
            "upper": None,
            "uniform_zero": None,
            "uniform_one": None,
            "W_a": w_a,
            "W_b": w_b,
        }

    def contrast_for(assignment: Sequence[int]) -> Fraction:
        events_a = ZERO
        events_b = ZERO
        assignment_map = {idx: bit for idx, bit in zip(unresolved_idx, assignment)}
        for i, loan in enumerate(loans):
            y = assignment_map[i] if loan["state"] == "U" else int(loan["y"])
            if y != 1:
                continue
            mass = _loan_weight(loan, weight)
            events_a += F(loan["a_A"]) * mass
            events_b += F(loan["a_B"]) * mass
        return events_a / w_a - events_b / w_b

    completions = list(product((0, 1), repeat=u)) if u else [()]
    values = [contrast_for(bits) for bits in completions]
    uniform_zero = contrast_for(tuple(0 for _ in range(u)))
    uniform_one = contrast_for(tuple(1 for _ in range(u)))
    return {
        "u": u,
        "n_completions": len(completions),
        "lower": min(values) if values else None,
        "upper": max(values) if values else None,
        "uniform_zero": uniform_zero,
        "uniform_one": uniform_one,
        "W_a": w_a,
        "W_b": w_b,
        "values": values,
    }


def enumerate_value_extrema(
    loans: Sequence[Mapping[str, Any]], gain_per_upb: Fraction, loss_per_upb: Fraction
) -> dict[str, Any]:
    unresolved_idx = [i for i, loan in enumerate(loans) if loan["state"] == "U"]
    u = len(unresolved_idx)

    def payoff_loan(loan: Mapping[str, Any], y: int) -> Fraction:
        upb = F(loan["upb"])
        gain = gain_per_upb * upb
        loss = loss_per_upb * upb
        return (F(loan["a_B"]) - F(loan["a_A"])) * (gain - F(y) * (gain + loss))

    resolved_sum = ZERO
    for loan in loans:
        if loan["state"] == "U":
            continue
        resolved_sum += payoff_loan(loan, int(loan["y"]))

    def contrast_for(assignment: Sequence[int]) -> Fraction:
        total = resolved_sum
        for idx, bit in zip(unresolved_idx, assignment):
            total += payoff_loan(loans[idx], bit)
        return total

    completions = list(product((0, 1), repeat=u)) if u else [()]
    values = [contrast_for(bits) for bits in completions]
    uniform_zero = contrast_for(tuple(0 for _ in range(u)))
    uniform_one = contrast_for(tuple(1 for _ in range(u)))
    width = ZERO
    for loan in loans:
        if loan["state"] != "U":
            continue
        upb = F(loan["upb"])
        width += abs(F(loan["a_B"]) - F(loan["a_A"])) * (gain_per_upb + loss_per_upb) * upb
    return {
        "u": u,
        "n_completions": len(completions),
        "lower": min(values) if values else None,
        "upper": max(values) if values else None,
        "uniform_zero": uniform_zero,
        "uniform_one": uniform_one,
        "width": width,
        "resolved": resolved_sum,
        "values": values,
    }


def monthly_rate_endpoints(
    cells: Sequence[Mapping[str, Any]], weight: str
) -> list[dict[str, Any]]:
    endpoints = []
    for cell in cells:
        parsed = parse_pair_cell(cell)
        rate = reconstruct_rate(parsed["groups"], weight)
        endpoints.append(public_rate(rate))
    return endpoints


def average_defined(values: Sequence[Fraction | None]) -> Fraction | None:
    present = [value for value in values if value is not None]
    if not present or len(present) != len(values):
        return None
    return sum(present, ZERO) / F(len(present))
