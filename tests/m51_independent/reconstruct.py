"""Reconstruct pooled endpoints and H6 from aggregate cells alone.

A missing required group fails. A missing group is never inferred to be zero.
Reconstruction must not reread labels.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Mapping, Sequence

OUTCOMES = ("E", "N", "U")
MEMBERSHIP = ("both", "added", "dropped", "neither")
BANDS = ("far_below", "near_below", "near_at_or_above", "far_above")
NEAR_BANDS = ("near_below", "near_at_or_above")
FAR_BANDS = ("far_below", "far_above")
SWITCH_JOINT = ("added", "dropped")

PREDICTIVE_REQUIRED = (
    "n_eligible",
    "n_resolved",
    "n_unresolved",
    "n_event",
    "n_negative",
    "upb_eligible",
    "upb_resolved",
    "upb_unresolved",
    "upb_event",
    "upb_negative",
    "loss_sum_A_resolved",
    "loss_sum_B_resolved",
    "loss_sum_U_min",
    "loss_sum_U_max",
    "logit_abs_diff_sum_U",
)

DECISION_SCALAR_REQUIRED = (
    "selected_count_A",
    "selected_count_B",
    "skipped_count_A",
    "skipped_count_B",
    "selected_upb_A",
    "selected_upb_B",
    "skipped_upb_A",
    "skipped_upb_B",
    "resolved_selected_count_A",
    "resolved_selected_count_B",
    "full_selected_count_A",
    "full_selected_count_B",
    "resolved_selected_upb_A",
    "resolved_selected_upb_B",
    "full_selected_upb_A",
    "full_selected_upb_B",
    "resolved_event_count_A",
    "resolved_event_count_B",
    "resolved_event_upb_A",
    "resolved_event_upb_B",
    "resolved_value_A",
    "resolved_value_B",
    "value_U_min",
    "value_U_max",
    "rate_count_U_min",
    "rate_count_U_max",
    "rate_upb_U_min",
    "rate_upb_U_max",
    "eligible_upb_resolved",
    "eligible_upb_full",
)

H6_WEIGHT_FIELDS = (
    "w_count",
    "w_upb",
    "sum_w_pA",
    "sum_w_pB",
    "sum_w_abs_p_diff",
    "sum_w_upb_pA",
    "sum_w_upb_pB",
    "sum_w_upb_abs_p_diff",
)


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


def _money(value: Any) -> Decimal:
    """UPB must be exact decimal text or Decimal. Value sums may be numeric strings."""
    if isinstance(value, float):
        raise ReconstructionError("float balances are rejected in reconstruction")
    return Decimal(str(value))


def _num(value: Any) -> float:
    return float(value)


def reconstruct_predictive(
    cells: Sequence[Mapping[str, Any]],
    prejoin: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not cells:
        raise ReconstructionError("no predictive cells")
    totals = {key: 0 for key in PREDICTIVE_REQUIRED if not key.startswith("upb_")}
    upb_keys = [key for key in PREDICTIVE_REQUIRED if key.startswith("upb_")]
    upb_totals = {key: Decimal("0") for key in upb_keys}
    loss_keys = (
        "loss_sum_A_resolved",
        "loss_sum_B_resolved",
        "loss_sum_U_min",
        "loss_sum_U_max",
        "logit_abs_diff_sum_U",
    )
    loss_totals = {key: 0.0 for key in loss_keys}
    for i, cell in enumerate(cells):
        ctx = f"predictive cell {i}"
        for key in PREDICTIVE_REQUIRED:
            _require(cell, key, ctx)
        for key in ("n_eligible", "n_resolved", "n_unresolved", "n_event", "n_negative"):
            totals[key] += int(cell[key])
        for key in upb_keys:
            upb_totals[key] += _dec(cell[key])
        for key in loss_keys:
            loss_totals[key] += _num(cell[key])
        if int(cell["n_resolved"]) + int(cell["n_unresolved"]) != int(cell["n_eligible"]):
            raise ReconstructionError(f"{ctx}: D != O + U")
        if int(cell["n_event"]) + int(cell["n_negative"]) != int(cell["n_resolved"]):
            raise ReconstructionError(f"{ctx}: O != E + N")
    n_resolved = totals["n_resolved"]
    n_eligible = totals["n_eligible"]
    resolved_contrast = None
    if n_resolved > 0:
        resolved_contrast = (
            loss_totals["loss_sum_A_resolved"] - loss_totals["loss_sum_B_resolved"]
        ) / n_resolved
    full_min = None
    full_max = None
    width = None
    if n_eligible > 0:
        resolved_diff = loss_totals["loss_sum_A_resolved"] - loss_totals["loss_sum_B_resolved"]
        full_min = (resolved_diff + loss_totals["loss_sum_U_min"]) / n_eligible
        full_max = (resolved_diff + loss_totals["loss_sum_U_max"]) / n_eligible
        width = loss_totals["logit_abs_diff_sum_U"] / n_eligible
    result = {
        "n_eligible": n_eligible,
        "n_resolved": n_resolved,
        "n_unresolved": totals["n_unresolved"],
        "n_event": totals["n_event"],
        "n_negative": totals["n_negative"],
        "upb_eligible": str(upb_totals["upb_eligible"]),
        "upb_resolved": str(upb_totals["upb_resolved"]),
        "upb_unresolved": str(upb_totals["upb_unresolved"]),
        "upb_event": str(upb_totals["upb_event"]),
        "upb_negative": str(upb_totals["upb_negative"]),
        **{key: loss_totals[key] for key in loss_keys},
        "resolved_loss_contrast": resolved_contrast,
        "full_loss_min": full_min,
        "full_loss_max": full_max,
        "loss_width": width,
    }
    if prejoin is not None:
        if "n_eligible" not in prejoin or "upb_eligible" not in prejoin:
            raise ReconstructionError("pre-join totals missing eligible keys or UPB")
        if int(prejoin["n_eligible"]) != n_eligible:
            raise ReconstructionError("reconstructed eligible count mismatches pre-join")
        if _dec(prejoin["upb_eligible"]) != upb_totals["upb_eligible"]:
            raise ReconstructionError("reconstructed eligible UPB mismatches pre-join")
        result["prejoin_match"] = True
    return result


def _require_membership(cell: Mapping[str, Any], ctx: str) -> dict[str, Any]:
    groups = _require(cell, "groups", ctx)
    out = {}
    for name in MEMBERSHIP:
        if name not in groups:
            raise ReconstructionError(f"missing membership group {name!r} in {ctx}")
        group = groups[name]
        parsed = {}
        for outcome in OUTCOMES:
            count_key = f"n_{outcome}"
            upb_key = f"upb_{outcome}"
            if count_key not in group:
                raise ReconstructionError(
                    f"missing {outcome} count for group {name!r} in {ctx}"
                )
            if upb_key not in group:
                raise ReconstructionError(
                    f"missing {outcome} UPB for group {name!r} in {ctx}"
                )
            parsed[count_key] = int(group[count_key])
            parsed[upb_key] = _dec(group[upb_key])
        if "n_collision_U" not in group or "upb_collision_U" not in group:
            raise ReconstructionError(f"missing collision fields for group {name!r} in {ctx}")
        parsed["n_collision_U"] = int(group["n_collision_U"])
        parsed["upb_collision_U"] = _dec(group["upb_collision_U"])
        out[name] = parsed
    return out


def _require_joint_selection(cell: Mapping[str, Any], ctx: str) -> dict[str, Any]:
    joint = _require(cell, "joint_selection_outcome", ctx)
    out = {}
    for arm in ("A", "B"):
        if arm not in joint:
            raise ReconstructionError(f"missing joint selection arm {arm} in {ctx}")
        out[arm] = {}
        for side in ("selected", "skipped"):
            if side not in joint[arm]:
                raise ReconstructionError(f"missing {arm} {side} in {ctx}")
            out[arm][side] = {}
            for outcome in OUTCOMES:
                if outcome not in joint[arm][side]:
                    raise ReconstructionError(
                        f"missing {arm} {side} outcome {outcome} in {ctx}"
                    )
                rec = joint[arm][side][outcome]
                if "n" not in rec or "upb" not in rec:
                    raise ReconstructionError(
                        f"missing n/upb for {arm} {side} {outcome} in {ctx}"
                    )
                out[arm][side][outcome] = {"n": int(rec["n"]), "upb": _dec(rec["upb"])}
    return out


def reconstruct_decision(
    cells: Sequence[Mapping[str, Any]],
    prejoin: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not cells:
        raise ReconstructionError("no decision cells")
    rate_fields = [key for key in DECISION_SCALAR_REQUIRED if key.startswith("rate_")]
    count_fields = [
        key
        for key in DECISION_SCALAR_REQUIRED
        if key not in rate_fields and "upb" not in key and "value" not in key
    ]
    upb_fields = [
        key
        for key in DECISION_SCALAR_REQUIRED
        if key not in rate_fields and ("upb" in key or "value" in key)
    ]
    counts = {key: 0 for key in count_fields}
    upbs = {key: Decimal("0") for key in upb_fields}
    rates = {key: 0.0 for key in rate_fields}
    pooled_groups = {
        name: {
            **{f"n_{o}": 0 for o in OUTCOMES},
            **{f"upb_{o}": Decimal("0") for o in OUTCOMES},
            "n_collision_U": 0,
            "upb_collision_U": Decimal("0"),
        }
        for name in MEMBERSHIP
    }
    pooled_joint = {
        arm: {
            side: {o: {"n": 0, "upb": Decimal("0")} for o in OUTCOMES}
            for side in ("selected", "skipped")
        }
        for arm in ("A", "B")
    }
    for i, cell in enumerate(cells):
        ctx = f"decision cell {i}"
        for key in DECISION_SCALAR_REQUIRED:
            _require(cell, key, ctx)
        groups = _require_membership(cell, ctx)
        joint = _require_joint_selection(cell, ctx)
        for key in count_fields:
            counts[key] += int(cell[key])
        for key in upb_fields:
            upbs[key] += _dec(cell[key])
        for key in rate_fields:
            rates[key] += _num(cell[key])
        for name in MEMBERSHIP:
            for o in OUTCOMES:
                pooled_groups[name][f"n_{o}"] += groups[name][f"n_{o}"]
                pooled_groups[name][f"upb_{o}"] += groups[name][f"upb_{o}"]
            pooled_groups[name]["n_collision_U"] += groups[name]["n_collision_U"]
            pooled_groups[name]["upb_collision_U"] += groups[name]["upb_collision_U"]
        for arm in ("A", "B"):
            for side in ("selected", "skipped"):
                for o in OUTCOMES:
                    pooled_joint[arm][side][o]["n"] += joint[arm][side][o]["n"]
                    pooled_joint[arm][side][o]["upb"] += joint[arm][side][o]["upb"]

    def resolved_rate(arm: str, weighted: bool) -> float | None:
        if weighted:
            den = upbs[f"resolved_selected_upb_{arm}"]
            num = upbs[f"resolved_event_upb_{arm}"]
            if den == 0:
                return None
            return float(num / den)
        den = counts[f"resolved_selected_count_{arm}"]
        num = counts[f"resolved_event_count_{arm}"]
        if den == 0:
            return None
        return num / den

    rc_a = resolved_rate("A", False)
    rc_b = resolved_rate("B", False)
    ru_a = resolved_rate("A", True)
    ru_b = resolved_rate("B", True)
    resolved_count_contrast = None if rc_a is None or rc_b is None else rc_a - rc_b
    resolved_upb_contrast = None if ru_a is None or ru_b is None else ru_a - ru_b

    # Pool primitive groups first. Full selected denominators include unresolved
    # selections. Full rate contrast is linear in shared U completions, so pooled
    # extrema are recomputed from pooled group U totals and pooled denominators.
    # Monthly rate endpoints are not added.
    full_den_a_n = (
        pooled_groups["both"]["n_E"]
        + pooled_groups["both"]["n_N"]
        + pooled_groups["both"]["n_U"]
        + pooled_groups["dropped"]["n_E"]
        + pooled_groups["dropped"]["n_N"]
        + pooled_groups["dropped"]["n_U"]
    )
    full_den_b_n = (
        pooled_groups["both"]["n_E"]
        + pooled_groups["both"]["n_N"]
        + pooled_groups["both"]["n_U"]
        + pooled_groups["added"]["n_E"]
        + pooled_groups["added"]["n_N"]
        + pooled_groups["added"]["n_U"]
    )
    full_den_a_upb = (
        pooled_groups["both"]["upb_E"]
        + pooled_groups["both"]["upb_N"]
        + pooled_groups["both"]["upb_U"]
        + pooled_groups["dropped"]["upb_E"]
        + pooled_groups["dropped"]["upb_N"]
        + pooled_groups["dropped"]["upb_U"]
    )
    full_den_b_upb = (
        pooled_groups["both"]["upb_E"]
        + pooled_groups["both"]["upb_N"]
        + pooled_groups["both"]["upb_U"]
        + pooled_groups["added"]["upb_E"]
        + pooled_groups["added"]["upb_N"]
        + pooled_groups["added"]["upb_U"]
    )
    res_ev_a_n = pooled_groups["both"]["n_E"] + pooled_groups["dropped"]["n_E"]
    res_ev_b_n = pooled_groups["both"]["n_E"] + pooled_groups["added"]["n_E"]
    res_ev_a_upb = pooled_groups["both"]["upb_E"] + pooled_groups["dropped"]["upb_E"]
    res_ev_b_upb = pooled_groups["both"]["upb_E"] + pooled_groups["added"]["upb_E"]

    def _u_extrema(den_a: float, den_b: float, weighted: bool) -> tuple[float, float]:
        u_min = 0.0
        u_max = 0.0
        for name, a_sel, b_sel in (
            ("both", True, True),
            ("added", False, True),
            ("dropped", True, False),
            ("neither", False, False),
        ):
            mass = (
                float(pooled_groups[name]["upb_U"])
                if weighted
                else float(pooled_groups[name]["n_U"])
            )
            ca = (mass / den_a) if a_sel and den_a else 0.0
            cb = (mass / den_b) if b_sel and den_b else 0.0
            # mass already totals the group; coefficient uses unit 1 for counts via mass/den
            # For counts, ca uses n_U/den which equals summing 1/den over U loans.
            contrib_if_all_event = ca - cb
            u_min += min(0.0, contrib_if_all_event)
            u_max += max(0.0, contrib_if_all_event)
        return u_min, u_max

    full_count_min = None
    full_count_max = None
    full_upb_min = None
    full_upb_max = None
    if full_den_a_n > 0 and full_den_b_n > 0:
        base = res_ev_a_n / full_den_a_n - res_ev_b_n / full_den_b_n
        u_min, u_max = _u_extrema(float(full_den_a_n), float(full_den_b_n), False)
        full_count_min = base + u_min
        full_count_max = base + u_max
    if full_den_a_upb > 0 and full_den_b_upb > 0:
        base = float(res_ev_a_upb / full_den_a_upb) - float(res_ev_b_upb / full_den_b_upb)
        u_min, u_max = _u_extrema(float(full_den_a_upb), float(full_den_b_upb), True)
        full_upb_min = base + u_min
        full_upb_max = base + u_max

    resolved_value_contrast = upbs["resolved_value_B"] - upbs["resolved_value_A"]
    # Value U extrema are additive; recompute from pooled groups at base payoffs
    # only as a consistency path. Stored monthly value_U extrema remain the
    # scenario-specific primitive and are summed.
    full_value_min = resolved_value_contrast + upbs["value_U_min"]
    full_value_max = resolved_value_contrast + upbs["value_U_max"]

    n_eligible = 0
    for name in MEMBERSHIP:
        n_eligible += sum(pooled_groups[name][f"n_{o}"] for o in OUTCOMES)
    upb_eligible = sum(
        (pooled_groups[name][f"upb_{o}"] for name in MEMBERSHIP for o in OUTCOMES),
        Decimal("0"),
    )

    switches = {
        "added": {
            "n": sum(pooled_groups["added"][f"n_{o}"] for o in OUTCOMES),
            "upb": str(sum((pooled_groups["added"][f"upb_{o}"] for o in OUTCOMES), Decimal("0"))),
        },
        "dropped": {
            "n": sum(pooled_groups["dropped"][f"n_{o}"] for o in OUTCOMES),
            "upb": str(
                sum((pooled_groups["dropped"][f"upb_{o}"] for o in OUTCOMES), Decimal("0"))
            ),
        },
    }

    result = {
        **counts,
        **{key: str(upbs[key]) for key in upb_fields},
        **rates,
        "groups": {
            name: {
                **{f"n_{o}": pooled_groups[name][f"n_{o}"] for o in OUTCOMES},
                **{f"upb_{o}": str(pooled_groups[name][f"upb_{o}"]) for o in OUTCOMES},
                "n_collision_U": pooled_groups[name]["n_collision_U"],
                "upb_collision_U": str(pooled_groups[name]["upb_collision_U"]),
            }
            for name in MEMBERSHIP
        },
        "joint_selection_outcome": {
            arm: {
                side: {
                    o: {
                        "n": pooled_joint[arm][side][o]["n"],
                        "upb": str(pooled_joint[arm][side][o]["upb"]),
                    }
                    for o in OUTCOMES
                }
                for side in ("selected", "skipped")
            }
            for arm in ("A", "B")
        },
        "resolved_rate_count_A": rc_a,
        "resolved_rate_count_B": rc_b,
        "resolved_rate_count_contrast": resolved_count_contrast,
        "resolved_rate_upb_A": ru_a,
        "resolved_rate_upb_B": ru_b,
        "resolved_rate_upb_contrast": resolved_upb_contrast,
        "full_rate_count_min": full_count_min,
        "full_rate_count_max": full_count_max,
        "full_rate_upb_min": full_upb_min,
        "full_rate_upb_max": full_upb_max,
        "resolved_value_contrast_B_minus_A": str(resolved_value_contrast),
        "full_value_min": str(full_value_min),
        "full_value_max": str(full_value_max),
        "n_eligible": n_eligible,
        "upb_eligible": str(upb_eligible),
        "switches": switches,
        "quota_fc_switches_zero": switches["added"]["n"] == 0 and switches["dropped"]["n"] == 0,
    }
    if prejoin is not None:
        for key in ("n_eligible", "upb_eligible", "selected_count_A", "selected_count_B"):
            if key not in prejoin:
                raise ReconstructionError(f"pre-join missing {key}")
        if int(prejoin["n_eligible"]) != n_eligible:
            raise ReconstructionError("decision eligible count mismatches pre-join")
        if _dec(prejoin["upb_eligible"]) != upb_eligible:
            raise ReconstructionError("decision eligible UPB mismatches pre-join")
        if int(prejoin["selected_count_A"]) != counts["selected_count_A"]:
            raise ReconstructionError("selected_count_A mismatches pre-join")
        if int(prejoin["selected_count_B"]) != counts["selected_count_B"]:
            raise ReconstructionError("selected_count_B mismatches pre-join")
        result["prejoin_match"] = True
    return result


def _h6_side_fields(rec: Mapping[str, Any], ctx: str) -> dict[str, Any]:
    out = {}
    for field in H6_WEIGHT_FIELDS:
        if field not in rec:
            raise ReconstructionError(f"missing H6 field {field} in {ctx}")
        if field in ("w_count",):
            out[field] = int(rec[field])
        elif field == "w_upb":
            out[field] = _dec(rec[field])
        else:
            out[field] = _num(rec[field]) if "upb" not in field else _num(rec[field])
            if field.startswith("sum_w_upb"):
                out[field] = _dec(rec[field])
            else:
                out[field] = _num(rec[field])
    return out


def reconstruct_h6(
    cells: Sequence[Mapping[str, Any]],
    prejoin: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not cells:
        raise ReconstructionError("no H6 cells")
    months = {}
    for i, cell in enumerate(cells):
        ctx = f"H6 cell {i}"
        for key in (
            "launch",
            "recipe",
            "pair",
            "policy",
            "decision_month",
            "bands",
        ):
            _require(cell, key, ctx)
        bands = cell["bands"]
        month_key = (
            str(cell["launch"]),
            str(cell["recipe"]),
            tuple(cell["pair"]) if not isinstance(cell["pair"], str) else cell["pair"],
            str(cell["policy"]),
            str(cell["decision_month"]),
        )
        parsed_bands = {}
        for band in BANDS:
            if band not in bands:
                raise ReconstructionError(f"missing H6 band {band!r} in {ctx}")
            parsed_bands[band] = {}
            for joint in MEMBERSHIP:
                if joint not in bands[band]:
                    raise ReconstructionError(
                        f"missing H6 joint decision {joint!r} in band {band} {ctx}"
                    )
                rec = bands[band][joint]
                if "by_outcome" not in rec:
                    raise ReconstructionError(
                        f"missing by_outcome for {band}/{joint} in {ctx}"
                    )
                side = _h6_side_fields(rec, f"{ctx} {band}/{joint}")
                by_outcome = {}
                acc = {
                    "w_count": 0,
                    "w_upb": Decimal("0"),
                    "sum_w_pA": 0.0,
                    "sum_w_pB": 0.0,
                    "sum_w_abs_p_diff": 0.0,
                    "sum_w_upb_pA": Decimal("0"),
                    "sum_w_upb_pB": Decimal("0"),
                    "sum_w_upb_abs_p_diff": Decimal("0"),
                }
                for outcome in OUTCOMES:
                    if outcome not in rec["by_outcome"]:
                        raise ReconstructionError(
                            f"missing {outcome} side for {band}/{joint} in {ctx}"
                        )
                    part = _h6_side_fields(
                        rec["by_outcome"][outcome], f"{ctx} {band}/{joint}/{outcome}"
                    )
                    by_outcome[outcome] = part
                    acc["w_count"] += part["w_count"]
                    acc["w_upb"] += part["w_upb"]
                    acc["sum_w_pA"] += part["sum_w_pA"]
                    acc["sum_w_pB"] += part["sum_w_pB"]
                    acc["sum_w_abs_p_diff"] += part["sum_w_abs_p_diff"]
                    acc["sum_w_upb_pA"] += part["sum_w_upb_pA"]
                    acc["sum_w_upb_pB"] += part["sum_w_upb_pB"]
                    acc["sum_w_upb_abs_p_diff"] += part["sum_w_upb_abs_p_diff"]
                if acc["w_count"] != side["w_count"]:
                    raise ReconstructionError(
                        f"altered count sum at {band}/{joint} in {ctx}"
                    )
                if acc["w_upb"] != side["w_upb"]:
                    raise ReconstructionError(f"altered UPB sum at {band}/{joint} in {ctx}")
                if abs(acc["sum_w_pA"] - side["sum_w_pA"]) > 1e-12:
                    raise ReconstructionError(f"altered pA sum at {band}/{joint} in {ctx}")
                if abs(acc["sum_w_pB"] - side["sum_w_pB"]) > 1e-12:
                    raise ReconstructionError(f"altered pB sum at {band}/{joint} in {ctx}")
                if abs(acc["sum_w_abs_p_diff"] - side["sum_w_abs_p_diff"]) > 1e-12:
                    raise ReconstructionError(
                        f"altered abs movement at {band}/{joint} in {ctx}"
                    )
                if acc["sum_w_upb_pA"] != side["sum_w_upb_pA"]:
                    raise ReconstructionError(
                        f"altered UPB pA sum at {band}/{joint} in {ctx}"
                    )
                if acc["sum_w_upb_pB"] != side["sum_w_upb_pB"]:
                    raise ReconstructionError(
                        f"altered UPB pB sum at {band}/{joint} in {ctx}"
                    )
                if acc["sum_w_upb_abs_p_diff"] != side["sum_w_upb_abs_p_diff"]:
                    raise ReconstructionError(
                        f"altered UPB abs movement at {band}/{joint} in {ctx}"
                    )
                parsed_bands[band][joint] = {"total": side, "by_outcome": by_outcome}
        months[month_key] = parsed_bands

    pooled = {
        band: {
            joint: {
                "total": {
                    "w_count": 0,
                    "w_upb": Decimal("0"),
                    "sum_w_pA": 0.0,
                    "sum_w_pB": 0.0,
                    "sum_w_abs_p_diff": 0.0,
                    "sum_w_upb_pA": Decimal("0"),
                    "sum_w_upb_pB": Decimal("0"),
                    "sum_w_upb_abs_p_diff": Decimal("0"),
                },
                "by_outcome": {
                    o: {
                        "w_count": 0,
                        "w_upb": Decimal("0"),
                        "sum_w_pA": 0.0,
                        "sum_w_pB": 0.0,
                        "sum_w_abs_p_diff": 0.0,
                        "sum_w_upb_pA": Decimal("0"),
                        "sum_w_upb_pB": Decimal("0"),
                        "sum_w_upb_abs_p_diff": Decimal("0"),
                    }
                    for o in OUTCOMES
                },
            }
            for joint in MEMBERSHIP
        }
        for band in BANDS
    }
    for parsed_bands in months.values():
        for band in BANDS:
            for joint in MEMBERSHIP:
                src = parsed_bands[band][joint]
                dst = pooled[band][joint]
                for field in (
                    "w_count",
                    "sum_w_pA",
                    "sum_w_pB",
                    "sum_w_abs_p_diff",
                ):
                    dst["total"][field] += src["total"][field]
                dst["total"]["w_upb"] += src["total"]["w_upb"]
                dst["total"]["sum_w_upb_pA"] += src["total"]["sum_w_upb_pA"]
                dst["total"]["sum_w_upb_pB"] += src["total"]["sum_w_upb_pB"]
                dst["total"]["sum_w_upb_abs_p_diff"] += src["total"]["sum_w_upb_abs_p_diff"]
                for o in OUTCOMES:
                    for field in (
                        "w_count",
                        "sum_w_pA",
                        "sum_w_pB",
                        "sum_w_abs_p_diff",
                    ):
                        dst["by_outcome"][o][field] += src["by_outcome"][o][field]
                    dst["by_outcome"][o]["w_upb"] += src["by_outcome"][o]["w_upb"]
                    dst["by_outcome"][o]["sum_w_upb_pA"] += src["by_outcome"][o]["sum_w_upb_pA"]
                    dst["by_outcome"][o]["sum_w_upb_pB"] += src["by_outcome"][o]["sum_w_upb_pB"]
                    dst["by_outcome"][o]["sum_w_upb_abs_p_diff"] += src["by_outcome"][o][
                        "sum_w_upb_abs_p_diff"
                    ]

    def exposure(bands: Sequence[str]) -> dict[str, Any]:
        w_count = 0
        w_upb = Decimal("0")
        for band in bands:
            for joint in MEMBERSHIP:
                w_count += pooled[band][joint]["total"]["w_count"]
                w_upb += pooled[band][joint]["total"]["w_upb"]
        return {"w_count": w_count, "w_upb": str(w_upb)}

    switches = []
    for band in BANDS:
        for joint in SWITCH_JOINT:
            rec = pooled[band][joint]
            switches.append(
                {
                    "a_side_band": band,
                    "joint_decision": joint,
                    "w_count": rec["total"]["w_count"],
                    "w_upb": str(rec["total"]["w_upb"]),
                    "by_outcome": {
                        o: {
                            "w_count": rec["by_outcome"][o]["w_count"],
                            "w_upb": str(rec["by_outcome"][o]["w_upb"]),
                            "sum_w_pA": rec["by_outcome"][o]["sum_w_pA"],
                            "sum_w_pB": rec["by_outcome"][o]["sum_w_pB"],
                            "sum_w_abs_p_diff": rec["by_outcome"][o]["sum_w_abs_p_diff"],
                        }
                        for o in OUTCOMES
                    },
                }
            )

    serial_bands = {}
    for band in BANDS:
        serial_bands[band] = {}
        for joint in MEMBERSHIP:
            rec = pooled[band][joint]
            serial_bands[band][joint] = {
                "w_count": rec["total"]["w_count"],
                "w_upb": str(rec["total"]["w_upb"]),
                "sum_w_pA": rec["total"]["sum_w_pA"],
                "sum_w_pB": rec["total"]["sum_w_pB"],
                "sum_w_abs_p_diff": rec["total"]["sum_w_abs_p_diff"],
                "sum_w_upb_pA": str(rec["total"]["sum_w_upb_pA"]),
                "sum_w_upb_pB": str(rec["total"]["sum_w_upb_pB"]),
                "sum_w_upb_abs_p_diff": str(rec["total"]["sum_w_upb_abs_p_diff"]),
                "by_outcome": {
                    o: {
                        "w_count": rec["by_outcome"][o]["w_count"],
                        "w_upb": str(rec["by_outcome"][o]["w_upb"]),
                        "sum_w_pA": rec["by_outcome"][o]["sum_w_pA"],
                        "sum_w_pB": rec["by_outcome"][o]["sum_w_pB"],
                        "sum_w_abs_p_diff": rec["by_outcome"][o]["sum_w_abs_p_diff"],
                        "sum_w_upb_pA": str(rec["by_outcome"][o]["sum_w_upb_pA"]),
                        "sum_w_upb_pB": str(rec["by_outcome"][o]["sum_w_upb_pB"]),
                        "sum_w_upb_abs_p_diff": str(
                            rec["by_outcome"][o]["sum_w_upb_abs_p_diff"]
                        ),
                    }
                    for o in OUTCOMES
                },
            }

    both_weights = {
        "count": sum(
            pooled[band][joint]["total"]["w_count"] for band in BANDS for joint in MEMBERSHIP
        ),
        "upb": str(
            sum(
                (
                    pooled[band][joint]["total"]["w_upb"]
                    for band in BANDS
                    for joint in MEMBERSHIP
                ),
                Decimal("0"),
            )
        ),
    }
    both_probability_sums = {
        "sum_w_pA": sum(
            pooled[band][joint]["total"]["sum_w_pA"] for band in BANDS for joint in MEMBERSHIP
        ),
        "sum_w_pB": sum(
            pooled[band][joint]["total"]["sum_w_pB"] for band in BANDS for joint in MEMBERSHIP
        ),
        "sum_w_upb_pA": str(
            sum(
                (
                    pooled[band][joint]["total"]["sum_w_upb_pA"]
                    for band in BANDS
                    for joint in MEMBERSHIP
                ),
                Decimal("0"),
            )
        ),
        "sum_w_upb_pB": str(
            sum(
                (
                    pooled[band][joint]["total"]["sum_w_upb_pB"]
                    for band in BANDS
                    for joint in MEMBERSHIP
                ),
                Decimal("0"),
            )
        ),
    }
    abs_movement = {
        "sum_w_abs_p_diff": sum(
            pooled[band][joint]["total"]["sum_w_abs_p_diff"]
            for band in BANDS
            for joint in MEMBERSHIP
        ),
        "sum_w_upb_abs_p_diff": str(
            sum(
                (
                    pooled[band][joint]["total"]["sum_w_upb_abs_p_diff"]
                    for band in BANDS
                    for joint in MEMBERSHIP
                ),
                Decimal("0"),
            )
        ),
    }

    result = {
        "bands": serial_bands,
        "both_weights": both_weights,
        "both_probability_sums": both_probability_sums,
        "absolute_movement": abs_movement,
        "near_exposure": exposure(NEAR_BANDS),
        "far_exposure": exposure(FAR_BANDS),
        "switches": switches,
        "u_on_both_sides": {
            band: {
                joint: serial_bands[band][joint]["by_outcome"]["U"] for joint in MEMBERSHIP
            }
            for band in BANDS
        },
    }
    if prejoin is not None:
        if "h6_exposure_count" not in prejoin or "h6_exposure_upb" not in prejoin:
            raise ReconstructionError("pre-join missing H6 exposure")
        total_count = result["near_exposure"]["w_count"] + result["far_exposure"]["w_count"]
        total_upb = _dec(result["near_exposure"]["w_upb"]) + _dec(result["far_exposure"]["w_upb"])
        if int(prejoin["h6_exposure_count"]) != total_count:
            raise ReconstructionError("H6 exposure count mismatches pre-join")
        if _dec(prejoin["h6_exposure_upb"]) != total_upb:
            raise ReconstructionError("H6 exposure UPB mismatches pre-join")
        result["prejoin_match"] = True
    return result
