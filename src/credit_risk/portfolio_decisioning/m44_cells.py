"""Emit additive aggregate cells from evaluated sufficient statistics.

The cells support independent reconstruction of pooled endpoints without
rereading outcomes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from credit_risk.portfolio_decisioning.m41_contract import MEMBERSHIP_GROUPS
from credit_risk.portfolio_decisioning.m44_contract import SCENARIO_COEFFICIENTS


def group_cell(stats: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n_events": int(stats["n_events"]),
        "n_negatives": int(stats["n_negatives"]),
        "n_unresolved": int(stats["n_unresolved"]),
        "upb_events": str(stats["upb_events"]),
        "upb_negatives": str(stats["upb_negatives"]),
        "upb_unresolved": str(stats["upb_unresolved"]),
    }


def pair_cell_from_metrics(
    *,
    launch: int,
    recipe: str,
    policy_id: str,
    pair: str,
    scenario_id: str,
    metrics: Mapping[str, Any],
    decision_month: str | None = None,
    calendar_year: int | None = None,
    control: bool = False,
) -> dict[str, Any]:
    gain, loss = SCENARIO_COEFFICIENTS[scenario_id]
    groups = {name: group_cell(metrics["groups"][name]) for name in MEMBERSHIP_GROUPS}
    added = groups["added"]
    dropped = groups["dropped"]
    near_far = dict(metrics.get("near_far") or {})
    return {
        "launch": launch,
        "recipe": recipe,
        "policy_id": policy_id,
        "pair": pair,
        "scenario_id": scenario_id,
        "decision_month": decision_month,
        "calendar_year": calendar_year,
        "control": control,
        "groups": groups,
        "eligible": group_cell(metrics["eligible"]),
        "gain_per_upb": str(gain),
        "loss_per_upb": str(loss),
        "u_added_n": int(added["n_unresolved"]),
        "u_dropped_n": int(dropped["n_unresolved"]),
        "u_added_upb": str(added["upb_unresolved"]),
        "u_dropped_upb": str(dropped["upb_unresolved"]),
        "near_switch_n": int(near_far.get("near_switch_n") or 0),
        "far_switch_n": int(near_far.get("far_switch_n") or 0),
        "near_switch_upb": str(near_far.get("near_switch_upb") or "0"),
        "far_switch_upb": str(near_far.get("far_switch_upb") or "0"),
        "n_compared": int(metrics.get("eligible", {}).get("n_eligible") or 0),
        "abs_p_move_sum": 0.0
        if near_far.get("abs_probability_movement_mean") is None
        else float(near_far["abs_probability_movement_mean"])
        * int(metrics.get("eligible", {}).get("n_eligible") or 0),
    }


def cells_from_pooled_rows(rows: Sequence[Mapping[str, Any]], *, control: bool = False) -> list[dict[str, Any]]:
    cells = []
    for row in rows:
        cells.append(
            pair_cell_from_metrics(
                launch=int(row["launch"]),
                recipe=str(row["recipe"]),
                policy_id=str(row["policy_id"]),
                pair=str(row["pair"]),
                scenario_id=str(row["scenario_id"]),
                metrics=row["metrics"],
                calendar_year=row.get("calendar_year"),
                control=control,
            )
        )
    return cells
