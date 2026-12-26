"""Invented M4.4 aggregate fixtures. No production records."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


def group(
    n_events: int = 0,
    n_negatives: int = 0,
    n_unresolved: int = 0,
    upb_events: str = "0",
    upb_negatives: str = "0",
    upb_unresolved: str = "0",
) -> dict[str, Any]:
    return {
        "n_events": n_events,
        "n_negatives": n_negatives,
        "n_unresolved": n_unresolved,
        "upb_events": upb_events,
        "upb_negatives": upb_negatives,
        "upb_unresolved": upb_unresolved,
    }


def eligible_from_groups(groups: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    totals = group()
    for cell in groups.values():
        totals["n_events"] += int(cell["n_events"])
        totals["n_negatives"] += int(cell["n_negatives"])
        totals["n_unresolved"] += int(cell["n_unresolved"])
        totals["upb_events"] = _add_str(totals["upb_events"], cell["upb_events"])
        totals["upb_negatives"] = _add_str(totals["upb_negatives"], cell["upb_negatives"])
        totals["upb_unresolved"] = _add_str(totals["upb_unresolved"], cell["upb_unresolved"])
    return totals


def _add_str(left: str, right: Any) -> str:
    from decimal import Decimal

    return format(Decimal(str(left)) + Decimal(str(right)), "f")


def pair_cell(
    *,
    groups: Mapping[str, Mapping[str, Any]],
    launch: int = 2008,
    recipe: str = "RCS-01",
    policy_id: str = "absolute_risk_limit",
    pair: str = "C_R",
    scenario_id: str = "base",
    decision_month: str = "2009-01",
    calendar_year: int = 2009,
    control: bool = False,
    near_switch_n: int | None = None,
    far_switch_n: int | None = None,
    near_switch_upb: str | None = None,
    far_switch_upb: str | None = None,
    n_compared: int = 0,
    abs_p_move_sum: float = 0.0,
) -> dict[str, Any]:
    added = groups["added"]
    dropped = groups["dropped"]
    switch_n = int(added["n_events"]) + int(added["n_negatives"]) + int(added["n_unresolved"])
    switch_n += int(dropped["n_events"]) + int(dropped["n_negatives"]) + int(dropped["n_unresolved"])
    if near_switch_n is None:
        near_switch_n = switch_n
    if far_switch_n is None:
        far_switch_n = 0
    added_upb = eligible_from_groups({"added": added})
    dropped_upb = eligible_from_groups({"dropped": dropped})
    added_elig = (
        _add_str(
            _add_str(added_upb["upb_events"], added_upb["upb_negatives"]),
            added_upb["upb_unresolved"],
        )
    )
    dropped_elig = (
        _add_str(
            _add_str(dropped_upb["upb_events"], dropped_upb["upb_negatives"]),
            dropped_upb["upb_unresolved"],
        )
    )
    switch_upb = _add_str(added_elig, dropped_elig)
    if near_switch_upb is None:
        near_switch_upb = switch_upb
    if far_switch_upb is None:
        far_switch_upb = "0"
    coefficients = {
        "half_loss": ("0.00093", "0.049535"),
        "base": ("0.00093", "0.09907"),
        "double_loss": ("0.00093", "0.19814"),
    }
    gain, loss = coefficients[scenario_id]
    groups_copy = {name: deepcopy(dict(cell)) for name, cell in groups.items()}
    return {
        "launch": launch,
        "recipe": recipe,
        "policy_id": policy_id,
        "pair": pair,
        "scenario_id": scenario_id,
        "decision_month": decision_month,
        "calendar_year": calendar_year,
        "control": control,
        "groups": groups_copy,
        "eligible": eligible_from_groups(groups_copy),
        "gain_per_upb": gain,
        "loss_per_upb": loss,
        "u_added_n": int(added["n_unresolved"]),
        "u_dropped_n": int(dropped["n_unresolved"]),
        "u_added_upb": str(added["upb_unresolved"]),
        "u_dropped_upb": str(dropped["upb_unresolved"]),
        "near_switch_n": near_switch_n,
        "far_switch_n": far_switch_n,
        "near_switch_upb": near_switch_upb,
        "far_switch_upb": far_switch_upb,
        "n_compared": n_compared,
        "abs_p_move_sum": abs_p_move_sum,
    }


# Case 1: every loan resolved. Bounds collapse to the resolved contrast.
CASE_01_NO_UNRESOLVED = pair_cell(
    groups={
        "both": group(10, 80, 0, "1000", "8000", "0"),
        "added": group(2, 8, 0, "200", "800", "0"),
        "dropped": group(3, 7, 0, "300", "700", "0"),
        "neither": group(5, 15, 0, "500", "1500", "0"),
    },
    n_compared=20,
    abs_p_move_sum=0.04,
)

# Case 2: every loan unresolved. Resolved rates and resolved value undefined.
# Counts stay small so 2^u enumeration remains tractable.
CASE_02_ALL_UNRESOLVED = pair_cell(
    groups={
        "both": group(0, 0, 2, "0", "0", "200"),
        "added": group(0, 0, 2, "0", "0", "180"),
        "dropped": group(0, 0, 1, "0", "0", "90"),
        "neither": group(0, 0, 3, "0", "0", "270"),
    },
    decision_month="2009-02",
)

# Case 3: added and dropped both present, with unequal selected denominators.
CASE_03_OPPOSITE_SWITCHES = pair_cell(
    groups={
        "both": group(4, 16, 0, "400", "1600", "0"),
        "added": group(1, 3, 2, "100", "300", "200"),
        "dropped": group(2, 8, 3, "200", "800", "300"),
        "neither": group(5, 20, 1, "500", "2000", "100"),
    },
    decision_month="2009-03",
)

# Case 4: unresolved loans selected by both arms still move rates because W_A != W_B.
CASE_04_COMMON_UNRESOLVED = pair_cell(
    groups={
        "both": group(10, 40, 10, "1000", "4000", "1000"),
        "added": group(0, 0, 0, "0", "0", "0"),
        "dropped": group(2, 8, 0, "200", "800", "0"),
        "neither": group(4, 16, 0, "400", "1600", "0"),
    },
    decision_month="2009-04",
)

# Case 5: F/C quota identity. Identical membership, zero switches.
CASE_05_FC_QUOTA_IDENTITY = pair_cell(
    groups={
        "both": group(8, 32, 5, "800", "3200", "500"),
        "added": group(0, 0, 0, "0", "0", "0"),
        "dropped": group(0, 0, 0, "0", "0", "0"),
        "neither": group(6, 24, 5, "600", "2400", "500"),
    },
    policy_id="fixed_share",
    pair="F_C",
    decision_month="2009-05",
)

# Case 6: neither arm selects anyone.
CASE_06_EMPTY_SELECTED = pair_cell(
    groups={
        "both": group(0, 0, 0, "0", "0", "0"),
        "added": group(0, 0, 0, "0", "0", "0"),
        "dropped": group(0, 0, 0, "0", "0", "0"),
        "neither": group(7, 13, 5, "700", "1300", "500"),
    },
    decision_month="2009-06",
)

# Case 7: selected loans are all unresolved; skipped loans may be resolved.
CASE_07_ALL_U_SELECTED = pair_cell(
    groups={
        "both": group(0, 0, 6, "0", "0", "600"),
        "added": group(0, 0, 2, "0", "0", "200"),
        "dropped": group(0, 0, 3, "0", "0", "300"),
        "neither": group(4, 11, 1, "400", "1100", "100"),
    },
    decision_month="2009-07",
)

# Case 8: base decomposition with nonzero net resolved UPB and net event UPB.
CASE_08_BASE_DECOMPOSITION = pair_cell(
    groups={
        "both": group(6, 24, 0, "900", "3600", "0"),
        "added": group(4, 6, 0, "800", "1200", "0"),
        "dropped": group(1, 9, 0, "100", "900", "0"),
        "neither": group(3, 7, 0, "300", "700", "0"),
    },
    recipe="WOE-01",
    decision_month="2009-08",
)

# Case 9: two months. Pooled W and pooled bounds must come from totals.
CASE_09_MONTH_A = pair_cell(
    groups={
        "both": group(1, 7, 2, "100", "700", "200"),
        "added": group(1, 1, 1, "80", "80", "40"),
        "dropped": group(0, 2, 1, "0", "160", "50"),
        "neither": group(1, 3, 1, "90", "270", "60"),
    },
    recipe="LGB-04",
    decision_month="2009-01",
)
CASE_09_MONTH_B = pair_cell(
    groups={
        "both": group(8, 40, 4, "1600", "8000", "800"),
        "added": group(0, 4, 2, "0", "400", "200"),
        "dropped": group(6, 10, 3, "900", "1500", "450"),
        "neither": group(5, 15, 2, "700", "2100", "280"),
    },
    recipe="LGB-04",
    decision_month="2009-02",
)
CASE_09_POOLED_MONTHS = {
    "cells": [CASE_09_MONTH_A, CASE_09_MONTH_B],
}

# Case 10: small u with opposite unresolved switches. Uniform 0/1 miss extrema.
CASE_10_UNIFORM_MISSES = pair_cell(
    groups={
        "both": group(2, 6, 1, "200", "600", "100"),
        "added": group(1, 1, 2, "50", "50", "80"),
        "dropped": group(0, 2, 2, "0", "100", "90"),
        "neither": group(1, 3, 1, "40", "120", "30"),
    },
    decision_month="2009-09",
)

CASES = {
    "01_no_unresolved": {
        "id": "01_no_unresolved",
        "title": "No unresolved loans",
        "input": CASE_01_NO_UNRESOLVED,
        "pool": False,
        "enumerate": True,
    },
    "02_all_unresolved": {
        "id": "02_all_unresolved",
        "title": "All unresolved, resolved result undefined, full bounds defined",
        "input": CASE_02_ALL_UNRESOLVED,
        "pool": False,
        "enumerate": True,
    },
    "03_opposite_switches_unequal_denominators": {
        "id": "03_opposite_switches_unequal_denominators",
        "title": "Opposite switches with unequal selected denominators",
        "input": CASE_03_OPPOSITE_SWITCHES,
        "pool": False,
        "enumerate": True,
    },
    "04_common_unresolved_unequal_W": {
        "id": "04_common_unresolved_unequal_W",
        "title": "Common unresolved selections that still affect rates because W_A != W_B",
        "input": CASE_04_COMMON_UNRESOLVED,
        "pool": False,
        "enumerate": True,
    },
    "05_fc_quota_identity": {
        "id": "05_fc_quota_identity",
        "title": "F/C quota identity: value contrast zero and rate contrast zero",
        "input": CASE_05_FC_QUOTA_IDENTITY,
        "pool": False,
        "enumerate": True,
    },
    "06_empty_selected_portfolio": {
        "id": "06_empty_selected_portfolio",
        "title": "Empty selected portfolio: rates undefined, empty-selection value zero",
        "input": CASE_06_EMPTY_SELECTED,
        "pool": False,
        "enumerate": True,
    },
    "07_all_u_selected_portfolio": {
        "id": "07_all_u_selected_portfolio",
        "title": "All-U selected portfolio: resolved rates undefined, full incidence bounds defined",
        "input": CASE_07_ALL_U_SELECTED,
        "pool": False,
        "enumerate": True,
    },
    "08_base_decomposition_identity": {
        "id": "08_base_decomposition_identity",
        "title": "Base decomposition identity",
        "input": CASE_08_BASE_DECOMPOSITION,
        "pool": False,
        "enumerate": True,
    },
    "09_pooled_months_recompute_W": {
        "id": "09_pooled_months_recompute_W",
        "title": "Pooled months whose rate W must be recomputed from totals, not from monthly endpoints",
        "input": CASE_09_POOLED_MONTHS,
        "pool": True,
        "enumerate": False,
    },
    "10_uniform_assignment_misses_extremum": {
        "id": "10_uniform_assignment_misses_extremum",
        "title": "Uniform all-zero or all-one unresolved assignment that misses at least one true extremum",
        "input": CASE_10_UNIFORM_MISSES,
        "pool": False,
        "enumerate": True,
    },
}
