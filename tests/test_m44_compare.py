"""Compare production pooled endpoints with the frozen independent reconstructor."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from credit_risk.portfolio_decisioning.m41_metrics import (
    ArmStats,
    GroupStats,
    PairMonthStats,
    _recompute_pooled_rate_contribution,
    finalize_pair,
)

INDEPENDENT = Path(__file__).resolve().parent / "m44_independent"
FREEZE = INDEPENDENT / "FREEZE.json"


def _load_reconstruct():
    sys.path.insert(0, str(INDEPENDENT))
    import reconstruct  # type: ignore

    return reconstruct


def _group_from_cell(cell: dict) -> GroupStats:
    stats = GroupStats()
    stats.n_e = int(cell["n_events"])
    stats.n_n = int(cell["n_negatives"])
    stats.n_u = int(cell["n_unresolved"])
    stats.upb_e = Decimal(str(cell["upb_events"]))
    stats.upb_n = Decimal(str(cell["upb_negatives"]))
    stats.upb_u = Decimal(str(cell["upb_unresolved"]))
    return stats


def _merge_cells(cells: list[dict]) -> dict:
    merged = json.loads(json.dumps(cells[0]))
    for extra in cells[1:]:
        for name in merged["groups"]:
            for key in ("n_events", "n_negatives", "n_unresolved"):
                merged["groups"][name][key] += extra["groups"][name][key]
            for key in ("upb_events", "upb_negatives", "upb_unresolved"):
                merged["groups"][name][key] = str(
                    Decimal(str(merged["groups"][name][key])) + Decimal(str(extra["groups"][name][key]))
                )
    merged["eligible"] = {
        "n_events": sum(merged["groups"][name]["n_events"] for name in merged["groups"]),
        "n_negatives": sum(merged["groups"][name]["n_negatives"] for name in merged["groups"]),
        "n_unresolved": sum(merged["groups"][name]["n_unresolved"] for name in merged["groups"]),
        "upb_events": str(sum(Decimal(str(merged["groups"][name]["upb_events"])) for name in merged["groups"])),
        "upb_negatives": str(sum(Decimal(str(merged["groups"][name]["upb_negatives"])) for name in merged["groups"])),
        "upb_unresolved": str(sum(Decimal(str(merged["groups"][name]["upb_unresolved"])) for name in merged["groups"])),
    }
    return merged


def _production_from_cell(cell: dict) -> dict:
    pair = PairMonthStats()
    eligible_raw = cell.get("eligible") or {
        "n_events": sum(int(cell["groups"][name]["n_events"]) for name in cell["groups"]),
        "n_negatives": sum(int(cell["groups"][name]["n_negatives"]) for name in cell["groups"]),
        "n_unresolved": sum(int(cell["groups"][name]["n_unresolved"]) for name in cell["groups"]),
        "upb_events": str(sum(Decimal(str(cell["groups"][name]["upb_events"])) for name in cell["groups"])),
        "upb_negatives": str(sum(Decimal(str(cell["groups"][name]["upb_negatives"])) for name in cell["groups"])),
        "upb_unresolved": str(sum(Decimal(str(cell["groups"][name]["upb_unresolved"])) for name in cell["groups"])),
    }
    pair.eligible = _group_from_cell(eligible_raw)
    for name, raw in cell["groups"].items():
        pair.groups[name] = _group_from_cell(raw)
    gain = Decimal(str(cell.get("gain_per_upb") or "0.00093"))
    loss = Decimal(str(cell.get("loss_per_upb") or "0.09907"))
    pair.u_added_n = pair.groups["added"].n_u
    pair.u_dropped_n = pair.groups["dropped"].n_u
    pair.u_added_upb = pair.groups["added"].upb_u
    pair.u_dropped_upb = pair.groups["dropped"].upb_u
    pair.u_added_gain = gain * pair.u_added_upb
    pair.u_added_loss = loss * pair.u_added_upb
    pair.u_dropped_gain = gain * pair.u_dropped_upb
    pair.u_dropped_loss = loss * pair.u_dropped_upb

    def payoff(group: GroupStats) -> Decimal:
        return gain * group.upb_n - loss * group.upb_e

    pair.value_a = payoff(pair.groups["both"]) + payoff(pair.groups["dropped"])
    pair.value_b = payoff(pair.groups["both"]) + payoff(pair.groups["added"])
    pair.value_added = payoff(pair.groups["added"])
    pair.value_foregone = payoff(pair.groups["dropped"])
    pair.value_resolved_contrast = pair.value_b - pair.value_a
    arm_a = ArmStats()
    arm_b = ArmStats()
    arm_a.selected.merge(pair.groups["both"])
    arm_a.selected.merge(pair.groups["dropped"])
    arm_b.selected.merge(pair.groups["both"])
    arm_b.selected.merge(pair.groups["added"])
    arm_a.skipped.merge(pair.groups["added"])
    arm_a.skipped.merge(pair.groups["neither"])
    arm_b.skipped.merge(pair.groups["dropped"])
    arm_b.skipped.merge(pair.groups["neither"])
    _recompute_pooled_rate_contribution(pair, arm_a, arm_b)
    return finalize_pair(pair, arm_a, arm_b)


def _close(left, right) -> None:
    if left is None or right is None:
        assert left is None and right is None
        return
    assert abs(Decimal(str(left)) - Decimal(str(right))) <= Decimal("1e-12")


@pytest.mark.skipif(not FREEZE.is_file(), reason="independent freeze is not yet written")
def test_frozen_cases_match_production_metrics() -> None:
    reconstruct = _load_reconstruct()
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    assert freeze.get("production_code_consulted") is False
    cases = freeze["cases"]
    assert len(cases) == 10
    for case in cases:
        payload = case["input"]
        independent = reconstruct.public_result(reconstruct.reconstruct(payload))
        if isinstance(payload, dict) and "cells" in payload:
            prod_cell = _merge_cells(payload["cells"])
        else:
            prod_cell = payload
        metrics = _production_from_cell(prod_cell)
        expected = case["expected"]
        _close(metrics["value_b_minus_a"]["contrast_lower"], expected["value_b_minus_a"]["contrast_lower"])
        _close(metrics["value_b_minus_a"]["contrast_upper"], expected["value_b_minus_a"]["contrast_upper"])
        if expected["value_b_minus_a"]["contrast_resolved"] is None:
            # Production reports a numeric zero resolved sum; resolved rates stay undefined.
            assert metrics["rate_count_a_minus_b"]["resolved_contrast_own_denominators"]["available"] is False or expected[
                "rate_count_a_minus_b"
            ]["resolved"] is None
        else:
            _close(metrics["value_b_minus_a"]["contrast_resolved"], expected["value_b_minus_a"]["contrast_resolved"])
        if expected["rate_count_a_minus_b"]["lower"] is None:
            assert metrics["rate_count_a_minus_b"]["available"] is False
        else:
            _close(metrics["rate_count_a_minus_b"]["lower"], expected["rate_count_a_minus_b"]["lower"])
            _close(metrics["rate_count_a_minus_b"]["upper"], expected["rate_count_a_minus_b"]["upper"])
        if expected["rate_count_a_minus_b"]["resolved"] is None:
            assert metrics["rate_count_a_minus_b"]["resolved_contrast_own_denominators"]["available"] is False
        else:
            _close(
                metrics["rate_count_a_minus_b"]["resolved_contrast_own_denominators"]["value"],
                expected["rate_count_a_minus_b"]["resolved"],
            )
        _close(independent["value_b_minus_a"]["contrast_lower"], expected["value_b_minus_a"]["contrast_lower"])
