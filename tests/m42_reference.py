"""Direct rational reference for tiny M4.2 control-year pools.

This module does not import production profile helpers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from typing import Any


def probability_fraction(probability: float) -> Fraction:
    return Fraction(Decimal(str(probability)))


def cell_fraction(probabilities: Sequence[float], tau: Fraction) -> Fraction:
    selected = sum(1 for item in probabilities if probability_fraction(item) < tau)
    return Fraction(selected, len(probabilities))


def equal_cell_mean(cells: Sequence[Sequence[float]], tau: Fraction) -> Fraction:
    total = sum((cell_fraction(cell, tau) for cell in cells), Fraction(0))
    return total / len(cells)


def pooled_mean(cells: Sequence[Sequence[float]], tau: Fraction) -> Fraction:
    selected = 0
    total = 0
    for cell in cells:
        selected += sum(1 for item in cell if probability_fraction(item) < tau)
        total += len(cell)
    return Fraction(selected, total)


def round_nearest_ties_down(value: Fraction, step: Fraction = Fraction(1, 100)) -> Fraction:
    scaled = value / step
    lower = math.floor(scaled)
    remainder = scaled - lower
    if remainder > Fraction(1, 2):
        return Fraction(lower + 1) * step
    return Fraction(lower) * step


def choose_tau(
    cells: Sequence[Sequence[float]],
    *,
    target: Fraction = Fraction(4, 5),
    grid_start: int = 1,
    grid_end: int = 9999,
    grid_denominator: int = 10000,
    pool_loans: bool = False,
) -> dict[str, Any]:
    best_tau = None
    best_reach = None
    best_distance = None
    means = []
    scorer = pooled_mean if pool_loans else equal_cell_mean
    for k in range(grid_start, grid_end + 1):
        tau = Fraction(k, grid_denominator)
        reach = scorer(cells, tau)
        means.append(reach)
        distance = abs(reach - target)
        if (
            best_distance is None
            or distance < best_distance
            or (distance == best_distance and tau < best_tau)
        ):
            best_tau = tau
            best_reach = reach
            best_distance = distance
    assert best_tau is not None and best_reach is not None
    q = round_nearest_ties_down(best_reach)
    return {
        "tau": best_tau,
        "achieved_mean_reach": best_reach,
        "q": q,
        "distance": best_distance,
        "means": means,
    }


def quota_size(q: Fraction, n_eligible: int) -> int:
    return (q.numerator * n_eligible) // q.denominator


def quota_mean(cells: Sequence[Sequence[float]], q: Fraction) -> Fraction:
    total = Fraction(0)
    for cell in cells:
        total += Fraction(quota_size(q, len(cell)), len(cell))
    return total / len(cells)


def boundary_mean(cells: Sequence[Sequence[float]], tau: Fraction) -> Fraction:
    total = Fraction(0)
    for cell in cells:
        equal = sum(1 for item in cell if probability_fraction(item) == tau)
        total += Fraction(equal, len(cell))
    return total / len(cells)


def cells_from_mapping(cells: Mapping[tuple[int, str, str], Sequence[float]]) -> list[Sequence[float]]:
    return [cells[key] for key in sorted(cells)]
