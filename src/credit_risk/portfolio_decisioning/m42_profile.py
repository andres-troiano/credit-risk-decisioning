"""Outcome-free control-year policy profiling.

Streams verified monthly predictions. Uses one shared F/C/R probability per
eligible loan and recipe. Chooses a synthetic (tau, q) proposal without
outcomes, maintenance results or economic values.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from credit_risk.predictive_benchmark.m24_calibration import require_m24_probability
from credit_risk.temporal_robustness.m31_access import control_months, is_control_month
from credit_risk.temporal_robustness.m31_contract import PREDICTION_FIELDS, REPLAY_ALIASES, SAFEGUARD_VERSION
from credit_risk.temporal_robustness.m31_seal import canonical_prediction_row
from credit_risk.portfolio_decisioning.m41_calendar import reject_launch_month_before_read
from credit_risk.portfolio_decisioning.m41_contract import (
    STRATEGIES,
    CandidateRecord,
    IntegrityError,
    canonical_loan_key,
    require_finite_margin,
    shortest_roundtrip_decimal,
)
from credit_risk.portfolio_decisioning.m41_select import (
    assert_strategy_invariants,
    parse_candidate,
    quota_size,
    validate_candidate_coverage,
)
from credit_risk.portfolio_decisioning.m41_seal import (
    VerifiedUpstream,
    filter_primary_rows,
    read_verified_upstream_month,
    verify_upstream,
)
from credit_risk.portfolio_decisioning.m42_contract import (
    MEMORY_BOUND,
    PRIMARY_ALIASES,
    PROFILE_VERSION,
    ProfileConfig,
    ProfileError,
    reject_forbidden_profile_fields,
)


def probability_fraction(probability: float) -> Fraction:
    return Fraction(shortest_roundtrip_decimal(probability))


def selection_count(sorted_probabilities: Sequence[Fraction], tau: Fraction) -> int:
    """Count p < tau by binary search on a sorted shared-probability cell."""
    return bisect.bisect_left(sorted_probabilities, tau)


def round_nearest_ties_down(value: Fraction, step: Fraction = Fraction(1, 100)) -> Fraction:
    if step <= 0:
        raise ProfileError("rounding step must be positive")
    scaled = value / step
    lower = math.floor(scaled)
    remainder = scaled - lower
    if remainder > Fraction(1, 2):
        rounded = lower + 1
    else:
        rounded = lower
    return Fraction(rounded) * step


def format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def exact_decimal_text(value: Fraction) -> str:
    return format(Decimal(value.numerator) / Decimal(value.denominator), "f")


def quota_from_fraction(q: Fraction, n_eligible: int) -> int:
    declared = Decimal(q.numerator) / Decimal(q.denominator)
    return quota_size(declared, n_eligible)


@dataclass
class ProfileMemory:
    peak_month_rows: int = 0
    peak_cell_loans: int = 0
    peak_cells_resident: int = 0
    peak_grid_accumulators: int = 0
    loan_threshold_matrix_entries: int = 0
    months_streamed: int = 0
    cells_scored: int = 0

    def observe_month(self, n_rows: int) -> None:
        self.peak_month_rows = max(self.peak_month_rows, n_rows)
        self.peak_cells_resident = max(self.peak_cells_resident, 1)
        self.months_streamed += 1

    def observe_cell(self, n_loans: int, n_grid: int) -> None:
        self.peak_cell_loans = max(self.peak_cell_loans, n_loans)
        self.peak_grid_accumulators = max(self.peak_grid_accumulators, n_grid)
        self.peak_cells_resident = max(self.peak_cells_resident, 1)
        self.cells_scored += 1
        self.loan_threshold_matrix_entries = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak_month_rows": self.peak_month_rows,
            "peak_cell_loans": self.peak_cell_loans,
            "peak_cells_resident": self.peak_cells_resident,
            "peak_grid_accumulators": self.peak_grid_accumulators,
            "loan_threshold_matrix_entries": self.loan_threshold_matrix_entries,
            "months_streamed": self.months_streamed,
            "cells_scored": self.cells_scored,
            "bound": MEMORY_BOUND,
        }


@dataclass(frozen=True)
class ControlCell:
    launch: int
    decision_month: str
    recipe: str
    loan_identifiers: tuple[str, ...]
    probabilities: tuple[float, ...]

    @property
    def n_eligible(self) -> int:
        return len(self.loan_identifiers)


def control_launch_months(config: ProfileConfig) -> tuple[tuple[int, str], ...]:
    rows: list[tuple[int, str]] = []
    for launch in config.launches:
        months = control_months(launch)
        if len(months) < config.control_month_count:
            raise ProfileError("launch is shorter than the configured control year")
        for month in months[: config.control_month_count]:
            rows.append((launch, month))
    return tuple(rows)


def expected_cell_keys(config: ProfileConfig) -> tuple[tuple[int, str, str], ...]:
    keys = []
    for launch, month in control_launch_months(config):
        for recipe in config.recipes:
            keys.append((launch, month, recipe))
    return tuple(keys)


def reject_out_of_scope_month(launch: int, month: str, config: ProfileConfig) -> None:
    gated = reject_launch_month_before_read(launch, month)
    allowed = set(control_months(launch)[: config.control_month_count])
    if gated not in allowed or not is_control_month(launch, gated):
        raise ProfileError("decision month is outside the control-year profile scope")


def reject_profile_request(
    *,
    launch: int | None = None,
    month: str | None = None,
    recipe: str | None = None,
    include_outcomes: bool = False,
    include_maintenance: bool = False,
    include_economics: bool = False,
    config: ProfileConfig | None = None,
) -> None:
    if include_outcomes:
        raise ProfileError("outcome access is outside the control-year profile scope")
    if include_maintenance:
        raise ProfileError("maintenance profiling is outside the control-year profile scope")
    if include_economics:
        raise ProfileError("economic scenario values are outside the control-year profile scope")
    if recipe is not None and recipe not in PRIMARY_ALIASES:
        raise ProfileError("discarded or unknown recipes cannot be profiled")
    if launch is not None and month is not None:
        reject_out_of_scope_month(launch, month, config or ProfileConfig())


def _sorted_probabilities(cell: ControlCell) -> tuple[Fraction, ...]:
    values = tuple(sorted(probability_fraction(item) for item in cell.probabilities))
    if len(values) != cell.n_eligible:
        raise ProfileError("control cell probability coverage is incomplete")
    return values


def _choose_tau(
    mean_reach: Sequence[Fraction],
    grid: Sequence[Fraction],
    target: Fraction,
) -> tuple[Fraction, Fraction]:
    best_distance = abs(mean_reach[0] - target)
    best_tau = grid[0]
    best_reach = mean_reach[0]
    for tau, reach in zip(grid, mean_reach, strict=True):
        distance = abs(reach - target)
        if distance < best_distance or (distance == best_distance and tau < best_tau):
            best_distance = distance
            best_tau = tau
            best_reach = reach
    return best_tau, best_reach


def _require_complete_support(observed: set[tuple[int, str, str]], config: ProfileConfig) -> None:
    expected = set(expected_cell_keys(config))
    if observed != expected:
        raise ProfileError("control-year support is incomplete")
    if config.expected_cells is not None and len(observed) != config.expected_cells:
        raise ProfileError("control-year cell count does not match the configured support")


def _reject_degenerate_q(q: Fraction) -> None:
    if not Fraction(0) < q < Fraction(1):
        raise ProfileError("rounded q is degenerate")


def _shared_cell_from_rows(
    *,
    rows: Sequence[CandidateRecord],
    eligible_keys: Sequence[tuple[str, str]],
    month: str,
    launch: int,
    recipe: str,
) -> ControlCell:
    by_strategy: dict[str, tuple[CandidateRecord, ...]] = {}
    for strategy in STRATEGIES:
        unit = [
            row
            for row in rows
            if row.launch == launch and row.recipe == recipe and row.strategy == strategy
        ]
        covered = validate_candidate_coverage(
            unit,
            eligible_keys=eligible_keys,
            month=month,
            launch=launch,
            recipe=recipe,
            strategy=strategy,
        )
        by_strategy[strategy] = covered
    if month[:4] != str(launch):
        raise ProfileError("control-year profile requires launch-year months")
    assert_strategy_invariants(by_strategy, launch_year=True)
    frozen = by_strategy["F"]
    identifiers = tuple(row.loan_identifier for row in frozen)
    probabilities = []
    for f_row, c_row, r_row in zip(by_strategy["F"], by_strategy["C"], by_strategy["R"], strict=True):
        if not (
            f_row.loan_identifier == c_row.loan_identifier == r_row.loan_identifier
            and f_row.predicted_probability
            == c_row.predicted_probability
            == r_row.predicted_probability
        ):
            raise IntegrityError("control-year F/C/R probabilities must match exactly")
        probabilities.append(f_row.predicted_probability)
    if not identifiers:
        raise ProfileError("control cell has incomplete support")
    return ControlCell(
        launch=launch,
        decision_month=month,
        recipe=recipe,
        loan_identifiers=identifiers,
        probabilities=tuple(probabilities),
    )


@dataclass(frozen=True)
class VerifiedPrediction:
    loan_identifier: str
    decision_month: str
    launch: int
    recipe: str
    strategy: str
    raw_margin: float
    predicted_probability: float

    def key(self) -> tuple[str, str]:
        return (self.loan_identifier, self.decision_month)


def parse_verified_prediction(row: Mapping[str, Any]) -> VerifiedPrediction:
    """Consume a sealed M3 prediction. Uses stored raw_margin and safeguarded p."""
    reject_forbidden_profile_fields(row)
    missing = [name for name in PREDICTION_FIELDS if name not in row]
    if missing:
        raise ProfileError("verified prediction is missing required fields")
    if "oriented_margin" in row and "raw_margin" not in row:
        raise ProfileError("verified prediction must carry the sealed raw margin")
    try:
        canonical = canonical_prediction_row(row)
        probability = require_m24_probability(canonical["predicted_probability"])
    except Exception as exc:
        raise IntegrityError("verified prediction failed the sealed M3 contract") from exc
    return VerifiedPrediction(
        loan_identifier=canonical_loan_key(canonical["loan_identifier"]),
        decision_month=str(canonical["decision_month"]),
        launch=int(canonical["launch"]),
        recipe=str(canonical["recipe"]),
        strategy=str(canonical["strategy"]),
        raw_margin=require_finite_margin(canonical["raw_margin"]),
        predicted_probability=probability,
    )


def _shared_cell_from_verified(
    *,
    rows: Sequence[VerifiedPrediction],
    eligible_keys: Sequence[tuple[str, str]],
    month: str,
    launch: int,
    recipe: str,
) -> ControlCell:
    expected = {(canonical_loan_key(loan), str(decision_month)) for loan, decision_month in eligible_keys}
    if not expected:
        raise ProfileError("control cell has incomplete support")
    by_strategy: dict[str, dict[tuple[str, str], VerifiedPrediction]] = {strategy: {} for strategy in STRATEGIES}
    for row in rows:
        if row.launch != launch or row.recipe != recipe or row.decision_month != month:
            continue
        if row.strategy not in by_strategy:
            raise IntegrityError("verified prediction strategy is not declared")
        key = row.key()
        if key in by_strategy[row.strategy]:
            raise IntegrityError("verified prediction key is duplicated")
        by_strategy[row.strategy][key] = row
    for strategy in STRATEGIES:
        if set(by_strategy[strategy]) != expected:
            raise IntegrityError("verified prediction coverage does not match eligible keys")
    ordered = tuple(sorted(expected, key=lambda item: item[0]))
    identifiers = []
    probabilities = []
    for key in ordered:
        f_row = by_strategy["F"][key]
        c_row = by_strategy["C"][key]
        r_row = by_strategy["R"][key]
        if not (
            f_row.raw_margin == c_row.raw_margin == r_row.raw_margin
            and f_row.predicted_probability
            == c_row.predicted_probability
            == r_row.predicted_probability
        ):
            raise IntegrityError("control-year F/C/R margins and stored probabilities must match exactly")
        identifiers.append(key[0])
        probabilities.append(f_row.predicted_probability)
    return ControlCell(
        launch=launch,
        decision_month=month,
        recipe=recipe,
        loan_identifiers=tuple(identifiers),
        probabilities=tuple(probabilities),
    )


def extract_control_cells_from_verified_predictions(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    month: str,
    config: ProfileConfig,
    eligible_keys: Sequence[tuple[str, str]],
) -> tuple[ControlCell, ...]:
    parsed_all = [parse_verified_prediction(row) for row in raw_rows]
    units = {(row.launch, row.recipe) for row in parsed_all}
    expected_units = {
        (launch, recipe)
        for launch in {row.launch for row in parsed_all}
        for recipe in REPLAY_ALIASES
    }
    if units != expected_units:
        raise ProfileError("verified month is missing a declared launch/recipe unit")
    control_here = [
        launch
        for launch in config.launches
        if any(row.launch == launch for row in parsed_all)
        and is_control_month(launch, month)
        and month in control_months(launch)[: config.control_month_count]
    ]
    if not control_here:
        return ()
    if len(control_here) != 1:
        raise ProfileError("a calendar month cannot be a control month for two launches")
    launch = control_here[0]
    primary = [row for row in parsed_all if row.recipe in config.recipes and row.launch == launch]
    cells = []
    recipe_keys: list[tuple[str, ...]] = []
    for recipe in config.recipes:
        cell = _shared_cell_from_verified(
            rows=primary,
            eligible_keys=eligible_keys,
            month=month,
            launch=launch,
            recipe=recipe,
        )
        recipe_keys.append(cell.loan_identifiers)
        cells.append(cell)
    if len(set(recipe_keys)) != 1:
        raise ProfileError("candidate sets are inconsistent across recipes")
    return tuple(cells)


def extract_control_cells_from_month(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    month: str,
    config: ProfileConfig,
    eligible_keys: Sequence[tuple[str, str]] | None = None,
) -> tuple[ControlCell, ...]:
    for row in raw_rows:
        reject_forbidden_profile_fields(row)
    parsed_all = [parse_candidate(row) for row in raw_rows]
    primary = [
        row
        for row in parsed_all
        if row.recipe in config.recipes and row.launch in config.launches
    ]
    control_here = [
        launch
        for launch in config.launches
        if any(row.launch == launch for row in parsed_all)
        and is_control_month(launch, month)
        and month in control_months(launch)[: config.control_month_count]
    ]
    if not control_here:
        return ()
    if len(control_here) != 1:
        raise ProfileError("a calendar month cannot be a control month for two launches")
    launch = control_here[0]
    month_keys = eligible_keys
    if month_keys is None:
        seen: list[tuple[str, str]] = []
        found: set[tuple[str, str]] = set()
        for row in primary:
            if row.launch != launch or row.strategy != "F":
                continue
            key = row.key()
            if key not in found:
                found.add(key)
                seen.append(key)
        month_keys = tuple(seen)
    if not month_keys:
        raise ProfileError("control month has no eligible keys")
    cells = []
    recipe_keys: list[tuple[str, ...]] = []
    for recipe in config.recipes:
        cell = _shared_cell_from_rows(
            rows=primary,
            eligible_keys=month_keys,
            month=month,
            launch=launch,
            recipe=recipe,
        )
        recipe_keys.append(cell.loan_identifiers)
        cells.append(cell)
    if len(set(recipe_keys)) != 1:
        raise ProfileError("candidate sets are inconsistent across recipes")
    return tuple(cells)


def _dispersion(values: Sequence[Fraction]) -> dict[str, str]:
    lowest = min(values)
    highest = max(values)
    mean = sum(values, Fraction(0)) / len(values)
    return {
        "mean": format_fraction(mean),
        "min": format_fraction(lowest),
        "max": format_fraction(highest),
        "range": format_fraction(highest - lowest),
    }


def _score_grid(
    cells: Sequence[ControlCell],
    *,
    config: ProfileConfig,
    memory: ProfileMemory,
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    grid = config.grid_points()
    fraction_sums = [Fraction(0) for _ in grid]
    for cell in cells:
        if cell.n_eligible <= 0:
            raise ProfileError("control cell has incomplete support")
        memory.observe_cell(cell.n_eligible, config.n_grid())
        sorted_p = _sorted_probabilities(cell)
        for index, tau in enumerate(grid):
            selected = selection_count(sorted_p, tau)
            fraction_sums[index] += Fraction(selected, cell.n_eligible)
        del sorted_p
    n_cells = len(cells)
    if n_cells == 0:
        raise ProfileError("control-year support is incomplete")
    mean_reach = tuple(total / n_cells for total in fraction_sums)
    return grid, mean_reach


def _proposal_from_means(
    mean_reach: Sequence[Fraction],
    grid: Sequence[Fraction],
    config: ProfileConfig,
) -> tuple[Fraction, Fraction, Fraction]:
    tau, achieved = _choose_tau(mean_reach, grid, config.target_reach)
    q = round_nearest_ties_down(achieved, config.q_step)
    _reject_degenerate_q(q)
    return tau, q, achieved


def _empty_diagnostics(config: ProfileConfig) -> dict[str, Any]:
    return {
        "recipe_reaches": {recipe: [] for recipe in config.recipes},
        "launch_reaches": {launch: [] for launch in config.launches},
        "quota_fractions": [],
        "boundary_fractions": [],
        "recipe_boundary": 0,
        "cell_rows": [],
    }


def _accumulate_cell_diagnostics(
    state: dict[str, Any],
    cell: ControlCell,
    *,
    tau: Fraction,
    q: Fraction,
) -> None:
    sorted_p = _sorted_probabilities(cell)
    selected = selection_count(sorted_p, tau)
    reach = Fraction(selected, cell.n_eligible)
    equal = sum(1 for item in sorted_p if item == tau)
    quota_k = quota_from_fraction(q, cell.n_eligible)
    quota_reach = Fraction(quota_k, cell.n_eligible)
    state["recipe_reaches"][cell.recipe].append(reach)
    state["launch_reaches"][cell.launch].append(reach)
    state["quota_fractions"].append(quota_reach)
    state["boundary_fractions"].append(Fraction(equal, cell.n_eligible))
    state["recipe_boundary"] += equal
    state["cell_rows"].append(
        {
            "launch": cell.launch,
            "decision_month": cell.decision_month,
            "recipe": cell.recipe,
            "n_eligible": cell.n_eligible,
            "n_selected": selected,
            "reach": format_fraction(reach),
            "boundary_count": equal,
            "quota_k": quota_k,
            "quota_reach": format_fraction(quota_reach),
        }
    )
    del sorted_p


def _finalize_result(
    *,
    config: ProfileConfig,
    memory: ProfileMemory,
    unique_keys: set[tuple[str, str]],
    recipe_observations: int,
    arm_rows: int,
    support_months: Sequence[str],
    grid: Sequence[Fraction],
    mean_reach: Sequence[Fraction],
    tau: Fraction,
    q: Fraction,
    achieved: Fraction,
    diagnostics: Mapping[str, Any],
    n_cells: int,
) -> dict[str, Any]:
    quota_fractions = diagnostics["quota_fractions"]
    boundary_fractions = diagnostics["boundary_fractions"]
    quota_mean = sum(quota_fractions, Fraction(0)) / len(quota_fractions)
    boundary_mean = sum(boundary_fractions, Fraction(0)) / len(boundary_fractions)
    distance = abs(achieved - config.target_reach)
    tie_count = sum(1 for reach in mean_reach if abs(reach - config.target_reach) == distance)
    chosen_index = next(index for index, item in enumerate(grid) if item == tau)
    adjacent = {
        "previous_tau": None if chosen_index == 0 else format_fraction(grid[chosen_index - 1]),
        "previous_mean_reach": None
        if chosen_index == 0
        else format_fraction(mean_reach[chosen_index - 1]),
        "next_tau": None if chosen_index == len(grid) - 1 else format_fraction(grid[chosen_index + 1]),
        "next_mean_reach": None
        if chosen_index == len(grid) - 1
        else format_fraction(mean_reach[chosen_index + 1]),
        "n_grid_points_at_chosen_reach": sum(1 for reach in mean_reach if reach == achieved),
    }
    return {
        "profile_version": PROFILE_VERSION,
        "frozen": False,
        "config": config.to_dict(),
        "support": {
            "n_cells": n_cells,
            "n_control_months": len(support_months),
            "control_months": list(support_months),
            "n_unique_loan_months": len(unique_keys),
            "n_recipe_observations": recipe_observations,
            "n_arm_rows": arm_rows,
            "recipes": list(config.recipes),
            "launches": list(config.launches),
        },
        "proposal": {
            "tau": format_fraction(tau),
            "tau_decimal": exact_decimal_text(tau),
            "q": format_fraction(q),
            "q_decimal": format(Decimal(q.numerator) / Decimal(q.denominator), ".2f"),
            "target_reach": format_fraction(config.target_reach),
            "achieved_mean_reach": format_fraction(achieved),
            "distance_to_target": format_fraction(distance),
            "n_tau_with_equal_distance": tie_count,
            "tie_break": "lower_tau",
            "adjacent": adjacent,
        },
        "dispersion": {
            "by_recipe": {
                recipe: _dispersion(values) for recipe, values in diagnostics["recipe_reaches"].items()
            },
            "by_launch": {
                str(launch): _dispersion(values) for launch, values in diagnostics["launch_reaches"].items()
            },
        },
        "boundary_mass": {
            "equal_cell_mean": format_fraction(boundary_mean),
            "n_recipe_observations_at_tau": diagnostics["recipe_boundary"],
        },
        "quota": {
            "mean_realized_reach_after_flooring": format_fraction(quota_mean),
            "q_minus_achieved_mean_reach": format_fraction(q - achieved),
            "quota_mean_minus_q": format_fraction(quota_mean - q),
            "quota_mean_minus_achieved": format_fraction(quota_mean - achieved),
        },
        "cells": list(diagnostics["cell_rows"]),
        "memory": memory.to_dict(),
        "n_grid": len(grid),
        "loan_counts_pooled_for_tau": False,
    }


def profile_cells(
    cells: Sequence[ControlCell],
    *,
    config: ProfileConfig | None = None,
    memory: ProfileMemory | None = None,
) -> dict[str, Any]:
    """Profile already-extracted control cells. Used by tiny invented pools."""
    chosen = ProfileConfig() if config is None else config
    tracker = ProfileMemory() if memory is None else memory
    observed: dict[tuple[int, str, str], ControlCell] = {}
    unique_keys: set[tuple[str, str]] = set()
    recipe_observations = 0
    for cell in cells:
        key = (cell.launch, cell.decision_month, cell.recipe)
        if key in observed:
            raise ProfileError("control cell is duplicated")
        observed[key] = cell
        recipe_observations += cell.n_eligible
        for loan_identifier in cell.loan_identifiers:
            unique_keys.add((loan_identifier, cell.decision_month))
    _require_complete_support(set(observed), chosen)
    ordered = [observed[key] for key in expected_cell_keys(chosen)]
    grid, mean_reach = _score_grid(ordered, config=chosen, memory=tracker)
    tau, q, achieved = _proposal_from_means(mean_reach, grid, chosen)
    diagnostics = _empty_diagnostics(chosen)
    for cell in ordered:
        _accumulate_cell_diagnostics(diagnostics, cell, tau=tau, q=q)
    support_months = []
    for _, month in control_launch_months(chosen):
        if month not in support_months:
            support_months.append(month)
    return _finalize_result(
        config=chosen,
        memory=tracker,
        unique_keys=unique_keys,
        recipe_observations=recipe_observations,
        arm_rows=recipe_observations * len(STRATEGIES),
        support_months=support_months,
        grid=grid,
        mean_reach=mean_reach,
        tau=tau,
        q=q,
        achieved=achieved,
        diagnostics=diagnostics,
        n_cells=len(observed),
    )


def _month_has_control(month: str, config: ProfileConfig, launches_present: set[int]) -> list[int]:
    return [
        launch
        for launch in config.launches
        if launch in launches_present
        and is_control_month(launch, month)
        and month in control_months(launch)[: config.control_month_count]
    ]


def profile_verified_upstream(
    *,
    verified: VerifiedUpstream,
    expected_pins: Mapping[str, str],
    config: ProfileConfig | None = None,
    eligible_keys_by_month: Mapping[str, Sequence[tuple[str, str]]] | None = None,
) -> dict[str, Any]:
    """Verify the four pins and 16 units, then stream control-year cells."""
    chosen = ProfileConfig() if config is None else config
    rechecked = verify_upstream(stage_dir=verified.stage_dir, expected_pins=expected_pins)
    if rechecked.pins != dict(verified.pins) or rechecked.months != verified.months:
        raise ProfileError("verified upstream identity changed before profiling")
    memory = ProfileMemory()
    grid = chosen.grid_points()
    fraction_sums = [Fraction(0) for _ in grid]
    observed_keys: set[tuple[int, str, str]] = set()
    unique_keys: set[tuple[str, str]] = set()
    recipe_observations = 0
    arm_rows = 0
    support_months: list[str] = []

    for month in rechecked.months:
        raw_rows = read_verified_upstream_month(rechecked, month)
        for row in raw_rows:
            reject_forbidden_profile_fields(row)
        memory.observe_month(len(raw_rows))
        parsed = [parse_candidate(row) for row in raw_rows]
        launches_present = {row.launch for row in parsed}
        primary_maps = filter_primary_rows(raw_rows)
        control_here = _month_has_control(month, chosen, launches_present)
        if not control_here:
            del raw_rows
            del parsed
            del primary_maps
            continue
        if len(control_here) != 1:
            raise ProfileError("a calendar month cannot be a control month for two launches")
        launch = control_here[0]
        if month not in support_months:
            support_months.append(month)
        eligible = None if eligible_keys_by_month is None else tuple(eligible_keys_by_month[month])
        cells = extract_control_cells_from_month(
            primary_maps,
            month=month,
            config=chosen,
            eligible_keys=eligible,
        )
        arm_rows += sum(
            1
            for row in parsed
            if row.launch == launch and row.recipe in chosen.recipes
        )
        for cell in cells:
            key = (cell.launch, cell.decision_month, cell.recipe)
            if key in observed_keys:
                raise ProfileError("control cell is duplicated")
            observed_keys.add(key)
            recipe_observations += cell.n_eligible
            for loan_identifier in cell.loan_identifiers:
                unique_keys.add((loan_identifier, cell.decision_month))
            memory.observe_cell(cell.n_eligible, chosen.n_grid())
            sorted_p = _sorted_probabilities(cell)
            for index, tau in enumerate(grid):
                selected = selection_count(sorted_p, tau)
                fraction_sums[index] += Fraction(selected, cell.n_eligible)
            del sorted_p
        del cells
        del raw_rows
        del parsed
        del primary_maps

    _require_complete_support(observed_keys, chosen)
    n_cells = len(observed_keys)
    mean_reach = tuple(total / n_cells for total in fraction_sums)
    tau, q, achieved = _proposal_from_means(mean_reach, grid, chosen)

    diagnostics = _empty_diagnostics(chosen)
    for month in rechecked.months:
        raw_rows = read_verified_upstream_month(rechecked, month)
        parsed = [parse_candidate(row) for row in raw_rows]
        launches_present = {row.launch for row in parsed}
        control_here = _month_has_control(month, chosen, launches_present)
        if not control_here:
            del raw_rows
            del parsed
            continue
        primary_maps = filter_primary_rows(raw_rows)
        eligible = None if eligible_keys_by_month is None else tuple(eligible_keys_by_month[month])
        cells = extract_control_cells_from_month(
            primary_maps,
            month=month,
            config=chosen,
            eligible_keys=eligible,
        )
        for cell in cells:
            memory.peak_cells_resident = max(memory.peak_cells_resident, 1)
            _accumulate_cell_diagnostics(diagnostics, cell, tau=tau, q=q)
        del cells
        del raw_rows
        del parsed
        del primary_maps

    result = _finalize_result(
        config=chosen,
        memory=memory,
        unique_keys=unique_keys,
        recipe_observations=recipe_observations,
        arm_rows=arm_rows,
        support_months=support_months,
        grid=grid,
        mean_reach=mean_reach,
        tau=tau,
        q=q,
        achieved=achieved,
        diagnostics=diagnostics,
        n_cells=n_cells,
    )
    result["upstream_pins"] = dict(rechecked.pins)
    result["upstream_run_id"] = rechecked.run_id
    result["filtered_after_verification"] = True
    result["n_upstream_units_verified"] = 16
    return result


def profile_synthetic_stage(
    *,
    stage_dir: Path,
    expected_pins: Mapping[str, str],
    config: ProfileConfig | None = None,
    eligible_keys_by_month: Mapping[str, Sequence[tuple[str, str]]] | None = None,
) -> dict[str, Any]:
    verified = verify_upstream(stage_dir=stage_dir, expected_pins=expected_pins)
    return profile_verified_upstream(
        verified=verified,
        expected_pins=expected_pins,
        config=config,
        eligible_keys_by_month=eligible_keys_by_month,
    )
