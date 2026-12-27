"""M4.2 configurable control-year profile contracts.

Synthetic exercise only. Numeric proposals stay parameterized. No real
policy freeze, outcome access or membership staging.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any, Mapping

from credit_risk.portfolio_decisioning.m41_contract import (
    DECLARED_LAUNCHES,
    NUMERIC_SEMANTICS_VERSION,
    PRIMARY_ALIASES,
    STRATEGIES,
    ContractError,
    declared_decimal,
    declared_proportion,
)

PROFILE_VERSION = "m4.2-control-year-profile-v1"
NUMERIC_SEMANTICS_VERSION = NUMERIC_SEMANTICS_VERSION
PRIMARY_ALIASES = PRIMARY_ALIASES
DECLARED_LAUNCHES = DECLARED_LAUNCHES
STRATEGIES = STRATEGIES

DEFAULT_GRID_START = 1
DEFAULT_GRID_END = 9999
DEFAULT_GRID_DENOMINATOR = 10000
DEFAULT_TARGET_NUMERATOR = 4
DEFAULT_TARGET_DENOMINATOR = 5
DEFAULT_Q_STEP = Decimal("0.01")
DEFAULT_CONTROL_MONTHS = 12
EXPECTED_FULL_CELLS = 144

FORBIDDEN_PROFILE_FIELDS: tuple[str, ...] = (
    "outcome_state",
    "binary_label",
    "resolution",
    "y",
    "event",
    "label",
    "followup",
    "future",
    "maintenance_result",
    "maintenance_contrast",
    "scenario_value",
    "gain",
    "loss",
    "payoff",
    "economic_value",
)

MEMORY_BOUND = (
    "One monthly verified partition, one control cell of shared probabilities, "
    "sorted-search selection counts and 9999 rational grid accumulators. No "
    "loan-by-threshold matrix, full-history loan list or outcome join."
)


class ProfileError(ContractError):
    """Safe profile failure. Messages never include row contents."""


def fraction_from_declared(value: Any, label: str) -> Fraction:
    amount = declared_decimal(value, label)
    return Fraction(amount)


def require_open_unit_fraction(value: Any, label: str) -> Fraction:
    amount = declared_proportion(value, label)
    return Fraction(amount)


def reject_forbidden_profile_fields(row: Mapping[str, Any]) -> None:
    lowered = {str(name).strip().lower() for name in row}
    for field in FORBIDDEN_PROFILE_FIELDS:
        if field in lowered:
            raise ProfileError("profile input contains outcome, maintenance or economic information")


@dataclass(frozen=True)
class ProfileConfig:
    """Configurable proposed rule. Values are proposals, not a freeze."""

    launches: tuple[int, ...] = DECLARED_LAUNCHES
    recipes: tuple[str, ...] = PRIMARY_ALIASES
    control_month_count: int = DEFAULT_CONTROL_MONTHS
    grid_start: int = DEFAULT_GRID_START
    grid_end: int = DEFAULT_GRID_END
    grid_denominator: int = DEFAULT_GRID_DENOMINATOR
    target_reach: Fraction = Fraction(DEFAULT_TARGET_NUMERATOR, DEFAULT_TARGET_DENOMINATOR)
    q_step: Fraction = Fraction(1, 100)
    expected_cells: int | None = EXPECTED_FULL_CELLS
    require_full_upstream_calendar: bool = True

    def grid_points(self) -> tuple[Fraction, ...]:
        if self.grid_start < 1 or self.grid_end < self.grid_start:
            raise ProfileError("threshold grid is empty or malformed")
        if self.grid_denominator <= 1:
            raise ProfileError("threshold grid denominator is malformed")
        return tuple(
            Fraction(k, self.grid_denominator) for k in range(self.grid_start, self.grid_end + 1)
        )

    def n_grid(self) -> int:
        return self.grid_end - self.grid_start + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_version": PROFILE_VERSION,
            "numeric_semantics_version": NUMERIC_SEMANTICS_VERSION,
            "launches": list(self.launches),
            "recipes": list(self.recipes),
            "control_month_count": self.control_month_count,
            "grid_start": self.grid_start,
            "grid_end": self.grid_end,
            "grid_denominator": self.grid_denominator,
            "target_reach": f"{self.target_reach.numerator}/{self.target_reach.denominator}",
            "q_step": f"{self.q_step.numerator}/{self.q_step.denominator}",
            "expected_cells": self.expected_cells,
            "threshold_rule": "strict_decimal_probability_less_than_tau",
            "cell_weight": "equal_launch_month_recipe",
            "tau_objective": "minimize_absolute_distance_to_target",
            "tau_tie_break": "lower_tau",
            "q_rounding": "nearest_step_ties_down",
            "shared_probability": "one_fcr_probability_per_loan_recipe",
            "overlap_rule": "control_launch_only",
            "frozen": False,
        }


def build_profile_config(
    *,
    launches: tuple[int, ...] | None = None,
    recipes: tuple[str, ...] | None = None,
    control_month_count: int = DEFAULT_CONTROL_MONTHS,
    grid_start: int = DEFAULT_GRID_START,
    grid_end: int = DEFAULT_GRID_END,
    grid_denominator: int = DEFAULT_GRID_DENOMINATOR,
    target_reach: Any = Fraction(DEFAULT_TARGET_NUMERATOR, DEFAULT_TARGET_DENOMINATOR),
    q_step: Any = DEFAULT_Q_STEP,
    expected_cells: int | None = EXPECTED_FULL_CELLS,
    require_full_upstream_calendar: bool = True,
) -> ProfileConfig:
    chosen_launches = DECLARED_LAUNCHES if launches is None else tuple(int(item) for item in launches)
    chosen_recipes = PRIMARY_ALIASES if recipes is None else tuple(str(item) for item in recipes)
    if not chosen_launches:
        raise ProfileError("at least one launch is required")
    if not chosen_recipes:
        raise ProfileError("at least one recipe is required")
    if any(item not in DECLARED_LAUNCHES for item in chosen_launches):
        raise ProfileError("profile launch is not an authorized development launch")
    if any(item not in PRIMARY_ALIASES for item in chosen_recipes):
        raise ProfileError("profile recipe is not a primary M4 recipe")
    if control_month_count < 1:
        raise ProfileError("control month count must be positive")
    if isinstance(target_reach, Fraction):
        target = target_reach
    else:
        target = require_open_unit_fraction(target_reach, "target reach")
    if not Fraction(0) < target < Fraction(1):
        raise ProfileError("target reach must lie in (0, 1)")
    if isinstance(q_step, Fraction):
        step = q_step
    else:
        step = fraction_from_declared(q_step, "q rounding step")
    if step <= 0 or step >= 1:
        raise ProfileError("q rounding step must lie in (0, 1)")
    config = ProfileConfig(
        launches=chosen_launches,
        recipes=chosen_recipes,
        control_month_count=control_month_count,
        grid_start=int(grid_start),
        grid_end=int(grid_end),
        grid_denominator=int(grid_denominator),
        target_reach=target,
        q_step=step,
        expected_cells=expected_cells,
        require_full_upstream_calendar=require_full_upstream_calendar,
    )
    config.grid_points()
    return config
