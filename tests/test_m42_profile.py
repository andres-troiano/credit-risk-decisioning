"""Synthetic M4.2 control-year profiling checks."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from credit_risk.portfolio_decisioning.m41_seal import SealError, verify_upstream, write_synthetic_upstream
from credit_risk.portfolio_decisioning.m42_contract import ProfileError, build_profile_config
from credit_risk.portfolio_decisioning.m42_engine import run_synthetic_control_profile
from credit_risk.portfolio_decisioning.m42_profile import (
    ControlCell,
    extract_control_cells_from_month,
    profile_cells,
    profile_synthetic_stage,
    reject_profile_request,
    round_nearest_ties_down,
)
from m41_fixtures import candidate_row, full_calendar_fixture
from m42_reference import (
    boundary_mean,
    choose_tau,
    equal_cell_mean,
    pooled_mean,
    quota_mean,
    round_nearest_ties_down as reference_round,
)


def _tiny_config(**overrides):
    payload = {
        "launches": (2008,),
        "recipes": ("RCS-01", "WOE-01"),
        "control_month_count": 1,
        "expected_cells": 2,
        "require_full_upstream_calendar": False,
    }
    payload.update(overrides)
    return build_profile_config(**payload)


def _cell(recipe: str, probabilities: list[float], *, launch: int = 2008, month: str = "2008-01") -> ControlCell:
    identifiers = tuple(f"SYN-{recipe}-{index:02d}" for index in range(len(probabilities)))
    return ControlCell(
        launch=launch,
        decision_month=month,
        recipe=recipe,
        loan_identifiers=identifiers,
        probabilities=tuple(probabilities),
    )


def _rows_for_month(
    *,
    month: str,
    launch: int,
    recipes: tuple[str, ...],
    probabilities: dict[str, list[float]],
    strategies: tuple[str, ...] = ("F", "C", "R"),
    mutate_strategy: tuple[str, float] | None = None,
) -> list[dict]:
    rows = []
    n = len(next(iter(probabilities.values())))
    for recipe in recipes:
        for strategy in strategies:
            for index, probability in enumerate(probabilities[recipe]):
                p_value = probability
                if mutate_strategy is not None and strategy == mutate_strategy[0] and index == 0:
                    p_value = mutate_strategy[1]
                rows.append(
                    candidate_row(
                        loan_identifier=f"SYN-{month}-{index:02d}",
                        decision_month=month,
                        launch=launch,
                        recipe=recipe,
                        strategy=strategy,
                        oriented_margin=-1.0 + 0.2 * index,
                        predicted_probability=p_value,
                        entry_upb=f"{100 + index}.00",
                    )
                )
    assert n
    return rows


def test_unequal_cells_equal_weight_differs_from_pooling() -> None:
    cells = [
        _cell("RCS-01", [0.25, 0.75, 0.75, 0.75, 0.75]),
        _cell("WOE-01", [0.25, 0.25]),
    ]
    config = _tiny_config()
    result = profile_cells(cells, config=config)
    reference = choose_tau([cell.probabilities for cell in cells])
    pooled = choose_tau([cell.probabilities for cell in cells], pool_loans=True)
    assert result["proposal"]["tau"] == f"{reference['tau'].numerator}/{reference['tau'].denominator}"
    assert result["proposal"]["achieved_mean_reach"] == (
        f"{reference['achieved_mean_reach'].numerator}/{reference['achieved_mean_reach'].denominator}"
    )
    assert reference["tau"] != pooled["tau"] or reference["achieved_mean_reach"] != pooled["achieved_mean_reach"]
    tau = reference["tau"]
    assert equal_cell_mean([cell.probabilities for cell in cells], tau) != pooled_mean(
        [cell.probabilities for cell in cells], tau
    )
    assert result["loan_counts_pooled_for_tau"] is False


def test_equality_at_grid_point_is_strict() -> None:
    cells = [
        _cell("RCS-01", [0.4999, 0.5, 0.5001]),
        _cell("WOE-01", [0.4999, 0.5, 0.5001]),
    ]
    config = _tiny_config()
    result = profile_cells(cells, config=config)
    tau = Fraction(5000, 10000)
    reach = equal_cell_mean([cell.probabilities for cell in cells], tau)
    assert reach == Fraction(1, 3)
    reference = choose_tau([cell.probabilities for cell in cells])
    assert result["proposal"]["tau"] == f"{reference['tau'].numerator}/{reference['tau'].denominator}"
    chosen = Fraction(result["proposal"]["tau"])
    if chosen == tau:
        assert Fraction(result["proposal"]["achieved_mean_reach"]) == Fraction(1, 3)


def test_flat_region_and_equidistant_candidates_prefer_lower_tau() -> None:
    cells = [
        _cell("RCS-01", [0.10, 0.20, 0.30, 0.90, 0.95]),
        _cell("WOE-01", [0.10, 0.20, 0.30, 0.90, 0.95]),
    ]
    config = _tiny_config()
    result = profile_cells(cells, config=config)
    reference = choose_tau([cell.probabilities for cell in cells])
    assert Fraction(result["proposal"]["tau"]) == reference["tau"]
    # Reach stays 3/5 on the flat band (0.30, 0.90], then becomes 4/5.
    assert Fraction(result["proposal"]["achieved_mean_reach"]) == Fraction(4, 5)
    assert Fraction(result["proposal"]["tau"]) == Fraction(9001, 10000)
    # Target 0.70 is equidistant from the 3/5 and 4/5 plateaus.
    mid = build_profile_config(
        launches=(2008,),
        recipes=("RCS-01", "WOE-01"),
        control_month_count=1,
        expected_cells=2,
        target_reach="0.70",
        require_full_upstream_calendar=False,
    )
    tied = profile_cells(cells, config=mid)
    tied_ref = choose_tau([cell.probabilities for cell in cells], target=Fraction(7, 10))
    assert Fraction(tied["proposal"]["tau"]) == tied_ref["tau"]
    assert tied_ref["distance"] == Fraction(1, 10)
    assert Fraction(tied["proposal"]["achieved_mean_reach"]) == Fraction(3, 5)
    assert tied_ref["tau"] == Fraction(3001, 10000)
    # Every tau in the winning flat region has the same mean; the lower edge wins.
    assert equal_cell_mean([cell.probabilities for cell in cells], Fraction(3001, 10000)) == Fraction(3, 5)
    assert equal_cell_mean([cell.probabilities for cell in cells], Fraction(9000, 10000)) == Fraction(3, 5)


def test_half_percentage_point_rounding_ties_down() -> None:
    assert round_nearest_ties_down(Fraction(161, 200)) == Fraction(80, 100)
    assert reference_round(Fraction(161, 200)) == Fraction(4, 5)
    assert round_nearest_ties_down(Fraction(805, 1000)) == Fraction(80, 100)
    cells = [
        _cell("RCS-01", [0.10] * 16 + [0.90] * 4),
        _cell("WOE-01", [0.10] * 81 + [0.90] * 19),
    ]
    config = _tiny_config(target_reach="0.805")
    result = profile_cells(cells, config=config)
    reference = choose_tau([cell.probabilities for cell in cells], target=Fraction(805, 1000))
    assert Fraction(result["proposal"]["achieved_mean_reach"]) == Fraction(161, 200)
    assert reference["achieved_mean_reach"] == Fraction(161, 200)
    assert Fraction(result["proposal"]["q"]) == Fraction(4, 5)
    assert result["proposal"]["q_decimal"] == "0.80"


def test_floor_effects_and_rounding_gap() -> None:
    cells = [
        _cell("RCS-01", [0.10, 0.20, 0.90]),
        _cell("WOE-01", [0.10, 0.20, 0.90]),
    ]
    config = _tiny_config(target_reach="0.67")
    result = profile_cells(cells, config=config)
    q = Fraction(result["proposal"]["q"])
    expected_quota = quota_mean([cell.probabilities for cell in cells], q)
    assert Fraction(result["quota"]["mean_realized_reach_after_flooring"]) == expected_quota
    assert expected_quota != q or Fraction(result["quota"]["quota_mean_minus_q"]) == 0
    assert "q_minus_achieved_mean_reach" in result["quota"]


def test_shuffled_input_matches_reference() -> None:
    probabilities = {
        "RCS-01": [0.11, 0.22, 0.33, 0.44],
        "WOE-01": [0.15, 0.25, 0.35, 0.45],
    }
    rows = _rows_for_month(
        month="2008-01",
        launch=2008,
        recipes=("RCS-01", "WOE-01"),
        probabilities=probabilities,
    )
    shuffled = list(reversed(rows))
    config = _tiny_config()
    left = extract_control_cells_from_month(rows, month="2008-01", config=config)
    right = extract_control_cells_from_month(shuffled, month="2008-01", config=config)
    left_result = profile_cells(left, config=config)
    right_result = profile_cells(right, config=config)
    reference = choose_tau([cell.probabilities for cell in left])
    assert left_result["proposal"] == right_result["proposal"]
    assert Fraction(left_result["proposal"]["tau"]) == reference["tau"]


def test_missing_cells_mismatched_arms_and_out_of_scope_are_rejected() -> None:
    config = _tiny_config()
    with pytest.raises(ProfileError):
        profile_cells([_cell("RCS-01", [0.1, 0.2])], config=config)
    rows = _rows_for_month(
        month="2008-01",
        launch=2008,
        recipes=("RCS-01", "WOE-01"),
        probabilities={"RCS-01": [0.1, 0.2], "WOE-01": [0.1, 0.2]},
        mutate_strategy=("R", 0.3),
    )
    with pytest.raises(Exception):
        extract_control_cells_from_month(rows, month="2008-01", config=config)
    with pytest.raises(ProfileError):
        reject_profile_request(include_outcomes=True)
    with pytest.raises(ProfileError):
        reject_profile_request(include_maintenance=True)
    with pytest.raises(ProfileError):
        reject_profile_request(include_economics=True)
    with pytest.raises(ProfileError):
        reject_profile_request(launch=2008, month="2009-03", config=config)
    with pytest.raises(ProfileError):
        reject_profile_request(recipe="LIN-01")
    with pytest.raises(Exception):
        reject_profile_request(launch=2008, month="2018-10", config=config)
    poisoned = _rows_for_month(
        month="2008-01",
        launch=2008,
        recipes=("RCS-01", "WOE-01"),
        probabilities={"RCS-01": [0.1, 0.2], "WOE-01": [0.1, 0.2]},
    )
    poisoned[0] = dict(poisoned[0])
    poisoned[0]["outcome_state"] = "E"
    with pytest.raises(ProfileError):
        extract_control_cells_from_month(poisoned, month="2008-01", config=config)


def test_overlap_uses_control_launch_only() -> None:
    control_rows = _rows_for_month(
        month="2010-01",
        launch=2010,
        recipes=("RCS-01", "WOE-01"),
        probabilities={"RCS-01": [0.12, 0.34], "WOE-01": [0.12, 0.34]},
    )
    older_rows = _rows_for_month(
        month="2010-01",
        launch=2008,
        recipes=("RCS-01", "WOE-01"),
        probabilities={"RCS-01": [0.91, 0.92], "WOE-01": [0.91, 0.92]},
    )
    config = build_profile_config(
        launches=(2008, 2010),
        recipes=("RCS-01", "WOE-01"),
        control_month_count=1,
        expected_cells=4,
        require_full_upstream_calendar=False,
    )
    # Only January is configured as the control month, so 2010-01 contributes
    # through launch 2010. Launch 2008 control support remains missing.
    mixed = control_rows + older_rows
    extracted = extract_control_cells_from_month(mixed, month="2010-01", config=config)
    assert {cell.launch for cell in extracted} == {2010}
    assert extracted[0].probabilities == (0.12, 0.34)


def test_degenerate_q_and_incomplete_support_stop() -> None:
    cells = [
        _cell("RCS-01", [0.99, 0.99]),
        _cell("WOE-01", [0.99, 0.99]),
    ]
    config = _tiny_config(target_reach="0.01")
    with pytest.raises(ProfileError):
        profile_cells(cells, config=config)


def test_full_synthetic_calendar_profile_and_damaged_excluded_unit(tmp_path: Path) -> None:
    fixture = full_calendar_fixture(n_loans=4)
    staged = run_synthetic_control_profile(
        tmp_root=tmp_path / "ok",
        months=fixture["months"],
        eligible_keys_by_month=fixture["eligible_keys_by_month"],
    )
    profile = staged["profile"]
    assert profile["support"]["n_cells"] == 144
    assert profile["support"]["n_unique_loan_months"] == 192
    assert profile["support"]["n_recipe_observations"] == 576
    assert profile["support"]["n_arm_rows"] == 1728
    assert profile["n_upstream_units_verified"] == 16
    assert profile["filtered_after_verification"] is True
    assert profile["frozen"] is False
    assert profile["memory"]["peak_cells_resident"] == 1
    assert profile["memory"]["loan_threshold_matrix_entries"] == 0
    assert profile["memory"]["peak_cell_loans"] <= 4
    recipes = set(profile["support"]["recipes"])
    assert recipes == {"RCS-01", "WOE-01", "LGB-04"}
    launches = {row["launch"] for row in profile["cells"]}
    assert launches == {2008, 2010, 2013, 2016}
    months_2010 = {row["decision_month"] for row in profile["cells"] if row["launch"] == 2010}
    assert "2010-01" in months_2010
    assert all(row["launch"] != 2008 or not row["decision_month"].startswith("2010") for row in profile["cells"])

    extracted = []
    config = build_profile_config()
    for month, rows in fixture["months"].items():
        extracted.extend(
            extract_control_cells_from_month(
                rows,
                month=month,
                config=config,
                eligible_keys=fixture["eligible_keys_by_month"][month],
            )
        )
    assert len(extracted) == 144
    reference = choose_tau([cell.probabilities for cell in extracted])
    assert Fraction(profile["proposal"]["tau"]) == reference["tau"]
    assert Fraction(profile["proposal"]["q"]) == reference["q"]
    tau = reference["tau"]
    q = reference["q"]
    pools = [cell.probabilities for cell in extracted]
    assert Fraction(profile["boundary_mass"]["equal_cell_mean"]) == boundary_mean(pools, tau)
    assert Fraction(profile["quota"]["mean_realized_reach_after_flooring"]) == quota_mean(pools, q)

    with pytest.raises((SealError, Exception)):
        run_synthetic_control_profile(
            tmp_root=tmp_path / "lin01",
            months=fixture["months"],
            eligible_keys_by_month=fixture["eligible_keys_by_month"],
            corrupt_lin01=True,
        )

    pins = dict(staged["upstream_pins"])
    pins["prediction_seal"] = "0" * 64
    with pytest.raises(SealError):
        profile_synthetic_stage(
            stage_dir=staged["upstream_dir"],
            expected_pins=pins,
            eligible_keys_by_month=fixture["eligible_keys_by_month"],
        )


def test_each_upstream_pin_blocks_profile(tmp_path: Path) -> None:
    fixture = full_calendar_fixture(n_loans=4)
    upstream = tmp_path / "upstream"
    pins = write_synthetic_upstream(out_dir=upstream, months=fixture["months"])
    verify_upstream(stage_dir=upstream, expected_pins=pins)
    for role in ("prepared_config", "seal_config", "prediction_seal", "stage_bind"):
        bad = dict(pins)
        bad[role] = "1" * 64
        with pytest.raises(SealError):
            profile_synthetic_stage(stage_dir=upstream, expected_pins=bad)
