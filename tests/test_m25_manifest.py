"""Synthetic M2.5 candidate-manifest and selection tests. No private inputs."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.predictive_benchmark.m21_identity import expected_historical_lineage
from credit_risk.predictive_benchmark.m22_logit import DEFAULT_MAX_ITER, fit_logit
from credit_risk.predictive_benchmark.m22_logistic import fit_logistic
from credit_risk.predictive_benchmark.m22_scorecard import ScorecardSettings, _fit_logit_helper
from credit_risk.predictive_benchmark.m24_calibration import mapping_settings
from credit_risk.predictive_benchmark.m25_manifest import (
    ADDITIVE_MAX_ITER,
    IMPLEMENTATION_FILES,
    LIGHTGBM_GRID,
    LOGISTIC_L2,
    MANIFEST_VERSION,
    N_BASE_RECIPES,
    N_SCHEDULED_FITS,
    RECIPE_VERSION,
    SELECTION_ABS_TOL,
    SPECIFICATION_ORDER,
    ManifestError,
    ManifestIntegrityError,
    build_candidate_grid,
    build_manifest,
    expected_calendar,
    freeze_manifest,
    load_frozen_manifest,
    scorecard_settings_for,
    select_specification,
    validate_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def _copy_public_root(tmp_path: Path) -> Path:
    for relative in IMPLEMENTATION_FILES:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    shutil.copy2(ROOT / "uv.lock", tmp_path / "uv.lock")
    return tmp_path


def _prob_for_loss(loss: float, label: int) -> float:
    if label == 1:
        probability = math.exp(-loss)
    else:
        probability = 1.0 - math.exp(-loss)
    return min(max(probability, 1e-12), 1.0 - 1e-12)


def _row(loan: str, month: str, *, label: int | None, loss: float | None) -> dict:
    payload = {
        "loan_identifier": loan,
        "decision_month": month,
        "binary_label": label,
    }
    if loss is None:
        payload["predicted_probability"] = 0.2 if label == 0 else 0.8
    else:
        payload["predicted_probability"] = _prob_for_loss(loss, 0 if label is None else int(label))
    return payload


def _complete_update(
    *,
    eligible: list[dict],
    resolved: list[dict],
    base_success: bool = True,
    primary_success: bool = True,
    diagnostic_success: bool = True,
    claimed_complete: bool = True,
) -> dict:
    return {
        "base_success": base_success,
        "primary_success": primary_success,
        "diagnostic_success": diagnostic_success,
        "sensitivity_success": True,
        "claimed_complete": claimed_complete,
        "eligible": eligible,
        "resolved": resolved,
    }


def _linear_candidates(
    losses: dict[str, float],
    *,
    updates: tuple[int, ...] = (2008,),
    month: str = "2008-01",
    extra_unresolved: bool = True,
    incomplete: set[str] | None = None,
    diagnostic_fail: set[str] | None = None,
    month_losses: dict[str, dict[str, list[tuple[str, str, int, float]]]] | None = None,
) -> tuple[list[dict], dict[int, list[tuple[str, str]]], dict[int, list[tuple[str, str]]]]:
    incomplete = incomplete or set()
    diagnostic_fail = diagnostic_fail or set()
    candidates = []
    expected_eligible: dict[int, list[tuple[str, str]]] = {year: [] for year in updates}
    expected_resolved: dict[int, list[tuple[str, str]]] = {year: [] for year in updates}
    for alias in ("LIN-01", "LIN-02", "LIN-03"):
        candidate_updates = {}
        for year in updates:
            if month_losses is not None:
                rows = month_losses[alias][str(year)]
                eligible_rows = [
                    _row(loan, decision_month, label=label, loss=loss)
                    for loan, decision_month, label, loss in rows
                ]
                resolved_rows = [row for row, item in zip(eligible_rows, rows) if item[2] in {0, 1}]
            else:
                resolved_rows = [_row("L1", month, label=0, loss=losses[alias])]
                eligible_rows = list(resolved_rows)
                if extra_unresolved:
                    eligible_rows.append(_row("U1", month, label=None, loss=losses[alias]))
            failed = alias in incomplete
            if not expected_eligible[year]:
                expected_eligible[year] = [
                    (row["loan_identifier"], row["decision_month"]) for row in eligible_rows
                ]
                expected_resolved[year] = [
                    (row["loan_identifier"], row["decision_month"]) for row in resolved_rows
                ]
            candidate_updates[year] = _complete_update(
                eligible=[] if failed else eligible_rows,
                resolved=[] if failed else resolved_rows,
                base_success=not failed,
                primary_success=not failed,
                diagnostic_success=alias not in diagnostic_fail,
                claimed_complete=not failed,
            )
        candidates.append({"alias": alias, "specification": "linear", "updates": candidate_updates})
    return candidates, expected_eligible, expected_resolved


def test_grid_cardinality_uniqueness_and_matched_penalties() -> None:
    grid = build_candidate_grid()
    recipes = [item for specification in SPECIFICATION_ORDER for item in grid[specification]]
    assert len(recipes) == N_BASE_RECIPES == 18
    assert [item["alias"] for item in grid["linear"]] == ["LIN-01", "LIN-02", "LIN-03"]
    assert [item["alias"] for item in grid["spline"]] == ["RCS-01", "RCS-02", "RCS-03"]
    assert [item["alias"] for item in grid["scorecard"]] == ["WOE-01", "WOE-02", "WOE-03", "WOE-04"]
    assert [item["alias"] for item in grid["lightgbm"]] == [row[0] for row in LIGHTGBM_GRID]
    assert len({item["alias"] for item in recipes}) == 18
    assert len({item["candidate_id"] for item in recipes}) == 18
    assert [item["l2"] for item in grid["linear"]] == list(LOGISTIC_L2)
    assert [item["l2"] for item in grid["spline"]] == list(LOGISTIC_L2)
    assert [item["l2"] for item in grid["linear"]] == [item["l2"] for item in grid["spline"]]
    assert all(item["max_iter"] == ADDITIVE_MAX_ITER for item in grid["linear"] + grid["spline"] + grid["scorecard"])
    assert all(item["settings"]["max_iter"] == str(ADDITIVE_MAX_ITER) for item in grid["linear"])
    trees = {
        (
            item["booster_params"]["num_leaves"],
            item["booster_params"]["max_depth"],
            item["booster_params"]["min_data_in_leaf"],
            item["booster_params"]["lambda_l2"],
            item["num_boost_round"],
        )
        for item in grid["lightgbm"]
    }
    assert trees == {
        (15, 4, 1000, 10.0, 75),
        (15, 4, 1000, 10.0, 150),
        (15, 4, 500, 5.0, 75),
        (15, 4, 500, 5.0, 150),
        (31, 5, 1000, 10.0, 75),
        (31, 5, 1000, 10.0, 150),
        (31, 5, 500, 5.0, 75),
        (31, 5, 500, 5.0, 150),
    }
    assert grid["lightgbm"][3]["alias"] == "LGB-04"
    assert grid["lightgbm"][3]["pilot_hyperparameters"] is True
    assert grid["scorecard"][0]["profile"] == "conservative"
    assert grid["scorecard"][0]["settings"]["max_ordinary_bins"] == "5"
    assert grid["scorecard"][2]["settings"]["max_ordinary_bins"] == "8"
    assert grid["scorecard"][0]["evidence_scaled"] is False
    assert DEFAULT_MAX_ITER == 1000


def test_calendar_bounds_and_scheduled_fits() -> None:
    calendar = expected_calendar()
    assert calendar["updates"] == list(range(2008, 2019))
    assert calendar["n_updates"] == 11
    assert calendar["n_unique_scoring_months"] == 129
    assert calendar["scoring_start"] == "2008-01"
    assert calendar["scoring_end"] == "2018-09"
    assert calendar["unique_scoring_months"][0] == "2008-01"
    assert calendar["unique_scoring_months"][-1] == "2018-09"
    assert "2018-10" not in calendar["unique_scoring_months"]
    payload = build_manifest(ROOT)
    assert payload["n_scheduled_fits"] == N_SCHEDULED_FITS == 198
    assert len(payload["scheduled_fits"]) == 198
    assert payload["calendar"]["maturity_offset_months"] == 27
    assert payload["calendar"]["train_months"] == 60
    assert payload["calendar"]["calibration_months"] == 12
    assert payload["seed"] == 42
    assert payload["term_levels"] == ["120", "180", "240", "300", "360", "other_valid", "missing"]
    assert payload["cross_checks"]["eligible_loans"] == 537925
    assert payload["cross_checks"]["resolved_loans"] == 537105
    assert payload["lineage"]["accepted_preflight"] == "preflight_20261225T170518Z"
    assert payload["lineage"]["accepted_pilot"] == "pilot_2018_20261225T171626Z"
    assert payload["lineage"]["lightgbm_reporting_semantics"]["historical_counts_overwritten"] is False
    assert mapping_settings()["review_before_m25_freeze"] is True
    assert payload["mapping"]["accepted_for_m25_freeze"] is True
    assert payload["mapping"]["event_count_gate"] is None
    assert payload["mapping"]["upper_slope_cutoff"] is None
    assert payload["mapping"]["safeguard_eps"] == 1e-12


def test_factories_pass_declared_budget_to_real_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []

    def capture_logit(*args, **kwargs):
        seen.append(int(kwargs["max_iter"]))
        return fit_logit(*args, **kwargs)

    monkeypatch.setattr("credit_risk.predictive_benchmark.m22_logistic.fit_logit", capture_logit)
    monkeypatch.setattr("credit_risk.predictive_benchmark.m22_logit.fit_logit", capture_logit)

    predictors = []
    labels = []
    keys = []
    for index in range(12):
        keys.append(KeyRow(f"S{index}", "2008-01"))
        labels.append(index % 2)
        predictors.append(
            {
                "classic_fico": str(640 + index),
                "original_ltv": str(70 + index),
                "original_dti": str(20 + index),
                "original_principal": str(150000 + index * 1000),
                "contractual_rate": f"{3.5 + index * 0.05:.2f}",
                "original_term": "360",
                "loan_purpose": "P",
                "occupancy_status": "P",
                "borrower_count": "one",
                "entry_age": str(index % 8),
            }
        )
    fit_logistic(
        keys,
        predictors,
        labels,
        specification="linear",
        l2=1e-4,
        lineage=expected_historical_lineage(),
        update_year=2008,
        seed=42,
        max_iter=ADDITIVE_MAX_ITER,
    )
    settings = scorecard_settings_for("conservative", 1e-4)
    evidence = [[float(index)] * 10 for index in range(12)]
    _fit_logit_helper(evidence, [index % 2 for index in range(12)], settings)
    assert seen == [ADDITIVE_MAX_ITER, ADDITIVE_MAX_ITER]
    assert isinstance(settings, ScorecardSettings)
    assert settings.max_iter == 5000


def test_deterministic_round_trip_tamper_and_overwrite(tmp_path: Path) -> None:
    root = _copy_public_root(tmp_path)
    first = build_manifest(root)
    second = build_manifest(root)
    assert first["content_digest"] == second["content_digest"]
    frozen = freeze_manifest(
        root,
        expected_run_id="20261224T165250Z_full",
        stamp="TESTSTAMP",
        require_lineage_files=False,
    )
    path = Path(frozen["output_dir"]) / "manifest.json"
    loaded = load_frozen_manifest(path, expected_digest=frozen["content_digest"])
    assert loaded["manifest_version"] == MANIFEST_VERSION
    assert loaded["recipe_version"] == RECIPE_VERSION
    assert loaded["content_digest"] == first["content_digest"]
    with pytest.raises(ManifestError, match="existing freeze"):
        freeze_manifest(
            root,
            expected_run_id="20261224T165250Z_full",
            stamp="OTHER",
            require_lineage_files=False,
        )
    tampered = json.loads(path.read_text())
    tampered["seed"] = 7
    path.write_text(json.dumps(tampered))
    with pytest.raises(ManifestIntegrityError, match="digest"):
        load_frozen_manifest(path, expected_digest=frozen["content_digest"])
    with pytest.raises(ManifestIntegrityError, match="digest"):
        validate_manifest(first, expected_digest="0" * 64)
    sidecar_only = json.loads((Path(frozen["output_dir"]) / "manifest.json").read_text())
    sidecar_only["content_digest"] = "0" * 64
    with pytest.raises(ManifestIntegrityError):
        validate_manifest(sidecar_only, expected_digest=frozen["content_digest"])


def test_selection_tie_priority_independent_of_input_order() -> None:
    candidates, eligible, resolved = _linear_candidates({"LIN-01": 0.40, "LIN-02": 0.40, "LIN-03": 0.55})
    forward = select_specification(
        "linear",
        candidates,
        expected_updates=(2008,),
        expected_eligible=eligible,
        expected_resolved=resolved,
    )
    reverse = select_specification(
        "linear",
        list(reversed(candidates)),
        expected_updates=(2008,),
        expected_eligible=eligible,
        expected_resolved=resolved,
    )
    assert forward["winner"] == reverse["winner"] == "LIN-01"
    assert forward["tied_aliases"] == ["LIN-01", "LIN-02"]


def test_near_tie_chain_does_not_propagate() -> None:
    minimum = 0.50
    candidates, eligible, resolved = _linear_candidates(
        {
            "LIN-01": minimum,
            "LIN-02": minimum + 0.5 * SELECTION_ABS_TOL,
            "LIN-03": minimum + 1.6 * SELECTION_ABS_TOL,
        }
    )
    result = select_specification(
        "linear",
        candidates,
        expected_updates=(2008,),
        expected_eligible=eligible,
        expected_resolved=resolved,
    )
    assert result["winner"] == "LIN-01"
    assert "LIN-02" in result["tied_aliases"]
    assert "LIN-03" not in result["tied_aliases"]


def test_unequal_months_pooling_changes_the_winner() -> None:
    month_losses = {
        "LIN-01": {
            "2008": [("A1", "2008-01", 0, 0.10), ("A2", "2008-01", 0, 0.10), ("A3", "2008-01", 0, 0.10), ("B1", "2008-02", 0, 1.00)],
        },
        "LIN-02": {
            "2008": [("A1", "2008-01", 0, 0.40), ("A2", "2008-01", 0, 0.40), ("A3", "2008-01", 0, 0.40), ("B1", "2008-02", 0, 0.20)],
        },
        "LIN-03": {
            "2008": [("A1", "2008-01", 0, 0.90), ("A2", "2008-01", 0, 0.90), ("A3", "2008-01", 0, 0.90), ("B1", "2008-02", 0, 0.90)],
        },
    }
    candidates, eligible, resolved = _linear_candidates(
        {},
        month_losses=month_losses,
        extra_unresolved=False,
    )
    result = select_specification(
        "linear",
        candidates,
        expected_updates=(2008,),
        expected_eligible=eligible,
        expected_resolved=resolved,
    )
    pooled_lin01 = (0.10 * 3 + 1.00) / 4
    pooled_lin02 = (0.40 * 3 + 0.20) / 4
    equal_month_lin01 = (0.10 + 1.00) / 2
    equal_month_lin02 = (0.40 + 0.20) / 2
    assert pooled_lin01 < pooled_lin02
    assert equal_month_lin02 < equal_month_lin01
    assert result["winner"] == "LIN-01"


def test_incomplete_candidates_diagnostic_failures_and_no_winner() -> None:
    candidates, eligible, resolved = _linear_candidates(
        {"LIN-01": 0.20, "LIN-02": 0.30, "LIN-03": 0.40},
        incomplete={"LIN-01"},
        diagnostic_fail={"LIN-02"},
    )
    result = select_specification(
        "linear",
        candidates,
        expected_updates=(2008,),
        expected_eligible=eligible,
        expected_resolved=resolved,
    )
    assert result["winner"] == "LIN-02"
    none, eligible, resolved = _linear_candidates(
        {"LIN-01": 0.20, "LIN-02": 0.30, "LIN-03": 0.40},
        incomplete={"LIN-01", "LIN-02", "LIN-03"},
    )
    gap = select_specification(
        "linear",
        none,
        expected_updates=(2008,),
        expected_eligible=eligible,
        expected_resolved=resolved,
    )
    assert gap["winner"] is None
    assert gap["gap"] == "no_viable_candidate"


def test_mismatched_support_and_claimed_complete_missing_predictions() -> None:
    candidates, eligible, resolved = _linear_candidates({"LIN-01": 0.20, "LIN-02": 0.30, "LIN-03": 0.40})
    broken = json.loads(json.dumps(candidates))
    broken[0]["updates"]["2008"]["resolved"] = broken[0]["updates"]["2008"]["resolved"][:-1]
    with pytest.raises(ManifestIntegrityError, match="resolved keys"):
        select_specification(
            "linear",
            broken,
            expected_updates=(2008,),
            expected_eligible=eligible,
            expected_resolved=resolved,
        )
    missing = json.loads(json.dumps(candidates))
    missing[0]["updates"]["2008"]["eligible"][0].pop("predicted_probability")
    with pytest.raises(ManifestIntegrityError, match="primary prediction"):
        select_specification(
            "linear",
            missing,
            expected_updates=(2008,),
            expected_eligible=eligible,
            expected_resolved=resolved,
        )
    later = json.loads(json.dumps(candidates))
    later[0]["updates"]["2008"]["eligible"][0]["decision_month"] = "2018-10"
    with pytest.raises(ManifestIntegrityError, match="boundary"):
        select_specification(
            "linear",
            later,
            expected_updates=(2008,),
            expected_eligible=eligible,
            expected_resolved=resolved,
        )
