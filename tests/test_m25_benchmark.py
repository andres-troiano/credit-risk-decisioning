"""Synthetic M2.5 benchmark executor tests. No private files or real tables."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from credit_risk.analytical_dataset.m13_access import TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_calendar import scoring_months_for_update
from credit_risk.predictive_benchmark.m25_benchmark import (
    BenchmarkError,
    BenchmarkIntegrityError,
    GuardedBenchmarkAccess,
    assess_saved_predictions,
    independent_membership,
    run_benchmark_on_access,
    seal_predictions,
    validate_execution_freeze,
)
from credit_risk.predictive_benchmark.m25_fitted import consume_recipe_settings
from credit_risk.predictive_benchmark.m25_manifest import (
    ADDITIVE_MAX_ITER,
    BENCHMARK_SEED,
    N_BASE_RECIPES,
    build_manifest,
)
from credit_risk.predictive_benchmark.m25_preflight import require_development_run_id
from test_m13_access import INDEX, _add_months, _candidate, _feature, _outcome

ROOT = Path(__file__).resolve().parents[1]
RUN = "20261224T165250Z_full"


def _month_span(start: str, end: str) -> list[str]:
    months = []
    current = start
    while current <= end:
        months.append(current)
        current = _add_months(current, 1)
    return months


def _varied_feature(loan_id: str, month: str, index: int) -> dict[str, str]:
    row = _feature(loan_id, month, fico=str(640 + (index % 80)))
    row["original_ltv"] = str(70 + (index % 25))
    row["original_dti"] = "" if index % 17 == 0 else str(20 + (index % 30))
    row["original_principal"] = str(150000 + (index % 50) * 1000)
    row["contractual_rate"] = f"{3.5 + (index % 20) * 0.05:.2f}"
    row["original_term"] = ("120", "180", "240", "300", "360", "200")[index % 6]
    row["loan_purpose"] = ("P", "C", "N", "R")[index % 4]
    row["occupancy_status"] = ("P", "I", "S")[index % 3]
    row["borrower_count"] = "multiple" if index % 5 == 0 else "one"
    row["entry_age"] = str(index % 14)
    row["run_id"] = RUN
    row["index_version"] = INDEX
    return row


def _candidate_row(loan_id: str, month: str) -> dict[str, str]:
    row = _candidate(loan_id, month)
    row["run_id"] = RUN
    row["index_version"] = INDEX
    row["age_at_most_six"] = "true" if int(month[-2:]) % 2 == 0 else "false"
    return row


def _outcome_row(loan_id: str, month: str, *, event: bool, unresolved: bool = False) -> dict[str, str]:
    if unresolved:
        row = _outcome(loan_id, month, state="U", collision="true")
    else:
        row = _outcome(loan_id, month, state="E" if event else "N")
    row["run_id"] = RUN
    row["index_version"] = INDEX
    return row


def _benchmark_tables(*, one_class_calibration: bool = False) -> TemporalTables:
    candidates: list[dict[str, str]] = []
    features: list[dict[str, str]] = []
    outcomes: list[dict[str, str]] = []
    index = 0

    def add(loan_id: str, month: str, *, event: bool, unresolved: bool = False) -> None:
        nonlocal index
        candidates.append(_candidate_row(loan_id, month))
        features.append(_varied_feature(loan_id, month, index))
        outcomes.append(_outcome_row(loan_id, month, event=event, unresolved=unresolved))
        index += 1

    for month in _month_span("2009-10", "2014-09"):
        for item in range(10):
            add(f"TR-{month}-{item:02d}", month, event=item % 4 == 0)
    for month in _month_span("2014-10", "2015-09"):
        for item in range(8):
            unresolved = item == 7
            event = False if one_class_calibration else item % 3 == 0
            add(
                f"CAL-{month}-{item:02d}",
                month,
                event=event,
                unresolved=unresolved,
            )
    for month in scoring_months_for_update(2018):
        for item in range(6):
            add(
                f"SC-{month}-{item:02d}",
                month,
                event=item % 3 == 0,
                unresolved=item == 5,
            )
    return TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=RUN,
        index_version=INDEX,
    )


def _access(*, one_class_calibration: bool = False) -> GuardedBenchmarkAccess:
    return GuardedBenchmarkAccess(TemporalReader(_benchmark_tables(one_class_calibration=one_class_calibration)))


def _manifest() -> dict:
    return build_manifest(ROOT, require_lineage_files=False)


def _recipes(manifest: dict) -> list[dict]:
    grid = manifest["grid"]
    return [item for specification in ("linear", "spline", "scorecard", "lightgbm") for item in grid[specification]]


@pytest.fixture(scope="module")
def synthetic_manifest() -> dict:
    return _manifest()


@pytest.fixture(scope="module")
def complete_run(tmp_path_factory: pytest.TempPathFactory, synthetic_manifest: dict) -> dict:
    out_dir = tmp_path_factory.mktemp("benchmark")
    access = _access()
    payload = run_benchmark_on_access(
        access,
        out_dir=out_dir,
        manifest=synthetic_manifest,
        recipes=_recipes(synthetic_manifest),
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    payload["_out_dir"] = str(out_dir)
    payload["_access_calls"] = dict(access.calls)
    return payload


def test_frozen_recipes_propagate_declared_settings(synthetic_manifest: dict) -> None:
    recipes = _recipes(synthetic_manifest)
    assert len(recipes) == N_BASE_RECIPES
    for recipe in recipes:
        consumed = consume_recipe_settings(recipe)
        assert consumed["seed"] == BENCHMARK_SEED
        if recipe["family"] in {"logistic", "scorecard"}:
            settings = consumed["settings"]
            if recipe["family"] == "logistic":
                assert dict(settings.values)["max_iter"] == str(ADDITIVE_MAX_ITER)
            else:
                assert settings.max_iter == ADDITIVE_MAX_ITER
        else:
            assert consumed["settings"].num_boost_round == recipe["num_boost_round"]
            assert consumed["settings"].learning_rate == 0.05


def test_changed_digest_and_altered_pin_are_rejected(tmp_path: Path, synthetic_manifest: dict) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(synthetic_manifest, indent=2, sort_keys=True) + "\n")
    with pytest.raises(BenchmarkIntegrityError, match="digest"):
        validate_execution_freeze(
            ROOT,
            manifest_path=manifest_path,
            expected_digest="0" * 64,
            expected_run_id=RUN,
            require_lineage_files=False,
            require_live_inputs=False,
        )
    with pytest.raises(Exception, match="authorized development run"):
        require_development_run_id("20261224T000000Z_full")
    from credit_risk.analytical_dataset.m13_access import TemporalAccessError
    from credit_risk.predictive_benchmark.m25_preflight import PreflightError, open_bulk_session

    with pytest.raises((PreflightError, TemporalAccessError)):
        open_bulk_session(tmp_path, RUN)


def test_synthetic_subset_cannot_authorize_production(tmp_path: Path, synthetic_manifest: dict) -> None:
    with pytest.raises(BenchmarkIntegrityError, match="partial schedule"):
        run_benchmark_on_access(
            _access(),
            out_dir=tmp_path / "prod",
            manifest=synthetic_manifest,
            recipes=_recipes(synthetic_manifest)[:4],
            updates=(2018,),
            production=True,
            expected_run_id=RUN,
        )


def test_assessment_requires_sealed_predictions(tmp_path: Path, synthetic_manifest: dict) -> None:
    access = _access()
    membership = independent_membership(access, updates=(2018,))
    with pytest.raises(BenchmarkError, match="sealed"):
        assess_saved_predictions(
            access,
            out_dir=tmp_path,
            recipes=_recipes(synthetic_manifest)[:1],
            membership=membership,
            units={},
            updates=(2018,),
        )
    assert access.calls["later_assessment"] == 0


def test_end_to_end_four_factories_lock_ranking(complete_run: dict, synthetic_manifest: dict) -> None:
    assert complete_run["ok"] is True
    assert complete_run["status"] == "SYNTHETIC COMPLETE"
    assert complete_run["n_units"] == N_BASE_RECIPES
    out_dir = Path(complete_run["_out_dir"])
    ranking = json.loads((out_dir / "ranking.json").read_text())
    assert ranking["immutable"] is True
    assert ranking["digest"] == complete_run["ranking_digest"]
    assert set(ranking["winners"]) == {"linear", "spline", "scorecard", "lightgbm"}
    seal = json.loads((out_dir / "predictions_seal.json").read_text())
    assert seal["sealed"] is True
    assert complete_run["_access_calls"]["later_assessment"] > 0
    assert complete_run["_access_calls"]["calibration_sensitivity"] > 0
    for recipe in _recipes(synthetic_manifest):
        unit = json.loads((out_dir / "units" / recipe["alias"] / "2018" / "unit.json").read_text())
        assert unit["status"] in {"complete", "statistical_failure"}
        if unit["status"] == "complete":
            month = scoring_months_for_update(2018)[0]
            raw = out_dir / "units" / recipe["alias"] / "2018" / "predictions" / month / "raw.csv.gz"
            assert raw.is_file()


def test_interruption_resume_reuses_verified_units(tmp_path: Path, synthetic_manifest: dict) -> None:
    recipes = _recipes(synthetic_manifest)
    first_dir = tmp_path / "interrupted"
    first_dir.mkdir()
    interrupted = run_benchmark_on_access(
        _access(),
        out_dir=first_dir,
        manifest=synthetic_manifest,
        recipes=recipes,
        updates=(2018,),
        production=False,
        stop_after_units=2,
        expected_run_id=RUN,
    )
    assert interrupted["status"] == "INTERRUPTED"
    completed = [path for path in (first_dir / "units").rglob("unit.json")]
    assert len(completed) == 2
    hashes = {
        str(path): json.loads(path.read_text())["files"]["fitted.pkl"]
        for path in completed
    }
    resumed = run_benchmark_on_access(
        _access(),
        out_dir=first_dir,
        manifest=synthetic_manifest,
        recipes=recipes,
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    assert resumed["ok"] is True
    units = list((first_dir / "units").rglob("unit.json"))
    assert len(units) == N_BASE_RECIPES
    for path in completed:
        payload = json.loads(path.read_text())
        assert payload["files"]["fitted.pkl"] == hashes[str(path)]


def test_recorded_mapping_failure_does_not_invent_predictions(
    tmp_path: Path, synthetic_manifest: dict
) -> None:
    from credit_risk.predictive_benchmark.m25_benchmark import run_candidate_update

    access = _access(one_class_calibration=True)
    membership = independent_membership(access, updates=(2018,))
    recipe = _recipes(synthetic_manifest)[0]
    unit_dir = tmp_path / "units" / recipe["alias"] / "2018"
    unit = run_candidate_update(
        access,
        recipe,
        2018,
        unit_dir=unit_dir,
        membership=membership,
        lineage=access.lineage,
    )
    assert unit["status"] == "statistical_failure"
    assert unit["primary_success"] is False
    month = scoring_months_for_update(2018)[0]
    primary = unit_dir / "predictions" / month / "primary_logistic.csv.gz"
    assert not primary.exists()


def test_mismatched_saved_keys_are_integrity_failures(
    complete_run: dict, synthetic_manifest: dict, tmp_path: Path
) -> None:
    source = Path(complete_run["_out_dir"])
    membership = json.loads((source / "membership_private.json").read_text())
    units = {}
    recipes = _recipes(synthetic_manifest)
    for recipe in recipes:
        unit = json.loads((source / "units" / recipe["alias"] / "2018" / "unit.json").read_text())
        units[f"{recipe['alias']}:2018"] = unit
    month = scoring_months_for_update(2018)[0]
    membership["by_month"][month] = membership["by_month"][month][:-1]
    with pytest.raises(BenchmarkIntegrityError, match="membership"):
        seal_predictions(
            source,
            recipes=recipes,
            membership=membership,
            units=units,
            updates=(2018,),
        )


def test_ranking_digest_is_verified_before_reuse(complete_run: dict) -> None:
    out_dir = Path(complete_run["_out_dir"])
    ranking_path = out_dir / "ranking.json"
    ranking = json.loads(ranking_path.read_text())
    original = ranking["digest"]
    tampered = dict(ranking)
    tampered["winners"] = dict(ranking["winners"])
    tampered["winners"]["linear"] = "LIN-03"
    ranking_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")
    from credit_risk.predictive_benchmark.m25_benchmark import _verify_ranking

    try:
        with pytest.raises(BenchmarkIntegrityError, match="ranking digest"):
            _verify_ranking(out_dir, original)
    finally:
        ranking_path.write_text(json.dumps(ranking, indent=2, sort_keys=True) + "\n")
