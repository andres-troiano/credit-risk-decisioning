"""Synthetic M2.6 integration tests. No private files or real tables."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from credit_risk.analytical_dataset.m13_access import TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_calendar import scoring_months_for_update
from credit_risk.predictive_benchmark.m24_calibration import CalibrationFitError
from credit_risk.predictive_benchmark.m25_benchmark import GuardedBenchmarkAccess, independent_membership
from credit_risk.predictive_benchmark.m25_manifest import N_BASE_RECIPES, build_manifest
from test_m25_benchmark import _benchmark_tables
from credit_risk.predictive_benchmark.m26_benchmark import (
    BenchmarkError,
    BenchmarkIntegrityError,
    assess_on_access,
    assess_saved_predictions,
    run_candidate_update,
    stage_on_access,
)
from credit_risk.predictive_benchmark.m26_calibration import MAPPING_SETTINGS_VERSION, SOLVER_NAME
from credit_risk.predictive_benchmark.m26_calibration_fit import fit_primary_logistic
from credit_risk.predictive_benchmark.m26_manifest import build_corrected_manifest
from credit_risk.predictive_benchmark.m26_seal import SEAL_FILENAME, VerifiedSeal, authorize_assessment_join
from test_m25_benchmark import RUN, _access, _recipes
from test_m26_calibration_fit import _rare_event_problem, independent_primary

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synthetic_manifest() -> dict:
    parent = build_manifest(ROOT, require_lineage_files=False)
    return build_corrected_manifest(ROOT, parent, parent_digest=parent["content_digest"])


@pytest.fixture(scope="module")
def staged_run(tmp_path_factory: pytest.TempPathFactory, synthetic_manifest: dict) -> dict:
    out_dir = tmp_path_factory.mktemp("m26-stage")
    access = _access()
    payload = stage_on_access(
        access,
        out_dir=out_dir,
        manifest=synthetic_manifest,
        source_root=ROOT,
        recipes=_recipes(synthetic_manifest),
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    payload["_out_dir"] = str(out_dir)
    payload["_access_calls"] = dict(access.calls)
    return payload


def test_stage_stops_before_assessment(staged_run: dict) -> None:
    assert staged_run["ok"] is True
    assert staged_run["assessment_started"] is False
    assert staged_run["later_assessment_called"] is False
    assert staged_run["_access_calls"].get("later_assessment", 0) == 0
    out_dir = Path(staged_run["_out_dir"])
    assert (out_dir / SEAL_FILENAME).is_file()
    assert not (out_dir / "predictions_seal.json").exists()
    assert not (out_dir / "ranking.json").exists()
    seal = json.loads((out_dir / SEAL_FILENAME).read_text())
    assert seal["digest"] == staged_run["seal_digest"]
    assert seal["counts"]["persisted_by_variant"]["raw"] > 0


def test_corrected_solver_is_recorded_on_units(staged_run: dict, synthetic_manifest: dict) -> None:
    out_dir = Path(staged_run["_out_dir"])
    for recipe in _recipes(synthetic_manifest):
        unit = json.loads((out_dir / "units" / recipe["alias"] / "2018" / "unit.json").read_text())
        assert unit["mapping_settings_version"] == MAPPING_SETTINGS_VERSION
        assert unit["mapping_solver"] == SOLVER_NAME
        mappings_path = out_dir / "units" / recipe["alias"] / "2018" / "mappings.json"
        if not unit["base_success"]:
            assert not mappings_path.exists()
            continue
        mappings = json.loads(mappings_path.read_text())
        diagnostics = mappings["primary_logistic"]["diagnostics"]
        assert diagnostics["settings_version"] == MAPPING_SETTINGS_VERSION
        if mappings["primary_logistic"]["success"]:
            assert diagnostics["solver"]["solver"] == SOLVER_NAME
            assert "residuals" in diagnostics
            assert "conditioning" in diagnostics
        else:
            assert mappings["primary_logistic"]["reason"]
            month = scoring_months_for_update(2018)[0]
            raw = out_dir / "units" / recipe["alias"] / "2018" / "predictions" / month / "raw.csv.gz"
            assert raw.is_file()


def test_legacy_mapping_fit_is_not_used(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, synthetic_manifest: dict) -> None:
    import credit_risk.predictive_benchmark.m24_calibration_run as legacy
    import credit_risk.predictive_benchmark.m26_calibration_run as corrected

    calls = {"legacy": 0, "corrected": 0}

    def count_legacy(*_args, **_kwargs):
        calls["legacy"] += 1
        raise AssertionError("legacy mapping fit was invoked")

    original_primary = corrected.fit_primary_logistic
    original_intercept = corrected.fit_intercept_only

    def count_primary(*args, **kwargs):
        calls["corrected"] += 1
        return original_primary(*args, **kwargs)

    def count_intercept(*args, **kwargs):
        calls["corrected"] += 1
        return original_intercept(*args, **kwargs)

    monkeypatch.setattr(legacy, "fit_primary_logistic", count_legacy)
    monkeypatch.setattr(legacy, "fit_intercept_only", count_legacy)
    monkeypatch.setattr(corrected, "fit_primary_logistic", count_primary)
    monkeypatch.setattr(corrected, "fit_intercept_only", count_intercept)
    recipe = _recipes(synthetic_manifest)[0]
    access = _access()
    membership = independent_membership(access, updates=(2018,))
    unit_dir = tmp_path / "units" / recipe["alias"] / "2018"
    unit = run_candidate_update(
        access,
        recipe,
        2018,
        unit_dir=unit_dir,
        membership=membership,
        lineage=access.lineage,
    )
    assert unit["base_success"] is True
    assert calls["legacy"] == 0
    assert calls["corrected"] >= 2


def test_supported_rare_event_matches_independent_reference() -> None:
    import numpy as np

    scores, labels = _rare_event_problem(26)
    trials = np.ones(len(labels), dtype=np.float64)
    fitted = fit_primary_logistic(scores, labels)
    intercept, slope = independent_primary(scores, labels, trials)
    assert fitted.slope == pytest.approx(slope, abs=1e-8)
    assert fitted.intercept == pytest.approx(intercept, abs=1e-8)
    assert fitted.diagnostics["solver"]["solver"] == SOLVER_NAME
    assert fitted.diagnostics["conditioning"]["relative_condition"] > 1e-12


def test_assessment_requires_independent_seal_digest(staged_run: dict, synthetic_manifest: dict) -> None:
    out_dir = Path(staged_run["_out_dir"])
    access = _access()
    with pytest.raises(BenchmarkIntegrityError, match="digest"):
        assess_on_access(
            access,
            out_dir=out_dir,
            manifest=synthetic_manifest,
            source_root=ROOT,
            expected_seal_digest="0" * 64,
            recipes=_recipes(synthetic_manifest),
            updates=(2018,),
            production=False,
            expected_run_id=RUN,
        )
    assert access.calls["later_assessment"] == 0


def test_manual_inventory_cannot_authorize_join() -> None:
    joined = {"called": False}

    def join(_inventory):
        joined["called"] = True

    with pytest.raises(Exception, match="verified seal"):
        authorize_assessment_join(object(), join)  # type: ignore[arg-type]
    assert joined["called"] is False


def test_assessment_and_ranking_on_staged_run(staged_run: dict, synthetic_manifest: dict) -> None:
    out_dir = Path(staged_run["_out_dir"])
    access = _access()
    payload = assess_on_access(
        access,
        out_dir=out_dir,
        manifest=synthetic_manifest,
        source_root=ROOT,
        expected_seal_digest=staged_run["seal_digest"],
        recipes=_recipes(synthetic_manifest),
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    assert payload["ok"] is True
    assert payload["later_assessment_called"] is True
    ranking = json.loads((out_dir / "ranking.json").read_text())
    assert ranking["immutable"] is True
    assert ranking["seal_digest"] == staged_run["seal_digest"]
    assert ranking["manifest_digest"] == synthetic_manifest["content_digest"]
    summary = json.loads((out_dir / "assessment_summary.json").read_text())
    assert summary["n_unresolved"] > 0
    private = json.loads((out_dir / "assessment_private.json").read_text())
    assert "selection_inputs" not in private
    assert (out_dir / "selection_inputs").is_dir()


def test_failed_primary_keeps_diagnostic_assessment(tmp_path: Path, synthetic_manifest: dict) -> None:
    access = _access(one_class_calibration=True)
    recipe = _recipes(synthetic_manifest)[0]
    out_dir = tmp_path / "failed-primary"
    out_dir.mkdir()
    staged = stage_on_access(
        access,
        out_dir=out_dir,
        manifest=synthetic_manifest,
        source_root=ROOT,
        recipes=[recipe],
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    unit = json.loads((out_dir / "units" / recipe["alias"] / "2018" / "unit.json").read_text())
    month = scoring_months_for_update(2018)[0]
    assert unit["base_success"] is True
    raw = out_dir / "units" / recipe["alias"] / "2018" / "predictions" / month / "raw.csv.gz"
    assert raw.is_file()
    assessed = assess_on_access(
        _access(one_class_calibration=True),
        out_dir=out_dir,
        manifest=synthetic_manifest,
        source_root=ROOT,
        expected_seal_digest=staged["seal_digest"],
        recipes=[recipe],
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    summary = json.loads((out_dir / "assessment_summary.json").read_text())
    candidate = summary["candidates"][recipe["alias"]]
    if unit["primary_success"] is False:
        assert candidate["complete_primary"] is False
        assert candidate["summaries"]["raw"]["n_eligible"] > 0
        shard = json.loads((out_dir / "selection_inputs" / f"{recipe['alias']}.json").read_text())
        assert shard["updates"]["2018"]["primary_success"] is False
        assert shard["updates"]["2018"]["claimed_complete"] is False
    assert assessed["n_unresolved"] >= 0


def test_partial_schedule_cannot_authorize_production(tmp_path: Path, synthetic_manifest: dict) -> None:
    with pytest.raises(BenchmarkIntegrityError, match="partial schedule"):
        stage_on_access(
            _access(),
            out_dir=tmp_path / "prod",
            manifest=synthetic_manifest,
            source_root=ROOT,
            recipes=_recipes(synthetic_manifest)[:4],
            updates=(2018,),
            production=True,
            expected_run_id=RUN,
        )


def test_historical_seal_cannot_authorize_assessment(tmp_path: Path, synthetic_manifest: dict) -> None:
    (tmp_path / "predictions_seal.json").write_text(json.dumps({"sealed": True}) + "\n")
    access = _access()
    with pytest.raises(BenchmarkIntegrityError, match="historical seal"):
        assess_on_access(
            access,
            out_dir=tmp_path,
            manifest=synthetic_manifest,
            source_root=ROOT,
            expected_seal_digest="a" * 64,
            recipes=_recipes(synthetic_manifest)[:1],
            updates=(2018,),
            production=False,
            expected_run_id=RUN,
        )
    assert access.calls["later_assessment"] == 0


def test_tamper_after_verification_fails_before_deserialization(
    staged_run: dict, synthetic_manifest: dict
) -> None:
    source = Path(staged_run["_out_dir"])
    out_dir = source.parent / "tamper-copy"
    if out_dir.exists():
        raise AssertionError("unexpected existing tamper directory")
    import shutil

    shutil.copytree(source, out_dir)
    access = _access()
    membership = independent_membership(access, updates=(2018,))
    from credit_risk.predictive_benchmark.m26_benchmark import _schedule_for_run
    from credit_risk.predictive_benchmark.m26_seal import verify_seal_for_assessment

    schedule = _schedule_for_run(
        synthetic_manifest,
        recipes=_recipes(synthetic_manifest),
        updates=(2018,),
        production=False,
        run_id=RUN,
    )
    verified = verify_seal_for_assessment(
        out_dir=out_dir,
        schedule=schedule,
        membership={
            "n_eligible": membership["n_eligible"],
            "n_unique_scoring_months": membership["n_unique_scoring_months"],
            "by_month": membership["by_month"],
            "by_update": membership["by_update"],
            "source_launches": membership["source_launches"],
        },
        source_root=ROOT,
        expected_manifest_digest=synthetic_manifest["content_digest"],
        expected_seal_digest=staged_run["seal_digest"],
    )
    fitted = out_dir / "units" / "LIN-01" / "2018" / "fitted.pkl"
    fitted.write_bytes(fitted.read_bytes() + b"x")
    with pytest.raises(Exception, match="changed after seal verification"):
        verified.require_artifact_before_deserialization(out_dir, "LIN-01", 2018, "fitted.pkl")
    assert access.calls["later_assessment"] == 0


def test_staging_resume_reuses_verified_units(tmp_path: Path, synthetic_manifest: dict) -> None:
    recipes = _recipes(synthetic_manifest)
    out_dir = tmp_path / "resume"
    out_dir.mkdir()
    interrupted = stage_on_access(
        _access(),
        out_dir=out_dir,
        manifest=synthetic_manifest,
        source_root=ROOT,
        recipes=recipes,
        updates=(2018,),
        production=False,
        stop_after_units=2,
        expected_run_id=RUN,
    )
    assert interrupted["status"] == "INTERRUPTED"
    completed = list((out_dir / "units").rglob("unit.json"))
    assert len(completed) == 2
    hashes = {str(path): json.loads(path.read_text())["files"]["fitted.pkl"] for path in completed}
    resumed = stage_on_access(
        _access(),
        out_dir=out_dir,
        manifest=synthetic_manifest,
        source_root=ROOT,
        recipes=recipes,
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    assert resumed["ok"] is True
    for path in completed:
        payload = json.loads(path.read_text())
        assert payload["files"]["fitted.pkl"] == hashes[str(path)]
    assert resumed["repeated_partial_units"] == 0


def test_later_outcomes_do_not_change_staged_predictions(tmp_path: Path, synthetic_manifest: dict) -> None:
    recipe = _recipes(synthetic_manifest)[0]
    tables = _benchmark_tables()
    mutated_outcomes = []
    scoring = set(scoring_months_for_update(2018))
    for row in tables.outcomes:
        item = dict(row)
        if item.get("decision_month") in scoring:
            item["outcome_state"] = "N" if item.get("outcome_state") == "E" else "E"
            item["binary_label"] = "0" if item["outcome_state"] == "N" else "1"
        mutated_outcomes.append(item)
    mutated = TemporalTables(
        candidates=tables.candidates,
        features=tables.features,
        outcomes=mutated_outcomes,
        run_id=tables.run_id,
        index_version=tables.index_version,
    )
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    stage_on_access(
        GuardedBenchmarkAccess(TemporalReader(tables)),
        out_dir=first,
        manifest=synthetic_manifest,
        source_root=ROOT,
        recipes=[recipe],
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    stage_on_access(
        GuardedBenchmarkAccess(TemporalReader(mutated)),
        out_dir=second,
        manifest=synthetic_manifest,
        source_root=ROOT,
        recipes=[recipe],
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    month = scoring_months_for_update(2018)[0]
    from credit_risk.feasibility.m02_io import iter_csv_gz
    from credit_risk.predictive_benchmark.m26_seal import RAW_SIDE_FIELDS

    left = list(iter_csv_gz(first / "units" / recipe["alias"] / "2018" / "predictions" / month / "raw.csv.gz", RAW_SIDE_FIELDS))
    right = list(iter_csv_gz(second / "units" / recipe["alias"] / "2018" / "predictions" / month / "raw.csv.gz", RAW_SIDE_FIELDS))
    assert left == right


def test_diagnostic_failure_keeps_complete_primary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, synthetic_manifest: dict
) -> None:
    import credit_risk.predictive_benchmark.m26_calibration_run as corrected

    original = corrected.fit_intercept_only

    def fail_intercept(*_args, **_kwargs):
        raise CalibrationFitError("nonconvergence")

    monkeypatch.setattr(corrected, "fit_intercept_only", fail_intercept)
    recipe = next(item for item in _recipes(synthetic_manifest) if item["alias"] == "LIN-01")
    out_dir = tmp_path / "diag-fail"
    out_dir.mkdir()
    staged = stage_on_access(
        _access(),
        out_dir=out_dir,
        manifest=synthetic_manifest,
        source_root=ROOT,
        recipes=[recipe],
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    unit = json.loads((out_dir / "units" / "LIN-01" / "2018" / "unit.json").read_text())
    assert unit["primary_success"] is True
    assert unit["intercept_success"] is False
    month = scoring_months_for_update(2018)[0]
    assert (out_dir / "units" / "LIN-01" / "2018" / "predictions" / month / "primary_logistic.csv.gz").is_file()
    assert not (out_dir / "units" / "LIN-01" / "2018" / "predictions" / month / "intercept_only.csv.gz").exists()
    assess_on_access(
        _access(),
        out_dir=out_dir,
        manifest=synthetic_manifest,
        source_root=ROOT,
        expected_seal_digest=staged["seal_digest"],
        recipes=[recipe],
        updates=(2018,),
        production=False,
        expected_run_id=RUN,
    )
    summary = json.loads((out_dir / "assessment_summary.json").read_text())
    candidate = summary["candidates"]["LIN-01"]
    assert candidate["complete_primary"] is True
    assert candidate["summaries"]["primary_logistic"]["n_eligible"] > 0
    assert candidate["summaries"]["intercept_only"]["complete"] is False
    monkeypatch.setattr(corrected, "fit_intercept_only", original)


def test_seal_verification_crosses_process_boundary(staged_run: dict, synthetic_manifest: dict) -> None:
    out_dir = Path(staged_run["_out_dir"])
    script = f"""
from pathlib import Path
from credit_risk.predictive_benchmark.m25_manifest import build_manifest
from credit_risk.predictive_benchmark.m26_manifest import build_corrected_manifest
from credit_risk.predictive_benchmark.m26_seal import synthetic_schedule, verify_seal_for_assessment
from credit_risk.analytical_dataset.m13_calendar import scoring_months_for_update
import json
root = Path({str(ROOT)!r})
parent = build_manifest(root, require_lineage_files=False)
manifest = build_corrected_manifest(root, parent, parent_digest=parent["content_digest"])
out_dir = Path({str(out_dir)!r})
membership = json.loads((out_dir / "membership_private.json").read_text())
recipes = [item for spec in ("linear","spline","scorecard","lightgbm") for item in manifest["grid"][spec]]
schedule = synthetic_schedule(
    run_id={RUN!r},
    manifest_digest=manifest["content_digest"],
    candidates=recipes,
    updates=(2018,),
    months_by_update={{2018: scoring_months_for_update(2018)}},
    lineage=manifest.get("lineage"),
)
verified = verify_seal_for_assessment(
    out_dir=out_dir,
    schedule=schedule,
    membership=membership,
    source_root=root,
    expected_manifest_digest=manifest["content_digest"],
    expected_seal_digest={staged_run["seal_digest"]!r},
    resume=True,
)
print(verified.digest)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == staged_run["seal_digest"]


def test_four_factories_complete_synthetic_schedule(staged_run: dict, synthetic_manifest: dict) -> None:
    out_dir = Path(staged_run["_out_dir"])
    units = list((out_dir / "units").rglob("unit.json"))
    assert len(units) == N_BASE_RECIPES
    families = {json.loads(path.read_text())["family"] for path in units}
    assert families == {"logistic", "scorecard", "lightgbm"}
