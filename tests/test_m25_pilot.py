"""Synthetic M2.5 January 2018 pilot tests. No private files, archives or real tables."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import pytest

from credit_risk.analytical_dataset.m13_access import TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_calendar import scoring_months_for_update
from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess
from credit_risk.predictive_benchmark.m23_lightgbm_features import training_design
from credit_risk.predictive_benchmark.m25_pilot import (
    ACCEPTED_PREFLIGHT_RELATIVE,
    FAILED_PREFLIGHT_RELATIVE,
    PILOT_L2,
    PILOT_SEED,
    PilotAccess,
    PilotError,
    _aggregate_lightgbm_support,
    _fit_specification,
    _mapping_summary,
    ranking_preserved,
    run_m25_pilot,
    run_pilot_on_access,
    verify_accepted_preflight,
)
from credit_risk.predictive_benchmark.m25_preflight import PREFLIGHT_VERSION, require_development_run_id
from test_m13_access import INDEX, RUN, _add_months, _candidate, _feature, _outcome

SYNTHETIC_IDENTITY = {
    "run_id": RUN,
    "index_version": INDEX,
    "m11_dataset_version": "m1.1-entries-v1.1",
    "m12_dataset_version": "m1.2-outcomes-v1",
}
SYNTHETIC_PREFLIGHT = {
    "path": "synthetic-preflight",
    "preflight_version": PREFLIGHT_VERSION,
    "status": "READY FOR PILOT REVIEW",
    "ok": True,
}


def _month_span(start: str, end: str) -> list[str]:
    months = []
    current = start
    while current <= end:
        months.append(current)
        current = _add_months(current, 1)
    return months


def _varied_feature(loan_id: str, month: str, index: int, *, event: bool) -> dict[str, str]:
    del event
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
    return row


def _pilot_tables() -> TemporalTables:
    candidates: list[dict[str, str]] = []
    features: list[dict[str, str]] = []
    outcomes: list[dict[str, str]] = []
    index = 0

    def add(loan_id: str, month: str, *, event: bool) -> None:
        nonlocal index
        state = "E" if event else "N"
        candidates.append(_candidate(loan_id, month))
        features.append(_varied_feature(loan_id, month, index, event=event))
        outcomes.append(_outcome(loan_id, month, state=state))
        index += 1

    for month in _month_span("2009-10", "2014-09"):
        for item in range(20):
            add(f"TR-{month}-{item:02d}", month, event=item % 5 == 0)
    for month in _month_span("2014-10", "2015-09"):
        for item in range(16):
            add(f"CAL-{month}-{item:02d}", month, event=item % 4 == 0)
    for month in scoring_months_for_update(2018):
        for item in range(4):
            add(f"SC-{month}-{item:02d}", month, event=item % 3 == 0)
    return TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=RUN,
        index_version=INDEX,
    )


def _access() -> BenchmarkAccess:
    return BenchmarkAccess(TemporalReader(_pilot_tables()))


def _accepted_preflight_payload() -> dict:
    return {
        "ok": True,
        "status": "READY FOR PILOT REVIEW",
        "preflight_version": PREFLIGHT_VERSION,
        "identity": {
            "run_id": "20261224T165250Z_full",
            "expected_run_id": "20261224T165250Z_full",
            "index_version": "m0.1-entry-v2",
            "m11_dataset_version": "m1.1-entries-v1.1",
            "m12_dataset_version": "m1.2-outcomes-v1",
            "access_version": "m1.3-temporal-access-v1",
            "calendar_version": "m1.3-calendar-v1",
            "reconciliation_version": "m1.4-reconciliation-v1",
        },
        "updates": [
            {
                "update_year": 2018,
                "training_resolved": 245890,
                "training_events": 1451,
                "calibration": {"resolved": 50824, "E": 210},
            }
        ],
    }


@pytest.fixture(scope="module")
def complete_pilot(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out_dir = tmp_path_factory.mktemp("pilot")
    access = _access()
    guarded = PilotAccess(access)
    payload = run_pilot_on_access(
        guarded,
        out_dir=out_dir,
        identity=SYNTHETIC_IDENTITY,
        preflight=SYNTHETIC_PREFLIGHT,
        require_real_counts=False,
    )
    payload["_out_dir"] = str(out_dir)
    payload["_calls"] = dict(guarded.calls)
    payload["_independent_keys"] = {
        month: {(key.loan_identifier, key.decision_month) for key in access.monthly_scoring(month).keys}
        for month in scoring_months_for_update(2018)
    }
    return payload


def test_accepted_preflight_is_pinned_and_failed_attempt_is_rejected(tmp_path: Path) -> None:
    accepted = tmp_path / ACCEPTED_PREFLIGHT_RELATIVE
    accepted.parent.mkdir(parents=True)
    accepted.write_text(json.dumps(_accepted_preflight_payload()))
    payload = verify_accepted_preflight(tmp_path)
    assert payload["status"] == "READY FOR PILOT REVIEW"
    assert payload["path"] == ACCEPTED_PREFLIGHT_RELATIVE
    with pytest.raises(PilotError, match="failed preflight"):
        verify_accepted_preflight(tmp_path, relative_path=FAILED_PREFLIGHT_RELATIVE)
    failed = dict(_accepted_preflight_payload())
    failed["ok"] = False
    failed["status"] = "BLOCKED"
    other = tmp_path / "other.json"
    other.write_text(json.dumps(failed))
    with pytest.raises(PilotError, match="successful review"):
        verify_accepted_preflight(tmp_path, relative_path="other.json")


def test_wrong_pin_and_missing_run_id_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="required"):
        require_development_run_id(None)
    payload = run_m25_pilot(tmp_path, expected_run_id="20261224T000000Z_full")
    assert payload["ok"] is False
    assert payload["status"] == "NEEDS REVIEW"
    payload = run_m25_pilot(tmp_path, expected_run_id=None)
    assert payload["ok"] is False


def test_wrong_preflight_path_cannot_authorize_the_pilot(tmp_path: Path) -> None:
    payload = run_m25_pilot(
        tmp_path,
        expected_run_id="20261224T165250Z_full",
        preflight_relative=FAILED_PREFLIGHT_RELATIVE,
    )
    assert payload["ok"] is False
    assert "accepted preflight" in str(payload["cause"])


def test_pilot_access_blocks_assessment_sensitivity_and_protected_months() -> None:
    guarded = PilotAccess(_access())
    with pytest.raises(PilotError, match="later assessment"):
        guarded.later_assessment()
    with pytest.raises(PilotError, match="sensitivity"):
        guarded.calibration_sensitivity(2018)
    with pytest.raises(PilotError, match="January-September 2018"):
        guarded.monthly_scoring("2018-10")
    with pytest.raises(PilotError, match="January-September 2018"):
        guarded.monthly_scoring("2017-12")
    with pytest.raises(PilotError, match="January 2018"):
        guarded.training(2017)
    assert guarded.calls["later_assessment"] == 1
    scored = guarded.monthly_scoring("2018-01")
    assert scored.keys
    for row in scored.predictors:
        assert tuple(row) == PREDICTOR_FIELDS
        assert "binary_label" not in row
        assert "outcome_state" not in row


def test_ranking_helper_detects_reversal() -> None:
    ok = ranking_preserved([-1.0, 0.0, 1.0], [0.2, 0.4, 0.8])
    assert ok["order_preserved"] is True
    bad = ranking_preserved([-1.0, 0.0, 1.0], [0.2, 0.8, 0.4])
    assert bad["order_preserved"] is False
    assert bad["reversals"] > 0


def test_aligned_membership_distinct_identities_and_complete_staged_output(complete_pilot: dict) -> None:
    assert complete_pilot["ok"] is True
    assert complete_pilot["status"] == "READY FOR MANIFEST REVIEW"
    assert complete_pilot["pilot_only"] is True
    membership = complete_pilot["membership"]
    assert membership["T"] == "2017-12"
    assert membership["train_window"] == ["2009-10", "2014-09"]
    assert membership["cal_window"] == ["2014-10", "2015-09"]
    assert membership["training_calibration_disjoint"] is True
    assert membership["scoring_months"] == list(scoring_months_for_update(2018))
    identities = [item["candidate_id"] for item in complete_pilot["specifications"]]
    assert len(identities) == 4
    assert len(set(identities)) == 4
    assert complete_pilot["n_base_fits"] == 4
    assert complete_pilot["n_successful_complete_specs"] == 4
    out_dir = Path(complete_pilot["_out_dir"])
    config = json.loads((out_dir / "config.json").read_text())
    assert config["pilot_only"] is True
    assert config["benchmark_manifest"] is False
    assert config["seed"] == PILOT_SEED
    assert config["specifications"]["linear"]["l2"] == PILOT_L2
    assert config["specifications"]["lightgbm"]["min_data_in_leaf"] == "500"
    independent = complete_pilot["_independent_keys"]
    from credit_risk.feasibility.m02_io import iter_csv_gz
    from credit_risk.predictive_benchmark.m25_pilot import PREDICTION_FIELDS

    for item in complete_pilot["specifications"]:
        saved = set()
        for month, expected in independent.items():
            path = out_dir / "predictions" / item["specification"] / month / "raw.csv.gz"
            observed = {(row["loan_identifier"], row["decision_month"]) for row in iter_csv_gz(path, PREDICTION_FIELDS)}
            assert observed == expected
            saved.update(observed)
        assert len(saved) == membership["scoring_distinct_loans"]
        assert (out_dir / "fits" / f"{item['specification']}_component.json").exists()
    dumped = json.dumps(complete_pilot["membership"]) + json.dumps(complete_pilot["diagnostics"])
    assert "TR-" not in dumped
    assert "SC-" not in dumped


def test_pilot_does_not_request_assessment_or_scoring_labels(complete_pilot: dict) -> None:
    assert complete_pilot["later_assessment_called"] is False
    assert complete_pilot["sensitivity_called"] is False
    assert complete_pilot["scoring_outcomes_consulted"] is False
    assert complete_pilot["_calls"].get("later_assessment", 0) == 0
    assert complete_pilot["_calls"].get("calibration_sensitivity", 0) == 0
    assert complete_pilot["_calls"]["training"] >= 1
    assert complete_pilot["_calls"]["monthly_scoring"] >= 9


def test_missing_scoring_key_is_detected_against_independent_membership(tmp_path: Path) -> None:
    access = _access()
    independent = {
        (key.loan_identifier, key.decision_month) for key in access.monthly_scoring("2018-01").keys
    }

    class DropAccess(PilotAccess):
        def monthly_scoring(self, scoring_month: str, **kwargs):
            batch = super().monthly_scoring(scoring_month, **kwargs)
            if scoring_month == "2018-01" and batch.keys:
                return replace(
                    batch,
                    keys=batch.keys[:-1],
                    predictors=batch.predictors[:-1],
                    exposure=batch.exposure[:-1],
                )
            return batch

    payload = run_pilot_on_access(
        DropAccess(access),
        out_dir=tmp_path,
        identity=SYNTHETIC_IDENTITY,
        preflight=SYNTHETIC_PREFLIGHT,
        require_real_counts=False,
    )
    saved = set()
    from credit_risk.feasibility.m02_io import iter_csv_gz
    from credit_risk.predictive_benchmark.m25_pilot import PREDICTION_FIELDS

    path = tmp_path / "predictions" / "linear" / "2018-01" / "raw.csv.gz"
    saved = {(row["loan_identifier"], row["decision_month"]) for row in iter_csv_gz(path, PREDICTION_FIELDS)}
    assert saved != independent
    assert len(saved) == len(independent) - 1
    assert payload["membership"]["scoring_month_counts"]["2018-01"] == len(independent) - 1


def test_duplicate_scoring_key_stops_the_pilot(tmp_path: Path) -> None:
    class DuplicateAccess(PilotAccess):
        def monthly_scoring(self, scoring_month: str, **kwargs):
            batch = super().monthly_scoring(scoring_month, **kwargs)
            if scoring_month == "2018-01" and batch.keys:
                return replace(
                    batch,
                    keys=batch.keys + (batch.keys[0],),
                    predictors=batch.predictors + (batch.predictors[0],),
                    exposure=batch.exposure + (batch.exposure[0],),
                )
            return batch

    with pytest.raises(PilotError, match="duplicate"):
        run_pilot_on_access(
            DuplicateAccess(_access()),
            out_dir=tmp_path,
            identity=SYNTHETIC_IDENTITY,
            preflight=SYNTHETIC_PREFLIGHT,
            require_real_counts=False,
        )


def test_unsupported_fit_is_recorded_without_stopping_independent_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args, **_kwargs):
        raise __import__("credit_risk.predictive_benchmark.m22_scorecard", fromlist=["ScorecardError"]).ScorecardError(
            "synthetic unsupported scorecard fit"
        )

    monkeypatch.setattr("credit_risk.predictive_benchmark.m25_pilot.fit_scorecard", boom)
    payload = run_pilot_on_access(
        _access(),
        out_dir=tmp_path,
        identity=SYNTHETIC_IDENTITY,
        preflight=SYNTHETIC_PREFLIGHT,
        require_real_counts=False,
    )
    assert payload["ok"] is False
    assert payload["status"] == "NEEDS REVIEW"
    dispositions = {item["specification"]: item["disposition"] for item in payload["specifications"]}
    assert dispositions["scorecard"] == "unsupported_fit_recorded"
    assert dispositions["linear"] == "complete"
    assert dispositions["spline"] == "complete"
    assert dispositions["lightgbm"] == "complete"
    assert any(item["specification"] == "scorecard" and item["stage"] == "base_fit" for item in payload["failures"])
    assert payload["n_successful_complete_specs"] == 3


def test_config_is_written_before_the_first_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {"config": False}

    def wrapped(*args, **kwargs):
        seen["config"] = (tmp_path / "config.json").exists()
        raise __import__("credit_risk.predictive_benchmark.m22_logistic", fromlist=["LogisticFitError"]).LogisticFitError(
            "stop after config check"
        )

    monkeypatch.setattr("credit_risk.predictive_benchmark.m25_pilot.fit_logistic", wrapped)
    monkeypatch.setattr(
        "credit_risk.predictive_benchmark.m25_pilot.fit_scorecard",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            __import__("credit_risk.predictive_benchmark.m22_scorecard", fromlist=["ScorecardError"]).ScorecardError("skip")
        ),
    )
    monkeypatch.setattr(
        "credit_risk.predictive_benchmark.m25_pilot.fit_lightgbm",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            __import__("credit_risk.predictive_benchmark.m23_lightgbm", fromlist=["LightGBMFitError"]).LightGBMFitError("skip")
        ),
    )
    payload = run_pilot_on_access(
        _access(),
        out_dir=tmp_path,
        identity=SYNTHETIC_IDENTITY,
        preflight=SYNTHETIC_PREFLIGHT,
        require_real_counts=False,
    )
    assert seen["config"] is True
    assert payload["status"] == "NEEDS REVIEW"
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["pilot_only"] is True


def _replace_dti(tables: TemporalTables, mode: str) -> TemporalTables:
    features = []
    for index, row in enumerate(tables.features):
        item = dict(row)
        if mode == "complete":
            item["original_dti"] = "0" if index % 19 == 0 else str(20 + (index % 30))
        elif mode == "all_missing":
            item["original_dti"] = ""
        elif mode == "mixed_zero":
            if index % 17 == 0:
                item["original_dti"] = ""
            elif index % 19 == 0:
                item["original_dti"] = "0"
            else:
                item["original_dti"] = str(20 + (index % 30))
        features.append(item)
    return TemporalTables(
        candidates=tables.candidates,
        features=features,
        outcomes=tables.outcomes,
        run_id=tables.run_id,
        index_version=tables.index_version,
    )


def _booster_dti(fitted, keys, predictors):
    design = fitted.transformed_design(keys, predictors)
    booster = training_design(design, fitted.preprocessing)
    full_index = fitted.column_names.index("original_dti")
    train_names = list(fitted.preprocessing.training_column_names)
    train_index = train_names.index("original_dti") if "original_dti" in train_names else None
    return design[:, full_index], None if train_index is None else booster[:, train_index]


def test_lightgbm_dti_reporting_matches_booster_inputs() -> None:
    import math

    mixed = PilotAccess(BenchmarkAccess(TemporalReader(_replace_dti(_pilot_tables(), "mixed_zero"))))
    train = mixed.training(2018)
    fitted = _fit_specification("lightgbm", "lightgbm", train, lineage=mixed.lineage)
    fingerprint = fitted.learned_fingerprint()
    dti_state = next(state for state in fitted.preprocessing.numeric if state.name == "original_dti")
    assert dti_state.path == "native_missing"
    assert dti_state.fill_value is None
    assert dti_state.median is not None
    train_full, train_booster = _booster_dti(fitted, train.keys, train.predictors)
    missing_train = [index for index, row in enumerate(train.predictors) if row["original_dti"] == ""]
    zero_train = [index for index, row in enumerate(train.predictors) if row["original_dti"] == "0"]
    assert missing_train and zero_train
    assert all(math.isnan(train_booster[index]) for index in missing_train)
    assert all(train_booster[index] == 0.0 for index in zero_train)
    assert all(train_full[index] == train_booster[index] or (math.isnan(train_full[index]) and math.isnan(train_booster[index])) for index in range(len(train.keys)))
    support = _aggregate_lightgbm_support(fitted, train.keys, train.predictors)
    assert support["missing"]["original_dti"] == len(missing_train)
    assert support["native_missing"]["original_dti"] == len(missing_train)
    assert support["fallback"]["original_dti"] == 0
    assert support["disabled_constant"]["original_dti"] == 0
    assert support["support_excursion"]["original_dti"] == 0
    fitted.support_report(train.keys, train.predictors)
    assert fitted.learned_fingerprint() == fingerprint

    scoring = mixed.monthly_scoring("2018-01")
    score_full, score_booster = _booster_dti(fitted, scoring.keys, scoring.predictors)
    missing_score = [index for index, row in enumerate(scoring.predictors) if row["original_dti"] == ""]
    assert all(math.isnan(score_booster[index]) for index in missing_score)
    score_support = _aggregate_lightgbm_support(fitted, scoring.keys, scoring.predictors)
    assert score_support["fallback"]["original_dti"] == 0
    assert score_support["native_missing"]["original_dti"] == len(missing_score)

    complete = PilotAccess(BenchmarkAccess(TemporalReader(_replace_dti(_pilot_tables(), "complete"))))
    complete_train = complete.training(2018)
    complete_fit = _fit_specification("lightgbm", "lightgbm", complete_train, lineage=complete.lineage)
    complete_state = next(state for state in complete_fit.preprocessing.numeric if state.name == "original_dti")
    assert complete_state.path == "complete_training"
    scoring_rows = [dict(row) for row in complete.monthly_scoring("2018-01").predictors]
    scoring_keys = complete.monthly_scoring("2018-01").keys
    scoring_rows[0]["original_dti"] = ""
    complete_full, complete_booster = _booster_dti(complete_fit, scoring_keys, scoring_rows)
    assert complete_booster[0] == pytest.approx(complete_state.median)
    complete_support = _aggregate_lightgbm_support(complete_fit, scoring_keys, scoring_rows)
    assert complete_support["fallback"]["original_dti"] == 1
    assert complete_support["native_missing"]["original_dti"] == 0
    assert complete_support["support_excursion"]["original_dti"] >= 1
    before = complete_fit.learned_fingerprint()
    complete_fit.support_report(scoring_keys, scoring_rows)
    assert complete_fit.learned_fingerprint() == before

    missing_train_tables = _replace_dti(_pilot_tables(), "all_missing")
    missing_access = PilotAccess(BenchmarkAccess(TemporalReader(missing_train_tables)))
    missing_batch = missing_access.training(2018)
    missing_fit = _fit_specification("lightgbm", "lightgbm", missing_batch, lineage=missing_access.lineage)
    missing_state = next(state for state in missing_fit.preprocessing.numeric if state.name == "original_dti")
    assert missing_state.path == "disabled_constant"
    later_rows = [dict(row) for row in missing_access.monthly_scoring("2018-01").predictors]
    later_keys = missing_access.monthly_scoring("2018-01").keys
    later_rows[0]["original_dti"] = "40"
    later_full, later_booster = _booster_dti(missing_fit, later_keys, later_rows)
    assert later_full[0] == 0.0
    assert later_booster is None
    later_support = _aggregate_lightgbm_support(missing_fit, later_keys, later_rows)
    assert later_support["disabled_constant"]["original_dti"] == len(later_keys)
    assert later_support["fallback"]["original_dti"] == 0
    missing_fit.support_report(later_keys, later_rows)
    assert missing_fit.preprocessing.numeric[2].path == "disabled_constant"


def test_mapping_summary_preserves_zero_and_solver_diagnostics(complete_pilot: dict) -> None:
    lightgbm = next(item for item in complete_pilot["specifications"] if item["specification"] == "lightgbm")
    intercept = lightgbm["mappings"]["intercept_only"]
    primary = lightgbm["mappings"]["primary_logistic"]
    assert intercept["slope"] == 1.0
    assert intercept["slope_fixed"] is True
    assert intercept["uncertainty"]["slope_se"] is None
    assert intercept["uncertainty"]["slope_se_estimated"] is False
    assert intercept["uncertainty"]["structural_slope_se"] == 0.0
    assert intercept["n_iter"] is not None and intercept["n_iter"] >= 1
    assert intercept["solver_success"] is True
    assert intercept["post_fit_accepted"] is True
    assert intercept["gradient_tol"] is not None
    assert primary["slope_fixed"] is False
    assert primary["uncertainty"]["slope_se"] is not None
    assert primary["n_iter"] is not None
    dummy = type("Mapping", (), {})()
    dummy.mapping_variant = "intercept_only"
    dummy.calibration_scenario = "resolved_only"
    dummy.success = True
    dummy.reason = None
    dummy.failure_kind = None
    dummy.intercept = 0.1
    dummy.slope = 1.0
    dummy.included_count = 4
    dummy.omitted_count = 0
    dummy.event_count = 1
    dummy.negative_count = 3
    dummy.uncertainty = {"defined": True, "reason": None, "intercept_se": 0.2, "slope_se": 0.0, "note": "slope is fixed at one"}
    dummy.diagnostics = {"solver": {"n_iter": 0, "success": True, "gradient_tol": 1e-10, "parameter_tol": 1e-12}}
    summary = _mapping_summary(dummy)
    assert summary["n_iter"] == 0
    assert summary["uncertainty"]["structural_slope_se"] == 0.0
    assert summary["uncertainty"]["intercept_se"] == 0.2


def test_public_pilot_entry_points_have_no_private_dependencies() -> None:
    source = Path("src/credit_risk/predictive_benchmark/m25_pilot.py").read_text()
    tree = ast.parse(source)
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                called.add(func.id)
            elif isinstance(func, ast.Attribute):
                called.add(func.attr)
    assert "pair_staged_with_assessment" not in called
    assert "include_sensitivity=False" in source.replace(" ", "")
    source_methods = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    assert "later_assessment" in source_methods
    assert "followup_view" not in source
    assert "data/raw" not in source
    test_tree = ast.parse(Path("tests/test_m25_pilot.py").read_text())
    imported = []
    for node in ast.walk(test_tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert "credit_risk.predictive_benchmark.m25_pilot" in imported
    cli = Path("src/credit_risk/cli.py").read_text()
    assert 'add_parser("pilot")' in cli
