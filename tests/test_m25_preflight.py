"""Synthetic M2.5 preflight tests. No private files, archives or real tables."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest

from credit_risk.analytical_dataset.m13_access import (
    MonthlyScoringRequest,
    TemporalAccess,
    TemporalAccessError,
    TemporalReader,
    TemporalTables,
    TrainingRequest,
)
from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule
from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, BenchmarkAccessError
from credit_risk.predictive_benchmark.m21_schedule import (
    launch_month_memberships,
    shared_scoring_months,
    unique_scoring_months,
)
from credit_risk.predictive_benchmark.m22_logistic import LogisticContractError, parse_predictor_row as parse_logistic
from credit_risk.predictive_benchmark.m22_scorecard import ScorecardError, parse_predictor_row as parse_scorecard
from credit_risk.predictive_benchmark.m23_lightgbm_features import LightGBMContractError, parse_predictor_row as parse_lightgbm
from credit_risk.predictive_benchmark.m24_calibration_run import scenario_labels
from credit_risk.feasibility.m02_io import write_json
from credit_risk.analytical_dataset.m14_contract import RECONCILIATION_VERSION
from credit_risk.predictive_benchmark.m25_preflight import (
    M1_CALIBRATION_REFERENCE,
    REQUIRED_DEVELOPMENT_RUN_ID,
    PreflightError,
    calendar_contract_summary,
    calibration_reference_matches,
    comparable_scenario_support,
    open_bulk_session,
    request_local_primary_counts,
    require_development_run_id,
    run_preflight_on_access,
    validate_specification_domains,
)
from test_m13_access import (
    INDEX,
    RUN,
    _candidate,
    _feature,
    _outcome,
    _tables,
    _write_m0_pin,
    _write_m1_artifacts,
)
from test_m24_integration import _tables as m24_integration_tables

PARSERS = (parse_logistic, parse_scorecard, parse_lightgbm)
PARSER_ERRORS = (LogisticContractError, ScorecardError, LightGBMContractError, KeyError)


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "classic_fico": "720",
        "original_ltv": "80",
        "original_dti": "35",
        "original_principal": "200000",
        "contractual_rate": "4.25",
        "original_term": "360",
        "loan_purpose": "P",
        "occupancy_status": "P",
        "borrower_count": "one",
        "entry_age": "2",
    }
    row.update(overrides)
    return {name: row[name] for name in PREDICTOR_FIELDS}


def _add_months(month: str, delta: int) -> str:
    year = int(month[:4])
    mon = int(month[5:7])
    total = year * 12 + (mon - 1) + delta
    year, mon0 = divmod(total, 12)
    return f"{year:04d}-{mon0 + 1:02d}"


def _month_span(start: str, end: str) -> list[str]:
    months = []
    current = start
    while current <= end:
        months.append(current)
        current = _add_months(current, 1)
    return months


def _development_tables(*, invalid_term_zero: bool = False) -> TemporalTables:
    candidates: list[dict[str, str]] = []
    features: list[dict[str, str]] = []
    outcomes: list[dict[str, str]] = []
    for index, month in enumerate(_month_span("1999-10", "2018-09")):
        loan_id = f"M-{month}"
        state = "E" if index % 7 == 0 else "N"
        term = "0" if invalid_term_zero and month == "2006-10" else ("120", "180", "240", "300", "360")[index % 5]
        dti = "0" if index % 11 == 0 else ("" if index % 13 == 0 else "35")
        candidates.append(_candidate(loan_id, month))
        features.append(_feature(loan_id, month))
        features[-1]["original_term"] = term
        features[-1]["original_dti"] = dti
        features[-1]["entry_age"] = str(index % 14)
        outcomes.append(_outcome(loan_id, month, state=state))
    for loan_id, month, collision in (
        ("CAL-COL", "2012-03", "true"),
        ("CAL-U", "2012-08", "false"),
    ):
        candidates.append(_candidate(loan_id, month))
        features.append(_feature(loan_id, month, fico="700"))
        row = _outcome(loan_id, month, state="U")
        row["unresolved_collision"] = collision
        if collision == "true":
            row["primary_reason"] = "same_month_event_exit"
        outcomes.append(row)
    return TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=RUN,
        index_version=INDEX,
    )


def test_request_local_zero_omitted_is_not_the_complete_pool() -> None:
    access = BenchmarkAccess(TemporalReader(m24_integration_tables()))
    primary = access.primary_calibration(2015)
    sensitivity = access.calibration_sensitivity(2015)
    local = request_local_primary_counts(primary)
    comparable = comparable_scenario_support(primary, sensitivity)
    assert len(sensitivity.keys) == 50
    assert local["included"] == 48
    assert local["omitted"] == 0
    assert local["positive"] == 15
    assert local["denominator_kind"] == "request_local_resolved_only"
    assert comparable["denominator"] == 50
    assert comparable["n_unresolved"] == 2
    assert comparable["n_collisions"] == 1
    expected = {
        "resolved_only": {"included": 48, "omitted": 2, "positive": 15},
        "collisions_as_positive": {"included": 49, "omitted": 1, "positive": 16},
        "unresolved_as_negative": {"included": 50, "omitted": 0, "positive": 15},
        "unresolved_as_positive": {"included": 50, "omitted": 0, "positive": 17},
    }
    for scenario, row in expected.items():
        observed = comparable["scenarios"][scenario]
        assert observed["included"] == row["included"]
        assert observed["omitted"] == row["omitted"]
        assert observed["positive"] == row["positive"]
        assert observed["denominator"] == 50
    for scenario in (
        "collisions_as_positive",
        "unresolved_as_negative",
        "unresolved_as_positive",
    ):
        _keys, labels, omitted = scenario_labels(sensitivity, scenario)
        observed = comparable["scenarios"][scenario]
        assert omitted == observed["omitted"]
        assert len(labels) == observed["included"]
        assert sum(labels) == observed["positive"]
    assert primary.labels == tuple(
        int(side["binary_label"])
        for side in sensitivity.side
        if side["outcome_state"] != "U"
    )


def test_wrong_identity_and_missing_run_id_are_rejected() -> None:
    with pytest.raises(PreflightError, match="required"):
        require_development_run_id(None)
    with pytest.raises(PreflightError, match="authorized development run"):
        require_development_run_id("20261224T000000Z_full")
    with pytest.raises(PreflightError, match="path"):
        require_development_run_id("data/interim/m0/accepted")
    assert require_development_run_id(REQUIRED_DEVELOPMENT_RUN_ID) == REQUIRED_DEVELOPMENT_RUN_ID


def test_widened_windows_and_protected_dates_are_rejected() -> None:
    access = BenchmarkAccess(TemporalReader(_development_tables()))
    canonical = authorized_update_schedule(2015)
    widened = replace(
        canonical,
        train_start="2006-09",
        train_months=("2006-09",) + canonical.train_months,
    )
    with pytest.raises(BenchmarkAccessError, match="canonical calendar"):
        access.training(2015, schedule=widened)
    with pytest.raises(BenchmarkAccessError, match="cutoff"):
        access.training(2015, cutoff="2020-12")
    with pytest.raises(BenchmarkAccessError, match="outside the authorized development calendar"):
        access.training(2019)
    with pytest.raises(BenchmarkAccessError):
        access.monthly_scoring("2018-10")
    reader = TemporalReader(_development_tables())
    with pytest.raises(TemporalAccessError):
        reader.monthly_scoring(MonthlyScoringRequest(launch=2016, scoring_month="2018-10"))
    with pytest.raises(TemporalAccessError):
        reader.training(TrainingRequest(update_year=2021))


def test_invalid_domains_distinguish_zero_missing_and_term_zero() -> None:
    zero = _row(original_dti="0", original_term="200", entry_age="0")
    missing = _row(original_dti="", original_term="", entry_age="")
    for parser in PARSERS:
        parsed_zero = parser(zero)
        parsed_missing = parser(missing)
        if parser is parse_scorecard:
            assert parsed_zero.numeric["original_dti"] == 0.0
            assert parsed_missing.numeric["original_dti"] is None
            assert parsed_zero.categorical["original_term"] == "other"
            assert parsed_missing.categorical["original_term"] == "missing"
        else:
            assert parsed_zero["original_dti"] == 0.0
            assert parsed_missing["original_dti"] is None
            assert parsed_zero["original_term"] == 200
            assert parsed_missing["original_term"] is None
    for parser in PARSERS:
        with pytest.raises(PARSER_ERRORS):
            parser(_row(original_term="0"))
        with pytest.raises(PARSER_ERRORS):
            parser(_row(original_dti="999"))
        with pytest.raises(PARSER_ERRORS):
            parser(_row(original_principal="0"))
        with pytest.raises(PARSER_ERRORS):
            parser(_row(loan_purpose="X"))
    from credit_risk.analytical_dataset.m13_access import KeyRow

    valid = validate_specification_domains(
        (KeyRow("A", "2015-01"),),
        (_row(original_dti="0"),),
        role="training",
        update_year=2015,
    )
    invalid = validate_specification_domains(
        (KeyRow("B", "2015-01"),),
        (_row(original_term="0"),),
        role="training",
        update_year=2015,
    )
    misaligned = validate_specification_domains(
        (KeyRow("C", "2015-01"), KeyRow("D", "2015-01")),
        (_row(),),
        role="training",
        update_year=2015,
    )
    assert valid["ok"] is True
    assert invalid["ok"] is False
    assert invalid["violations"]
    assert all("original_term" == item["field"] or item["field"] == "schema" for item in invalid["violations"])
    assert all("B" not in str(item) for item in invalid["violations"])
    assert misaligned["ok"] is False


def _rewrite_run_id(tables: TemporalTables, run_id: str) -> TemporalTables:
    def rewrite(rows):
        out = []
        for row in rows:
            item = dict(row)
            item["run_id"] = run_id
            out.append(item)
        return out

    return TemporalTables(
        candidates=rewrite(tables.candidates),
        features=rewrite(tables.features),
        outcomes=rewrite(tables.outcomes or []),
        run_id=run_id,
        index_version=tables.index_version,
    )


def _write_development_session(root: Path) -> None:
    run_id = REQUIRED_DEVELOPMENT_RUN_ID
    tables = _rewrite_run_id(_tables([("PIN1", "2015-01", "N", "40.00")]), run_id)
    accepted = root / "data/interim/m0/accepted"
    accepted.mkdir(parents=True, exist_ok=True)
    from credit_risk.analytical_dataset.m13_contract import (
        CANDIDATE_TABLE_FIELDS,
        FEATURE_TABLE_FIELDS,
        OUTCOME_TABLE_FIELDS,
    )
    from credit_risk.core.schema import ENTRY_INDEX_FIELDS, FOLLOWUP_VIEW_FIELDS, POPULATION_VIEW_FIELDS
    from credit_risk.feasibility.m02_io import write_csv_gz
    from credit_risk.core.inventory import sha256_file

    index_row = {name: "" for name in ENTRY_INDEX_FIELDS}
    index_row.update({"index_version": INDEX, "loan_identifier": "PIN1", "entry_month": "2015-01", "source_vintage": "2015"})
    pop_row = {name: "" for name in POPULATION_VIEW_FIELDS}
    pop_row.update({"index_version": INDEX, "loan_identifier": "PIN1", "entry_month": "2015-01"})
    follow_row = {name: "" for name in FOLLOWUP_VIEW_FIELDS}
    follow_row.update(
        {
            "index_version": INDEX,
            "loan_identifier": "PIN1",
            "entry_month": "2015-01",
            "period": "2015-02",
            "months_since_entry": "1",
        }
    )
    write_csv_gz(accepted / "entry_index.csv.gz", ENTRY_INDEX_FIELDS, [index_row])
    write_csv_gz(accepted / "population_view.csv.gz", POPULATION_VIEW_FIELDS, [pop_row])
    write_csv_gz(accepted / "followup_view.csv.gz", FOLLOWUP_VIEW_FIELDS, [follow_row])
    write_csv_gz(
        accepted / "followup_coverage.csv.gz",
        ("index_version", "loan_identifier", "entry_month", "n_followup_rows"),
        [{"index_version": INDEX, "loan_identifier": "PIN1", "entry_month": "2015-01", "n_followup_rows": "1"}],
    )
    write_json(accepted / "run_manifest.json", {"run_id": run_id, "label": "full", "index_version": INDEX, "years_read": [2015]})
    write_json(
        root / "data/interim/m0/CURRENT.json",
        {
            "accepted_path": "data/interim/m0/accepted",
            "run_id": run_id,
            "index_version": INDEX,
            "files": {
                name: sha256_file(accepted / name)
                for name in (
                    "entry_index.csv.gz",
                    "population_view.csv.gz",
                    "followup_view.csv.gz",
                    "followup_coverage.csv.gz",
                    "run_manifest.json",
                )
            },
        },
    )
    write_json(
        root / "artifacts/m0_1/access_config.json",
        {
            "pretest_information_cutoff": "2020-12",
            "extraction_allowance_months": 3,
            "horizon_months": 24,
            "latest_allowed_decision": "2018-09",
            "followup_start_offset": 1,
            "followup_end_offset": 24,
        },
    )
    interim = root / "data/interim/m1" / run_id
    write_csv_gz(interim / "candidates.csv.gz", CANDIDATE_TABLE_FIELDS, tables.candidates)
    write_csv_gz(interim / "features.csv.gz", FEATURE_TABLE_FIELDS, tables.features)
    write_csv_gz(interim / "outcomes.csv.gz", OUTCOME_TABLE_FIELDS, tables.outcomes or [])
    write_json(interim / "run_manifest.json", {"dataset_version": "m1.1-entries-v1.1", "run_id": run_id, "index_version": INDEX})
    write_json(
        interim / "outcomes_manifest.json",
        {
            "dataset_version": "m1.2-outcomes-v1",
            "interface_version": "m1.2-outcome-fn-v1",
            "m11_dataset_version": "m1.1-entries-v1.1",
            "run_id": run_id,
            "index_version": INDEX,
            "files": {
                "m11_candidates_sha256": sha256_file(interim / "candidates.csv.gz"),
                "m11_features_sha256": sha256_file(interim / "features.csv.gz"),
            },
        },
    )
    write_json(
        root / "artifacts" / "m1_4" / run_id / "run_manifest.json",
        {"run_id": run_id, "reconciliation_version": RECONCILIATION_VERSION, "ok": True},
    )


def test_bulk_session_end_recheck_detects_changed_pin_and_artifact(tmp_path: Path) -> None:
    _write_development_session(tmp_path)
    session, access, identity = open_bulk_session(tmp_path, REQUIRED_DEVELOPMENT_RUN_ID)
    assert identity["run_id"] == REQUIRED_DEVELOPMENT_RUN_ID
    assert isinstance(access.source, TemporalReader)
    scored = access.monthly_scoring("2015-01")
    assert [key.loan_identifier for key in scored.keys] == ["PIN1"]
    session.recheck()

    pointer = tmp_path / "data/interim/m0/CURRENT.json"
    original_pointer = pointer.read_text()
    pointer.write_text(original_pointer.replace(REQUIRED_DEVELOPMENT_RUN_ID, "20261224T180001Z_full"))
    still_served = access.monthly_scoring("2015-01")
    assert [key.loan_identifier for key in still_served.keys] == ["PIN1"]
    with pytest.raises(TemporalAccessError, match="changed after pin"):
        session.recheck()
    pointer.write_text(original_pointer)
    session.recheck()

    from credit_risk.analytical_dataset.m13_contract import CANDIDATE_TABLE_FIELDS
    from credit_risk.feasibility.m02_io import write_csv_gz

    candidate = dict(_rewrite_run_id(_tables([("PIN1", "2015-01", "N", "41.00")]), REQUIRED_DEVELOPMENT_RUN_ID).candidates[0])
    write_csv_gz(
        tmp_path / "data/interim/m1" / REQUIRED_DEVELOPMENT_RUN_ID / "candidates.csv.gz",
        CANDIDATE_TABLE_FIELDS,
        [candidate],
    )
    served_after_disk_change = access.monthly_scoring("2015-01")
    assert [key.loan_identifier for key in served_after_disk_change.keys] == ["PIN1"]
    with pytest.raises(TemporalAccessError, match="candidate identity"):
        session.recheck()


def test_changed_pin_is_rejected(tmp_path: Path) -> None:
    _write_m0_pin(tmp_path)
    tables = _tables([("PIN1", "2015-01", "N", "40.00")])
    _write_m1_artifacts(tmp_path, tables)
    access = TemporalAccess(tmp_path, expected_run_id=RUN)
    access.recheck()
    pointer = tmp_path / "data/interim/m0/CURRENT.json"
    payload = pointer.read_text()
    pointer.write_text(payload.replace(RUN, "20261224T180001Z_full"))
    with pytest.raises(TemporalAccessError, match="changed after pin"):
        access.recheck()
    with pytest.raises(TemporalAccessError):
        TemporalAccess(tmp_path, expected_run_id=RUN)


def test_calibration_reference_fails_on_genuine_mismatch() -> None:
    expected = dict(M1_CALIBRATION_REFERENCE[2008])
    observed = {
        "eligible": expected["eligible"],
        "E": expected["E"],
        "N": expected["resolved"] - expected["E"],
        "U": expected["U"],
        "resolved": expected["resolved"],
        "collisions": expected["collisions"],
    }
    assert calibration_reference_matches(observed, expected) is True
    mismatched = dict(observed)
    mismatched["E"] = expected["E"] + 1
    assert calibration_reference_matches(mismatched, expected) is False
    access = BenchmarkAccess(TemporalReader(_development_tables()))
    payload = run_preflight_on_access(access, require_real_references=True)
    assert payload["ok"] is False
    assert payload["status"] == "BLOCKED"
    update_2008 = next(row for row in payload["updates"] if row["update_year"] == 2008)
    assert update_2008["reference_ok"] is False
    assert update_2008["calibration"]["eligible"] != expected["eligible"]


def test_calendar_membership_counts() -> None:
    summary = calendar_contract_summary()
    assert summary["ok"] is True
    assert summary["n_updates"] == 11
    assert summary["n_launch_month_memberships"] == 213
    assert summary["n_shared_months"] == 84
    assert summary["n_unique_scoring_months"] == 129
    assert len(launch_month_memberships()) == 213
    assert len(shared_scoring_months()) == 84
    assert unique_scoring_months()[0] == "2008-01"
    assert unique_scoring_months()[-1] == "2018-09"


def test_synthetic_preflight_support_and_no_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("preflight must not fit, predict or assess")

    monkeypatch.setattr("credit_risk.predictive_benchmark.m22_logistic.fit_logistic", boom)
    monkeypatch.setattr("credit_risk.predictive_benchmark.m22_scorecard.fit_scorecard_from_training", boom)
    monkeypatch.setattr("credit_risk.predictive_benchmark.m23_lightgbm.fit_lightgbm_from_training", boom)
    monkeypatch.setattr("credit_risk.predictive_benchmark.m24_calibration_run.run_calibration_update", boom)
    monkeypatch.setattr(BenchmarkAccess, "later_assessment", boom)
    access = BenchmarkAccess(TemporalReader(_development_tables()))
    payload = run_preflight_on_access(access, require_real_references=False)
    assert payload["ok"] is True
    assert payload["status"] == "READY FOR PILOT REVIEW"
    assert payload["fitting_called"] is False
    assert payload["prediction_called"] is False
    assert payload["later_assessment_called"] is False
    assert payload["scoring"]["n_unique_months"] == 129
    assert payload["scoring"]["outcomes_consulted"] is False
    assert payload["calendar"]["n_launch_month_memberships"] == 213
    support_2015 = next(row for row in payload["training_support"] if row["update_year"] == 2015)
    assert support_2015["n_resolved"] > 0
    assert set(support_2015["terms"]) == {
        "120",
        "180",
        "240",
        "300",
        "360",
        "other_valid",
        "missing",
    }
    assert payload["term_vocabulary"]["decision"] == "left_for_review"
    january_2015 = next(row for row in payload["updates"] if row["update_year"] == 2015)
    assert january_2015["scenario_support"]["request_local_primary"]["omitted"] == 0
    assert january_2015["scenario_support"]["scenarios"]["resolved_only"]["omitted"] == 2


def test_invalid_term_zero_blocks_without_row_leakage() -> None:
    access = BenchmarkAccess(TemporalReader(_development_tables(invalid_term_zero=True)))
    payload = run_preflight_on_access(access, require_real_references=False)
    assert payload["ok"] is False
    assert payload["status"] == "BLOCKED"
    assert payload["domain"]["ok"] is False
    dumped = str(payload["domain"])
    assert "M-2006-10" not in dumped
    assert payload["domain"]["violations"]
    assert any(item["field"] == "original_term" for item in payload["domain"]["violations"])


def test_preflight_source_never_calls_fit_prediction_or_assessment() -> None:
    source = Path("src/credit_risk/predictive_benchmark/m25_preflight.py").read_text()
    tree = ast.parse(source)
    forbidden = {
        "fit_logistic",
        "fit_scorecard",
        "fit_scorecard_from_training",
        "fit_lightgbm",
        "fit_lightgbm_from_training",
        "predict_margins",
        "emit_margins",
        "later_assessment",
        "run_calibration_update",
        "fit_primary_logistic",
        "fit_intercept_only",
    }
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                called.add(func.id)
            elif isinstance(func, ast.Attribute):
                called.add(func.attr)
    assert called.isdisjoint(forbidden)
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert "credit_risk.predictive_benchmark.m24_calibration_run" not in imported
    assert "credit_risk.predictive_benchmark.m24_metrics" not in imported


def test_public_preflight_module_does_not_open_private_paths() -> None:
    source = Path("src/credit_risk/predictive_benchmark/m25_preflight.py").read_text()
    assert "followup_view" not in source
    assert "data/raw" not in source
    test_source = Path("tests/test_m25_preflight.py").read_text()
    assert "CURRENT.json" in test_source
