"""Synthetic M3.2 information-boundary and calibration-authorization tests."""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_access import (
    KeyRow,
    MonthlyScoringRequest,
    PrimaryCalibrationRequest,
    TemporalReader,
    TemporalTables,
)
from credit_risk.temporal_robustness.m31_state import recipe_key
from credit_risk.temporal_robustness.m32_engine import EngineStop, ReplayEngine
from m32_fixtures import RUN, estimator_tables, feature, outcome


def _clone_tables(tables: TemporalTables) -> TemporalTables:
    return TemporalTables(
        candidates=deepcopy(tables.candidates),
        features=deepcopy(tables.features),
        outcomes=deepcopy(tables.outcomes),
        run_id=tables.run_id,
    )


def test_jointly_flipped_label_is_rejected_before_state_acceptance() -> None:
    reader = TemporalReader(estimator_tables())
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="RCS-01")
    launched = engine.book.unit(recipe_key(2008, "RCS-01"))
    cal = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2009))
    flipped = [1 - int(label) for label in cal.labels]
    caller_pairs = tuple(
        (key.loan_identifier, key.decision_month, int(label))
        for key, label in zip(cal.keys, flipped, strict=True)
    )
    with pytest.raises(EngineStop, match="authoritative reader"):
        engine.update_unit(
            launch=2008,
            recipe="RCS-01",
            update_year=2009,
            c_override={"keys": cal.keys, "labels": flipped, "pairs": caller_pairs},
            r_override={"keys": cal.keys, "labels": flipped},
        )
    current = engine.book.unit(recipe_key(2008, "RCS-01"))
    assert current.retrained.base_ref == launched.retrained.base_ref
    assert 2009 not in (engine.book.snapshots.get(recipe_key(2008, "RCS-01")) or {})


def test_jointly_substituted_off_window_key_is_rejected() -> None:
    reader = TemporalReader(estimator_tables())
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="LIN-01")
    launched = engine.book.unit(recipe_key(2008, "LIN-01"))
    cal = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2009))
    keys = list(cal.keys)
    keys[0] = KeyRow("SC-2008-01-00", "2008-01")
    with pytest.raises(EngineStop, match="authoritative reader"):
        engine.update_unit(
            launch=2008,
            recipe="LIN-01",
            update_year=2009,
            c_override={"keys": tuple(keys), "labels": cal.labels},
            r_override={"keys": tuple(keys), "labels": cal.labels},
        )
    current = engine.book.unit(recipe_key(2008, "LIN-01"))
    assert current.frozen.base_ref == launched.frozen.base_ref


def test_future_labels_and_unrelated_rows_do_not_change_earlier_predictions() -> None:
    tables = estimator_tables()
    reader = TemporalReader(tables)
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="RCS-01")
    pool = engine.current_pool(launch=2008, scoring_month="2008-03")
    before = engine.score_month(
        launch=2008, recipe="RCS-01", scoring_month="2008-03", pool_identity=pool
    )
    frozen_margin = before[0]["raw_margin"]
    mutated = _clone_tables(tables)
    for row in mutated.outcomes or []:
        if row["decision_month"] >= "2008-01":
            row["outcome_state"] = "E" if row["outcome_state"] != "E" else "N"
            row["binary_label"] = "1" if row["outcome_state"] == "E" else "0"
    later = TemporalReader(mutated)
    later_engine = ReplayEngine(later, expected_run_id=RUN)
    later_engine.launch_unit(launch=2008, recipe="RCS-01")
    later_pool = later_engine.current_pool(launch=2008, scoring_month="2008-03")
    after = later_engine.score_month(
        launch=2008, recipe="RCS-01", scoring_month="2008-03", pool_identity=later_pool
    )
    assert [row["raw_margin"] for row in after] == [row["raw_margin"] for row in before]
    target = before[0]["loan_identifier"]
    unrelated = _clone_tables(tables)
    for row in unrelated.features:
        if row["decision_month"] == "2008-03" and row["loan_identifier"] != target:
            row["classic_fico"] = "610"
    other_reader = TemporalReader(unrelated)
    other_engine = ReplayEngine(other_reader, expected_run_id=RUN)
    other_engine.launch_unit(launch=2008, recipe="RCS-01")
    other_pool = other_engine.current_pool(launch=2008, scoring_month="2008-03")
    other_rows = other_engine.score_month(
        launch=2008, recipe="RCS-01", scoring_month="2008-03", pool_identity=other_pool
    )
    target_after = next(row for row in other_rows if row["loan_identifier"] == target and row["strategy"] == "F")
    assert target_after["raw_margin"] == frozen_margin


def test_calibration_only_mutation_does_not_change_base_fit() -> None:
    tables = estimator_tables()
    reader = TemporalReader(tables)
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="WOE-01")
    base_ref = engine.book.unit(recipe_key(2008, "WOE-01")).frozen.base_ref
    mutated = _clone_tables(tables)
    for row in mutated.features:
        if "2004-10" <= row["decision_month"] <= "2005-09":
            row["classic_fico"] = "800"
    other = ReplayEngine(TemporalReader(mutated), expected_run_id=RUN)
    other.launch_unit(launch=2008, recipe="WOE-01")
    assert other.book.unit(recipe_key(2008, "WOE-01")).frozen.base_ref == base_ref
    assert other.book.unit(recipe_key(2008, "WOE-01")).frozen.mapping_ref != engine.book.unit(
        recipe_key(2008, "WOE-01")
    ).frozen.mapping_ref


def test_memory_probe_releases_monthly_rows() -> None:
    reader = TemporalReader(estimator_tables())
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="LGB-04")
    for month in ("2008-01", "2008-02", "2008-03"):
        pool = engine.current_pool(launch=2008, scoring_month=month)
        engine.score_month(launch=2008, recipe="LGB-04", scoring_month=month, pool_identity=pool)
        assert engine.memory.retained_loan_rows == 0
        assert engine.memory.active_scoring_rows == 0
    snapshot = engine.memory.snapshot()
    assert snapshot["peak_fit_rows"] > 0
    assert snapshot["peak_scoring_rows"] > 0
    assert snapshot["retained_loan_rows"] == 0
    assert snapshot["peak_fitted_objects"] >= 1
