"""Synthetic delayed engine isolation, reuse fallback and first-year identity."""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_access import TemporalReader, TemporalTables
from credit_risk.temporal_robustness.m32_engine import ReplayEngine
from credit_risk.temporal_robustness.m36_access import DelayedAccess, DelayedCalibrationRequest, DelayedTrainingRequest
from credit_risk.temporal_robustness.m36_engine import DelayEngineStop, DelayedReplayEngine
from credit_risk.temporal_robustness.m36_state import delayed_recipe_key
from m32_fixtures import RUN, estimator_tables


def _clone(tables: TemporalTables) -> TemporalTables:
    return TemporalTables(
        candidates=deepcopy(tables.candidates),
        features=deepcopy(tables.features),
        outcomes=deepcopy(tables.outcomes),
        run_id=tables.run_id,
    )


def _launch_and_delay(recipe: str = "RCS-01") -> tuple[DelayedReplayEngine, TemporalReader]:
    reader = TemporalReader(estimator_tables(end_scoring="2010-12"))
    engine = DelayedReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe=recipe)
    engine.update_unit(launch=2008, recipe=recipe, scheduled_year=2009)
    return engine, reader


def test_lin01_is_rejected_and_first_delayed_update_needs_no_2007_fit() -> None:
    reader = TemporalReader(estimator_tables())
    engine = DelayedReplayEngine(reader, expected_run_id=RUN)
    with pytest.raises(Exception, match="RCS-01, WOE-01 and LGB-04"):
        engine.launch_unit(launch=2008, recipe="LIN-01")
    engine.launch_unit(launch=2008, recipe="RCS-01")
    engine.update_unit(launch=2008, recipe="RCS-01", scheduled_year=2009)
    access = DelayedAccess(reader)
    train = access.training(DelayedTrainingRequest(launch=2008, scheduled_year=2009))
    assert train.m13_request_year == 2008
    assert all(item.get("update") != 2007 for item in engine.traces)


def test_first_post_launch_year_matches_frozen_on_current_loans() -> None:
    engine, reader = _launch_and_delay()
    primary = ReplayEngine(reader, expected_run_id=RUN)
    primary.launch_unit(launch=2008, recipe="RCS-01")
    primary.update_unit(launch=2008, recipe="RCS-01", update_year=2009)
    frozen = primary.score_month(
        launch=2008,
        recipe="RCS-01",
        scoring_month="2009-01",
        pool_identity=primary.current_pool(launch=2008, scoring_month="2009-01"),
    )
    f_probs = [row["predicted_probability"] for row in frozen if row["strategy"] == "F"]
    rows = engine.score_month(launch=2008, recipe="RCS-01", scoring_month="2009-01")
    c_rows = [row for row in rows if row["strategy"] == "C"]
    r_rows = [row for row in rows if row["strategy"] == "R"]
    assert c_rows and r_rows
    for c_row, r_row, f_prob in zip(c_rows, r_rows, f_probs, strict=True):
        assert c_row["raw_margin"] == r_row["raw_margin"]
        assert c_row["predicted_probability"] == r_row["predicted_probability"]
        assert c_row["base_ref"] == r_row["base_ref"]
        assert c_row["predicted_probability"] == f_prob
        assert r_row["predicted_probability"] == f_prob


def test_later_year_matches_direct_cutoff_corrected_fit() -> None:
    engine, reader = _launch_and_delay()
    engine.update_unit(launch=2008, recipe="RCS-01", scheduled_year=2010)
    comparison = engine.compare_direct_fit(
        launch=2008,
        recipe="RCS-01",
        scheduled_year=2010,
        scoring_month="2010-01",
    )
    assert comparison["window_year"] == 2009
    assert comparison["max_abs_margin"] <= 1e-12
    primary = ReplayEngine(reader, expected_run_id=RUN)
    primary.launch_unit(launch=2008, recipe="RCS-01")
    primary.update_unit(launch=2008, recipe="RCS-01", update_year=2009)
    primary.update_unit(launch=2008, recipe="RCS-01", update_year=2010)
    frozen = primary.score_month(
        launch=2008,
        recipe="RCS-01",
        scoring_month="2010-01",
        pool_identity=primary.current_pool(launch=2008, scoring_month="2010-01"),
    )
    delayed = engine.score_month(launch=2008, recipe="RCS-01", scoring_month="2010-01")
    f_margins = [row["raw_margin"] for row in frozen if row["strategy"] == "F"]
    c_margins = [row["raw_margin"] for row in delayed if row["strategy"] == "C"]
    assert f_margins == c_margins


def test_january_2010_mixed_role_overlap_keeps_launch_roles_separate() -> None:
    reader = TemporalReader(estimator_tables(end_scoring="2010-12"))
    delayed = DelayedReplayEngine(reader, expected_run_id=RUN)
    delayed.launch_unit(launch=2008, recipe="RCS-01")
    delayed.update_unit(launch=2008, recipe="RCS-01", scheduled_year=2009)
    delayed.update_unit(launch=2008, recipe="RCS-01", scheduled_year=2010)
    delayed.launch_unit(launch=2010, recipe="RCS-01")
    older = delayed.score_month(launch=2008, recipe="RCS-01", scoring_month="2010-01")
    newer = delayed.score_month(launch=2010, recipe="RCS-01", scoring_month="2010-01")
    older_keys = {(row["loan_identifier"], row["decision_month"]) for row in older}
    newer_keys = {(row["loan_identifier"], row["decision_month"]) for row in newer}
    assert older_keys == newer_keys
    older_c = [row for row in older if row["strategy"] == "C"]
    newer_c = [row for row in newer if row["strategy"] == "C"]
    newer_r = [row for row in newer if row["strategy"] == "R"]
    assert [row["raw_margin"] for row in newer_c] == [row["raw_margin"] for row in newer_r]
    assert [row["predicted_probability"] for row in newer_c] == [
        row["predicted_probability"] for row in newer_r
    ]
    assert [row["base_ref"] for row in older_c] != [row["base_ref"] for row in newer_c]
    assert delayed.book.unit_at(delayed_recipe_key(2008, "RCS-01"), 2010).frozen.base_ref != (
        delayed.book.unit_at(delayed_recipe_key(2010, "RCS-01"), 2010).frozen.base_ref
    )


def test_october_2007_label_cannot_affect_delayed_january_2011() -> None:
    tables = estimator_tables(end_scoring="2011-03")
    reader = TemporalReader(tables)
    engine = DelayedReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="RCS-01")
    for year in (2009, 2010, 2011):
        engine.update_unit(launch=2008, recipe="RCS-01", scheduled_year=year)
    before = engine.score_month(launch=2008, recipe="RCS-01", scoring_month="2011-01")
    mutated = _clone(tables)
    outcomes = []
    for row in mutated.outcomes or []:
        if row["decision_month"] == "2007-10" and row["outcome_state"] in {"E", "N"}:
            flipped = dict(row)
            flipped["outcome_state"] = "N" if row["outcome_state"] == "E" else "E"
            flipped["binary_label"] = "0" if flipped["outcome_state"] == "N" else "1"
            outcomes.append(flipped)
        else:
            outcomes.append(row)
    mutated.outcomes = outcomes
    access = DelayedAccess(TemporalReader(mutated))
    cal = access.primary_calibration(DelayedCalibrationRequest(launch=2008, scheduled_year=2011))
    assert all(key.decision_month != "2007-10" for key in cal.batch.keys)
    engine2 = DelayedReplayEngine(TemporalReader(mutated), expected_run_id=RUN)
    engine2.launch_unit(launch=2008, recipe="RCS-01")
    for year in (2009, 2010, 2011):
        engine2.update_unit(launch=2008, recipe="RCS-01", scheduled_year=year)
    after = engine2.score_month(launch=2008, recipe="RCS-01", scoring_month="2011-01")
    assert [row["predicted_probability"] for row in before] == [row["predicted_probability"] for row in after]


def test_jointly_altered_calibration_label_is_rejected() -> None:
    engine, reader = _launch_and_delay()
    access = DelayedAccess(reader)
    cal = access.primary_calibration(DelayedCalibrationRequest(launch=2008, scheduled_year=2010))
    flipped = [1 - int(label) for label in cal.batch.labels]
    launched = engine.book.unit(delayed_recipe_key(2008, "RCS-01"))
    with pytest.raises(DelayEngineStop, match="authoritative delayed reader"):
        engine.update_unit(
            launch=2008,
            recipe="RCS-01",
            scheduled_year=2010,
            c_override={"keys": cal.batch.keys, "labels": flipped},
            r_override={"keys": cal.batch.keys, "labels": flipped},
        )
    current = engine.book.unit(delayed_recipe_key(2008, "RCS-01"))
    assert current.retrained.base_ref == launched.retrained.base_ref


def test_future_mutation_does_not_change_earlier_delayed_predictions() -> None:
    tables = estimator_tables(end_scoring="2010-12")
    reader = TemporalReader(tables)
    engine = DelayedReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="RCS-01")
    engine.update_unit(launch=2008, recipe="RCS-01", scheduled_year=2009)
    before = engine.score_month(launch=2008, recipe="RCS-01", scoring_month="2009-06")
    mutated = _clone(tables)
    outcomes = []
    for row in mutated.outcomes or []:
        if row["decision_month"] >= "2010-01" and row["outcome_state"] in {"E", "N"}:
            flipped = dict(row)
            flipped["outcome_state"] = "N" if row["outcome_state"] == "E" else "E"
            flipped["binary_label"] = "0" if flipped["outcome_state"] == "N" else "1"
            outcomes.append(flipped)
        else:
            outcomes.append(row)
    mutated.outcomes = outcomes
    engine2 = DelayedReplayEngine(TemporalReader(mutated), expected_run_id=RUN)
    engine2.launch_unit(launch=2008, recipe="RCS-01")
    engine2.update_unit(launch=2008, recipe="RCS-01", scheduled_year=2009)
    after = engine2.score_month(launch=2008, recipe="RCS-01", scoring_month="2009-06")
    assert [row["predicted_probability"] for row in before] == [row["predicted_probability"] for row in after]
    scoring_before = reader.monthly_scoring.__wrapped__ if hasattr(reader.monthly_scoring, "__wrapped__") else None
    del scoring_before
    pool_before = DelayedAccess(reader).monthly_scoring(launch=2008, scoring_month="2009-06")
    pool_after = DelayedAccess(TemporalReader(mutated)).monthly_scoring(launch=2008, scoring_month="2009-06")
    assert pool_before.keys == pool_after.keys
    assert pool_before.predictors == pool_after.predictors


def test_hash_or_prediction_cannot_substitute_for_fitted_state() -> None:
    engine, _reader = _launch_and_delay()
    with pytest.raises(DelayEngineStop, match="incomplete|hash or a prediction"):
        engine.update_unit(
            launch=2008,
            recipe="RCS-01",
            scheduled_year=2010,
            verified_prior={"hash_only": True, "base_ref": "abc"},
        )


def test_shared_launch_identity_against_primary_engine() -> None:
    reader = TemporalReader(estimator_tables())
    primary = ReplayEngine(reader, expected_run_id=RUN)
    delayed = DelayedReplayEngine(reader, expected_run_id=RUN)
    primary.launch_unit(launch=2008, recipe="WOE-01")
    delayed.launch_unit(launch=2008, recipe="WOE-01")
    primary_rows = primary.score_month(
        launch=2008,
        recipe="WOE-01",
        scoring_month="2008-01",
        pool_identity=primary.current_pool(launch=2008, scoring_month="2008-01"),
    )
    delayed_rows = delayed.score_month(launch=2008, recipe="WOE-01", scoring_month="2008-01")
    f_probs = [row["predicted_probability"] for row in primary_rows if row["strategy"] == "F"]
    c_probs = [row["predicted_probability"] for row in delayed_rows if row["strategy"] == "C"]
    assert f_probs == c_probs
