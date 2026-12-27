"""Synthetic M3.2 engine integration on frozen M2 estimators."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_access import (
    MonthlyScoringRequest,
    PrimaryCalibrationRequest,
    TemporalReader,
    TrainingRequest,
)
from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule
from credit_risk.predictive_benchmark.m21_access import lineage_from_source
from credit_risk.predictive_benchmark.m24_calibration import apply_primary_mapping
from credit_risk.temporal_robustness.m31_identity import FitReuseEvidence, ReuseRequest
from credit_risk.temporal_robustness.m31_state import recipe_key
from credit_risk.temporal_robustness.m32_contract import MAPPING_ATOL, MARGIN_ATOL, PROBABILITY_ATOL, REPLAY_ALIASES
from credit_risk.temporal_robustness.m32_engine import EngineStop, ReplayEngine, engine_config
from credit_risk.temporal_robustness.m32_evidence import freeze_fitting_inputs, scoring_pool_identity
from credit_risk.temporal_robustness.m32_fit import direct_fresh_fit, score_margins
from credit_risk.temporal_robustness.m32_recipes import bind_recipe_to_lineage, source_recipe
from m32_fixtures import RUN, estimator_tables


def _max_abs(left, right) -> float:
    return max(abs(float(a) - float(b)) for a, b in zip(left, right, strict=True))


@pytest.fixture(scope="module")
def estimator_reader() -> TemporalReader:
    return TemporalReader(estimator_tables())


@pytest.fixture(scope="module")
def launched_engine(estimator_reader: TemporalReader) -> ReplayEngine:
    engine = ReplayEngine(estimator_reader, expected_run_id=RUN)
    for recipe in REPLAY_ALIASES:
        engine.launch_unit(launch=2008, recipe=recipe)
        engine.update_unit(launch=2008, recipe=recipe, update_year=2009)
        engine.update_unit(launch=2008, recipe=recipe, update_year=2010)
        engine.launch_unit(launch=2010, recipe=recipe)
    return engine


def test_source_recipes_expose_frozen_primary_settings() -> None:
    rcs = source_recipe("RCS-01")
    woe = source_recipe("WOE-01")
    lgb = source_recipe("LGB-04")
    lin = source_recipe("LIN-01")
    assert rcs["family"] == "logistic" and rcs["specification"] == "spline" and rcs["l2"] == 0.0001
    assert woe["profile"] == "conservative" and woe["l2"] == 0.0001
    assert lgb["coupled_leaves_depth"] == [15, 4]
    assert lgb["coupled_min_data_lambda"] == [500, 5.0]
    assert lgb["num_boost_round"] == 150
    assert lin["specification"] == "linear" and lin["l2"] == 0.0001


def test_january_windows_and_early_outcomes(estimator_reader: TemporalReader) -> None:
    schedule = authorized_update_schedule(2008)
    assert schedule.T == "2007-12"
    assert schedule.m == "2005-09"
    assert schedule.train_start == "1999-10" and schedule.train_end == "2004-09"
    assert schedule.cal_start == "2004-10" and schedule.cal_end == "2005-09"
    train = estimator_reader.training(TrainingRequest(update_year=2008))
    cal = estimator_reader.primary_calibration(PrimaryCalibrationRequest(update_year=2008))
    train_ids = {key.loan_identifier for key in train.keys}
    cal_ids = {key.loan_identifier for key in cal.keys}
    assert "EARLY08" not in train_ids and "EARLY08" not in cal_ids
    assert "PAY08" not in train_ids and "PAY08" not in cal_ids
    assert train_ids.isdisjoint(cal_ids)


def test_shared_launch_later_update_and_direct_fit(launched_engine: ReplayEngine, estimator_reader: TemporalReader) -> None:
    engine = launched_engine
    lineage = lineage_from_source(estimator_reader)
    discrepancies = {}
    for recipe in REPLAY_ALIASES:
        key = recipe_key(2008, recipe)
        launch_state = engine.book.unit_at(key, 2008)
        updated = engine.book.unit_at(key, 2009)
        assert launch_state.frozen.base_ref == launch_state.recalibrated.base_ref == launch_state.retrained.base_ref
        assert updated.frozen.base_ref == launch_state.frozen.base_ref
        assert updated.recalibrated.base_ref == launch_state.frozen.base_ref
        assert updated.retrained.base_ref != launch_state.frozen.base_ref
        assert updated.retrained.effective_base_update == 2009
        pool = engine.current_pool(launch=2008, scoring_month="2008-01")
        launch_rows = engine.score_month(
            launch=2008, recipe=recipe, scoring_month="2008-01", pool_identity=pool
        )
        f_rows = [row for row in launch_rows if row["strategy"] == "F"]
        c_rows = [row for row in launch_rows if row["strategy"] == "C"]
        r_rows = [row for row in launch_rows if row["strategy"] == "R"]
        assert [row["raw_margin"] for row in f_rows] == [row["raw_margin"] for row in c_rows] == [
            row["raw_margin"] for row in r_rows
        ]
        later_pool = engine.current_pool(launch=2008, scoring_month="2009-01")
        later_rows = engine.score_month(
            launch=2008, recipe=recipe, scoring_month="2009-01", pool_identity=later_pool
        )
        f_later = [row for row in later_rows if row["strategy"] == "F"]
        c_later = [row for row in later_rows if row["strategy"] == "C"]
        r_later = [row for row in later_rows if row["strategy"] == "R"]
        assert [row["raw_margin"] for row in f_later] == [row["raw_margin"] for row in c_later]
        assert [row["raw_margin"] for row in r_later] != [row["raw_margin"] for row in f_later]
        train = estimator_reader.training(TrainingRequest(update_year=2009))
        cal = estimator_reader.primary_calibration(PrimaryCalibrationRequest(update_year=2009))
        direct = direct_fresh_fit(
            alias=recipe,
            lineage=lineage,
            update_year=2009,
            train=freeze_fitting_inputs(train),
            cal_keys=cal.keys,
            cal_predictors=cal.predictors,
            cal_labels=cal.labels,
        )
        engine_r = engine.fitted[updated.retrained.base_ref]
        engine_margins = score_margins(engine_r, cal.keys, cal.predictors)
        margin_diff = _max_abs(engine_margins, direct["margins"])
        intercept_diff = abs(updated.retrained.intercept - direct["mapping"].intercept)
        slope_diff = abs(updated.retrained.slope - direct["mapping"].slope)
        engine_probs = [
            apply_primary_mapping(margin, updated.retrained.intercept, updated.retrained.slope).predicted_probability
            for margin in engine_margins
        ]
        direct_probs = [
            apply_primary_mapping(margin, direct["mapping"].intercept, direct["mapping"].slope).predicted_probability
            for margin in direct["margins"]
        ]
        prob_diff = _max_abs(engine_probs, direct_probs)
        frozen = engine.fitted[launch_state.frozen.base_ref]
        c_margins = score_margins(frozen, cal.keys, cal.predictors)
        from credit_risk.predictive_benchmark.m26_calibration_fit import fit_primary_logistic

        direct_c = fit_primary_logistic(c_margins, cal.labels)
        c_margin_diff = _max_abs(
            [row["raw_margin"] for row in c_later],
            score_margins(
                frozen,
                estimator_reader.monthly_scoring(
                    MonthlyScoringRequest(launch=2008, scoring_month="2009-01")
                ).keys,
                estimator_reader.monthly_scoring(
                    MonthlyScoringRequest(launch=2008, scoring_month="2009-01")
                ).predictors,
            ),
        )
        discrepancies[recipe] = {
            "r_margin": margin_diff,
            "r_intercept": intercept_diff,
            "r_slope": slope_diff,
            "r_probability": prob_diff,
            "c_intercept": abs(updated.recalibrated.intercept - direct_c.intercept),
            "c_slope": abs(updated.recalibrated.slope - direct_c.slope),
            "c_score_margin": c_margin_diff,
        }
        assert margin_diff <= MARGIN_ATOL
        assert intercept_diff <= MAPPING_ATOL
        assert slope_diff <= MAPPING_ATOL
        assert prob_diff <= PROBABILITY_ATOL
        assert discrepancies[recipe]["c_intercept"] <= MAPPING_ATOL
        assert discrepancies[recipe]["c_slope"] <= MAPPING_ATOL
        recipe_bound = bind_recipe_to_lineage(source_recipe(recipe), lineage)
        assert recipe_bound["settings_digest"] == source_recipe(recipe)["settings_digest"]
    launched_engine.traces.append({"direct_fit_discrepancies": discrepancies})


def test_january_2010_overlap_keeps_launch_states_separate(launched_engine: ReplayEngine) -> None:
    older = launched_engine.book.unit_at(recipe_key(2008, "RCS-01"), 2010)
    newer = launched_engine.book.unit_at(recipe_key(2010, "RCS-01"), 2010)
    assert older.frozen.base_ref != newer.frozen.base_ref
    older_pool = launched_engine.current_pool(launch=2008, scoring_month="2010-01")
    newer_pool = launched_engine.current_pool(launch=2010, scoring_month="2010-01")
    older_rows = launched_engine.score_month(
        launch=2008, recipe="RCS-01", scoring_month="2010-01", pool_identity=older_pool
    )
    newer_rows = launched_engine.score_month(
        launch=2010, recipe="RCS-01", scoring_month="2010-01", pool_identity=newer_pool
    )
    assert {row["loan_identifier"] for row in older_rows} == {row["loan_identifier"] for row in newer_rows}
    newer_f = [row for row in newer_rows if row["strategy"] == "F"]
    newer_r = [row for row in newer_rows if row["strategy"] == "R"]
    assert [row["raw_margin"] for row in newer_f] == [row["raw_margin"] for row in newer_r]


def test_pool_identity_and_reuse_gate(estimator_reader: TemporalReader) -> None:
    engine = ReplayEngine(estimator_reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="LIN-01")
    with pytest.raises(EngineStop, match="pool identity"):
        engine.score_month(launch=2008, recipe="LIN-01", scoring_month="2008-02", pool_identity=None)
    batch = estimator_reader.monthly_scoring(MonthlyScoringRequest(launch=2008, scoring_month="2008-02"))
    identity = scoring_pool_identity(batch)
    rows = engine.score_month(
        launch=2008, recipe="LIN-01", scoring_month="2008-02", pool_identity=identity
    )
    assert rows
    with pytest.raises(EngineStop):
        engine.launch_unit(
            launch=2010,
            recipe="LIN-01",
            reuse=ReuseRequest(requested=True, fit=FitReuseEvidence(), expected_fit=FitReuseEvidence()),
        )
    assert recipe_key(2010, "LIN-01") not in engine.book.units


def test_reader_pin_cannot_be_replaced_by_config(estimator_reader: TemporalReader) -> None:
    with pytest.raises(EngineStop, match="run identity"):
        ReplayEngine(estimator_reader, expected_run_id="other-run")
    config = engine_config(run_id="descriptive-only")
    assert config["reader_authenticated_by"] == "independent_run_pin_and_m1.3_reader"


def test_development_boundaries_reject_later_months(estimator_reader: TemporalReader) -> None:
    engine = ReplayEngine(estimator_reader, expected_run_id=RUN)
    with pytest.raises(Exception):
        engine.access.monthly_scoring(launch=2016, scoring_month="2018-10")
    with pytest.raises(Exception):
        authorized_update_schedule(2019)
    with pytest.raises(Exception):
        estimator_reader.monthly_scoring(MonthlyScoringRequest(launch=2016, scoring_month="2018-10"))
