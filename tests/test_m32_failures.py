"""Synthetic M3.2 paired failure, carry-forward and recovery tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_access import TemporalReader
from credit_risk.predictive_benchmark.m24_calibration import FAILURE_ONE_CLASS, CalibrationFitError
from credit_risk.predictive_benchmark.m26_calibration_fit import MappingSolveError
from credit_risk.temporal_robustness.m31_state import recipe_key
from credit_risk.temporal_robustness.m32_engine import EngineStop, ReplayEngine
from credit_risk.temporal_robustness.m32_fit import UnclassifiedFitError
from m32_fixtures import RUN, estimator_tables, one_class_training_tables


def _fail_mapping(scores, labels):
    raise MappingSolveError(FAILURE_ONE_CLASS, "injected calibration failure")


def _unclassified_base(*_args, **_kwargs):
    raise UnclassifiedFitError("injected unclassified base failure")


def test_paired_calibration_failure_carries_both_states_and_recovers() -> None:
    reader = TemporalReader(estimator_tables())
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="RCS-01")
    launched = engine.book.unit(recipe_key(2008, "RCS-01"))
    engine.update_unit(
        launch=2008,
        recipe="RCS-01",
        update_year=2009,
        mapping_fitter=_fail_mapping,
    )
    carried = engine.book.unit(recipe_key(2008, "RCS-01"))
    assert carried.recalibrated.mapping_ref == launched.recalibrated.mapping_ref
    assert carried.retrained.base_ref == launched.retrained.base_ref
    assert carried.retrained.mapping_ref == launched.retrained.mapping_ref
    assert carried.frozen.scheduled_update == 2009
    assert carried.recalibrated.effective_mapping_update == 2008
    reasons = [item.reason for item in carried.history if item.scheduled_update == 2009]
    assert FAILURE_ONE_CLASS in reasons or "paired_calibration_carry_forward" in reasons
    engine.update_unit(launch=2008, recipe="RCS-01", update_year=2010)
    recovered = engine.book.unit(recipe_key(2008, "RCS-01"))
    assert recovered.retrained.effective_base_update == 2010
    assert recovered.recalibrated.effective_mapping_update == 2010
    assert recovered.frozen.base_ref == launched.frozen.base_ref


def test_classified_post_launch_base_failure_carries_forward() -> None:
    reader = TemporalReader(estimator_tables())
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="LIN-01")
    launched = engine.book.unit(recipe_key(2008, "LIN-01"))

    def one_class_base(recipe, keys, predictors, labels, *, lineage, update_year):
        from credit_risk.temporal_robustness.m32_fit import StatisticalFitError

        raise StatisticalFitError(
            "one_class",
            (
                ("window_validated", "true"),
                ("class_support", "single_class"),
                ("n_events", "0"),
                ("n_negatives", str(len(labels))),
            ),
        )

    engine.update_unit(
        launch=2008,
        recipe="LIN-01",
        update_year=2009,
        base_fitter=one_class_base,
    )
    carried = engine.book.unit(recipe_key(2008, "LIN-01"))
    history = [item for item in carried.history if item.scheduled_update == 2009]
    assert history[0].strategy == "C" and history[0].reason == "unattempted_due_to_r_base_failure"
    assert history[1].strategy == "R" and history[1].reason == "one_class"
    assert carried.retrained.base_ref == launched.retrained.base_ref
    assert carried.recalibrated.mapping_ref == launched.recalibrated.mapping_ref


def test_unclassified_base_failure_stops_and_keeps_prior_state() -> None:
    reader = TemporalReader(estimator_tables())
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="WOE-01")
    launched = engine.book.unit(recipe_key(2008, "WOE-01"))
    with pytest.raises(EngineStop):
        engine.update_unit(
            launch=2008,
            recipe="WOE-01",
            update_year=2009,
            base_fitter=_unclassified_base,
        )
    current = engine.book.unit(recipe_key(2008, "WOE-01"))
    assert current.retrained.base_ref == launched.retrained.base_ref
    assert 2009 not in (engine.book.snapshots.get(recipe_key(2008, "WOE-01")) or {})


def test_launch_single_class_window_is_unsupported_without_restart() -> None:
    reader = TemporalReader(one_class_training_tables())
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="LGB-04")
    state = engine.book.unit(recipe_key(2008, "LGB-04"))
    assert state.supported is False
    assert state.gap_reason == "one_class"
    with pytest.raises(Exception):
        engine.update_unit(launch=2008, recipe="LGB-04", update_year=2009)


def test_january_2010_older_carry_forward_and_new_launch() -> None:
    reader = TemporalReader(estimator_tables())
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="RCS-01")
    engine.update_unit(launch=2008, recipe="RCS-01", update_year=2009)
    prior = engine.book.unit(recipe_key(2008, "RCS-01"))
    engine.update_unit(
        launch=2008,
        recipe="RCS-01",
        update_year=2010,
        mapping_fitter=_fail_mapping,
    )
    carried = engine.book.unit(recipe_key(2008, "RCS-01"))
    assert carried.retrained.base_ref == prior.retrained.base_ref
    engine.launch_unit(launch=2010, recipe="RCS-01")
    launched = engine.book.unit(recipe_key(2010, "RCS-01"))
    assert launched.supported is True
    assert launched.frozen.base_ref != carried.frozen.base_ref
    assert carried.retrained.effective_base_update == 2009
