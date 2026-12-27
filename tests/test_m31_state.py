"""Synthetic M3.1 F/C/R state-transition tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.temporal_robustness.m31_state import (
    ReplayBook,
    ReplayStop,
    StateError,
    calibration_window_from_pairs,
    failed_mapping_proposal,
    fake_probability,
    fake_raw_margin,
    recipe_key,
    successful_base_proposal,
    successful_mapping_proposal,
)
from credit_risk.temporal_robustness.m31_access import M31Access, control_months
from credit_risk.analytical_dataset.m13_access import TemporalReader
from m31_fixtures import replay_fixture


PREDICTORS = {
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
PAIRS_2009 = (("C09A", "2005-10", 0), ("C09B", "2006-09", 1))
PAIRS_2010 = (("C10A", "2006-10", 0), ("C10B", "2007-09", 1))
PAIRS_2011 = (("C11A", "2007-10", 0), ("C11B", "2008-09", 1))
PAIRS_2012 = (("C12A", "2008-10", 0), ("C12B", "2009-09", 1))


def _success_update(book: ReplayBook, *, launch: int, recipe: str, year: int, pairs, intercept: float, slope: float):
    key = recipe_key(launch, recipe)
    state = book.unit(key)
    window = calibration_window_from_pairs(year, pairs)
    r_base = successful_base_proposal(key=key, update_year=year)
    return book.apply_update(
        launch=launch,
        recipe=recipe,
        update_year=year,
        calibration_pairs=pairs,
        c_proposal=successful_mapping_proposal(
            base_ref=state.frozen.base_ref,
            window=window,
            intercept=intercept,
            slope=slope,
            role="C",
        ),
        r_base=r_base,
        r_proposal=successful_mapping_proposal(
            base_ref=r_base.base_ref,
            window=window,
            intercept=intercept + 0.1,
            slope=slope,
            role="R",
        ),
        scoring_keys_f=(("L1", f"{year}-01"),),
        scoring_keys_c=(("L1", f"{year}-01"),),
        scoring_keys_r=(("L1", f"{year}-01"),),
    )


def test_launch_control_months_keep_identical_fcr_scores() -> None:
    book = ReplayBook()
    state = book.launch(launch=2008, recipe="RCS-01", intercept=0.0, slope=1.0)
    access = M31Access(TemporalReader(replay_fixture()))
    for month in control_months(2008):
        batch = access.monthly_scoring(launch=2008, scoring_month=month)
        for predictors in batch.predictors:
            margins = []
            probabilities = []
            for strategy in ("F", "C", "R"):
                pipeline = book.strategy_pipeline(state.key, strategy, 2008)
                margin = fake_raw_margin(pipeline if strategy == "R" else book.strategy_pipeline(state.key, "F", 2008), predictors)
                margins.append(margin)
                probabilities.append(fake_probability(pipeline, margin))
            assert margins[0] == margins[1] == margins[2]
            assert probabilities[0] == probabilities[1] == probabilities[2]
    assert state.frozen.effective_base_update == 2008
    assert state.recalibrated.mapping_ref == state.frozen.mapping_ref


def test_success_then_one_sided_failure_then_retry() -> None:
    book = ReplayBook()
    book.launch(launch=2008, recipe="RCS-01")
    accepted = _success_update(book, launch=2008, recipe="RCS-01", year=2009, pairs=PAIRS_2009, intercept=0.2, slope=1.1)
    assert accepted.recalibrated.effective_mapping_update == 2009
    assert accepted.retrained.effective_base_update == 2009
    launch_c = accepted.recalibrated
    launch_r = accepted.retrained
    key = recipe_key(2008, "RCS-01")
    window = calibration_window_from_pairs(2010, PAIRS_2010)
    r_base = successful_base_proposal(key=key, update_year=2010)
    carried = book.apply_update(
        launch=2008,
        recipe="RCS-01",
        update_year=2010,
        calibration_pairs=PAIRS_2010,
        c_proposal=failed_mapping_proposal(base_ref=accepted.frozen.base_ref, window=window, reason="one_class"),
        r_base=r_base,
        r_proposal=successful_mapping_proposal(
            base_ref=r_base.base_ref, window=window, intercept=0.4, slope=1.2, role="R"
        ),
    )
    assert carried.recalibrated.mapping_ref == launch_c.mapping_ref
    assert carried.retrained.base_ref == launch_r.base_ref
    assert carried.retrained.mapping_ref == launch_r.mapping_ref
    assert carried.history[-2].accepted is False
    retried = _success_update(book, launch=2008, recipe="RCS-01", year=2011, pairs=PAIRS_2011, intercept=0.5, slope=1.3)
    assert retried.recalibrated.effective_mapping_update == 2011
    assert retried.retrained.effective_base_update == 2011
    assert retried.frozen.effective_base_update == 2008
    assert retried.frozen.effective_mapping_update == 2008


def test_r_only_and_consecutive_failures_carry_both_states() -> None:
    book = ReplayBook()
    launched = book.launch(launch=2008, recipe="WOE-01")
    key = launched.key
    window = calibration_window_from_pairs(2009, PAIRS_2009)
    r_base = successful_base_proposal(key=key, update_year=2009)
    first = book.apply_update(
        launch=2008,
        recipe="WOE-01",
        update_year=2009,
        calibration_pairs=PAIRS_2009,
        c_proposal=successful_mapping_proposal(
            base_ref=launched.frozen.base_ref, window=window, intercept=0.2, slope=1.1, role="C"
        ),
        r_base=r_base,
        r_proposal=failed_mapping_proposal(base_ref=r_base.base_ref, window=window, reason="nonconvergence"),
    )
    assert first.recalibrated.mapping_ref == launched.recalibrated.mapping_ref
    assert first.retrained.mapping_ref == launched.retrained.mapping_ref
    window_2010 = calibration_window_from_pairs(2010, PAIRS_2010)
    r_base_2010 = successful_base_proposal(key=key, update_year=2010)
    second = book.apply_update(
        launch=2008,
        recipe="WOE-01",
        update_year=2010,
        calibration_pairs=PAIRS_2010,
        c_proposal=failed_mapping_proposal(base_ref=first.frozen.base_ref, window=window_2010, reason="score_dispersion"),
        r_base=r_base_2010,
        r_proposal=failed_mapping_proposal(base_ref=r_base_2010.base_ref, window=window_2010, reason="nonpositive_slope"),
    )
    assert second.recalibrated.mapping_ref == launched.recalibrated.mapping_ref
    assert second.retrained.base_ref == launched.retrained.base_ref


def test_consecutive_failures_keep_last_valid_2009_states() -> None:
    book = ReplayBook()
    book.launch(launch=2008, recipe="RCS-01")
    accepted = _success_update(book, launch=2008, recipe="RCS-01", year=2009, pairs=PAIRS_2009, intercept=0.2, slope=1.1)
    key = recipe_key(2008, "RCS-01")
    for year, pairs in ((2010, PAIRS_2010), (2011, PAIRS_2011)):
        window = calibration_window_from_pairs(year, pairs)
        r_base = successful_base_proposal(key=key, update_year=year)
        carried = book.apply_update(
            launch=2008,
            recipe="RCS-01",
            update_year=year,
            calibration_pairs=pairs,
            c_proposal=failed_mapping_proposal(base_ref=accepted.frozen.base_ref, window=window, reason="one_class"),
            r_base=r_base,
            r_proposal=failed_mapping_proposal(base_ref=r_base.base_ref, window=window, reason="nonconvergence"),
        )
        assert carried.recalibrated.mapping_ref == accepted.recalibrated.mapping_ref
        assert carried.retrained.base_ref == accepted.retrained.base_ref
        assert carried.frozen.effective_mapping_update == 2008
        assert carried.recalibrated.effective_mapping_update == 2009
        assert carried.retrained.effective_base_update == 2009
    retry_window = calibration_window_from_pairs(2012, PAIRS_2012)
    assert retry_window.cutoff == "2011-12"
    assert retry_window.start == "2008-10"
    assert retry_window.end == "2009-09"


def test_lin01_failure_does_not_change_rcs01() -> None:
    book = ReplayBook()
    rcs = book.launch(launch=2008, recipe="RCS-01")
    lin = book.launch(launch=2008, recipe="LIN-01")
    _success_update(book, launch=2008, recipe="RCS-01", year=2009, pairs=PAIRS_2009, intercept=0.2, slope=1.1)
    window = calibration_window_from_pairs(2009, PAIRS_2009)
    r_base = successful_base_proposal(key=lin.key, update_year=2009)
    book.apply_update(
        launch=2008,
        recipe="LIN-01",
        update_year=2009,
        calibration_pairs=PAIRS_2009,
        c_proposal=failed_mapping_proposal(base_ref=lin.frozen.base_ref, window=window, reason="one_class"),
        r_base=r_base,
        r_proposal=successful_mapping_proposal(
            base_ref=r_base.base_ref, window=window, intercept=0.3, slope=1.1, role="R"
        ),
    )
    assert book.unit(rcs.key).recalibrated.effective_mapping_update == 2009
    assert book.unit(lin.key).recalibrated.mapping_ref == lin.recalibrated.mapping_ref
    assert book.unit(lin.key).retrained.base_ref == lin.retrained.base_ref


def test_unsupported_launch_records_gap_and_cannot_update() -> None:
    book = ReplayBook()
    state = book.launch(launch=2016, recipe="LGB-04", supported=False, gap_reason="unsupported_launch")
    assert state.supported is False
    assert state.frozen is None
    assert state.history[0].reason == "unsupported_launch"
    with pytest.raises(StateError, match="unsupported"):
        book.apply_update(
            launch=2016,
            recipe="LGB-04",
            update_year=2017,
            calibration_pairs=PAIRS_2009,
            c_proposal=failed_mapping_proposal(base_ref="x", window=calibration_window_from_pairs(2017, PAIRS_2009), reason="one_class"),
            r_base=successful_base_proposal(key=state.key, update_year=2017),
            r_proposal=failed_mapping_proposal(base_ref="y", window=calibration_window_from_pairs(2017, PAIRS_2009), reason="one_class"),
        )


def test_overlapping_launches_and_logistic_specs_stay_isolated() -> None:
    book = ReplayBook()
    launch_2008 = book.launch(launch=2008, recipe="RCS-01")
    launch_2010 = book.launch(launch=2010, recipe="RCS-01")
    lin = book.launch(launch=2008, recipe="LIN-01")
    rcs = launch_2008
    _success_update(book, launch=2010, recipe="RCS-01", year=2011, pairs=PAIRS_2011, intercept=0.9, slope=1.4)
    carried_window = calibration_window_from_pairs(2009, PAIRS_2009)
    key = recipe_key(2008, "RCS-01")
    r_base = successful_base_proposal(key=key, update_year=2009)
    carried = book.apply_update(
        launch=2008,
        recipe="RCS-01",
        update_year=2009,
        calibration_pairs=PAIRS_2009,
        c_proposal=failed_mapping_proposal(base_ref=launch_2008.frozen.base_ref, window=carried_window, reason="one_class"),
        r_base=r_base,
        r_proposal=successful_mapping_proposal(
            base_ref=r_base.base_ref, window=carried_window, intercept=0.3, slope=1.1, role="R"
        ),
    )
    assert carried.retrained.base_ref == launch_2008.retrained.base_ref
    assert book.unit(recipe_key(2010, "RCS-01")).retrained.effective_base_update == 2011
    assert lin.key != rcs.key
    assert lin.frozen.base_ref != launch_2008.frozen.base_ref
    assert launch_2010.frozen.base_ref != launch_2008.frozen.base_ref
    other = {"classic_fico": "610", **{k: v for k, v in PREDICTORS.items() if k != "classic_fico"}}
    frozen_margin = fake_raw_margin(launch_2008.frozen, PREDICTORS)
    assert fake_raw_margin(launch_2008.frozen, PREDICTORS) == frozen_margin
    assert fake_raw_margin(launch_2008.frozen, other) != frozen_margin


def test_skipped_year_is_rejected_as_a_missing_transition() -> None:
    book = ReplayBook()
    launched = book.launch(launch=2008, recipe="RCS-01")
    window = calibration_window_from_pairs(2010, PAIRS_2010)
    r_base = successful_base_proposal(key=launched.key, update_year=2010)
    with pytest.raises(ReplayStop, match="contiguous"):
        book.apply_update(
            launch=2008,
            recipe="RCS-01",
            update_year=2010,
            calibration_pairs=PAIRS_2010,
            c_proposal=successful_mapping_proposal(
                base_ref=launched.frozen.base_ref, window=window, intercept=0.2, slope=1.1, role="C"
            ),
            r_base=r_base,
            r_proposal=successful_mapping_proposal(
                base_ref=r_base.base_ref, window=window, intercept=0.3, slope=1.1, role="R"
            ),
        )


def test_integrity_mismatch_and_post_launch_base_failure_stop() -> None:
    book = ReplayBook()
    launched = book.launch(launch=2008, recipe="RCS-01")
    window = calibration_window_from_pairs(2009, PAIRS_2009)
    r_base = successful_base_proposal(key=launched.key, update_year=2009)
    with pytest.raises(ReplayStop, match="original frozen base"):
        book.apply_update(
            launch=2008,
            recipe="RCS-01",
            update_year=2009,
            calibration_pairs=PAIRS_2009,
            c_proposal=successful_mapping_proposal(
                base_ref="not-the-frozen-base", window=window, intercept=0.2, slope=1.1, role="C"
            ),
            r_base=r_base,
            r_proposal=successful_mapping_proposal(
                base_ref=r_base.base_ref, window=window, intercept=0.2, slope=1.1, role="R"
            ),
        )
    with pytest.raises(ReplayStop, match="pending a policy decision"):
        book.apply_update(
            launch=2008,
            recipe="RCS-01",
            update_year=2009,
            calibration_pairs=PAIRS_2009,
            c_proposal=successful_mapping_proposal(
                base_ref=launched.frozen.base_ref, window=window, intercept=0.2, slope=1.1, role="C"
            ),
            r_base=type(r_base)(
                success=False,
                reason="base_fit_failure",
                preprocessing_ref=None,
                base_ref=None,
                score_seed=None,
            ),
            r_proposal=successful_mapping_proposal(
                base_ref="missing", window=window, intercept=0.2, slope=1.1, role="R"
            ),
        )
    other_window = calibration_window_from_pairs(2009, (("OTHER", "2005-10", 1),))
    with pytest.raises(ReplayStop, match="calibration"):
        book.apply_update(
            launch=2008,
            recipe="RCS-01",
            update_year=2009,
            calibration_pairs=PAIRS_2009,
            c_proposal=successful_mapping_proposal(
                base_ref=launched.frozen.base_ref, window=window, intercept=0.2, slope=1.1, role="C"
            ),
            r_base=r_base,
            r_proposal=successful_mapping_proposal(
                base_ref=r_base.base_ref, window=other_window, intercept=0.2, slope=1.1, role="R"
            ),
        )
