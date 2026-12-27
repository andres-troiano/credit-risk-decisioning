"""Forward-path retention and invalid-seal assessment isolation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_access import TemporalReader
from credit_risk.predictive_benchmark.m24_calibration import FAILURE_ONE_CLASS
from credit_risk.predictive_benchmark.m26_calibration_fit import MappingSolveError
from credit_risk.temporal_robustness.m31_access import M31Access
from credit_risk.temporal_robustness.m31_replay import launch_declared_units, stage_synthetic_replay
from credit_risk.temporal_robustness.m31_seal import AssessmentSpy, SealIntegrityError, assess_verified_unit, verify_and_release
from credit_risk.temporal_robustness.m31_state import ReplayBook, recipe_key
from credit_risk.temporal_robustness.m32_engine import ReplayEngine
from credit_risk.temporal_robustness.m33_eval import evaluate_after_verification
from m31_fixtures import replay_fixture
from m32_fixtures import RUN, estimator_tables


def _fail_mapping(scores, labels):
    raise MappingSolveError(FAILURE_ONE_CLASS, "injected calibration failure")


def test_forward_path_releases_superseded_fits_across_updates_and_skip() -> None:
    reader = TemporalReader(estimator_tables())
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="RCS-01")
    retained = [len(engine.fitted)]
    engine.update_unit(launch=2008, recipe="RCS-01", update_year=2009)
    engine.release_superseded_fits()
    retained.append(len(engine.fitted))
    engine.update_unit(launch=2008, recipe="RCS-01", update_year=2010)
    engine.release_superseded_fits()
    retained.append(len(engine.fitted))
    engine.update_unit(
        launch=2008,
        recipe="RCS-01",
        update_year=2011,
        mapping_fitter=_fail_mapping,
    )
    engine.release_superseded_fits()
    retained.append(len(engine.fitted))
    carried = engine.book.unit(recipe_key(2008, "RCS-01"))
    assert carried.retrained.effective_base_update == 2010
    assert max(retained) <= 2
    assert retained[-1] <= 2
    assert engine.fitted[carried.frozen.base_ref] is not None
    assert engine.fitted[carried.retrained.base_ref] is not None
    # Historical evidence remains by immutable reference, not by live objects.
    historical_refs = {
        snapshot.retrained.base_ref
        for snapshot in engine.book.snapshots[recipe_key(2008, "RCS-01")].values()
        if snapshot.retrained is not None
    }
    assert len(historical_refs) >= 3
    assert set(engine.fitted) <= historical_refs | {carried.frozen.base_ref}


def test_invalid_seal_never_calls_assessment(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    book = launch_declared_units(ReplayBook())
    out_dir = tmp_path / "replay"
    seal = stage_synthetic_replay(
        out_dir=out_dir,
        reader=reader,
        book=book,
        config={"run_id": "synthetic-m31", "purpose": "m3.3-invalid-seal"},
    )
    spy = AssessmentSpy(reader)
    with pytest.raises(SealIntegrityError):
        evaluate_after_verification(
            out_dir=out_dir,
            reader=reader,
            expected_config_digest=seal["config_digest"],
            expected_seal_digest="0" * 64,
            spy=spy,
        )
    assert spy.calls == 0
    verified = verify_and_release(
        out_dir=out_dir,
        access=M31Access(reader),
        expected_config_digest=seal["config_digest"],
        expected_seal_digest=seal["digest"],
    )
    partition = out_dir / "partitions" / "2016-01.csv.gz"
    original = partition.read_bytes()
    partition.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
    spy_after = AssessmentSpy(reader)
    with pytest.raises(SealIntegrityError):
        assess_verified_unit(
            verified,
            spy_after,
            launch=2016,
            scoring_month="2016-01",
            family="logistic",
            specification="spline",
            recipe="RCS-01",
        )
    assert spy_after.calls == 0
