"""Full synthetic calendar seal coverage with M3.1 stand-ins. Distinct from estimator integration."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_access import TemporalReader
from credit_risk.temporal_robustness.m31_replay import iter_monthly_prediction_partitions, launch_declared_units, stage_synthetic_replay
from credit_risk.temporal_robustness.m31_seal import AssessmentSpy, assess_verified_unit, verify_and_release
from credit_risk.temporal_robustness.m31_state import ReplayBook
from m31_fixtures import replay_fixture


CONFIG = {"run_id": "synthetic-m31", "purpose": "m3.2-calendar-standin"}


class GuardedPartitions:
    def __init__(self, inner):
        self.inner = inner
        self.consumed = 0

    def __iter__(self):
        for item in self.inner:
            self.consumed += 1
            yield item

    def __len__(self):
        raise AssertionError("replay-wide partition list is forbidden")


def test_full_calendar_standin_seal_and_separate_enu_assessment(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    book = launch_declared_units(ReplayBook())
    out_dir = tmp_path / "replay"
    from credit_risk.temporal_robustness.m31_access import M31Access

    access = M31Access(reader)
    partitions = GuardedPartitions(iter_monthly_prediction_partitions(access, book))
    seal = stage_synthetic_replay(
        out_dir=out_dir,
        reader=reader,
        book=book,
        config=CONFIG,
        partitions=partitions,
    )
    assert seal["assessment_authorized"] is False
    assert partitions.consumed == 129
    verified = verify_and_release(
        out_dir=out_dir,
        access=access,
        expected_config_digest=seal["config_digest"],
        expected_seal_digest=seal["digest"],
    )
    spy = AssessmentSpy(reader)
    assessed = assess_verified_unit(
        verified,
        spy,
        launch=2016,
        scoring_month="2016-01",
        family="logistic",
        specification="spline",
        recipe="RCS-01",
    )
    states = {row["outcome_state"] for row in assessed.outcomes}
    assert states == {"E", "N", "U"}
    unresolved = [row for row in assessed.outcomes if row["outcome_state"] == "U"]
    assert unresolved and unresolved[0]["binary_label"] is None
    assert spy.calls == 1
