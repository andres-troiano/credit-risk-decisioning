"""Named synthetic M5.1 access-separation checks."""

from __future__ import annotations

from pathlib import Path

from credit_risk.held_out_evaluation.m51_access import FakeReader, index_from_tables
from credit_risk.held_out_evaluation.m51_calendar import update_schedule
from credit_risk.held_out_evaluation.m51_guard import Ledger, M51Dispatch, M51Guard, SyntheticIndex, permitted_requests
from credit_risk.held_out_evaluation.m51_state import initial_state, score_arms
from m51_support import build_tables


def test_scoring_has_no_future_fields_and_fitting_is_resolved(tmp_path: Path) -> None:
    tables = build_tables()
    index = SyntheticIndex(index_from_tables(tables))
    reader = FakeReader(tables)
    guard = M51Guard(run_id="m51-test", index=index, ledger=Ledger(path=tmp_path / "ledger.jsonl"))
    dispatch = M51Dispatch(guard, reader)

    score_plan = permitted_requests("scoring", run_id="m51-test", index=index)
    score_permit = dispatch.open_plan("scoring", score_plan)
    scoring = dispatch.dispatch(score_plan[0], score_permit)
    assert scoring["labels_included"] is False
    assert reader.label_loads == 0
    for predictor in scoring["predictors"]:
        assert "outcome_state" not in predictor
        assert "binary_label" not in predictor
        assert "entry_upb" not in predictor
    for exposure in scoring["exposure"]:
        assert "entry_upb" in exposure

    train_plan = permitted_requests("training", run_id="m51-test", index=index)
    cal_plan = permitted_requests("calibration", run_id="m51-test", index=index)
    train_permit = dispatch.open_plan("training", train_plan)
    cal_permit = dispatch.open_plan("calibration", cal_plan)
    train = dispatch.dispatch(train_plan[0], train_permit)
    cal = dispatch.dispatch(cal_plan[0], cal_permit)
    assert set(train["keys"]).isdisjoint(cal["keys"])
    assert train["window_start"] == update_schedule(2019).train_start
    assert cal["window_end"] == update_schedule(2019).cal_end
    assert all(label in {0, 1} for label in train["labels"])
    assert cal["arms"] == ("C", "R")
    assert len(cal["keys"]) == len(cal["labels"])


def test_frozen_score_ignores_future_labels_and_other_pool_loans() -> None:
    state = initial_state("RCS-01", launch_margins=[-1.0, 1.0], launch_labels=[0, 1])
    loan = {
        "classic_fico": "710",
        "original_ltv": "80",
        "original_dti": "30",
        "original_principal": "180000",
        "contractual_rate": "4.2",
        "original_term": "360",
        "loan_purpose": "P",
        "occupancy_status": "P",
        "borrower_count": "1",
        "entry_age": "2",
    }
    other = dict(loan)
    other["classic_fico"] = "640"
    first = score_arms(state, [loan])
    second = score_arms(state, [loan, other])
    assert first["F"][0] == second["F"][0]
    assert first["C"][0] == second["C"][0]
