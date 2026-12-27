"""Named synthetic M5.1 guard and invalid-plan checks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m51_access import FakeReader, index_from_tables
from credit_risk.held_out_evaluation.m51_calendar import scoring_role
from credit_risk.held_out_evaluation.m51_contract import GuardError
from credit_risk.held_out_evaluation.m51_guard import (
    Ledger,
    M51Dispatch,
    M51Guard,
    SyntheticIndex,
    bind_live_reader,
    permitted_requests,
)
from m51_support import build_tables


def _setup(tmp_path: Path):
    tables = build_tables(start="2018-10", end="2023-12")
    index = SyntheticIndex(index_from_tables(tables))
    ledger = Ledger(path=tmp_path / "ledger.jsonl")
    reader = FakeReader(tables)
    guard = M51Guard(run_id="m51-test", index=index, ledger=ledger)
    dispatch = M51Dispatch(guard, reader)
    return tables, index, ledger, reader, guard, dispatch


def test_live_binding_disabled() -> None:
    with pytest.raises(GuardError):
        bind_live_reader()


def test_valid_assessment_plan_is_108(tmp_path: Path) -> None:
    _, index, _, reader, _, dispatch = _setup(tmp_path)
    plan = permitted_requests("assessment", run_id="m51-test", index=index)
    permit = dispatch.open_plan("assessment", plan)
    assert len(plan) == 108
    assert reader.label_loads == 0
    assert permit.purpose == "assessment"


def _invalid_plan_zero_labels(tmp_path: Path, mutator) -> None:
    _, index, _, reader, guard, dispatch = _setup(tmp_path)
    plan = list(permitted_requests("assessment", run_id="m51-test", index=index))
    mutator(plan, index)
    with pytest.raises(GuardError):
        dispatch.open_plan("assessment", plan)
    assert reader.label_loads == 0
    assert reader.calls == 0
    assert guard.label_callbacks == 0


def test_bad_last_request_makes_zero_label_calls(tmp_path: Path) -> None:
    def mutate(plan, index):
        last = plan[-1]
        plan[-1] = replace(last, recipe="LIN-01")

    _invalid_plan_zero_labels(tmp_path, mutate)


def test_wrong_purpose_zero_labels(tmp_path: Path) -> None:
    def mutate(plan, index):
        plan[0] = replace(plan[0], purpose="scoring")

    _invalid_plan_zero_labels(tmp_path, mutate)


def test_run_in_substitution_zero_labels(tmp_path: Path) -> None:
    def mutate(plan, index):
        plan[0] = replace(plan[0], month="2019-01", role=scoring_role("2019-01"), keys=index.keys_for_month("2019-01"))

    _invalid_plan_zero_labels(tmp_path, mutate)


def test_extra_launch_zero_labels(tmp_path: Path) -> None:
    def mutate(plan, index):
        plan[0] = replace(plan[0], launch=2016)

    _invalid_plan_zero_labels(tmp_path, mutate)


def test_wrong_cutoff_zero_labels(tmp_path: Path) -> None:
    def mutate(plan, index):
        plan[0] = replace(plan[0], cutoff="2020-12")

    _invalid_plan_zero_labels(tmp_path, mutate)


def test_duplicate_replacing_valid_request_same_total(tmp_path: Path) -> None:
    def mutate(plan, index):
        plan[-1] = plan[0]

    _invalid_plan_zero_labels(tmp_path, mutate)


def test_missing_repeated_swapped_or_extra_keys(tmp_path: Path) -> None:
    _, index, _, reader, _, dispatch = _setup(tmp_path)
    plan = list(permitted_requests("assessment", run_id="m51-test", index=index))
    keys = list(plan[0].keys)
    plan[0] = replace(plan[0], keys=tuple(keys[:-1]))
    with pytest.raises(GuardError):
        dispatch.open_plan("assessment", plan)
    assert reader.label_loads == 0

    plan = list(permitted_requests("assessment", run_id="m51-test", index=index))
    plan[0] = replace(plan[0], keys=tuple(list(plan[0].keys) + ["SYN-EXTRA"]))
    with pytest.raises(GuardError):
        dispatch.open_plan("assessment", plan)
    assert reader.label_loads == 0

    plan = list(permitted_requests("assessment", run_id="m51-test", index=index))
    swapped = list(plan[0].keys)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    # Sorted authoritative keys: a swap of two distinct keys fails equality.
    if swapped != list(plan[0].keys):
        plan[0] = replace(plan[0], keys=tuple(swapped))
        with pytest.raises(GuardError):
            dispatch.open_plan("assessment", plan)
        assert reader.label_loads == 0


def test_extra_or_missing_arms(tmp_path: Path) -> None:
    def mutate(plan, index):
        plan[0] = replace(plan[0], arms=("F", "C"))

    _invalid_plan_zero_labels(tmp_path, mutate)

    def mutate_extra(plan, index):
        plan[0] = replace(plan[0], arms=("F", "C", "R", "F"))

    _invalid_plan_zero_labels(tmp_path, mutate_extra)


def test_forged_caller_calendar_zero_labels(tmp_path: Path) -> None:
    def mutate(plan, index):
        forged = (
            {
                "january": "2019",
                "T": "2018-11",
                "m": "2016-09",
                "training": "2010-10/2015-09",
                "calibration": "2015-10/2016-09",
                "role": "launch_and_run_in",
            },
        )
        plan[0] = replace(plan[0], caller_calendar=forged)

    _invalid_plan_zero_labels(tmp_path, mutate)


def test_preload_reader_is_not_invoked_by_invalid_plan(tmp_path: Path) -> None:
    tables = build_tables(start="2018-10", end="2023-12")
    index = SyntheticIndex(index_from_tables(tables))
    reader = FakeReader(tables, preload_labels=True)
    guard = M51Guard(run_id="m51-test", index=index, ledger=Ledger(path=tmp_path / "ledger.jsonl"))
    dispatch = M51Dispatch(guard, reader)
    plan = list(permitted_requests("assessment", run_id="m51-test", index=index))
    plan[-1] = replace(plan[-1], recipe="LIN-01")
    with pytest.raises(GuardError):
        dispatch.open_plan("assessment", plan)
    assert reader.label_loads == 0
    assert reader.preloaded is False


def test_reused_permit_makes_zero_additional_calls(tmp_path: Path) -> None:
    tables = build_tables(start="2010-10", end="2023-12")
    index = SyntheticIndex(index_from_tables(tables))
    reader = FakeReader(tables)
    guard = M51Guard(run_id="m51-test", index=index, ledger=Ledger(path=tmp_path / "ledger.jsonl"))
    dispatch = M51Dispatch(guard, reader)
    plan = permitted_requests("structural_validation", run_id="m51-test", index=index)
    permit = dispatch.open_plan("structural_validation", plan)
    dispatch.dispatch(plan[0], permit)
    calls = reader.calls
    with pytest.raises(GuardError):
        dispatch.dispatch(plan[0], permit)
    assert reader.calls == calls
    assert reader.label_loads == 0


def test_midstream_failure_stops_without_retry(tmp_path: Path) -> None:
    tables, index, ledger, reader, guard, dispatch = _setup(tmp_path)
    plan = permitted_requests("structural_validation", run_id="m51-test", index=index)
    permit = dispatch.open_plan("structural_validation", plan)

    def boom(request):
        raise RuntimeError("synthetic failure")

    reader.handle = boom  # type: ignore[method-assign]
    with pytest.raises(GuardError):
        dispatch.dispatch(plan[0], permit)
    assert guard.session_failed is True
    with pytest.raises(GuardError):
        dispatch.open_plan("training", permitted_requests("training", run_id="m51-test", index=index))


def test_logging_failure_fails_closed(tmp_path: Path) -> None:
    tables = build_tables(start="2018-10", end="2023-12")
    index = SyntheticIndex(index_from_tables(tables))
    ledger = Ledger(path=tmp_path / "ledger.jsonl", fail_writes=True)
    guard = M51Guard(run_id="m51-test", index=index, ledger=ledger)
    dispatch = M51Dispatch(guard, FakeReader(tables))
    plan = permitted_requests("assessment", run_id="m51-test", index=index)
    with pytest.raises(GuardError):
        dispatch.open_plan("assessment", plan)


def test_ledger_is_non_identifying(tmp_path: Path) -> None:
    tables, index, ledger, reader, guard, dispatch = _setup(tmp_path)
    plan = permitted_requests("structural_validation", run_id="m51-test", index=index)
    permit = dispatch.open_plan("structural_validation", plan)
    dispatch.dispatch(plan[0], permit)
    blob = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8")
    assert "SYN-" not in blob
    assert "loan_identifier" not in blob
    assert "binary_label" not in blob
