"""Named isolated M5.4 guard and access tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m51_calendar import RESERVED_MONTHS
from credit_risk.held_out_evaluation.m54_contract import AMENDMENT_SHA256, PermissionDenied
from credit_risk.held_out_evaluation.m54_guard import (
    Ledger,
    M54Guard,
    assessment_plan,
    expected_permit,
    request_plan_digest,
    validate_assessment_plan,
)
from credit_risk.held_out_evaluation.m54_reader import GuardedEvaluationReader
from m54_support import AUTH, write_followup_zip


def _guard(tmp_path: Path, *, fail_writes: bool = False) -> M54Guard:
    dest = tmp_path / "run"
    dest.mkdir()
    ledger = Ledger(path=dest / "ledger.jsonl", fail_writes=fail_writes)
    return M54Guard(run_id=AUTH, destination=dest, ledger=ledger, allow_live=False)


def _permit(guard: M54Guard):
    plan = assessment_plan(run_id=AUTH)
    return expected_permit(
        run_id=AUTH,
        destination=guard.destination,
        inventory_digest="inv",
        request_plan_digest=request_plan_digest(plan),
        amendment_sha256=AMENDMENT_SHA256,
        live=False,
    )


def test_missing_permit_opens_nothing(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    with pytest.raises(PermissionDenied, match="missing permit"):
        guard.authorize(None)
    source = tmp_path / "src"
    source.mkdir()
    reader = GuardedEvaluationReader(guard, source, allow_live=False)
    with pytest.raises(PermissionDenied):
        reader.inspect_members("sample_2021.zip")
    assert reader.stats.followup_rows_decoded == 0
    assert reader.stats.physical_member_opens == 0


def test_substituted_request_at_unchanged_count_loads_no_labels() -> None:
    plan = list(assessment_plan(run_id=AUTH))
    swapped = plan[0]
    plan[0] = type(swapped)(
        purpose="assessment",
        run_id=AUTH,
        launch=2019,
        month="2021-02",
        recipe="RCS-01",
        cutoff=swapped.cutoff,
        arms=("F", "C", "R"),
    )
    with pytest.raises(PermissionDenied):
        validate_assessment_plan(plan, run_id=AUTH)


def test_run_in_or_control_injection_is_rejected() -> None:
    plan = list(assessment_plan(run_id=AUTH))
    item = plan[-1]
    plan[-1] = type(item)(
        purpose="assessment",
        run_id=AUTH,
        launch=2019,
        month="2020-12",
        recipe=item.recipe,
        cutoff=item.cutoff,
        arms=("F", "C", "R"),
    )
    with pytest.raises(PermissionDenied, match="run-in"):
        validate_assessment_plan(plan, run_id=AUTH)


def test_wrong_cutoff_or_year_is_rejected() -> None:
    plan = list(assessment_plan(run_id=AUTH))
    item = plan[0]
    plan[0] = type(item)(
        purpose="assessment",
        run_id=AUTH,
        launch=2019,
        month=item.month,
        recipe=item.recipe,
        cutoff="2025-12",
        arms=("F", "C", "R"),
    )
    with pytest.raises(PermissionDenied, match="cutoff"):
        validate_assessment_plan(plan, run_id=AUTH)
    plan = list(assessment_plan(run_id=AUTH))
    plan[0] = type(item)(
        purpose="assessment",
        run_id=AUTH,
        launch=2018,
        month=item.month,
        recipe=item.recipe,
        cutoff=item.cutoff,
        arms=("F", "C", "R"),
    )
    with pytest.raises(PermissionDenied, match="launch"):
        validate_assessment_plan(plan, run_id=AUTH)


def test_extra_arm_is_rejected() -> None:
    plan = list(assessment_plan(run_id=AUTH))
    item = plan[0]
    plan[0] = type(item)(
        purpose="assessment",
        run_id=AUTH,
        launch=2019,
        month=item.month,
        recipe=item.recipe,
        cutoff=item.cutoff,
        arms=("F", "C", "R", "X"),
    )
    with pytest.raises(PermissionDenied, match="arms"):
        validate_assessment_plan(plan, run_id=AUTH)


def test_duplicate_or_swapped_keys_are_rejected() -> None:
    plan = list(assessment_plan(run_id=AUTH))
    monthly = {month: ("SYN-A", "SYN-B") for month in RESERVED_MONTHS}
    plan[0] = type(plan[0])(
        purpose="assessment",
        run_id=AUTH,
        launch=2019,
        month=plan[0].month,
        recipe=plan[0].recipe,
        cutoff=plan[0].cutoff,
        arms=("F", "C", "R"),
        keys=("SYN-B", "SYN-A"),
    )
    with pytest.raises(PermissionDenied, match="keys"):
        validate_assessment_plan(plan, run_id=AUTH, monthly_keys=monthly)


def test_reuse_after_success_or_interruption_is_denied(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    guard.authorize(_permit(guard))
    guard.complete()
    guard2 = M54Guard(run_id=AUTH, destination=guard.destination, ledger=Ledger(path=guard.destination / "ledger.jsonl"), allow_live=False)
    with pytest.raises(PermissionDenied, match="restart"):
        guard2.authorize(_permit(guard2))


def test_concurrent_execution_is_rejected(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    guard.authorize(_permit(guard))
    other = M54Guard(run_id=AUTH, destination=guard.destination, ledger=Ledger(path=tmp_path / "other.jsonl"), allow_live=False)
    with pytest.raises(PermissionDenied, match="concurrent"):
        other.authorize(_permit(other))
    guard.release()


def test_logging_failure_is_denied(tmp_path: Path) -> None:
    guard = _guard(tmp_path, fail_writes=True)
    with pytest.raises(PermissionDenied, match="ledger write failed"):
        guard.authorize(_permit(guard))


def test_bad_pins_fail_before_member_open(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    guard.authorize(_permit(guard))
    source = tmp_path / "src"
    write_followup_zip(source, {"SYN-M54-0001": "2021-01"})
    reader = GuardedEvaluationReader(guard, source, allow_live=False)
    with pytest.raises(Exception, match="archive identity mismatch"):
        reader.hash_archives({"sample_2021.zip": "0" * 64})
    assert reader.stats.physical_member_opens == 0
    guard.release()


def test_eager_preload_is_rejected(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    guard.authorize(_permit(guard))
    source = tmp_path / "src"
    source.mkdir()
    reader = GuardedEvaluationReader(guard, source, allow_live=False)
    with pytest.raises(PermissionDenied, match="preload"):
        reader.attempt_preload()
    assert reader.stats.followup_rows_decoded == 0
    guard.release()


def test_followup_before_opening_decodes_nothing(tmp_path: Path) -> None:
    guard = _guard(tmp_path)
    guard.authorize(_permit(guard))
    source = tmp_path / "src"
    path = write_followup_zip(source, {"SYN-M54-0001": "2021-01"})
    reader = GuardedEvaluationReader(guard, source, allow_live=False)
    reader.hash_archives({"sample_2021.zip": __import__("hashlib").sha256(path.read_bytes()).hexdigest()})
    with pytest.raises(PermissionDenied, match="opening"):
        reader.collect_reserved_followup(("sample_2021.zip",), authorized={"SYN-M54-0001": "2021-01"}, cutoff="2025-12")
    assert reader.stats.followup_rows_decoded == 0
    guard.release()
