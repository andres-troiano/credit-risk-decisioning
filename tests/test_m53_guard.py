"""Named M5.3 guard, pin and access-boundary tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m53_contract import PermissionDenied
from credit_risk.held_out_evaluation.m53_guard import Ledger, M53Guard, permitted_requests
from credit_risk.held_out_evaluation.m53_reader import GuardedReplayReader
from credit_risk.held_out_evaluation.m53_run import run_replay
from m53_support import AUTH, REPO_ROOT, make_permit, write_synthetic_tree


def test_missing_permit_opens_nothing(tmp_path: Path) -> None:
    dest = tmp_path / "out"
    dest.mkdir()
    guard = M53Guard(run_id=AUTH, destination=dest, ledger=Ledger(dest / "ledger.jsonl"))
    with pytest.raises(PermissionDenied, match="missing permit"):
        guard.authorize(None)


def test_live_permit_without_binding_is_denied(tmp_path: Path) -> None:
    dest = tmp_path / "out"
    dest.mkdir()
    guard = M53Guard(run_id="M53-REPLAY-02", destination=dest, ledger=Ledger(dest / "ledger.jsonl"))
    permit = make_permit(dest, live=True, identity="M53-REPLAY-02")
    with pytest.raises(PermissionDenied, match="live replay access is disabled"):
        guard.authorize(permit)


def test_generic_live_locator_is_denied(tmp_path: Path) -> None:
    dest = tmp_path / "out"
    dest.mkdir()
    guard = M53Guard(run_id=AUTH, destination=dest, ledger=Ledger(dest / "ledger.jsonl"))
    with pytest.raises(PermissionDenied, match="real source locator"):
        GuardedReplayReader(guard, Path("data/raw/freddie_mac/sample"), allow_live=False)


def test_restart_and_concurrent_reuse_rejected(tmp_path: Path) -> None:
    dest = tmp_path / "out"
    dest.mkdir()
    ledger = Ledger(dest / "ledger.jsonl")
    first = M53Guard(run_id=AUTH, destination=dest, ledger=ledger, allow_live=False)
    first.authorize(make_permit(dest))
    second = M53Guard(run_id=AUTH, destination=dest, ledger=Ledger(dest / "ledger.jsonl"), allow_live=False)
    with pytest.raises(PermissionDenied, match="concurrent reuse|restart"):
        second.authorize(make_permit(dest))
    first.complete()
    restarted = M53Guard(run_id=AUTH, destination=dest, ledger=Ledger(dest / "ledger.jsonl"))
    with pytest.raises(PermissionDenied, match="restart"):
        restarted.authorize(make_permit(dest))


def test_malformed_last_request_loads_no_labels(tmp_path: Path) -> None:
    dest = tmp_path / "out"
    dest.mkdir()
    guard = M53Guard(run_id=AUTH, destination=dest, ledger=Ledger(dest / "ledger.jsonl"))
    guard.authorize(make_permit(dest))
    plan = list(permitted_requests("scoring", run_id=AUTH))
    plan[-1] = plan[-1].__class__(**{**plan[-1].__dict__, "recipe": "LIN-01"})
    with pytest.raises(PermissionDenied):
        guard.open_plan("scoring", plan)
    guard.complete()


def test_assessment_purpose_is_rejected(tmp_path: Path) -> None:
    dest = tmp_path / "out"
    dest.mkdir()
    guard = M53Guard(run_id=AUTH, destination=dest, ledger=Ledger(dest / "ledger.jsonl"))
    guard.authorize(make_permit(dest))
    with pytest.raises(PermissionDenied, match="not authorized"):
        permitted_requests("assessment", run_id=AUTH)
    guard.complete()


def test_bad_pins_fail_before_member_open(tmp_path: Path) -> None:
    tree = write_synthetic_tree(tmp_path / "src", loans_per_month=2)
    dest = tmp_path / "out"
    pins = dict(tree["pins"])
    pins["sample_2019.zip"] = "0" * 64
    with pytest.raises(Exception, match="archive identity mismatch"):
        run_replay(
            repo_root=REPO_ROOT,
            source_root=tree["sample"],
            destination=dest,
            retained_dir=tmp_path / "retained",
            authorization_identity=AUTH,
            live=False,
            pins=pins,
        )
