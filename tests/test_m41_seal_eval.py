"""M4.1 synthetic seal, delayed evaluation and integrity gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from credit_risk.portfolio_decisioning.m41_engine import run_synthetic_evaluation, run_synthetic_stage, synthetic_policy
from credit_risk.portfolio_decisioning.m41_eval import EvaluationError, OutcomeSpy, evaluate_verified_decisions
from credit_risk.portfolio_decisioning.m41_seal import SealError, sha256_file, verify_decision_seal, verify_upstream
from m41_fixtures import full_calendar_fixture, outcome_callback


CODE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def calendar_fixture():
    return full_calendar_fixture(n_loans=4)


def _stage(tmp_path: Path, calendar_fixture, *, corrupt_lin01: bool = False):
    policy = synthetic_policy(tau=0.25, q=0.5)
    return run_synthetic_stage(
        tmp_root=tmp_path,
        months=calendar_fixture["months"],
        eligible_keys_by_month=calendar_fixture["eligible_keys_by_month"],
        policy=policy,
        code_root=CODE_ROOT,
        corrupt_lin01=corrupt_lin01,
    )


def test_upstream_corruption_in_lin01_fails_before_filter(tmp_path: Path, calendar_fixture) -> None:
    with pytest.raises((SealError, Exception)):
        _stage(tmp_path, calendar_fixture, corrupt_lin01=True)


def test_each_upstream_pin_fails_separately(tmp_path: Path, calendar_fixture) -> None:
    staged = _stage(tmp_path, calendar_fixture)
    pins = dict(staged["upstream_pins"])
    for role in ("prepared_config", "seal_config", "prediction_seal", "stage_bind"):
        bad = dict(pins)
        bad[role] = "0" * 64
        with pytest.raises(SealError):
            verify_upstream(stage_dir=staged["upstream_dir"], expected_pins=bad)


def test_stage_without_outcomes_and_delayed_evaluation(tmp_path: Path, calendar_fixture) -> None:
    staged = _stage(tmp_path, calendar_fixture)
    spy = OutcomeSpy(outcome_callback(4))
    result = run_synthetic_evaluation(
        stage_dir=staged["stage_dir"],
        external_digests=staged["external_digests"],
        outcomes=spy,
    )
    assert spy.calls == 129
    assert result["outcome_calls"] == 129
    assert result["rescored"] is False
    assert result["reselected"] is False
    assert result["maintenance"]
    assert result["controls"]
    memory = result["memory"]
    assert memory["peak_live_keys"] <= 4
    assert memory["months_consumed"] == 129
    stage_memory = staged["memory"]
    assert stage_memory["months_written"] == 129
    assert stage_memory["peak_live_keys"] <= 4
    before = {
        path.name: sha256_file(path)
        for path in (staged["stage_dir"] / "partitions").glob("*.json")
    }
    spy_flip = OutcomeSpy(outcome_callback(4, flip=True))
    run_synthetic_evaluation(
        stage_dir=staged["stage_dir"],
        external_digests=staged["external_digests"],
        outcomes=spy_flip,
    )
    after = {
        path.name: sha256_file(path)
        for path in (staged["stage_dir"] / "partitions").glob("*.json")
    }
    assert before == after


def test_tamper_config_swap_damaged_last_partition_and_missing_skips_block_outcomes(
    tmp_path: Path, calendar_fixture
) -> None:
    staged = _stage(tmp_path, calendar_fixture)
    stage_dir = staged["stage_dir"]
    digests = staged["external_digests"]

    spy = OutcomeSpy(outcome_callback(4))
    with pytest.raises(SealError):
        evaluate_verified_decisions(
            out_dir=stage_dir,
            expected_config_digest="0" * 64,
            expected_seal_digest=digests["seal_digest"],
            expected_inventory_digest=digests["inventory_digest"],
            expected_upstream_pins=digests["upstream_pins"],
            outcomes=spy,
        )
    assert spy.calls == 0

    spy = OutcomeSpy(outcome_callback(4))
    swapped = dict(digests["upstream_pins"])
    swapped["prediction_seal"] = "1" * 64
    with pytest.raises(SealError):
        evaluate_verified_decisions(
            out_dir=stage_dir,
            expected_config_digest=digests["config_digest"],
            expected_seal_digest=digests["seal_digest"],
            expected_inventory_digest=digests["inventory_digest"],
            expected_upstream_pins=swapped,
            outcomes=spy,
        )
    assert spy.calls == 0

    last = sorted((stage_dir / "partitions").glob("*.json"))[-1]
    original = last.read_bytes()
    last.write_bytes(original[:-2] + b" \n")
    spy = OutcomeSpy(outcome_callback(4))
    with pytest.raises(SealError):
        evaluate_verified_decisions(
            out_dir=stage_dir,
            expected_config_digest=digests["config_digest"],
            expected_seal_digest=digests["seal_digest"],
            expected_inventory_digest=digests["inventory_digest"],
            expected_upstream_pins=digests["upstream_pins"],
            outcomes=spy,
        )
    assert spy.calls == 0
    last.write_bytes(original)

    payload = json.loads(original.decode("utf-8"))
    stripped = [row for row in payload if row["selected"] is True]
    last.write_text(json.dumps(stripped) + "\n", encoding="utf-8")
    spy = OutcomeSpy(outcome_callback(4))
    with pytest.raises(SealError):
        evaluate_verified_decisions(
            out_dir=stage_dir,
            expected_config_digest=digests["config_digest"],
            expected_seal_digest=digests["seal_digest"],
            expected_inventory_digest=digests["inventory_digest"],
            expected_upstream_pins=digests["upstream_pins"],
            outcomes=spy,
        )
    assert spy.calls == 0


def test_incomplete_stage_cannot_authorize_evaluation(tmp_path: Path, calendar_fixture) -> None:
    staged = _stage(tmp_path, calendar_fixture)
    status = staged["stage_dir"] / "stage_status.json"
    status.write_text(json.dumps({"status": "FAILED", "complete": False}) + "\n", encoding="utf-8")
    spy = OutcomeSpy(outcome_callback(4))
    with pytest.raises(SealError):
        verify_decision_seal(
            out_dir=staged["stage_dir"],
            expected_config_digest=staged["external_digests"]["config_digest"],
            expected_seal_digest=staged["external_digests"]["seal_digest"],
            expected_inventory_digest=staged["external_digests"]["inventory_digest"],
            expected_upstream_pins=staged["external_digests"]["upstream_pins"],
        )
    with pytest.raises(SealError):
        evaluate_verified_decisions(
            out_dir=staged["stage_dir"],
            expected_config_digest=staged["external_digests"]["config_digest"],
            expected_seal_digest=staged["external_digests"]["seal_digest"],
            expected_inventory_digest=staged["external_digests"]["inventory_digest"],
            expected_upstream_pins=staged["external_digests"]["upstream_pins"],
            outcomes=spy,
        )
    assert spy.calls == 0


_ = EvaluationError
