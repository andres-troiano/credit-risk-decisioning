"""M4.1 synthetic orchestration. No live data, fitting or CLI wiring."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from credit_risk.portfolio_decisioning.m41_calendar import calendar_support, reject_decision_month_before_read
from credit_risk.portfolio_decisioning.m41_contract import PolicyConfig, build_policy_config
from credit_risk.portfolio_decisioning.m41_eval import OutcomeSpy, evaluate_verified_decisions
from credit_risk.portfolio_decisioning.m41_seal import (
    MockMonthReader,
    gated_read,
    stage_decisions,
    verify_upstream,
    write_synthetic_upstream,
)


def synthetic_policy(*, tau: float, q: float, payoff_scale: str = "0.10") -> PolicyConfig:
    return build_policy_config(tau=tau, q=q, payoff_scale=payoff_scale)


def reject_before_reader(reader: MockMonthReader, month: str, launch: int | None = None) -> None:
    try:
        gated_read(reader, month, launch=launch)
    except Exception:
        if reader.calls:
            raise AssertionError("reader ran before the calendar gate")
        raise


def run_synthetic_stage(
    *,
    tmp_root: Path,
    months: Mapping[str, Sequence[Mapping[str, Any]]],
    eligible_keys_by_month: Mapping[str, Sequence[tuple[str, str]]],
    policy: PolicyConfig,
    code_root: Path,
    corrupt_lin01: bool = False,
) -> dict[str, Any]:
    upstream_dir = tmp_root / "upstream"
    stage_dir = tmp_root / "decisions"
    pins = write_synthetic_upstream(out_dir=upstream_dir, months=months, corrupt_lin01=corrupt_lin01)
    if corrupt_lin01:
        # Pins are taken from the corrupted files; verification must still fail on content.
        pass
    verified = verify_upstream(stage_dir=upstream_dir, expected_pins=pins)
    reader = MockMonthReader({month: months[month] for month in verified.months})
    staged = stage_decisions(
        out_dir=stage_dir,
        reader=reader,
        eligible_keys_by_month=eligible_keys_by_month,
        policy=policy,
        upstream_pins=pins,
        upstream_dir=upstream_dir,
        code_root=code_root,
    )
    return {
        "upstream_dir": upstream_dir,
        "stage_dir": stage_dir,
        "upstream_pins": pins,
        "external_digests": staged["external_digests"],
        "memory": staged["memory"],
        "reader_calls": list(reader.calls),
        "calendar": calendar_support(),
    }


def run_synthetic_evaluation(
    *,
    stage_dir: Path,
    external_digests: Mapping[str, Any],
    outcomes: OutcomeSpy,
) -> dict[str, Any]:
    return evaluate_verified_decisions(
        out_dir=stage_dir,
        expected_config_digest=str(external_digests["config_digest"]),
        expected_seal_digest=str(external_digests["seal_digest"]),
        expected_inventory_digest=str(external_digests["inventory_digest"]),
        expected_upstream_pins=external_digests["upstream_pins"],
        outcomes=outcomes,
    )


def request_month_before_reader(month: str) -> str:
    return reject_decision_month_before_read(month)
