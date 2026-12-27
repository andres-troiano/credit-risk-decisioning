"""Named synthetic M5.1 end-to-end path on invented tables."""

from __future__ import annotations

from pathlib import Path

from credit_risk.held_out_evaluation.m51_engine import run_synthetic_path
from credit_risk.held_out_evaluation.m51_guard import bind_live_reader
from m51_support import REPORTING_EVIDENCE, build_tables
import pytest
from credit_risk.held_out_evaluation.m51_contract import GuardError


def test_synthetic_path_seals_then_evaluates_108(tmp_path: Path) -> None:
    tables = build_tables()
    result = run_synthetic_path(
        tables=tables,
        root=tmp_path,
        reporting_evidence=REPORTING_EVIDENCE,
    )
    assert result["n_scoring_months"] == 60
    assert result["n_evaluation_requests"] == 108
    assert result["evaluations"] == 108
    assert result["n_partitions"] == 180
    assert result["live_binding"] is False
    assert result["peak_partition_rows"] == 2
    assert result["reconcile"]["assessment"]["completed"] == 108
    with pytest.raises(GuardError):
        bind_live_reader()
