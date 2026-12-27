"""Isolation spies for named M5.1 synthetic tests."""

from __future__ import annotations

import builtins
from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m51_engine import run_synthetic_path
from m51_support import REPORTING_EVIDENCE, build_tables

FORBIDDEN_MARKERS = (
    "/data/",
    "/artifacts/",
    "CURRENT.json",
    "manifest.json",
)


class AccessSpy:
    def __init__(self) -> None:
        self.hits: list[str] = []
        self._open = builtins.open

    def __enter__(self) -> "AccessSpy":
        spy = self

        def wrapped(file, *args, **kwargs):
            path = str(file)
            if any(marker in path for marker in FORBIDDEN_MARKERS):
                spy.hits.append(path)
                raise AssertionError("forbidden path access")
            return spy._open(file, *args, **kwargs)

        builtins.open = wrapped  # type: ignore[assignment]
        return self

    def __exit__(self, *args) -> None:
        builtins.open = self._open  # type: ignore[assignment]


def test_engine_uses_isolated_root_and_no_real_paths(tmp_path: Path) -> None:
    tables = build_tables(loans_per_month=2)
    with AccessSpy() as spy:
        result = run_synthetic_path(
            tables=tables,
            root=tmp_path,
            reporting_evidence=REPORTING_EVIDENCE,
        )
    assert spy.hits == []
    assert str(tmp_path) in str(tmp_path)
    assert result["evaluations"] == 108
    assert (tmp_path / "ledger.jsonl").exists()
