"""Realistic synthetic partition sizing for M4.3 membership."""

from __future__ import annotations

import resource
import sys
from pathlib import Path

from credit_risk.temporal_robustness.m34_runner import directory_bytes, peak_rss_bytes
from credit_risk.portfolio_decisioning.m43_contract import MEMBERSHIP_FIELDS, RESOURCE_LIMITS
from credit_risk.portfolio_decisioning.m43_seal import membership_bytes


def _peak_rss() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def test_reference_peak_partition_disk_and_memory(tmp_path: Path) -> None:
    n_rows = int(RESOURCE_LIMITS["reference_peak_upstream_rows"])
    rows = []
    for index in range(n_rows):
        rows.append(
            {
                "loan_identifier": f"SZ-{index:06d}",
                "decision_month": "2012-06",
                "launch": 2010,
                "family": "logistic",
                "specification": "spline",
                "recipe": "RCS-01",
                "strategy": "F",
                "scheduled_update": 2012,
                "effective_base_update": 2012,
                "effective_mapping_update": 2012,
                "raw_margin": -1.25,
                "predicted_probability": 0.02,
                "entry_upb": "123456.78",
                "safeguard_version": "m2.4-probability-safeguard-v1",
                "selected_absolute": "true",
                "selected_fixed_share": "false",
                "quota_k": 1,
                "boundary_tie": "false",
                "safeguard_probability_tie": "false",
                "near_band": "false",
                "below_tau": "true",
                "control_month": "false",
                "carry_forward": "false",
                "maintenance_month": "true",
            }
        )
    payload = membership_bytes(rows)
    path = tmp_path / "peak.csv.gz"
    path.write_bytes(payload)
    disk = directory_bytes(tmp_path)
    estimated_stage = disk * 129
    assert len(payload) > 0
    assert disk == path.stat().st_size
    assert estimated_stage < int(RESOURCE_LIMITS["disk_bytes_budget"])
    assert _peak_rss() > 0
    assert peak_rss_bytes() > 0
    assert set(rows[0]) == set(MEMBERSHIP_FIELDS)
