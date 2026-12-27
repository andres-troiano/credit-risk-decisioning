"""Realistic synthetic partition sizing for M4.4 assessment."""

from __future__ import annotations

import resource
import sys
from decimal import Decimal
from pathlib import Path

from credit_risk.temporal_robustness.m34_runner import peak_rss_bytes
from credit_risk.portfolio_decisioning.m43_seal import iter_membership_bytes, membership_bytes
from credit_risk.portfolio_decisioning.m44_contract import RESOURCE_LIMITS
from credit_risk.portfolio_decisioning.m44_membership import parse_compact_row


def _peak_rss() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def test_reference_peak_partition_disk_and_memory(tmp_path: Path) -> None:
    n_rows = int(RESOURCE_LIMITS["reference_peak_membership_rows"])
    rows = []
    for index in range(n_rows):
        probability = 0.001 + (index % 97) * 0.0002
        selected_abs = probability < 0.0093
        selected_quota = index < ((4 * n_rows) // 5)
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
                "raw_margin": -1.25 + (index % 50) * 0.01,
                "predicted_probability": probability,
                "entry_upb": f"{100000 + (index % 1000) * 12}.{(index % 100):02d}",
                "safeguard_version": "m2.4-probability-safeguard-v1",
                "selected_absolute": "true" if selected_abs else "false",
                "selected_fixed_share": "true" if selected_quota else "false",
                "quota_k": (4 * n_rows) // 5,
                "boundary_tie": "false",
                "safeguard_probability_tie": "false",
                "near_band": "true" if 0.00744 <= probability <= 0.01116 else "false",
                "below_tau": "true" if selected_abs else "false",
                "control_month": "false",
                "carry_forward": "false",
                "maintenance_month": "true",
            }
        )
    payload = membership_bytes(rows)
    path = tmp_path / "2012-06.csv.gz"
    path.write_bytes(payload)
    loaded = iter_membership_bytes(path.read_bytes())
    assert len(loaded) == n_rows
    parsed = [parse_compact_row(row) for row in loaded[:100]]
    assert parsed[0]["entry_upb"] == Decimal(loaded[0]["entry_upb"])
    disk = path.stat().st_size
    rss = max(_peak_rss(), peak_rss_bytes())
    assert disk < int(RESOURCE_LIMITS["disk_bytes_budget"])
    assert rss < int(RESOURCE_LIMITS["peak_rss_bytes_budget"])
    # Varied compact rows are larger than a constant synthetic partition.
    assert disk > 100_000
