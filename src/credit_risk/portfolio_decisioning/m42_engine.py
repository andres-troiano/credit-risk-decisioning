"""M4.2 synthetic orchestration. No live data, fitting or CLI wiring."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from credit_risk.portfolio_decisioning.m41_seal import verify_upstream, write_synthetic_upstream
from credit_risk.portfolio_decisioning.m42_contract import ProfileConfig, build_profile_config
from credit_risk.portfolio_decisioning.m42_profile import profile_verified_upstream, reject_profile_request


def synthetic_profile_config(**kwargs: Any) -> ProfileConfig:
    return build_profile_config(**kwargs)


def run_synthetic_control_profile(
    *,
    tmp_root: Path,
    months: Mapping[str, Sequence[Mapping[str, Any]]],
    eligible_keys_by_month: Mapping[str, Sequence[tuple[str, str]]] | None = None,
    config: ProfileConfig | None = None,
    corrupt_lin01: bool = False,
    pin_overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    reject_profile_request()
    upstream_dir = tmp_root / "upstream"
    pins = write_synthetic_upstream(
        out_dir=upstream_dir,
        months=months,
        corrupt_lin01=corrupt_lin01,
    )
    expected = dict(pins)
    if pin_overrides:
        expected.update(pin_overrides)
    verified = verify_upstream(stage_dir=upstream_dir, expected_pins=expected)
    result = profile_verified_upstream(
        verified=verified,
        expected_pins=expected,
        config=config,
        eligible_keys_by_month=eligible_keys_by_month,
    )
    return {
        "upstream_dir": upstream_dir,
        "upstream_pins": pins,
        "profile": result,
    }
