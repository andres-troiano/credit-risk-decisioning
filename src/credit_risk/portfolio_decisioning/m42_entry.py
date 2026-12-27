"""Guarded M4.2 control-profile entry. Live execution stays closed by default."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from credit_risk.portfolio_decisioning.m42_adapter import AdapterError, profile_verified_m34b_stage
from credit_risk.portfolio_decisioning.m42_contract import build_profile_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="credit-risk-m42-profile")
    parser.add_argument("--root", required=True)
    parser.add_argument("--source", required=True, choices=("synthetic", "live"))
    parser.add_argument("--authorize-development", action="store_true")
    parser.add_argument("--expected-run-id", required=True)
    parser.add_argument("--stage-dir", required=True)
    parser.add_argument("--expected-prepared-config-digest", required=True)
    parser.add_argument("--expected-seal-config-digest", required=True)
    parser.add_argument("--expected-prediction-seal-digest", required=True)
    parser.add_argument("--expected-stage-bind-digest", required=True)
    parser.add_argument("--prepared-config")
    parser.add_argument("--expected-unique-scoring-loans", type=int)
    parser.add_argument("--outcome-identity-path")
    parser.add_argument("--include-outcomes", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.source == "live" and not args.prepared_config:
        print("m42_error=live control profile requires the pinned prepared configuration")
        return 1
    if args.source == "live" and not args.authorize_development:
        print("m42_error=live source is not authorized in this execution")
        return 1
    if args.include_outcomes:
        print("m42_error=outcome-row access is not authorized for the control profile")
        return 1
    try:
        result = profile_verified_m34b_stage(
            root=Path(args.root),
            expected_run_id=args.expected_run_id,
            source_kind=args.source,
            stage_dir=Path(args.stage_dir),
            expected_pins={
                "prepared_config": args.expected_prepared_config_digest,
                "seal_config": args.expected_seal_config_digest,
                "prediction_seal": args.expected_prediction_seal_digest,
                "stage_bind": args.expected_stage_bind_digest,
            },
            config=build_profile_config(),
            allow_live=bool(args.authorize_development and args.source == "live"),
            include_outcomes=False,
            expected_unique_scoring_loans=args.expected_unique_scoring_loans,
            outcome_identity_path=None if not args.outcome_identity_path else Path(args.outcome_identity_path),
            prepared_config_path=None if not args.prepared_config else Path(args.prepared_config),
        )
    except AdapterError as exc:
        print(f"m42_error={exc}")
        return 1
    out = Path(args.out)
    if out.exists():
        print("m42_error=profile output already exists")
        return 1
    payload = {
        "proposal": result["proposal"],
        "support": {
            key: value
            for key, value in result["support"].items()
            if key != "control_months"
        },
        "dispersion": result["dispersion"],
        "boundary_mass": result["boundary_mass"],
        "quota": result["quota"],
        "reads": result["reads"],
        "calendar": result["calendar"],
        "n_upstream_units_verified": result["n_upstream_units_verified"],
        "filtered_after_verification": result["filtered_after_verification"],
        "numeric_semantics_version": result["numeric_semantics_version"],
        "adapter_version": result["adapter_version"],
        "memory": result["memory"],
        "elapsed_seconds": result["elapsed_seconds"],
        "peak_rss_bytes": result["peak_rss_bytes"],
        "frozen": False,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"status=PROFILED")
    print(f"tau={result['proposal']['tau_decimal']}")
    print(f"q={result['proposal']['q_decimal']}")
    print("frozen=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
