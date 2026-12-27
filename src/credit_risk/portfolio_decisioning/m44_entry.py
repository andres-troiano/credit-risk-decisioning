"""Guarded M4.4 assessment entry. Live execution stays closed by default."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from credit_risk.portfolio_decisioning.m44_adapter import AssessmentError, assess_verified_stage, preflight_verified_stage
from credit_risk.portfolio_decisioning.m44_contract import LIVE_EXPECTED_JOINS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="credit-risk-m44-assessment")
    parser.add_argument("--root", required=True)
    parser.add_argument("--source", required=True, choices=("synthetic", "live"))
    parser.add_argument("--authorize-development", action="store_true")
    parser.add_argument("--authorize-assessment", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--expected-run-id", required=True)
    parser.add_argument("--stage-dir", required=True)
    parser.add_argument("--expected-config-digest", required=True)
    parser.add_argument("--expected-seal-digest", required=True)
    parser.add_argument("--expected-inventory-digest", required=True)
    parser.add_argument("--expected-summary-digest", required=True)
    parser.add_argument("--expected-prepared-config-digest", required=True)
    parser.add_argument("--expected-seal-config-digest", required=True)
    parser.add_argument("--expected-prediction-seal-digest", required=True)
    parser.add_argument("--expected-stage-bind-digest", required=True)
    parser.add_argument("--expected-policy-digest")
    parser.add_argument("--policy-path")
    parser.add_argument("--outcome-identity-path")
    parser.add_argument("--expected-outcome-digest")
    parser.add_argument("--m42-rule")
    parser.add_argument("--m42-profile")
    parser.add_argument("--expected-m42-rule-digest")
    parser.add_argument("--expected-m42-profile-digest")
    parser.add_argument("--expected-joins", type=int, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.source == "live" and not args.authorize_development:
        print("m44_error=live source is not authorized in this execution")
        return 1
    if not args.preflight and not args.authorize_assessment:
        print("m44_error=assessment is not authorized in this execution")
        return 1
    common = dict(
        root=Path(args.root),
        expected_run_id=args.expected_run_id,
        source_kind=args.source,
        stage_dir=Path(args.stage_dir),
        expected_config_digest=args.expected_config_digest,
        expected_seal_digest=args.expected_seal_digest,
        expected_inventory_digest=args.expected_inventory_digest,
        expected_summary_digest=args.expected_summary_digest,
        expected_upstream_pins={
            "prepared_config": args.expected_prepared_config_digest,
            "seal_config": args.expected_seal_config_digest,
            "prediction_seal": args.expected_prediction_seal_digest,
            "stage_bind": args.expected_stage_bind_digest,
        },
        allow_live=bool(args.authorize_development and args.source == "live"),
        expected_policy_digest=args.expected_policy_digest,
        policy_path=None if not args.policy_path else Path(args.policy_path),
        outcome_identity_path=None if not args.outcome_identity_path else Path(args.outcome_identity_path),
        expected_outcome_digest=args.expected_outcome_digest,
        require_live_pins=args.source == "live",
        rule_path=None if not args.m42_rule else Path(args.m42_rule),
        profile_path=None if not args.m42_profile else Path(args.m42_profile),
        expected_rule_digest=args.expected_m42_rule_digest,
        expected_profile_digest=args.expected_m42_profile_digest,
        out_dir=Path(args.out),
    )
    try:
        if args.preflight:
            result = preflight_verified_stage(**common)
            print("status=PREFLIGHT")
            print("outcome_calls=0")
            print(json.dumps({"elapsed_seconds": result["elapsed_seconds"], "peak_rss_bytes": result["peak_rss_bytes"]}))
            return 0
        result = assess_verified_stage(
            **common,
            authorize_assessment=True,
            expected_joins=LIVE_EXPECTED_JOINS if args.expected_joins is None and args.source == "live" else args.expected_joins,
        )
    except AssessmentError as exc:
        print(f"m44_error={exc}")
        return 1
    print("status=ASSESSED")
    print(f"outcome_calls={result['result']['outcome_calls']}")
    print(f"rescored={result['result']['rescored']}")
    print(f"reselected={result['result']['reselected']}")
    print(json.dumps({"elapsed_seconds": result["elapsed_seconds"], "peak_rss_bytes": result["peak_rss_bytes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
