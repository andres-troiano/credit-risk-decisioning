"""Guarded M4.3 membership entry. Live execution stays closed by default."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from credit_risk.temporal_robustness.m34_runner import detect_code_root
from credit_risk.portfolio_decisioning.m43_adapter import MembershipError, stage_verified_membership
from credit_risk.portfolio_decisioning.m43_contract import Q_DECLARED, TAU_DECLARED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="credit-risk-m43-membership")
    parser.add_argument("--root", required=True)
    parser.add_argument("--source", required=True, choices=("synthetic", "live"))
    parser.add_argument("--authorize-development", action="store_true")
    parser.add_argument("--expected-run-id", required=True)
    parser.add_argument("--stage-dir", required=True)
    parser.add_argument("--prepared-config")
    parser.add_argument("--expected-prepared-config-digest", required=True)
    parser.add_argument("--expected-seal-config-digest", required=True)
    parser.add_argument("--expected-prediction-seal-digest", required=True)
    parser.add_argument("--expected-stage-bind-digest", required=True)
    parser.add_argument("--expected-unique-scoring-loans", type=int)
    parser.add_argument("--outcome-identity-path")
    parser.add_argument("--m42-rule")
    parser.add_argument("--m42-profile")
    parser.add_argument("--expected-m42-rule-digest")
    parser.add_argument("--expected-m42-profile-digest")
    parser.add_argument("--policy-tau", default=str(TAU_DECLARED))
    parser.add_argument("--policy-q", default=str(Q_DECLARED))
    parser.add_argument("--include-outcomes", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.source == "live" and not args.authorize_development:
        print("m43_error=live source is not authorized in this execution")
        return 1
    if args.include_outcomes:
        print("m43_error=outcome-row access is not authorized for membership staging")
        return 1
    if args.source == "live" and not args.prepared_config:
        print("m43_error=live membership staging requires the pinned prepared configuration")
        return 1
    try:
        result = stage_verified_membership(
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
            out_dir=Path(args.out),
            code_root=detect_code_root(),
            allow_live=bool(args.authorize_development and args.source == "live"),
            include_outcomes=False,
            prepared_config_path=None if not args.prepared_config else Path(args.prepared_config),
            outcome_identity_path=None if not args.outcome_identity_path else Path(args.outcome_identity_path),
            expected_unique_scoring_loans=args.expected_unique_scoring_loans,
            policy_tau=args.policy_tau,
            policy_q=args.policy_q,
            rule_path=None if not args.m42_rule else Path(args.m42_rule),
            profile_path=None if not args.m42_profile else Path(args.m42_profile),
            expected_rule_digest=args.expected_m42_rule_digest,
            expected_profile_digest=args.expected_m42_profile_digest,
        )
    except MembershipError as exc:
        print(f"m43_error={exc}")
        return 1
    summary_path = Path(args.out) / "entry_summary.json"
    payload = {
        "external_digests": result["external_digests"],
        "support": result["support"],
        "reads": result["reads"],
        "memory": result["memory"],
        "elapsed_seconds": result["elapsed_seconds"],
        "peak_rss_bytes": result["peak_rss_bytes"],
        "disk_bytes": result["disk_bytes"],
        "evaluation_authorized": False,
    }
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("status=SEALED")
    print(f"config_digest={result['external_digests']['config_digest']}")
    print(f"seal_digest={result['external_digests']['seal_digest']}")
    print(f"inventory_digest={result['external_digests']['inventory_digest']}")
    print("evaluation_authorized=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
