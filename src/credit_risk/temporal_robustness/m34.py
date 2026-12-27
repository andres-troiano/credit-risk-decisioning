"""M3.4 development-replay entry point.

Prepare, stage and assess are separate commands. No default live root.
This M3.4a execution authorizes synthetic fixtures only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from credit_risk.temporal_robustness.m34_contract import SOURCE_SYNTHETIC
from credit_risk.temporal_robustness.m34_runner import RunnerError, RunnerStop, prepare_replay, stage_replay, verify_and_assess


def _root(value: str) -> Path:
    return Path(value).resolve()


def _recipe_pins(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise RunnerError("recipe pin file must be a JSON object")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="credit-risk-m34")
    parser.add_argument("--root", required=True)
    parser.add_argument("--source", required=True, choices=("synthetic", "live"))
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare")
    prepare.add_argument("--expected-run-id", required=True)
    prepare.add_argument("--handoff", required=True)
    prepare.add_argument("--expected-handoff-digest", required=True)
    prepare.add_argument("--expected-manifest-digest", required=True)
    prepare.add_argument("--expected-ranking-digest", required=True)
    prepare.add_argument("--expected-m2-seal-digest", required=True)
    prepare.add_argument("--recipe-pins", required=True)
    prepare.add_argument("--config-out", required=True)
    prepare.add_argument("--code-root", default=None)

    stage = sub.add_parser("stage")
    stage.add_argument("--expected-run-id", required=True)
    stage.add_argument("--config", required=True)
    stage.add_argument("--expected-config-digest", required=True)
    stage.add_argument("--output-dir", required=True)
    stage.add_argument("--code-root", default=None)

    assess = sub.add_parser("assess")
    assess.add_argument("--expected-run-id", required=True)
    assess.add_argument("--config", required=True)
    assess.add_argument("--expected-prepared-config-digest", required=True)
    assess.add_argument("--expected-config-digest", required=True)
    assess.add_argument("--run-dir", required=True)
    assess.add_argument("--expected-seal-digest", required=True)
    assess.add_argument("--expected-stage-bind-digest", required=True)
    assess.add_argument("--assess-out", required=True)

    args = parser.parse_args(argv)
    if args.source != SOURCE_SYNTHETIC:
        print("m34_error=live source is not authorized in this execution")
        return 1
    root = _root(args.root)
    try:
        if args.command == "prepare":
            pins_path = Path(args.recipe_pins)
            if not pins_path.is_absolute():
                pins_path = (root / pins_path).resolve()
            payload = prepare_replay(
                root=root,
                expected_run_id=args.expected_run_id,
                source_kind=args.source,
                handoff_path=Path(args.handoff),
                expected_handoff_digest=args.expected_handoff_digest,
                expected_manifest_digest=args.expected_manifest_digest,
                expected_ranking_digest=args.expected_ranking_digest,
                expected_m2_seal_digest=args.expected_m2_seal_digest,
                recipe_pins=_recipe_pins(pins_path),
                config_out=Path(args.config_out),
                code_root=None if args.code_root is None else Path(args.code_root),
                allow_live=False,
            )
            summary = payload["summary"]
            print(f"status={summary['status']}")
            print(f"config_digest={summary['config_digest']}")
            print("retain_config_digest_outside_output_tree=true")
            print(f"fitting_called={summary['fitting_called']}")
            return 0
        if args.command == "stage":
            payload = stage_replay(
                root=root,
                expected_run_id=args.expected_run_id,
                source_kind=args.source,
                config_path=Path(args.config),
                expected_config_digest=args.expected_config_digest,
                out_dir=Path(args.output_dir),
                code_root=None if args.code_root is None else Path(args.code_root),
                allow_live=False,
            )
            summary = payload["summary"]
            print(f"status={summary['status']}")
            print(f"prepared_config_digest={summary['prepared_config_digest']}")
            print(f"config_digest={summary['config_digest']}")
            print(f"seal_digest={summary['seal_digest']}")
            print("retain_seal_digest_outside_output_tree=true")
            print(f"assessment_called={summary['assessment_called']}")
            return 0
        if args.command == "assess":
            payload = verify_and_assess(
                root=root,
                expected_run_id=args.expected_run_id,
                source_kind=args.source,
                config_path=Path(args.config),
                expected_prepared_config_digest=args.expected_prepared_config_digest,
                expected_config_digest=args.expected_config_digest,
                run_dir=Path(args.run_dir),
                expected_seal_digest=args.expected_seal_digest,
                expected_stage_bind_digest=args.expected_stage_bind_digest,
                assess_out=Path(args.assess_out),
                allow_live=False,
            )
            summary = payload["summary"]
            print(f"status={summary['status']}")
            print(f"source_seal_digest={summary['source_seal_digest']}")
            print(f"assessment_calls={summary['assessment_calls']}")
            print(f"rescored={summary['rescored']}")
            return 0
    except (RunnerError, RunnerStop) as exc:
        print(f"m34_error={exc}")
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
