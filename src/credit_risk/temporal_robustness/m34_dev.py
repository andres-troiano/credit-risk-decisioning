"""Explicit M3.4 development adapter for prepare and stage.

This entry point uses the existing runner and the approved M1.3 reader.
Default calls refuse live access. Assessment is not exposed.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from credit_risk.temporal_robustness.m34_contract import SOURCE_LIVE
from credit_risk.temporal_robustness.m34_runner import RunnerError, RunnerStop, prepare_replay, stage_replay

ADAPTER_VERSION = "m3.4b-development-adapter-v1"


def _require_development_authorization(development_authorized: bool) -> None:
    if development_authorized is not True:
        raise RunnerError("development adapter is not authorized in this execution")


def _require_live_source(source_kind: str) -> str:
    kind = str(source_kind or "").strip()
    if kind != SOURCE_LIVE:
        raise RunnerError("development adapter requires explicit live source")
    return kind


def prepare_development(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    handoff_path: Path,
    expected_handoff_digest: str,
    expected_manifest_digest: str,
    expected_ranking_digest: str,
    expected_m2_seal_digest: str,
    recipe_pins: Mapping[str, Mapping[str, str]],
    config_out: Path,
    code_root: Path | None = None,
    development_authorized: bool = False,
) -> dict[str, Any]:
    """Validate live identity and freeze an M3 configuration. Does not fit or score."""
    _require_development_authorization(development_authorized)
    kind = _require_live_source(source_kind)
    return prepare_replay(
        root=root,
        expected_run_id=expected_run_id,
        source_kind=kind,
        handoff_path=handoff_path,
        expected_handoff_digest=expected_handoff_digest,
        expected_manifest_digest=expected_manifest_digest,
        expected_ranking_digest=expected_ranking_digest,
        expected_m2_seal_digest=expected_m2_seal_digest,
        recipe_pins=recipe_pins,
        config_out=config_out,
        code_root=code_root,
        allow_live=True,
    )


def stage_development(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    config_path: Path,
    expected_config_digest: str,
    out_dir: Path,
    code_root: Path | None = None,
    development_authorized: bool = False,
    interrupt_after_months: int | None = None,
) -> dict[str, Any]:
    """Fit, score and seal through the existing runner. Does not assess."""
    _require_development_authorization(development_authorized)
    kind = _require_live_source(source_kind)
    return stage_replay(
        root=root,
        expected_run_id=expected_run_id,
        source_kind=kind,
        config_path=config_path,
        expected_config_digest=expected_config_digest,
        out_dir=out_dir,
        code_root=code_root,
        allow_live=True,
        interrupt_after_months=interrupt_after_months,
    )


def _root(value: str) -> Path:
    return Path(value).resolve()


def _recipe_pins(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise RunnerError("recipe pin file must be a JSON object")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="credit-risk-m34-dev")
    parser.add_argument("--root", required=True)
    parser.add_argument("--source", required=True, choices=("live",))
    parser.add_argument("--authorize-development", action="store_true")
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

    args = parser.parse_args(argv)
    if not args.authorize_development:
        print("m34_error=development adapter is not authorized in this execution")
        return 1
    root = _root(args.root)
    try:
        if args.command == "prepare":
            pins_path = Path(args.recipe_pins)
            if not pins_path.is_absolute():
                pins_path = (root / pins_path).resolve()
            payload = prepare_development(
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
                development_authorized=True,
            )
            summary = payload["summary"]
            print(f"status={summary['status']}")
            print(f"config_digest={summary['config_digest']}")
            print("retain_config_digest_outside_output_tree=true")
            print(f"fitting_called={summary['fitting_called']}")
            print("assessment_called=false")
            return 0
        if args.command == "stage":
            payload = stage_development(
                root=root,
                expected_run_id=args.expected_run_id,
                source_kind=args.source,
                config_path=Path(args.config),
                expected_config_digest=args.expected_config_digest,
                out_dir=Path(args.output_dir),
                code_root=None if args.code_root is None else Path(args.code_root),
                development_authorized=True,
            )
            summary = payload["summary"]
            print(f"status={summary['status']}")
            print(f"prepared_config_digest={summary['prepared_config_digest']}")
            print(f"config_digest={summary['config_digest']}")
            print(f"seal_digest={summary['seal_digest']}")
            print(f"stage_bind_digest={summary['stage_bind_digest']}")
            print("retain_seal_digest_outside_output_tree=true")
            print(f"assessment_called={summary['assessment_called']}")
            return 0
    except (RunnerError, RunnerStop) as exc:
        print(f"m34_error={exc}")
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
