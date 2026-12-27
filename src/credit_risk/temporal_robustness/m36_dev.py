"""Private M3.6b development adapter for delayed prepare, stage and verify.

Default calls refuse live access. Assessment is not exposed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from credit_risk.temporal_robustness.m36_contract import ADAPTER_VERSION, SOURCE_LIVE
from credit_risk.temporal_robustness.m34_access import AccessError
from credit_risk.temporal_robustness.m36_runner import (
    DelayRunnerError,
    DelayRunnerStop,
    prepare_delayed,
    stage_delayed,
    verify_delayed_stage,
)
from credit_risk.temporal_robustness.m36_seal import DelaySealError, DelaySealIntegrityError

ADAPTER_VERSION = ADAPTER_VERSION


def _require_development_authorization(development_authorized: bool) -> None:
    if development_authorized is not True:
        raise DelayRunnerError("development adapter is not authorized in this execution")


def _require_live_source(source_kind: str) -> str:
    kind = str(source_kind or "").strip()
    if kind != SOURCE_LIVE:
        raise DelayRunnerError("development adapter requires explicit live source")
    return kind


def prepare_development(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    baseline_run_dir: Path,
    expected_baseline_prepared_config_digest: str,
    expected_baseline_config_digest: str,
    expected_baseline_seal_digest: str,
    expected_baseline_bind_digest: str,
    baseline_prepared_config_path: Path,
    expected_handoff_digest: str,
    expected_lockfile_digest: str,
    config_out: Path,
    development_authorized: bool = False,
    code_root: Path | None = None,
) -> dict[str, Any]:
    _require_development_authorization(development_authorized)
    kind = _require_live_source(source_kind)
    return prepare_delayed(
        root=root,
        expected_run_id=expected_run_id,
        source_kind=kind,
        baseline_run_dir=baseline_run_dir,
        expected_baseline_config_digest=expected_baseline_config_digest,
        expected_baseline_seal_digest=expected_baseline_seal_digest,
        config_out=config_out,
        allow_live=True,
        expected_baseline_prepared_config_digest=expected_baseline_prepared_config_digest,
        expected_baseline_bind_digest=expected_baseline_bind_digest,
        baseline_prepared_config_path=baseline_prepared_config_path,
        expected_handoff_digest=expected_handoff_digest,
        expected_lockfile_digest=expected_lockfile_digest,
        code_root=code_root,
    )


def stage_development(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    config_path: Path,
    expected_config_digest: str,
    baseline_run_dir: Path,
    expected_baseline_prepared_config_digest: str,
    expected_baseline_config_digest: str,
    expected_baseline_seal_digest: str,
    expected_baseline_bind_digest: str,
    baseline_prepared_config_path: Path,
    expected_handoff_digest: str,
    expected_lockfile_digest: str,
    out_dir: Path,
    development_authorized: bool = False,
    interrupt_after_months: int | None = None,
    code_root: Path | None = None,
) -> dict[str, Any]:
    _require_development_authorization(development_authorized)
    kind = _require_live_source(source_kind)
    return stage_delayed(
        root=root,
        expected_run_id=expected_run_id,
        source_kind=kind,
        config_path=config_path,
        expected_config_digest=expected_config_digest,
        baseline_run_dir=baseline_run_dir,
        expected_baseline_config_digest=expected_baseline_config_digest,
        expected_baseline_seal_digest=expected_baseline_seal_digest,
        out_dir=out_dir,
        allow_live=True,
        expected_baseline_prepared_config_digest=expected_baseline_prepared_config_digest,
        expected_baseline_bind_digest=expected_baseline_bind_digest,
        baseline_prepared_config_path=baseline_prepared_config_path,
        expected_handoff_digest=expected_handoff_digest,
        expected_lockfile_digest=expected_lockfile_digest,
        interrupt_after_months=interrupt_after_months,
        code_root=code_root,
    )


def verify_development(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    delayed_config_path: Path,
    expected_delayed_config_digest: str,
    delayed_run_dir: Path,
    expected_delayed_seal_digest: str,
    expected_delayed_bind_digest: str,
    baseline_run_dir: Path,
    expected_baseline_prepared_config_digest: str,
    expected_baseline_config_digest: str,
    expected_baseline_seal_digest: str,
    expected_baseline_bind_digest: str,
    baseline_prepared_config_path: Path,
    expected_handoff_digest: str,
    expected_lockfile_digest: str,
    development_authorized: bool = False,
    verify_out: Path | None = None,
    code_root: Path | None = None,
) -> dict[str, Any]:
    _require_development_authorization(development_authorized)
    kind = _require_live_source(source_kind)
    return verify_delayed_stage(
        root=root,
        expected_run_id=expected_run_id,
        source_kind=kind,
        delayed_config_path=delayed_config_path,
        expected_delayed_config_digest=expected_delayed_config_digest,
        delayed_run_dir=delayed_run_dir,
        expected_delayed_seal_digest=expected_delayed_seal_digest,
        expected_delayed_bind_digest=expected_delayed_bind_digest,
        baseline_run_dir=baseline_run_dir,
        expected_baseline_config_digest=expected_baseline_config_digest,
        expected_baseline_seal_digest=expected_baseline_seal_digest,
        allow_live=True,
        expected_baseline_prepared_config_digest=expected_baseline_prepared_config_digest,
        expected_baseline_bind_digest=expected_baseline_bind_digest,
        baseline_prepared_config_path=baseline_prepared_config_path,
        expected_handoff_digest=expected_handoff_digest,
        expected_lockfile_digest=expected_lockfile_digest,
        verify_out=verify_out,
        code_root=code_root,
    )


def _root(value: str) -> Path:
    return Path(value).resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="credit-risk-m36-dev")
    parser.add_argument("--root", required=True)
    parser.add_argument("--source", required=True, choices=("live",))
    parser.add_argument("--authorize-development", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare")
    prepare.add_argument("--expected-run-id", required=True)
    prepare.add_argument("--baseline-run-dir", required=True)
    prepare.add_argument("--baseline-prepared-config", required=True)
    prepare.add_argument("--expected-baseline-prepared-config-digest", required=True)
    prepare.add_argument("--expected-baseline-config-digest", required=True)
    prepare.add_argument("--expected-baseline-seal-digest", required=True)
    prepare.add_argument("--expected-baseline-bind-digest", required=True)
    prepare.add_argument("--expected-handoff-digest", required=True)
    prepare.add_argument("--expected-lockfile-digest", required=True)
    prepare.add_argument("--config-out", required=True)

    stage = sub.add_parser("stage")
    stage.add_argument("--expected-run-id", required=True)
    stage.add_argument("--config", required=True)
    stage.add_argument("--expected-config-digest", required=True)
    stage.add_argument("--baseline-run-dir", required=True)
    stage.add_argument("--baseline-prepared-config", required=True)
    stage.add_argument("--expected-baseline-prepared-config-digest", required=True)
    stage.add_argument("--expected-baseline-config-digest", required=True)
    stage.add_argument("--expected-baseline-seal-digest", required=True)
    stage.add_argument("--expected-baseline-bind-digest", required=True)
    stage.add_argument("--expected-handoff-digest", required=True)
    stage.add_argument("--expected-lockfile-digest", required=True)
    stage.add_argument("--output-dir", required=True)

    verify = sub.add_parser("verify")
    verify.add_argument("--expected-run-id", required=True)
    verify.add_argument("--config", required=True)
    verify.add_argument("--expected-config-digest", required=True)
    verify.add_argument("--delayed-run-dir", required=True)
    verify.add_argument("--expected-delayed-seal-digest", required=True)
    verify.add_argument("--expected-delayed-bind-digest", required=True)
    verify.add_argument("--baseline-run-dir", required=True)
    verify.add_argument("--baseline-prepared-config", required=True)
    verify.add_argument("--expected-baseline-prepared-config-digest", required=True)
    verify.add_argument("--expected-baseline-config-digest", required=True)
    verify.add_argument("--expected-baseline-seal-digest", required=True)
    verify.add_argument("--expected-baseline-bind-digest", required=True)
    verify.add_argument("--expected-handoff-digest", required=True)
    verify.add_argument("--expected-lockfile-digest", required=True)
    verify.add_argument("--verify-out", default=None)

    args = parser.parse_args(argv)
    if not args.authorize_development:
        print("m36_error=development adapter is not authorized in this execution")
        return 1
    root = _root(args.root)
    try:
        if args.command == "prepare":
            payload = prepare_development(
                root=root,
                expected_run_id=args.expected_run_id,
                source_kind=args.source,
                baseline_run_dir=Path(args.baseline_run_dir),
                expected_baseline_prepared_config_digest=args.expected_baseline_prepared_config_digest,
                expected_baseline_config_digest=args.expected_baseline_config_digest,
                expected_baseline_seal_digest=args.expected_baseline_seal_digest,
                expected_baseline_bind_digest=args.expected_baseline_bind_digest,
                baseline_prepared_config_path=Path(args.baseline_prepared_config),
                expected_handoff_digest=args.expected_handoff_digest,
                expected_lockfile_digest=args.expected_lockfile_digest,
                config_out=Path(args.config_out),
                development_authorized=True,
            )
            summary = payload["summary"]
            print(f"status={summary['status']}")
            print(f"config_digest={summary['config_digest']}")
            print("retain_config_digest_outside_output_tree=true")
            print("assessment_called=false")
            return 0
        if args.command == "stage":
            payload = stage_development(
                root=root,
                expected_run_id=args.expected_run_id,
                source_kind=args.source,
                config_path=Path(args.config),
                expected_config_digest=args.expected_config_digest,
                baseline_run_dir=Path(args.baseline_run_dir),
                expected_baseline_prepared_config_digest=args.expected_baseline_prepared_config_digest,
                expected_baseline_config_digest=args.expected_baseline_config_digest,
                expected_baseline_seal_digest=args.expected_baseline_seal_digest,
                expected_baseline_bind_digest=args.expected_baseline_bind_digest,
                baseline_prepared_config_path=Path(args.baseline_prepared_config),
                expected_handoff_digest=args.expected_handoff_digest,
                expected_lockfile_digest=args.expected_lockfile_digest,
                out_dir=Path(args.output_dir),
                development_authorized=True,
            )
            summary = payload["summary"]
            print(f"status={summary['status']}")
            print(f"config_digest={summary['config_digest']}")
            print(f"seal_digest={summary['seal_digest']}")
            print(f"stage_bind_digest={summary['stage_bind_digest']}")
            print("retain_seal_digest_outside_output_tree=true")
            print(f"assessment_called={summary['assessment_called']}")
            print(f"n_logical_maintenance_rows={summary['n_logical_maintenance_rows']}")
            return 0
        if args.command == "verify":
            payload = verify_development(
                root=root,
                expected_run_id=args.expected_run_id,
                source_kind=args.source,
                delayed_config_path=Path(args.config),
                expected_delayed_config_digest=args.expected_config_digest,
                delayed_run_dir=Path(args.delayed_run_dir),
                expected_delayed_seal_digest=args.expected_delayed_seal_digest,
                expected_delayed_bind_digest=args.expected_delayed_bind_digest,
                baseline_run_dir=Path(args.baseline_run_dir),
                expected_baseline_prepared_config_digest=args.expected_baseline_prepared_config_digest,
                expected_baseline_config_digest=args.expected_baseline_config_digest,
                expected_baseline_seal_digest=args.expected_baseline_seal_digest,
                expected_baseline_bind_digest=args.expected_baseline_bind_digest,
                baseline_prepared_config_path=Path(args.baseline_prepared_config),
                expected_handoff_digest=args.expected_handoff_digest,
                expected_lockfile_digest=args.expected_lockfile_digest,
                development_authorized=True,
                verify_out=None if args.verify_out is None else Path(args.verify_out),
            )
            summary = payload["summary"]
            print(f"status={summary['status']}")
            print(f"delayed_seal_digest={summary['delayed_seal_digest']}")
            print(f"assessment_called={summary['assessment_called']}")
            return 0
    except (DelayRunnerError, DelayRunnerStop, DelaySealError, DelaySealIntegrityError, AccessError) as exc:
        print(f"m36_error={exc}")
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
