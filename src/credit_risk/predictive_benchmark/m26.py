"""M2.6 corrected-benchmark entry point.

Staging and assessment are separate commands. Staging never opens outcomes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from credit_risk.predictive_benchmark.m25_benchmark import BenchmarkError, BenchmarkIntegrityError
from credit_risk.predictive_benchmark.m26_benchmark import run_m26_assess, run_m26_stage
from credit_risk.predictive_benchmark.m26_manifest import (
    PARENT_MANIFEST_DIGEST,
    PARENT_MANIFEST_RELATIVE,
    ManifestError,
    ManifestIntegrityError,
    freeze_corrected_manifest,
    load_corrected_manifest,
)
from credit_risk.predictive_benchmark.m25_manifest import load_frozen_manifest


def _root(value: str) -> Path:
    return Path(value).resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="credit-risk-m26")
    parser.add_argument("--root", default=".")
    sub = parser.add_subparsers(dest="command", required=True)

    freeze = sub.add_parser("freeze-manifest")
    freeze.add_argument("--expected-run-id", required=True)
    freeze.add_argument("--parent-manifest", default=PARENT_MANIFEST_RELATIVE)
    freeze.add_argument("--expected-parent-digest", default=PARENT_MANIFEST_DIGEST)

    validate = sub.add_parser("validate-manifest")
    validate.add_argument("--manifest", required=True)
    validate.add_argument("--expected-manifest-digest", required=True)
    validate.add_argument("--parent-manifest", default=PARENT_MANIFEST_RELATIVE)
    validate.add_argument("--expected-parent-digest", default=PARENT_MANIFEST_DIGEST)

    stage = sub.add_parser("stage")
    stage.add_argument("--manifest", required=True)
    stage.add_argument("--expected-manifest-digest", required=True)
    stage.add_argument("--expected-run-id", required=True)
    stage.add_argument("--resume", default=None)

    assess = sub.add_parser("assess")
    assess.add_argument("--run-dir", required=True)
    assess.add_argument("--manifest", required=True)
    assess.add_argument("--expected-manifest-digest", required=True)
    assess.add_argument("--expected-run-id", required=True)
    assess.add_argument("--expected-seal-digest", required=True)
    assess.add_argument("--resume", action="store_true")

    args = parser.parse_args(argv)
    root = _root(args.root)
    try:
        if args.command == "freeze-manifest":
            parent_path = Path(args.parent_manifest)
            if not parent_path.is_absolute():
                parent_path = (root / parent_path).resolve()
            payload = freeze_corrected_manifest(
                root,
                expected_run_id=args.expected_run_id,
                parent_manifest_path=parent_path,
                expected_parent_digest=args.expected_parent_digest,
            )
            print(f"wrote {payload.get('output_dir')}")
            print(f"status={payload['status']}")
            print(f"manifest_version={payload['manifest_version']}")
            print(f"content_digest={payload['content_digest']}")
            print(f"parent_manifest_digest={payload['parent_manifest_digest']}")
            return 0
        if args.command == "validate-manifest":
            manifest_path = Path(args.manifest)
            if not manifest_path.is_absolute():
                manifest_path = (root / manifest_path).resolve()
            parent_path = Path(args.parent_manifest)
            if not parent_path.is_absolute():
                parent_path = (root / parent_path).resolve()
            parent = load_frozen_manifest(parent_path, expected_digest=args.expected_parent_digest)
            payload = load_corrected_manifest(
                manifest_path,
                expected_digest=args.expected_manifest_digest,
                parent=parent,
                root=root,
            )
            print(f"manifest_version={payload['manifest_version']}")
            print(f"content_digest={payload['content_digest']}")
            print("manifest_ok=true")
            return 0
        if args.command == "stage":
            manifest_path = Path(args.manifest)
            if not manifest_path.is_absolute():
                manifest_path = (root / manifest_path).resolve()
            resume = None if args.resume is None else Path(args.resume)
            payload = run_m26_stage(
                root,
                manifest_path=manifest_path,
                expected_digest=args.expected_manifest_digest,
                expected_run_id=args.expected_run_id,
                resume_dir=resume,
            )
            print(f"status={payload.get('status')}")
            print(f"output_dir={payload.get('output_dir')}")
            print(f"manifest_digest={payload.get('manifest_digest')}")
            print(f"seal_digest={payload.get('seal_digest')}")
            print("retain_seal_digest_outside_output_dir=true")
            return 0 if payload.get("ok") else 1
        if args.command == "assess":
            manifest_path = Path(args.manifest)
            if not manifest_path.is_absolute():
                manifest_path = (root / manifest_path).resolve()
            payload = run_m26_assess(
                root,
                run_dir=Path(args.run_dir),
                manifest_path=manifest_path,
                expected_digest=args.expected_manifest_digest,
                expected_run_id=args.expected_run_id,
                expected_seal_digest=args.expected_seal_digest,
                resume=bool(args.resume),
            )
            print(f"status={payload.get('status')}")
            print(f"output_dir={payload.get('output_dir')}")
            print(f"seal_digest={payload.get('seal_digest')}")
            print(f"ranking_digest={payload.get('ranking_digest')}")
            return 0 if payload.get("ok") else 1
    except (BenchmarkError, BenchmarkIntegrityError, ManifestError, ManifestIntegrityError) as exc:
        print(f"m26_error={exc}")
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
