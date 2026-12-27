"""Command-line entry point for M0.1, M0.2, M0.3, M1.1, M1.2, M1.3, M1.4 and M2.5."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from credit_risk.core.access import (
    INDEX_VERSION,
    MANIFEST_VERSION,
    freeze_access_config,
)
from credit_risk.core.boundary import run_boundary_checks
from credit_risk.core.inventory import build_manifest, sha256_file, structural_field_counts, write_json
from credit_risk.core.isolation import ArchiveGate
from credit_risk.core.months import Month
from credit_risk.core.reader import (
    analytical_summary,
    build_views,
    scan_coverage_periods,
    validate_views,
    write_csv_gz,
)
from credit_risk.core.schema import ENTRY_INDEX_FIELDS, POPULATION_VIEW_FIELDS


def _root(value: str) -> Path:
    return Path(value).resolve()


def cmd_inventory(root: Path) -> int:
    gate = ArchiveGate(allow_development_reads=False)
    manifest = build_manifest(root, gate)
    out = root / "artifacts/m0_1/manifest.json"
    write_json(out, manifest)
    print(f"wrote {out.relative_to(root)}")
    print(f"sample_archives={len(manifest['samples']['archives'])}")
    print(f"missing_years={manifest['samples']['missing_years']}")
    print(f"reserved_metadata_only={manifest['samples']['reserved_years_metadata_only']}")
    return 0


def cmd_freeze_config(root: Path, coverage_end: str | None, coverage_basis: str) -> int:
    coverage_month = None
    if coverage_end:
        year, month = coverage_end.split("-")
        coverage_month = Month(int(year), int(month))
    config = freeze_access_config(coverage_end=coverage_month, coverage_basis=coverage_basis)
    payload = config.to_dict()
    payload["frozen_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = root / "artifacts/m0_1/access_config.json"
    write_json(out, payload)
    print(f"wrote {out.relative_to(root)}")
    print(f"latest_allowed_decision={payload['latest_allowed_decision']}")
    print(f"extraction_allowance_months={payload['extraction_allowance_months']}")
    return 0


def cmd_schema_check(root: Path) -> int:
    gate = ArchiveGate(allow_development_reads=True)
    years = list(range(1999, 2019))
    summary = structural_field_counts(root / "data/raw/freddie_mac/sample", gate, years)
    if gate.reserved_members_opened():
        raise SystemExit("isolation failure: reserved members opened")
    out = root / "artifacts/m0_1/schema_field_counts.json"
    write_json(out, summary)
    print(f"wrote {out.relative_to(root)}")
    print(f"compatible={summary['compatible']}")
    print(f"opened_development_members={len(gate.opened_members)}")
    return 0 if summary["compatible"] else 1


def _load_config(root: Path):
    from credit_risk.core.access import AccessConfig

    payload = json.loads((root / "artifacts/m0_1/access_config.json").read_text())
    return AccessConfig(
        config_version=payload["config_version"],
        index_version=payload["index_version"],
        entry_rule=payload["entry_rule"],
        horizon_months=payload["horizon_months"],
        pretest_information_cutoff=payload["pretest_information_cutoff"],
        extraction_allowance_months=payload["extraction_allowance_months"],
        extraction_allowance_role=payload["extraction_allowance_role"],
        performance_coverage_end=payload["performance_coverage_end"],
        performance_coverage_basis=payload["performance_coverage_basis"],
        latest_allowed_decision=payload["latest_allowed_decision"],
        followup_start_offset=payload["followup_start_offset"],
        followup_end_offset=payload["followup_end_offset"],
        development_archive_years=tuple(payload["development_archive_years"]),
        reserved_archive_years=tuple(payload["reserved_archive_years"]),
        notes=tuple(payload["notes"]),
    )


def cmd_coverage(root: Path) -> int:
    gate = ArchiveGate(allow_development_reads=True)
    years = list(range(1999, 2019))
    min_period, max_period, exceptions = scan_coverage_periods(
        root / "data/raw/freddie_mac/sample", gate, years
    )
    if gate.reserved_members_opened():
        raise SystemExit("isolation failure: reserved members opened")
    payload = {
        "min_period": min_period,
        "max_period": max_period,
        "exceptions": exceptions,
        "basis": "development_archive_period_scan_keys_and_periods_only",
        "reserved_archives_opened": False,
    }
    out = root / "artifacts/m0_1/development_coverage_scan.json"
    write_json(out, payload)
    print(f"wrote {out.relative_to(root)}")
    print(f"min_period={min_period}")
    print(f"max_period={max_period}")
    return 0


def _disk_usage(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def cmd_boundary_checks(root: Path) -> int:
    report = run_boundary_checks(root / "artifacts/m0_1/_boundary_work")
    write_json(root / "artifacts/m0_1/boundary_checks.json", report)
    print(f"all_passed={report['all_passed']}")
    print(f"n_passed={report['n_passed']}/{report['n_checks']}")
    return 0 if report["all_passed"] else 1


def cmd_build(root: Path, years: list[int] | None, label: str) -> int:
    config_path = root / "artifacts/m0_1/access_config.json"
    checks_path = root / "artifacts/m0_1/boundary_checks.json"
    if not config_path.exists():
        raise SystemExit("access configuration is missing")
    if not checks_path.exists():
        raise SystemExit("boundary checks have not been recorded")
    checks = json.loads(checks_path.read_text())
    if not checks.get("all_passed"):
        raise SystemExit("boundary checks did not pass")
    config = _load_config(root)
    if not config.latest_allowed_decision or not config.performance_coverage_end:
        raise SystemExit("coverage and latest decision must be frozen before the extract")

    selected_years = years or list(config.development_archive_years)
    if any(year >= 2019 for year in selected_years):
        raise SystemExit("refusing to read reserved vintages")

    gate = ArchiveGate(allow_development_reads=True)
    started = time.perf_counter()
    staging_preview = root / "data/interim/m0" / f"_staging_preview_{label}"
    result = build_views(
        root / "data/raw/freddie_mac/sample",
        gate,
        config,
        selected_years,
        followup_path=staging_preview / "followup_view.csv.gz",
    )
    elapsed = time.perf_counter() - started
    if gate.reserved_members_opened():
        raise SystemExit("isolation failure: reserved members opened")
    validation = validate_views(result, config)
    summary = analytical_summary(result)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{label}"
    staging = root / "data/interim/m0" / f"_staging_{run_id}"
    accepted = root / "data/interim/m0" / "accepted"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    write_csv_gz(staging / "entry_index.csv.gz", ENTRY_INDEX_FIELDS, result.index_rows)
    write_csv_gz(staging / "population_view.csv.gz", POPULATION_VIEW_FIELDS, result.population_rows)
    streamed = staging_preview / "followup_view.csv.gz"
    streamed.replace(staging / "followup_view.csv.gz")
    if staging_preview.exists():
        shutil.rmtree(staging_preview, ignore_errors=True)
    write_csv_gz(
        staging / "followup_coverage.csv.gz",
        ("index_version", "loan_identifier", "entry_month", "n_followup_rows"),
        result.coverage_rows,
    )
    run_manifest = {
        "run_id": run_id,
        "label": label,
        "index_version": INDEX_VERSION,
        "manifest_version": MANIFEST_VERSION,
        "config_version": config.config_version,
        "years_read": selected_years,
        "elapsed_seconds": round(elapsed, 3),
        "validation": validation,
        "summary": summary,
        "opened_members": [
            {"year": year, "member": member} for year, member in result.opened_members
        ],
        "coverage_min_period": result.coverage_min_period,
        "coverage_max_period": result.coverage_max_period,
        "output_bytes": _disk_usage(staging),
    }
    write_json(staging / "run_manifest.json", run_manifest)

    artifact_dir = root / "artifacts/m0_1"
    write_json(artifact_dir / f"{label}_summary.json", {"validation": validation, "summary": summary, "elapsed_seconds": round(elapsed, 3), "output_bytes": run_manifest["output_bytes"], "years_read": selected_years})

    if not validation["ok"]:
        print("validation_failed")
        print("staging_kept_for_inspection")
        return 1

    if label == "smoke":
        smoke_dir = root / "data/interim/m0" / "smoke"
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir)
        staging.rename(smoke_dir)
    elif label == "full":
        if accepted.exists():
            backup = root / "data/interim/m0" / f"_previous_{run_id}"
            accepted.rename(backup)
        staging.rename(accepted)
        pointer = {
            "accepted_path": "data/interim/m0/accepted",
            "run_id": run_id,
            "index_version": INDEX_VERSION,
            "files": {
                name: sha256_file(accepted / name)
                for name in (
                    "entry_index.csv.gz",
                    "population_view.csv.gz",
                    "followup_view.csv.gz",
                    "followup_coverage.csv.gz",
                    "run_manifest.json",
                )
            },
        }
        write_json(root / "data/interim/m0/CURRENT.json", pointer)
        write_json(artifact_dir / "accepted_pointer.json", pointer)
    print(f"label={label}")
    print(f"elapsed_seconds={round(elapsed, 3)}")
    print(f"n_index={summary['n_index']}")
    print(f"n_followup={summary['n_followup']}")
    print(f"validation_ok={validation['ok']}")
    print(f"output_bytes={run_manifest['output_bytes']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="credit-risk")
    sub = parser.add_subparsers(dest="command", required=True)

    m01 = sub.add_parser("m01")
    m01_sub = m01.add_subparsers(dest="m01_command", required=True)

    inv = m01_sub.add_parser("inventory")
    inv.add_argument("--root", default=".")

    freeze = m01_sub.add_parser("freeze-config")
    freeze.add_argument("--root", default=".")
    freeze.add_argument("--coverage-end", default=None)
    freeze.add_argument("--coverage-basis", default="unset")

    schema = m01_sub.add_parser("schema-check")
    schema.add_argument("--root", default=".")

    cov = m01_sub.add_parser("coverage-scan")
    cov.add_argument("--root", default=".")

    bound = m01_sub.add_parser("boundary-checks")
    bound.add_argument("--root", default=".")

    build = m01_sub.add_parser("build")
    build.add_argument("--root", default=".")
    build.add_argument("--years", default=None, help="Comma-separated development years")
    build.add_argument("--label", default="full")

    m02 = sub.add_parser("m02")
    m02_sub = m02.add_subparsers(dest="m02_command", required=True)
    for name in ("preflight", "population", "follow-up", "integrate"):
        cmd = m02_sub.add_parser(name)
        cmd.add_argument("--root", default=".")
        cmd.add_argument(
            "--expected-run-id",
            default=None,
            help=(
                "Independently expected accepted full-run identifier. "
                "Defaults to the historical run 20261224T165250Z_full."
            ),
        )

    m03 = sub.add_parser("m03")
    m03_sub = m03.add_subparsers(dest="m03_command", required=True)
    for name in ("preflight", "audit"):
        cmd = m03_sub.add_parser(name)
        cmd.add_argument("--root", default=".")
        cmd.add_argument(
            "--expected-run-id",
            default=None,
            help=(
                "Independently expected accepted full-run identifier. "
                "Defaults to the historical run 20261224T165250Z_full."
            ),
        )

    m11 = sub.add_parser("m11")
    m11_sub = m11.add_subparsers(dest="m11_command", required=True)
    for name in ("preflight", "build"):
        cmd = m11_sub.add_parser(name)
        cmd.add_argument("--root", default=".")
        cmd.add_argument(
            "--expected-run-id",
            default=None,
            help=(
                "Independently expected accepted full-run identifier. "
                "Defaults to the historical run 20261224T165250Z_full."
            ),
        )

    m12 = sub.add_parser("m12")
    m12_sub = m12.add_subparsers(dest="m12_command", required=True)
    for name in ("preflight", "build"):
        cmd = m12_sub.add_parser(name)
        cmd.add_argument("--root", default=".")
        cmd.add_argument(
            "--expected-run-id",
            default=None,
            help=(
                "Independently expected accepted full-run identifier. "
                "Defaults to the historical run 20261224T165250Z_full."
            ),
        )

    m13 = sub.add_parser("m13")
    m13_sub = m13.add_subparsers(dest="m13_command", required=True)
    for name in ("preflight", "smoke"):
        cmd = m13_sub.add_parser(name)
        cmd.add_argument("--root", default=".")
        cmd.add_argument(
            "--expected-run-id",
            default=None,
            help=(
                "Independently expected accepted full-run identifier. "
                "Defaults to the historical run 20261224T165250Z_full."
            ),
        )

    m14 = sub.add_parser("m14")
    m14_sub = m14.add_subparsers(dest="m14_command", required=True)
    for name in ("preflight", "reconcile"):
        cmd = m14_sub.add_parser(name)
        cmd.add_argument("--root", default=".")
        cmd.add_argument(
            "--expected-run-id",
            default=None,
            help=(
                "Independently expected accepted full-run identifier. "
                "Defaults to the historical run 20261224T165250Z_full."
            ),
        )

    m25 = sub.add_parser("m25")
    m25_sub = m25.add_subparsers(dest="m25_command", required=True)
    preflight_m25 = m25_sub.add_parser("preflight")
    preflight_m25.add_argument("--root", default=".")
    preflight_m25.add_argument(
        "--expected-run-id",
        required=True,
        help="Independently expected accepted full-run identifier. Required for M2.5.",
    )
    pilot_m25 = m25_sub.add_parser("pilot")
    pilot_m25.add_argument("--root", default=".")
    pilot_m25.add_argument(
        "--expected-run-id",
        required=True,
        help="Independently expected accepted full-run identifier. Required for M2.5.",
    )
    freeze_m25 = m25_sub.add_parser("freeze-manifest")
    freeze_m25.add_argument("--root", default=".")
    freeze_m25.add_argument(
        "--expected-run-id",
        required=True,
        help="Independently expected accepted full-run identifier. Required for M2.5.",
    )
    validate_m25 = m25_sub.add_parser("validate-manifest")
    validate_m25.add_argument("--root", default=".")
    validate_m25.add_argument(
        "--manifest",
        required=True,
        help="Path to the frozen machine-readable manifest.",
    )
    validate_m25.add_argument(
        "--expected-manifest-digest",
        required=True,
        help="Independently supplied expected content digest. Required for later execution.",
    )

    args = parser.parse_args(argv)
    root = _root(args.root)
    if args.command == "m01":
        if args.m01_command == "inventory":
            return cmd_inventory(root)
        if args.m01_command == "freeze-config":
            return cmd_freeze_config(root, args.coverage_end, args.coverage_basis)
        if args.m01_command == "schema-check":
            return cmd_schema_check(root)
        if args.m01_command == "coverage-scan":
            return cmd_coverage(root)
        if args.m01_command == "boundary-checks":
            return cmd_boundary_checks(root)
        if args.m01_command == "build":
            years = None
            if args.years:
                years = [int(item) for item in args.years.split(",")]
            return cmd_build(root, years, args.label)
        return 2
    if args.command == "m02":
        return cmd_m02(root, args.m02_command, args.expected_run_id)
    if args.command == "m03":
        return cmd_m03(root, args.m03_command, args.expected_run_id)
    if args.command == "m11":
        return cmd_m11(root, args.m11_command, args.expected_run_id)
    if args.command == "m12":
        return cmd_m12(root, args.m12_command, args.expected_run_id)
    if args.command == "m13":
        return cmd_m13(root, args.m13_command, args.expected_run_id)
    if args.command == "m14":
        return cmd_m14(root, args.m14_command, args.expected_run_id)
    if args.command == "m25":
        return cmd_m25(root, args)
    return 2


def cmd_m02(root: Path, command: str, expected_run_id: str | None = None) -> int:
    from credit_risk.feasibility.m02_io import M02IOError, write_json
    from credit_risk.feasibility.m02_preflight import run_preflight

    try:
        if command == "preflight":
            report = run_preflight(root, expected_run_id=expected_run_id)
            run_id = (report.get("pinned") or {}).get("run_id") or "unpinned"
            out = root / "artifacts/m0_2" / run_id / "preflight.json"
            write_json(out, report)
            print(f"wrote {out.relative_to(root)}")
            print(f"preflight_ok={report['ok']}")
            failed = [item["id"] for item in report["checks"] if not item["passed"]]
            if failed:
                print("failed_checks=" + ",".join(failed))
            return 0 if report["ok"] else 1
        from credit_risk.feasibility.m02_run import run_followup_audit, run_integration, run_population_audit

        if command == "population":
            payload = run_population_audit(root, expected_run_id=expected_run_id)
            print(f"n_evidence={payload['n_evidence']}")
            print(f"elapsed_seconds={payload['elapsed_seconds']}")
            return 0
        if command == "follow-up":
            payload = run_followup_audit(root, expected_run_id=expected_run_id)
            print(f"n_evidence={payload['n_evidence']}")
            print(f"elapsed_seconds={payload['elapsed_seconds']}")
            return 0
        if command == "integrate":
            payload = run_integration(root, expected_run_id=expected_run_id)
            print(f"n_integrated={payload['summary']['n_integrated']}")
            print(f"elapsed_seconds={payload['elapsed_seconds']}")
            return 0
    except M02IOError as exc:
        print(f"m02_error={exc}")
        return 1
    return 2


def cmd_m03(root: Path, command: str, expected_run_id: str | None = None) -> int:
    from credit_risk.feasibility.m02_io import M02IOError, write_json
    from credit_risk.feasibility.m03_audit import M03AuditError
    from credit_risk.feasibility.m03_run import output_root, run_m03_audit, run_m03_preflight

    try:
        if command == "preflight":
            report = run_m03_preflight(root, expected_run_id=expected_run_id)
            run_id = (report.get("pinned") or {}).get("run_id") or "unpinned"
            out = output_root(root, run_id) / "preflight.json"
            write_json(out, report)
            print(f"wrote {out.relative_to(root)}")
            print(f"preflight_ok={report['ok']}")
            failed = [item["id"] for item in report["checks"] if not item["passed"]]
            if failed:
                print("failed_checks=" + ",".join(failed))
            return 0 if report["ok"] else 1
        if command == "audit":
            payload = run_m03_audit(root, expected_run_id=expected_run_id)
            summary = payload["summary"]
            print(f"n_index={summary['n_index']}")
            print(f"n_eligible={summary['n_eligible']}")
            print(f"n_excluded={summary['n_excluded']}")
            print(f"n_pending={summary['n_pending']}")
            print(f"elapsed_seconds={payload['elapsed_seconds']}")
            return 0
    except (M02IOError, M03AuditError) as exc:
        print(f"m03_error={exc}")
        return 1
    return 2


def cmd_m11(root: Path, command: str, expected_run_id: str | None = None) -> int:
    from credit_risk.feasibility.m02_io import M02IOError, write_json
    from credit_risk.analytical_dataset.m1_run import M1RunError, artifact_root, run_m11_build, run_m11_preflight

    try:
        if command == "preflight":
            report = run_m11_preflight(root, expected_run_id=expected_run_id)
            run_id = (report.get("pinned") or {}).get("run_id") or "unpinned"
            out = artifact_root(root, run_id) / "preflight.json"
            write_json(out, report)
            print(f"wrote {out.relative_to(root)}")
            print(f"preflight_ok={report['ok']}")
            failed = [item["id"] for item in report["checks"] if not item["passed"]]
            if failed:
                print("failed_checks=" + ",".join(failed))
            return 0 if report["ok"] else 1
        if command == "build":
            payload = run_m11_build(root, expected_run_id=expected_run_id)
            summary = payload["summary"]
            print(f"n_index={summary['n_index']}")
            print(f"n_eligible={summary['n_eligible']}")
            print(f"n_excluded={summary['n_excluded']}")
            print(f"n_pending={summary['n_pending']}")
            print(f"eligible_upb={summary['eligible_upb']}")
            print(f"n_age_le_6={summary['n_age_le_6']}")
            print(f"elapsed_seconds={payload['elapsed_seconds']}")
            return 0
    except (M02IOError, M1RunError) as exc:
        print(f"m11_error={exc}")
        return 1
    return 2


def cmd_m12(root: Path, command: str, expected_run_id: str | None = None) -> int:
    from credit_risk.feasibility.m02_io import M02IOError, write_json
    from credit_risk.analytical_dataset.m12_run import M12RunError, artifact_root, run_m12_build, run_m12_preflight

    try:
        if command == "preflight":
            report = run_m12_preflight(root, expected_run_id=expected_run_id)
            run_id = (report.get("pinned") or {}).get("run_id") or "unpinned"
            out = artifact_root(root, run_id) / "preflight.json"
            write_json(out, report)
            print(f"wrote {out.relative_to(root)}")
            print(f"preflight_ok={report['ok']}")
            failed = [item["id"] for item in report["checks"] if not item["passed"]]
            if failed:
                print("failed_checks=" + ",".join(failed))
            return 0 if report["ok"] else 1
        if command == "build":
            payload = run_m12_build(root, expected_run_id=expected_run_id)
            summary = payload["summary"]
            observed = summary["observed"]
            print(f"n_outcomes={summary['n_outcomes']}")
            print(f"n_eligible_candidates={summary['n_eligible_candidates']}")
            print(f"n_ineligible_skipped={summary['n_ineligible_skipped']}")
            print(f"n_missing_eligible_histories={summary['n_missing_eligible_histories']}")
            print(f"E={observed['E']}")
            print(f"N={observed['N']}")
            print(f"U={observed['U']}")
            print(f"eligible_upb={observed['eligible_upb']}")
            print(f"elapsed_seconds={payload['elapsed_seconds']}")
            return 0
    except (M02IOError, M12RunError) as exc:
        print(f"m12_error={exc}")
        return 1
    return 2


def cmd_m13(root: Path, command: str, expected_run_id: str | None = None) -> int:
    from credit_risk.feasibility.m02_io import M02IOError, write_json
    from credit_risk.analytical_dataset.m13_run import M13RunError, artifact_root, run_m13_preflight, run_m13_smoke

    try:
        if command == "preflight":
            report = run_m13_preflight(root, expected_run_id=expected_run_id)
            run_id = (report.get("pinned") or {}).get("run_id") or "unpinned"
            out = artifact_root(root, run_id) / "preflight.json"
            write_json(out, report)
            print(f"wrote {out.relative_to(root)}")
            print(f"preflight_ok={report['ok']}")
            failed = [item["id"] for item in report["checks"] if not item["passed"]]
            if failed:
                print("failed_checks=" + ",".join(failed))
            return 0 if report["ok"] else 1
        if command == "smoke":
            payload = run_m13_smoke(root, expected_run_id=expected_run_id)
            first = payload["first_update"]
            last = payload["last_update"]
            overlap = payload["overlap"]
            print(f"run_id={payload['run_id']}")
            print(f"first_update={first['update_year']}")
            print(f"first_train={first['train_start']}..{first['train_end']}")
            print(f"first_cal={first['cal_start']}..{first['cal_end']}")
            print(f"first_training_n={first['training']['n_keys']}")
            print(f"first_calibration_n={first['calibration']['n_keys']}")
            print(f"first_scoring_n={first['scoring_2008_01']['n_keys']}")
            print(f"last_update={last['update_year']}")
            print(f"last_train={last['train_start']}..{last['train_end']}")
            print(f"last_cal={last['cal_start']}..{last['cal_end']}")
            print(f"last_training_n={last['training']['n_keys']}")
            print(f"last_calibration_n={last['calibration']['n_keys']}")
            print(f"last_scoring_2018_01_n={last['scoring_2018_01']['n_keys']}")
            print(f"last_scoring_2018_09_n={last['scoring_2018_09']['n_keys']}")
            print(f"overlap_month={overlap['scoring_month']}")
            print(f"overlap_keys_match={overlap['keys_match']}")
            print(f"overlap_n={overlap['n_keys_launch_2013']}")
            print(f"elapsed_seconds={payload['elapsed_seconds']}")
            return 0
    except (M02IOError, M13RunError) as exc:
        print(f"m13_error={exc}")
        return 1
    return 2


def cmd_m14(root: Path, command: str, expected_run_id: str | None = None) -> int:
    from credit_risk.feasibility.m02_io import M02IOError, write_json
    from credit_risk.analytical_dataset.m14_run import M14RunError, artifact_root, run_m14_preflight, run_m14_reconcile

    try:
        if command == "preflight":
            report = run_m14_preflight(root, expected_run_id=expected_run_id)
            run_id = (report.get("pinned") or {}).get("run_id") or "unpinned"
            out = artifact_root(root, run_id) / "preflight.json"
            write_json(out, report)
            print(f"wrote {out.relative_to(root)}")
            print(f"preflight_ok={report['ok']}")
            failed = [item["id"] for item in report["checks"] if not item["passed"]]
            if failed:
                print("failed_checks=" + ",".join(failed))
            return 0 if report["ok"] else 1
        if command == "reconcile":
            payload = run_m14_reconcile(root, expected_run_id=expected_run_id)
            print(f"run_id={payload['run_id']}")
            print(f"reconciliation_ok={payload['ok']}")
            print(f"eligible={payload['overall']['D']}")
            print(f"E={payload['overall']['E']}")
            print(f"N={payload['overall']['N']}")
            print(f"U={payload['overall']['U']}")
            print(f"window_failures={payload['window_failures']}")
            print(f"scoring_failures={payload['scoring']['failures']}")
            print(f"elapsed_seconds={payload['elapsed_seconds']}")
            return 0
    except (M02IOError, M14RunError) as exc:
        print(f"m14_error={exc}")
        return 1
    return 2


def cmd_m25(root: Path, args: argparse.Namespace) -> int:
    from credit_risk.predictive_benchmark.m25_preflight import PreflightError, persist_preflight, run_m25_preflight
    from credit_risk.predictive_benchmark.m25_pilot import PilotError, run_m25_pilot
    from credit_risk.predictive_benchmark.m25_manifest import ManifestError, freeze_manifest, load_frozen_manifest

    command = args.m25_command
    expected_run_id = getattr(args, "expected_run_id", None)
    try:
        if command == "freeze-manifest":
            payload = freeze_manifest(root, expected_run_id=expected_run_id)
            print(f"wrote {payload.get('output_dir')}")
            print(f"status={payload['status']}")
            print(f"manifest_version={payload['manifest_version']}")
            print(f"content_digest={payload['content_digest']}")
            print(f"n_base_recipes={payload['n_base_recipes']}")
            print(f"n_scheduled_fits={payload['n_scheduled_fits']}")
            return 0
        if command == "validate-manifest":
            manifest_path = Path(args.manifest)
            if not manifest_path.is_absolute():
                manifest_path = (root / manifest_path).resolve()
            payload = load_frozen_manifest(
                manifest_path,
                expected_digest=args.expected_manifest_digest,
            )
            print(f"manifest_version={payload['manifest_version']}")
            print(f"content_digest={payload['content_digest']}")
            print("manifest_ok=true")
            return 0
        if command == "pilot":
            payload = run_m25_pilot(root, expected_run_id=expected_run_id)
            print(f"wrote {payload.get('output_dir')}")
            print(f"status={payload['status']}")
            if payload.get("cause"):
                print(f"cause={payload['cause']}")
            identity = payload.get("identity") or {}
            if identity:
                print(f"run_id={identity.get('run_id')}")
            print(f"n_base_fits={payload.get('n_base_fits')}")
            print(f"n_logical_predictions={payload.get('n_logical_predictions')}")
            print(f"elapsed_seconds={payload.get('elapsed_seconds')}")
            return 0 if payload.get("ok") else 1
        if command == "preflight":
            payload = run_m25_preflight(root, expected_run_id=expected_run_id)
            out_dir = persist_preflight(root, payload)
            print(f"wrote {out_dir.relative_to(root)}")
            print(f"status={payload['status']}")
            if payload.get("cause"):
                print(f"cause={payload['cause']}")
            identity = payload.get("identity") or {}
            if identity:
                print(f"run_id={identity.get('run_id')}")
                print(f"index_version={identity.get('index_version')}")
            scoring = payload.get("scoring") or {}
            if scoring:
                print(f"scoring_unique_keys={scoring.get('n_distinct_eligible_keys')}")
            domain = payload.get("domain") or {}
            if domain:
                print(f"domain_ok={domain.get('ok')}")
            vocab = payload.get("term_vocabulary") or {}
            if vocab:
                print(f"recommended_vocabulary={vocab.get('recommended_vocabulary')}")
            print(f"elapsed_seconds={payload.get('elapsed_seconds')}")
            return 0 if payload.get("ok") else 1
    except (PreflightError, PilotError, ManifestError) as exc:
        print(f"m25_error={exc}")
        return 1
    return 2
