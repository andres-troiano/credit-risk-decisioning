"""Synthetic reproduction checks for accepted-run pinning. No real archives."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_contract import (
    PINNED_INDEX_VERSION,
    PINNED_RUN_ID,
    POPULATION_EVIDENCE_FIELDS,
    FOLLOWUP_EVIDENCE_FIELDS,
)
from credit_risk.feasibility.m02_io import (
    M02IOError,
    pin_accepted_run,
    recheck_pointer,
    write_csv_gz,
    write_json,
)
from credit_risk.feasibility.m02_preflight import run_preflight
from credit_risk.feasibility.m03_audit import assemble_loan_rows, summarize_audit
from credit_risk.feasibility.m03_run import run_m03_preflight
from credit_risk.core.schema import ENTRY_INDEX_FIELDS, FOLLOWUP_VIEW_FIELDS, POPULATION_VIEW_FIELDS

HISTORICAL = PINNED_RUN_ID
ALT_RUN = "20261224T180000Z_full"
INDEX = PINNED_INDEX_VERSION


def _write_access_config(root: Path, **overrides) -> None:
    payload = {
        "pretest_information_cutoff": "2020-12",
        "extraction_allowance_months": 3,
        "horizon_months": 24,
        "latest_allowed_decision": "2018-09",
        "followup_start_offset": 1,
        "followup_end_offset": 24,
    }
    payload.update(overrides)
    write_json(root / "artifacts/m0_1/access_config.json", payload)


def _index_row(loan_id: str, month: str = "2015-06", index_version: str = INDEX) -> dict[str, str]:
    return {
        "index_version": index_version,
        "loan_identifier": loan_id,
        "entry_month": month,
        "source_vintage": month[:4],
        "n_performance_rows": "2",
        "n_entry_month_rows": "1",
        "conflicting_first_records": "false",
        "duplicate_first_month_rows": "false",
        "cross_file_duplicate": "false",
        "origination_linked": "true",
    }


def _population_row(loan_id: str, month: str = "2015-06", index_version: str = INDEX, **overrides) -> dict[str, str]:
    row = {
        "index_version": index_version,
        "loan_identifier": loan_id,
        "classic_fico": "720",
        "vantagescore_4_0": "9999",
        "first_payment_date": "201505",
        "maturity_date": "204505",
        "occupancy_status": "P",
        "original_cltv": "75",
        "original_dti": "35",
        "original_upb": "200000",
        "original_ltv": "80",
        "original_interest_rate": "4.25",
        "loan_purpose": "P",
        "original_loan_term": "360",
        "number_of_borrowers": "1",
        "channel": "R",
        "property_type": "SF",
        "number_of_units": "1",
        "postal_code": "12345",
        "entry_month": month,
        "entry_current_actual_upb": "199000.25",
        "entry_delinquency_status": "00",
        "entry_loan_age": "2",
        "entry_remaining_months_to_legal_maturity": "359",
        "entry_modification_flag": "",
        "entry_zero_balance_code": "",
        "entry_zero_balance_effective_date": "",
        "origination_linked": "true",
        "entry_row_count": "1",
        "conflicting_first_records": "false",
        "duplicate_first_month_rows": "false",
    }
    row.update(overrides)
    return row


def _followup_row(
    loan_id: str, month: str, period: str, offset: int, index_version: str = INDEX
) -> dict[str, str]:
    return {
        "index_version": index_version,
        "loan_identifier": loan_id,
        "entry_month": month,
        "period": period,
        "months_since_entry": str(offset),
        "current_loan_delinquency_status": "00",
        "current_actual_upb": "198000",
        "zero_balance_code": "",
        "zero_balance_effective_date": "",
    }


def write_accepted_run(
    root: Path,
    run_id: str,
    *,
    label: str = "full",
    index_version: str = INDEX,
    entry_month: str = "2015-06",
    followup_period: str = "2015-07",
    latest_followup: str | None = None,
) -> dict:
    accepted = root / "data/interim/m0/accepted"
    accepted.mkdir(parents=True, exist_ok=True)
    loan_id = "SYN1"
    index_rows = [_index_row(loan_id, entry_month, index_version)]
    pop_rows = [_population_row(loan_id, entry_month, index_version)]
    period = latest_followup or followup_period
    follow_rows = [
        _followup_row(loan_id, entry_month, followup_period, 1, index_version),
        _followup_row(
            loan_id,
            entry_month,
            period,
            24 if period != followup_period else 2,
            index_version,
        ),
    ]
    coverage_rows = [
        {
            "index_version": index_version,
            "loan_identifier": loan_id,
            "entry_month": entry_month,
            "n_followup_rows": str(len(follow_rows)),
        }
    ]
    write_csv_gz(accepted / "entry_index.csv.gz", ENTRY_INDEX_FIELDS, index_rows)
    write_csv_gz(accepted / "population_view.csv.gz", POPULATION_VIEW_FIELDS, pop_rows)
    write_csv_gz(accepted / "followup_view.csv.gz", FOLLOWUP_VIEW_FIELDS, follow_rows)
    write_csv_gz(
        accepted / "followup_coverage.csv.gz",
        ("index_version", "loan_identifier", "entry_month", "n_followup_rows"),
        coverage_rows,
    )
    manifest = {
        "run_id": run_id,
        "label": label,
        "index_version": index_version,
        "years_read": [2015],
    }
    write_json(accepted / "run_manifest.json", manifest)
    pointer = {
        "accepted_path": "data/interim/m0/accepted",
        "run_id": run_id,
        "index_version": index_version,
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
    _write_access_config(root)
    return pointer


def _write_m02_summaries(root: Path, run_id: str, index_version: str = INDEX) -> None:
    base = root / "artifacts/m0_2" / run_id
    for name in ("population", "follow_up", "integrated"):
        write_json(
            base / name / "summary.json",
            {"run_id": run_id, "index_version": index_version},
        )
        (base / name / "evidence.csv.gz").parent.mkdir(parents=True, exist_ok=True)
        fields = POPULATION_EVIDENCE_FIELDS if name == "population" else FOLLOWUP_EVIDENCE_FIELDS
        if name == "integrated":
            fields = ("loan_identifier",)
        write_csv_gz(base / name / "evidence.csv.gz", fields, [])


def test_historical_default_pins_current_accepted_run(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, HISTORICAL)
    pinned = pin_accepted_run(tmp_path)
    assert pinned["run_id"] == HISTORICAL
    assert pinned["index_version"] == INDEX
    assert pinned["manifest_label"] == "full"
    pointer = json.loads((tmp_path / "data/interim/m0/CURRENT.json").read_text())
    assert pointer["run_id"] == HISTORICAL


def test_default_accepts_historical_id_when_pointer_matches(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, HISTORICAL)
    pinned = pin_accepted_run(tmp_path)
    assert pinned["run_id"] == HISTORICAL
    assert pinned["expected_run_id"] == HISTORICAL


def test_default_rejects_a_different_accepted_id(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    with pytest.raises(M02IOError, match="unexpected run_id"):
        pin_accepted_run(tmp_path)


def test_explicit_pin_accepts_matching_full_run(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    pinned = pin_accepted_run(tmp_path, ALT_RUN)
    assert pinned["run_id"] == ALT_RUN
    assert pinned["expected_run_id"] == ALT_RUN


def test_explicit_pin_rejects_mismatched_pointer(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    with pytest.raises(M02IOError, match="unexpected run_id"):
        pin_accepted_run(tmp_path, "20261224T190000Z_full")


def test_wrong_index_fails(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN, index_version="m0.1-entry-v1")
    with pytest.raises(M02IOError, match="index_version"):
        pin_accepted_run(tmp_path, ALT_RUN)


def test_changed_content_fails_hash_check(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    path = tmp_path / "data/interim/m0/accepted/entry_index.csv.gz"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(M02IOError, match="hash mismatch"):
        pin_accepted_run(tmp_path, ALT_RUN)


def test_partial_run_fails(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, "20261224T180000Z_smoke", label="smoke")
    with pytest.raises(M02IOError, match="full development run"):
        pin_accepted_run(tmp_path, "20261224T180000Z_smoke")


def test_expanded_cutoff_in_access_config_fails(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    _write_access_config(tmp_path, latest_allowed_decision="2018-12")
    with pytest.raises(M02IOError, match="latest_allowed_decision"):
        pin_accepted_run(tmp_path, ALT_RUN)


def test_pointer_change_during_execution_fails(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    pinned = pin_accepted_run(tmp_path, ALT_RUN)
    pointer_path = tmp_path / "data/interim/m0/CURRENT.json"
    pointer = json.loads(pointer_path.read_text())
    pointer["run_id"] = HISTORICAL
    pointer_path.write_text(json.dumps(pointer))
    with pytest.raises(M02IOError, match="changed after pin"):
        recheck_pointer(tmp_path, pinned)


def test_incorrect_published_totals_fail_preflight(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    report = run_preflight(tmp_path, expected_run_id=ALT_RUN)
    failed = {item["id"] for item in report["checks"] if not item["passed"]}
    assert "pin_run" not in failed
    assert "index_count" in failed
    assert report["ok"] is False


def test_expanded_decision_month_fails_preflight(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN, entry_month="2018-10")
    report = run_preflight(tmp_path, expected_run_id=ALT_RUN)
    failed = {item["id"] for item in report["checks"] if not item["passed"]}
    assert "index_max_month" in failed


def test_expanded_followup_month_fails_preflight(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN, followup_period="2015-07", latest_followup="2020-10")
    report = run_preflight(tmp_path, expected_run_id=ALT_RUN)
    failed = {item["id"] for item in report["checks"] if not item["passed"]}
    assert "followup_latest_month" in failed


def test_stale_m02_evidence_is_not_reused(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    _write_m02_summaries(tmp_path, HISTORICAL)
    report = run_m03_preflight(tmp_path, expected_run_id=ALT_RUN)
    failed = {item["id"] for item in report["checks"] if not item["passed"]}
    assert "m02_evidence_present" in failed or "m02_evidence_identity" in failed
    assert report["ok"] is False


def test_copied_stale_evidence_fails_identity(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    _write_m02_summaries(tmp_path, ALT_RUN)
    stale = tmp_path / "artifacts/m0_2" / ALT_RUN / "population" / "summary.json"
    write_json(stale, {"run_id": HISTORICAL, "index_version": INDEX})
    report = run_m03_preflight(tmp_path, expected_run_id=ALT_RUN)
    failed = {item["id"] for item in report["checks"] if not item["passed"]}
    assert "m02_evidence_identity" in failed


def test_equivalent_inputs_match_across_run_ids() -> None:
    index_rows = [
        {
            "loan_identifier": "SYN1",
            "entry_month": "2015-06",
            "index_version": INDEX,
            "origination_linked": "true",
            "source_vintage": "2015",
        }
    ]
    population = [_population_row("SYN1")]
    followup = [
        {
            "index_version": INDEX,
            "run_id": "run-a",
            "audit_version": "m0.2-audit-v1",
            "loan_identifier": "SYN1",
            "entry_month": "2015-06",
            "provisional_state": "negative",
            "exit_code": "",
            "exit_verified_voluntary": "false",
            "flag_zero_history": "false",
            "flag_same_month_event_and_exit": "false",
            "flag_exit_code_01_unverified": "false",
            "flag_other_exit": "false",
            "flag_missing_months": "false",
            "flag_conflicting_duplicates": "false",
        }
    ]
    rows_a = assemble_loan_rows(
        index_rows=index_rows,
        population_view=population,
        followup_evidence=followup,
        run_id="run-a",
        index_version=INDEX,
    )
    followup_b = [dict(followup[0], run_id="run-b")]
    rows_b = assemble_loan_rows(
        index_rows=index_rows,
        population_view=population,
        followup_evidence=followup_b,
        run_id="run-b",
        index_version=INDEX,
    )
    summary_a = summarize_audit(rows_a)
    summary_b = summarize_audit(rows_b)
    for key in ("n_index", "n_eligible", "n_excluded", "n_pending", "eligible_upb", "index_upb"):
        assert summary_a[key] == summary_b[key]
    assert summary_a["eligible_labels"]["E"] == summary_b["eligible_labels"]["E"]
    assert rows_a[0]["run_id"] != rows_b[0]["run_id"]


def test_expected_run_id_rejects_paths(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, HISTORICAL)
    with pytest.raises(M02IOError, match="must not be a path"):
        pin_accepted_run(tmp_path, "../accepted")


def test_unexpected_accepted_path_fails(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    pointer_path = tmp_path / "data/interim/m0/CURRENT.json"
    pointer = json.loads(pointer_path.read_text())
    pointer["accepted_path"] = "data/interim/m0/other"
    pointer_path.write_text(json.dumps(pointer))
    with pytest.raises(M02IOError, match="unexpected accepted_path"):
        pin_accepted_run(tmp_path, ALT_RUN)


def test_reserved_years_fail(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, ALT_RUN)
    manifest_path = tmp_path / "data/interim/m0/accepted/run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["years_read"] = [2015, 2019]
    manifest_path.write_text(json.dumps(manifest))
    pointer_path = tmp_path / "data/interim/m0/CURRENT.json"
    pointer = json.loads(pointer_path.read_text())
    from credit_risk.core.inventory import sha256_file as hash_file

    pointer["files"]["run_manifest.json"] = hash_file(manifest_path)
    pointer_path.write_text(json.dumps(pointer))
    with pytest.raises(M02IOError, match="reserved vintages"):
        pin_accepted_run(tmp_path, ALT_RUN)


def test_cli_requires_explicit_pin_for_a_new_id(tmp_path: Path) -> None:
    from credit_risk.cli import cmd_m02, cmd_m03

    write_accepted_run(tmp_path, ALT_RUN)
    assert cmd_m02(tmp_path, "preflight") == 1
    failed = json.loads((tmp_path / "artifacts/m0_2/unpinned/preflight.json").read_text())
    failed_ids = {item["id"] for item in failed["checks"] if not item["passed"]}
    assert "pin_accepted_run" in failed_ids

    assert cmd_m02(tmp_path, "preflight", ALT_RUN) == 1
    explicit = json.loads((tmp_path / "artifacts/m0_2" / ALT_RUN / "preflight.json").read_text())
    explicit_failed = {item["id"] for item in explicit["checks"] if not item["passed"]}
    assert "pin_run" not in explicit_failed
    assert "index_count" in explicit_failed

    assert cmd_m03(tmp_path, "preflight", ALT_RUN) == 1
    m03 = json.loads((tmp_path / "artifacts/m0_3" / ALT_RUN / "preflight.json").read_text())
    m03_failed = {item["id"] for item in m03["checks"] if not item["passed"]}
    assert "pin_run" not in m03_failed
    assert "m02_evidence_present" in m03_failed
