"""Synthetic M0.1 boundary checks. Same cutoff logic as real runs."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from credit_risk.core.access import freeze_access_config, latest_allowed_decision
from credit_risk.core.isolation import ArchiveGate, IsolationError
from credit_risk.core.months import Month, parse_iso_month
from credit_risk.core.parse import ParseError
from credit_risk.core.reader import analytical_summary, build_views, validate_views
from credit_risk.core.schema import FOLLOWUP_VIEW_FIELDS, POPULATION_VIEW_FIELDS
from credit_risk.core.synthetic import origination_fields, performance_fields, write_sample_zip


def _config(coverage: str, allowance: int):
    return freeze_access_config(
        coverage_end=parse_iso_month(coverage),
        coverage_basis="synthetic",
        allowance_months=allowance,
    )


def _loan(year: int, seq: int) -> str:
    return f"SYN{year}{seq:07d}"


def _write_loan(
    sample_dir: Path,
    vintage: int,
    loan_id: str,
    periods: list[tuple[str, str, str]],
    orig_overrides: dict[str, str] | None = None,
    extra_perf: list[list[str]] | None = None,
) -> None:
    orig = origination_fields(loan_identifier=loan_id, **(orig_overrides or {}))
    perf = [
        performance_fields(
            loan_identifier=loan_id,
            period=period,
            current_loan_delinquency_status=status,
            current_actual_upb=upb,
        )
        for period, status, upb in periods
    ]
    if extra_perf:
        perf.extend(extra_perf)
    write_sample_zip(
        sample_dir / f"sample_{vintage}.zip",
        vintage,
        [orig],
        perf,
    )


def _run(sample_dir: Path, coverage: str, allowance: int, years: list[int]):
    gate = ArchiveGate(allow_development_reads=True)
    config = _config(coverage, allowance)
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        result = build_views(sample_dir, gate, config, years)
    captured = stdout.getvalue() + stderr.getvalue()
    return config, result, gate, captured


def _contains_secret(text: str, secrets: list[str]) -> bool:
    return any(secret in text for secret in secrets)


def run_boundary_checks(work_dir: Path) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []

    def record(check_id: str, expected: str, observed: Any, passed: bool, skipped: bool = False) -> None:
        checks.append(
            {
                "id": check_id,
                "expected": expected,
                "observed": observed,
                "passed": passed,
                "skipped": skipped,
            }
        )

    # Check 1: zero lag, December 2018 admitted with December 2020 follow-up; January 2019 excluded.
    d1 = work_dir / "c1"
    sample = d1 / "sample"
    dec_id = _loan(2018, 1)
    jan_id = _loan(2018, 2)
    write_sample_zip(
        sample / "sample_2018.zip",
        2018,
        [
            origination_fields(loan_identifier=dec_id),
            origination_fields(loan_identifier=jan_id),
        ],
        [
            performance_fields(loan_identifier=dec_id, period="201812", current_loan_delinquency_status="00"),
            performance_fields(loan_identifier=dec_id, period="202012", current_loan_delinquency_status="01"),
            performance_fields(loan_identifier=jan_id, period="201901", current_loan_delinquency_status="00"),
            performance_fields(loan_identifier=jan_id, period="202012", current_loan_delinquency_status="03"),
        ],
    )
    config, result, gate, captured = _run(sample, "2020-12", 0, [2018])
    ids = {row["loan_identifier"] for row in result.index_rows}
    follow_periods = {
        row["period"] for row in result.followup_rows if row["loan_identifier"] == dec_id
    }
    jan_in_views = jan_id in ids or any(row["loan_identifier"] == jan_id for row in result.population_rows + result.followup_rows)
    passed = (
        config.latest_allowed_decision == "2018-12"
        and ids == {dec_id}
        and "2020-12" in follow_periods
        and not jan_in_views
        and jan_id not in captured
        and dec_id not in captured
    )
    record(
        "zero_lag_dec2018_included_jan2019_excluded",
        "December 2018 enters; December 2020 follow-up allowed; January 2019 excluded from every view",
        {
            "latest_allowed_decision": config.latest_allowed_decision,
            "index_size": len(result.index_rows),
            "dec_followup_has_2020_12": "2020-12" in follow_periods,
            "jan2019_present": jan_in_views,
        },
        passed,
    )

    # Check 2: three-month allowance admits September 2018 and excludes October, even after early exit.
    d2 = work_dir / "c2"
    sample = d2 / "sample"
    sep_id = _loan(2018, 3)
    oct_id = _loan(2018, 4)
    write_sample_zip(
        sample / "sample_2018.zip",
        2018,
        [
            origination_fields(loan_identifier=sep_id),
            origination_fields(loan_identifier=oct_id),
        ],
        [
            performance_fields(loan_identifier=sep_id, period="201809"),
            performance_fields(loan_identifier=sep_id, period="201810"),
            performance_fields(
                loan_identifier=oct_id,
                period="201810",
                current_loan_delinquency_status="03",
                zero_balance_code="01",
                current_actual_upb="0.00",
            ),
            performance_fields(loan_identifier=oct_id, period="201811", zero_balance_code="01"),
        ],
    )
    config, result, _, captured = _run(sample, "2020-12", 3, [2018])
    ids = {row["loan_identifier"] for row in result.index_rows}
    oct_present = oct_id in ids or any(
        row["loan_identifier"] == oct_id for row in result.population_rows + result.followup_rows
    )
    passed = config.latest_allowed_decision == "2018-09" and ids == {sep_id} and not oct_present
    record(
        "allowance_sep2018_admitted_oct2018_excluded",
        "September 2018 admitted; October 2018 excluded despite early event or payoff",
        {
            "latest_allowed_decision": config.latest_allowed_decision,
            "index_ids_match_september": ids == {sep_id},
            "october_present": oct_present,
        },
        passed,
    )

    # Earlier P tightens the boundary.
    config_tight, result_tight, _, _ = _run(sample, "2020-06", 3, [2018])
    tight_ids = {row["loan_identifier"] for row in result_tight.index_rows}
    expected_latest = latest_allowed_decision(
        coverage_end=parse_iso_month("2020-06"), allowance_months=3
    ).iso()
    passed = expected_latest == "2018-06" and config_tight.latest_allowed_decision == "2018-06" and sep_id not in tight_ids
    record(
        "earlier_coverage_tightens_boundary",
        "Coverage ending 2020-06 with allowance 3 makes 2018-06 the latest decision and excludes September 2018",
        {
            "latest_allowed_decision": config_tight.latest_allowed_decision,
            "september_present": sep_id in tight_ids,
        },
        passed,
    )

    # Check 3: unsorted rows, cross-file repeats, ineligible first report, conflicting first records.
    d3 = work_dir / "c3"
    sample = d3 / "sample"
    loan = _loan(2015, 1)
    write_sample_zip(
        sample / "sample_2015.zip",
        2015,
        [origination_fields(loan_identifier=loan, postal_code="021")],
        [
            performance_fields(loan_identifier=loan, period="201506", current_loan_delinquency_status="00"),
            performance_fields(loan_identifier=loan, period="201901", current_loan_delinquency_status="00"),
            performance_fields(loan_identifier=loan, period="201501", current_loan_delinquency_status="03"),
            performance_fields(loan_identifier=loan, period="201501", current_loan_delinquency_status="00"),
        ],
    )
    write_sample_zip(
        sample / "sample_2016.zip",
        2016,
        [origination_fields(loan_identifier=loan)],
        [
            performance_fields(loan_identifier=loan, period="201503", current_loan_delinquency_status="00"),
        ],
    )
    config, result, _, captured = _run(sample, "2020-12", 3, [2015, 2016])
    row = result.index_rows[0] if result.index_rows else {}
    pop = result.population_rows[0] if result.population_rows else {}
    passed = (
        len(result.index_rows) == 1
        and row.get("entry_month") == "2015-01"
        and row.get("conflicting_first_records") == "true"
        and row.get("cross_file_duplicate") == "true"
        and pop.get("entry_delinquency_status") in {"03", "00"}
        and row.get("entry_month") != "2015-06"
    )
    record(
        "earliest_entry_unsorted_cross_file_conflict",
        "One earliest entry; later current status cannot replace it; conflicting first records flagged",
        {
            "n_index": len(result.index_rows),
            "entry_month": row.get("entry_month"),
            "conflicting_first_records": row.get("conflicting_first_records"),
            "cross_file_duplicate": row.get("cross_file_duplicate"),
        },
        passed,
    )

    # Ineligible first report in 2019 with later current status remains excluded.
    d3b = work_dir / "c3b"
    sample = d3b / "sample"
    late = _loan(2018, 9)
    write_sample_zip(
        sample / "sample_2018.zip",
        2018,
        [origination_fields(loan_identifier=late)],
        [
            performance_fields(loan_identifier=late, period="201906", current_loan_delinquency_status="00"),
            performance_fields(loan_identifier=late, period="201901", current_loan_delinquency_status="03"),
        ],
    )
    _, result, _, captured = _run(sample, "2020-12", 3, [2018])
    present = any(
        late == row["loan_identifier"]
        for row in result.index_rows + result.population_rows + result.followup_rows
    )
    record(
        "later_current_status_cannot_admit_ineligible_first_report",
        "A 2019 first report stays excluded even if a later row is current",
        {"present_in_views": present, "n_index": len(result.index_rows)},
        (not present) and len(result.index_rows) == 0,
    )

    # Check 4: January 2015 follow-up window, gaps and duplicates preserved.
    d4 = work_dir / "c4"
    sample = d4 / "sample"
    jan = _loan(2015, 2)
    write_sample_zip(
        sample / "sample_2015.zip",
        2015,
        [origination_fields(loan_identifier=jan)],
        [
            performance_fields(loan_identifier=jan, period="201501", current_loan_delinquency_status="00"),
            performance_fields(loan_identifier=jan, period="201502", current_loan_delinquency_status="01"),
            performance_fields(loan_identifier=jan, period="201502", current_loan_delinquency_status="01"),
            performance_fields(loan_identifier=jan, period="201701", current_loan_delinquency_status="00"),
            performance_fields(loan_identifier=jan, period="201702", current_loan_delinquency_status="03"),
        ],
    )
    _, result, _, _ = _run(sample, "2020-12", 3, [2015])
    periods = [row["period"] for row in result.followup_rows]
    offsets = [int(row["months_since_entry"]) for row in result.followup_rows]
    passed = (
        "2015-02" in periods
        and "2017-01" in periods
        and "2015-01" not in periods
        and "2017-02" not in periods
        and periods.count("2015-02") == 2
        and "2015-03" not in periods
        and min(offsets) >= 1
        and max(offsets) <= 24
    )
    record(
        "january_2015_followup_window_gaps_duplicates",
        "Follow-up is February 2015 through January 2017; months 0 and 25 excluded; gaps and duplicates preserved",
        {"periods": periods, "offsets": offsets},
        passed,
    )

    # Check 5: reserved outcome changes and post-horizon sentinel do not affect allowed outputs.
    d5 = work_dir / "c5a"
    sample = d5 / "sample"
    keep = _loan(2017, 1)
    reserved = _loan(2019, 1)
    write_sample_zip(
        sample / "sample_2017.zip",
        2017,
        [origination_fields(loan_identifier=keep)],
        [
            performance_fields(loan_identifier=keep, period="201706"),
            performance_fields(loan_identifier=keep, period="201707", current_loan_delinquency_status="00"),
            performance_fields(loan_identifier=keep, period="201906", current_loan_delinquency_status="00"),
            performance_fields(
                loan_identifier=keep,
                period="201908",
                current_loan_delinquency_status="00",
            ),
        ],
    )
    write_sample_zip(
        sample / "sample_2019.zip",
        2019,
        [origination_fields(loan_identifier=reserved)],
        [
            performance_fields(
                loan_identifier=reserved,
                period="201901",
                current_loan_delinquency_status="00",
                current_actual_upb="111111.00",
            )
        ],
    )
    config, result_a, gate_a, captured_a = _run(sample, "2020-12", 3, [2017])
    summary_a = analytical_summary(result_a)

    d5b = work_dir / "c5b"
    sample_b = d5b / "sample"
    write_sample_zip(
        sample_b / "sample_2017.zip",
        2017,
        [origination_fields(loan_identifier=keep)],
        [
            performance_fields(loan_identifier=keep, period="201706"),
            performance_fields(loan_identifier=keep, period="201707", current_loan_delinquency_status="00"),
            performance_fields(loan_identifier=keep, period="201906", current_loan_delinquency_status="00"),
            performance_fields(
                loan_identifier=keep,
                period="201908",
                current_loan_delinquency_status="RA",
            ),
            performance_fields(
                loan_identifier=keep,
                period="202101",
                current_loan_delinquency_status="XX",
                current_actual_upb="SENTINEL_POST_HORIZON",
            ),
        ],
    )
    write_sample_zip(
        sample_b / "sample_2019.zip",
        2019,
        [origination_fields(loan_identifier=reserved)],
        [
            performance_fields(
                loan_identifier=reserved,
                period="201901",
                current_loan_delinquency_status="03",
                current_actual_upb="999999.00",
            )
        ],
    )
    _, result_b, gate_b, captured_b = _run(sample_b, "2020-12", 3, [2017])
    summary_b = analytical_summary(result_b)
    reserved_open_failed = False
    try:
        with ArchiveGate(allow_development_reads=True).open_member(
            sample_b / "sample_2019.zip", "sample_perf_2019.txt"
        ):
            pass
    except IsolationError:
        reserved_open_failed = True
    secrets = [keep, reserved, "SENTINEL_POST_HORIZON", "999999.00", "111111.00"]
    leak = _contains_secret(captured_a + captured_b + json.dumps(summary_a) + json.dumps(summary_b), secrets)
    passed = (
        summary_a == summary_b
        and reserved_open_failed
        and gate_a.reserved_members_opened() == []
        and gate_b.reserved_members_opened() == []
        and all(year < 2019 for year, _ in gate_a.opened_members + gate_b.opened_members)
        and not leak
        and "2021-01" not in summary_a["followup_period_counts"]
        and "2019-08" not in summary_a["followup_period_counts"]
    )
    record(
        "reserved_outcomes_and_sentinel_do_not_change_allowed_outputs",
        "Allowed summaries stay identical; reserved members unread; no sentinel or key leakage in captured output",
        {
            "summaries_equal": summary_a == summary_b,
            "reserved_open_refused": reserved_open_failed,
            "leak_detected": leak,
            "opened_years": sorted({year for year, _ in gate_b.opened_members}),
        },
        passed,
    )

    # Check 6: preserve raw tokens; reject bad field counts; allowlists.
    d6 = work_dir / "c6"
    sample = d6 / "sample"
    raw_id = _loan(2014, 1)
    write_sample_zip(
        sample / "sample_2014.zip",
        2014,
        [
            origination_fields(
                loan_identifier=raw_id,
                postal_code="021",
                original_dti="",
                classic_fico="0700",
                original_ltv="080",
            )
        ],
        [
            performance_fields(
                loan_identifier=raw_id,
                period="201403",
                current_loan_delinquency_status="XX",
                loan_age="001",
                current_actual_upb="",
            ),
            performance_fields(
                loan_identifier=raw_id,
                period="201404",
                current_loan_delinquency_status="RA",
                zero_balance_code="09",
            ),
        ],
    )
    _, result, _, captured = _run(sample, "2020-12", 3, [2014])
    pop = result.population_rows[0]
    follow = result.followup_rows[0]
    preserved = (
        pop["postal_code"] == "021"
        and pop["original_dti"] == ""
        and pop["classic_fico"] == "0700"
        and pop["original_ltv"] == "080"
        and pop["entry_delinquency_status"] == "XX"
        and pop["entry_loan_age"] == "001"
        and pop["entry_current_actual_upb"] == ""
        and follow["current_loan_delinquency_status"] == "RA"
        and follow["zero_balance_code"] == "09"
    )
    allowlist_ok = (
        tuple(pop.keys()) == POPULATION_VIEW_FIELDS
        and tuple(follow.keys()) == FOLLOWUP_VIEW_FIELDS
        and "classic_fico" not in follow
        and "original_ltv" not in follow
        and "period" not in pop
        and "current_loan_delinquency_status" not in pop
        and "defect_settlement_date" not in follow
        and "defect_settlement_date" not in pop
    )
    parse_message = ""
    parse_rejected = False
    bad = d6 / "bad"
    write_sample_zip(
        bad / "sample_2014.zip",
        2014,
        [origination_fields(loan_identifier=raw_id)[:-1]],
        [performance_fields(loan_identifier=raw_id, period="201403")],
    )
    try:
        _run(bad, "2020-12", 3, [2014])
    except ParseError as exc:
        parse_rejected = True
        parse_message = str(exc)
    parse_safe = parse_rejected and raw_id not in parse_message and "021" not in parse_message
    validation = validate_views(result, _config("2020-12", 3))
    passed = preserved and allowlist_ok and parse_safe and validation["ok"] and raw_id not in captured
    record(
        "raw_tokens_allowlists_and_safe_parse_rejection",
        "Leading zeros, empty fields and special codes preserved; incompatible counts rejected without row text; allowlists hold",
        {
            "preserved": preserved,
            "allowlist_ok": allowlist_ok,
            "parse_rejected_safely": parse_safe,
            "validation_ok": validation["ok"],
        },
        passed,
    )

    # Admitted loan: ineligible first status, later current status. Entry stays at first report.
    d7 = work_dir / "c7"
    sample = d7 / "sample"
    admitted = _loan(2016, 7)
    write_sample_zip(
        sample / "sample_2016.zip",
        2016,
        [origination_fields(loan_identifier=admitted, first_payment_date="201702", maturity_date="204701")],
        [
            performance_fields(
                loan_identifier=admitted,
                period="201701",
                current_loan_delinquency_status="03",
                current_actual_upb="188000.00",
            ),
            performance_fields(
                loan_identifier=admitted,
                period="201706",
                current_loan_delinquency_status="00",
                current_actual_upb="180000.00",
            ),
        ],
    )
    _, result, _, captured = _run(sample, "2020-12", 3, [2016])
    index_row = result.index_rows[0] if result.index_rows else {}
    pop_row = result.population_rows[0] if result.population_rows else {}
    passed = (
        len(result.index_rows) == 1
        and index_row.get("entry_month") == "2017-01"
        and pop_row.get("entry_month") == "2017-01"
        and pop_row.get("entry_delinquency_status") == "03"
        and pop_row.get("first_payment_date") == "201702"
        and pop_row.get("maturity_date") == "204701"
        and admitted not in captured
    )
    record(
        "admitted_ineligible_first_status_not_replaced",
        "An admitted loan keeps its earliest entry month and first status after a later current report",
        {
            "n_index": len(result.index_rows),
            "entry_month": index_row.get("entry_month"),
            "entry_status_preserved": pop_row.get("entry_delinquency_status") == "03",
            "contractual_dates_preserved": pop_row.get("first_payment_date") == "201702"
            and pop_row.get("maturity_date") == "204701",
        },
        passed,
    )

    # Later defect date on an in-window termination row must not change allowed outputs.
    def _termination_archive(sample_dir: Path, defect_date: str) -> None:
        loan_id = _loan(2015, 8)
        write_sample_zip(
            sample_dir / "sample_2015.zip",
            2015,
            [origination_fields(loan_identifier=loan_id)],
            [
                performance_fields(loan_identifier=loan_id, period="201501"),
                performance_fields(
                    loan_identifier=loan_id,
                    period="201506",
                    current_loan_delinquency_status="00",
                    current_actual_upb="0.00",
                    zero_balance_code="01",
                    zero_balance_effective_date="201506",
                    defect_settlement_date=defect_date,
                ),
            ],
        )

    d8a = work_dir / "c8a"
    d8b = work_dir / "c8b"
    _termination_archive(d8a / "sample", "")
    _termination_archive(d8b / "sample", "201801")
    _, result_a, _, captured_a = _run(d8a / "sample", "2020-12", 3, [2015])
    _, result_b, _, captured_b = _run(d8b / "sample", "2020-12", 3, [2015])
    summary_a = analytical_summary(result_a)
    summary_b = analytical_summary(result_b)
    logical_equal = (
        result_a.index_rows == result_b.index_rows
        and result_a.population_rows == result_b.population_rows
        and result_a.followup_rows == result_b.followup_rows
        and result_a.coverage_rows == result_b.coverage_rows
        and summary_a == summary_b
    )
    schema_clean = (
        "defect_settlement_date" not in FOLLOWUP_VIEW_FIELDS
        and "defect_settlement_date" not in POPULATION_VIEW_FIELDS
        and all("defect_settlement_date" not in row for row in result_a.followup_rows + result_b.followup_rows)
        and all("defect_settlement_date" not in row for row in result_a.population_rows + result_b.population_rows)
    )
    secrets = [_loan(2015, 8), "201801"]
    leak = _contains_secret(captured_a + captured_b + json.dumps(summary_a) + json.dumps(summary_b), [_loan(2015, 8)])
    passed = logical_equal and schema_clean and not leak and "201801" not in json.dumps(summary_a)
    record(
        "later_defect_date_does_not_change_allowed_outputs",
        "Changing only a later defect settlement date leaves index, views, coverage and summaries unchanged; field absent from output schema",
        {
            "logical_contents_equal": logical_equal,
            "defect_field_absent": schema_clean,
            "n_index": len(result_a.index_rows),
            "n_followup": result_a.n_followup,
        },
        passed,
    )

    # Future zero-balance effective dates are masked; contemporaneous dates and contractual dates remain.
    d9 = work_dir / "c9"
    sample = d9 / "sample"
    masked_id = _loan(2014, 4)
    write_sample_zip(
        sample / "sample_2014.zip",
        2014,
        [
            origination_fields(
                loan_identifier=masked_id,
                first_payment_date="201406",
                maturity_date="204405",
            )
        ],
        [
            performance_fields(
                loan_identifier=masked_id,
                period="201403",
                zero_balance_code="01",
                zero_balance_effective_date="201405",
            ),
            performance_fields(
                loan_identifier=masked_id,
                period="201404",
                zero_balance_code="01",
                zero_balance_effective_date="201404",
            ),
            performance_fields(
                loan_identifier=masked_id,
                period="201405",
                zero_balance_code="09",
                zero_balance_effective_date="201412",
            ),
        ],
    )
    _, result, _, captured = _run(sample, "2020-12", 3, [2014])
    pop = result.population_rows[0]
    follow_by_period = {row["period"]: row for row in result.followup_rows}
    passed = (
        pop["entry_zero_balance_code"] == "01"
        and pop["entry_zero_balance_effective_date"] == ""
        and pop["first_payment_date"] == "201406"
        and pop["maturity_date"] == "204405"
        and follow_by_period["2014-04"]["zero_balance_effective_date"] == "201404"
        and follow_by_period["2014-04"]["zero_balance_code"] == "01"
        and follow_by_period["2014-05"]["zero_balance_effective_date"] == ""
        and follow_by_period["2014-05"]["zero_balance_code"] == "09"
        and result.exceptions.get("masked_future_entry_zero_balance_effective_date") == 1
        and result.exceptions.get("masked_future_followup_zero_balance_effective_date") == 1
        and masked_id not in captured
    )
    record(
        "future_zero_balance_effective_dates_masked",
        "Zero-balance effective dates later than the reporting month are blanked; codes and contractual dates remain",
        {
            "entry_date_masked": pop.get("entry_zero_balance_effective_date") == "",
            "contemporaneous_followup_kept": follow_by_period.get("2014-04", {}).get("zero_balance_effective_date")
            == "201404",
            "future_followup_masked": follow_by_period.get("2014-05", {}).get("zero_balance_effective_date") == "",
            "contractual_dates_preserved": pop.get("first_payment_date") == "201406"
            and pop.get("maturity_date") == "204405",
        },
        passed,
    )

    all_passed = all(item["passed"] and not item["skipped"] for item in checks)
    return {
        "all_passed": all_passed,
        "n_checks": len(checks),
        "n_passed": sum(1 for item in checks if item["passed"]),
        "n_failed": sum(1 for item in checks if not item["passed"] and not item["skipped"]),
        "n_skipped": sum(1 for item in checks if item["skipped"]),
        "checks": checks,
        "zero_lag_synthetic_only": True,
        "real_run_allowance_months": 3,
    }
