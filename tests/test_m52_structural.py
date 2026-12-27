"""Named synthetic M5.2 entry, coverage and plan checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m52_contract import StructuralStop
from credit_risk.held_out_evaluation.m52_run import run_structural_validation
from m52_support import (
    AUTH,
    make_permit,
    orig_row,
    perf_row,
    write_docs,
    write_invented_archives,
    yyyymm,
)


def _run(tmp_path: Path, **archive_kwargs):
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir(parents=True)
    write_invented_archives(source, **archive_kwargs)
    guide, notes = write_docs(tmp_path)
    return run_structural_validation(
        permit=make_permit(dest, source),
        authorization_identity=AUTH,
        source_root=source,
        destination=dest,
        guide_path=guide,
        notes_path=notes,
    )


def test_production_entry_on_invented_archives(tmp_path: Path) -> None:
    extra_orig = {
        2018: [
            orig_row("F18Q10000001", first_payment="201803", borrowers="02"),
            orig_row("F18Q20000002", first_payment="201809", borrowers="03"),
            orig_row("F18Q40000003", first_payment="201901", borrowers="01"),
        ],
        2019: [orig_row("F19Q10000004", first_payment="201906", borrowers="01")],
        2010: [orig_row("F10Q10000005", first_payment="201003", borrowers="01")],
    }
    extra_perf = {
        2018: [
            perf_row("F18Q10000001", "201803", upb="150000.25", age="001"),
            perf_row("F18Q20000002", "201808", upb="175000.50", age="000"),
            perf_row("F18Q40000003", "201812", upb="180000.00", age="001"),
            perf_row("F18Q40000003", "201901", upb="179000.00", status="03", loss="12.00"),
        ],
        2019: [
            perf_row("F18Q40000003", "201901", upb="179000.00"),
            perf_row("F19Q10000004", "201905", upb="160000.00", age="000"),
            perf_row("F19Q10000004", "201906", upb="159500.10", status="01", zb="01", zb_date="201906"),
        ],
        2010: [
            perf_row("F10Q10000005", "201009", upb="120000.00"),
            perf_row("F10Q10000005", "201010", upb="119000.00"),
        ],
    }
    result = _run(tmp_path, extra_orig=extra_orig, extra_perf=extra_perf)
    assert result["complete"] is True
    assert result["index"]["n_overlap_fitting_and_scoring"] >= 1
    assert result["index"]["borrower_regimes"]["pre_2018q2"] >= 1
    assert result["index"]["borrower_regimes"]["from_2018q2"] >= 1
    assert result["index"]["n_lookback_only"] >= 1
    assert result["plans"]["n_training_callbacks"] == 5
    assert result["plans"]["n_calibration_callbacks"] == 5
    assert result["plans"]["n_monthly_pools"] == 60
    assert result["plans"]["n_month_recipe_partitions"] == 180
    assert result["plans"]["n_evaluation_requests"] == 108
    assert result["invoked"] == {"training": 0, "calibration": 0, "scoring": 0, "assessment": 0}
    assert result["later_outcome_fields_materialized"] is False
    assert result["support"]["structural_support_distinct_from_individual_gaps"] is True
    assert result["support"]["calendar_support_is_structural"] is True
    assert "individual_missing_months" not in result["support"]
    assert result["memory"]["resident_followup_rows"] == 0
    assert result["memory"]["resident_partition_payloads"] == 0
    ledger = (tmp_path / "out" / "ledger.jsonl").read_text(encoding="utf-8")
    assert "F18Q" not in ledger
    assert "loan_identifier" not in ledger
    monthly = result["index"]["monthly"]
    assert "2018-12" in monthly
    assert monthly["2018-03"]["eligible_upb"] == "150000.25"
    assert "2019-05" in monthly
    assert "2010-09" not in monthly


def test_later_outcomes_cannot_change_structural_outputs(tmp_path: Path) -> None:
    extra_orig = {2019: [orig_row("F19Q10000004", first_payment="201902")]}
    base_perf = {
        2019: [
            perf_row("F19Q10000004", "201902", upb="160000.00"),
            perf_row("F19Q10000004", "201903", upb="159000.00", status="00"),
        ]
    }
    first = _run(tmp_path / "a", extra_orig=extra_orig, extra_perf=base_perf)
    mutated = {
        2019: [
            perf_row("F19Q10000004", "201902", upb="160000.00"),
            perf_row(
                "F19Q10000004",
                "201903",
                upb="1.00",
                status="09",
                zb="01",
                zb_date="201903",
                loss="999.00",
            ),
        ]
    }
    second = _run(tmp_path / "b", extra_orig=extra_orig, extra_perf=mutated)
    assert first["eligible_fingerprint"] == second["eligible_fingerprint"]
    assert first["index"]["monthly"] == second["index"]["monthly"]


def test_duplicate_and_conflicting_and_modified_entries(tmp_path: Path) -> None:
    extra_orig = {
        2019: [
            orig_row("F19Q10000011", first_payment="201902"),
            orig_row("F19Q10000012", first_payment="201902"),
            orig_row("F19Q10000013", first_payment="201902"),
        ]
    }
    extra_perf = {
        2019: [
            perf_row("F19Q10000011", "201902", upb="100000.00"),
            perf_row("F19Q10000011", "201902", upb="100000.00"),
            perf_row("F19Q10000012", "201902", upb="100000.00"),
            perf_row("F19Q10000012", "201902", upb="100001.00"),
            perf_row("F19Q10000013", "201902", upb="100000.00", modification="Y"),
        ]
    }
    result = _run(tmp_path, extra_orig=extra_orig, extra_perf=extra_perf)
    assert result["index"]["n_pending"] >= 1
    assert result["index"]["n_excluded_other"] >= 2


def test_truncated_december_and_undocumented_change_stop(tmp_path: Path) -> None:
    with pytest.raises(StructuralStop):
        _run(tmp_path / "trunc", last_coverage_month="2025-11")
    source = tmp_path / "docs" / "src"
    dest = tmp_path / "docs" / "out"
    source.mkdir(parents=True)
    write_invented_archives(source)
    guide, notes = write_docs(tmp_path / "docs", documented=False)
    with pytest.raises(StructuralStop):
        run_structural_validation(
            permit=make_permit(dest, source),
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )
    source2 = tmp_path / "last" / "src"
    dest2 = tmp_path / "last" / "out"
    source2.mkdir(parents=True)
    write_invented_archives(source2)
    guide2, notes2 = write_docs(tmp_path / "last")
    with pytest.raises(StructuralStop):
        run_structural_validation(
            permit=make_permit(dest2, source2),
            authorization_identity=AUTH,
            source_root=source2,
            destination=dest2,
            guide_path=guide2,
            notes_path=notes2,
            reporting_evidence={
                "guide_present": True,
                "release_notes_present": True,
                "change_documented": True,
                "affected_months": ["2025-10"],
                "affected_fields": ["zero_balance_code"],
                "m1_ascertainment_preserved_through": "2025-12",
                "outcomes_profiled": False,
                "inferred_from_last_date_only": True,
            },
        )


def test_missing_calendar_month_is_structural_not_individual(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir(parents=True)
    write_invented_archives(source, last_coverage_month="2025-12")
    # Remove March 2022 coverage by rewriting 2009 performance without that month.
    from credit_risk.core.synthetic import write_sample_zip
    from m52_support import coverage_rows, orig_row as cov_orig

    rows = [row for row in coverage_rows() if row[1] != "202203"]
    write_sample_zip(source / "sample_2009.zip", 2009, [cov_orig("F09Q10000999", first_payment="200902")], rows)
    guide, notes = write_docs(tmp_path)
    with pytest.raises(StructuralStop):
        run_structural_validation(
            permit=make_permit(dest, source),
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )


def test_memory_stress_keeps_followup_off_heap(tmp_path: Path) -> None:
    extra_orig = {2020: []}
    extra_perf = {2020: []}
    for i in range(40):
        loan = f"F20Q1{i:07d}"
        extra_orig[2020].append(orig_row(loan, first_payment="202002"))
        extra_perf[2020].append(perf_row(loan, "202002", upb="110000.00"))
        extra_perf[2020].append(perf_row(loan, "202003", status="03", loss="5.00"))
    result = _run(tmp_path, extra_orig=extra_orig, extra_perf=extra_perf)
    assert result["memory"]["peak_key_states"] >= 40
    assert result["memory"]["n_rows_streamed"] > result["memory"]["peak_key_states"]
    assert result["memory"]["resident_followup_rows"] == 0
    assert result["memory"]["limits"]["max_resident_followup_rows"] == 0
    _ = yyyymm
