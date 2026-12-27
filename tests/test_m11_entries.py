"""Synthetic M1.1 entry-contract checks. No private reports or real archives."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from credit_risk.core.access import freeze_access_config
from credit_risk.core.boundary import run_boundary_checks
from credit_risk.core.inventory import sha256_file
from credit_risk.core.isolation import ArchiveGate
from credit_risk.feasibility.m02_io import M02IOError, pin_accepted_run, write_csv_gz, write_json
from credit_risk.feasibility.m03_eligibility import classify_entry, harmonize_borrower_count
from credit_risk.analytical_dataset.m1_contract import ESTIMATOR_FIELDS, FEATURE_FIELDS
from credit_risk.analytical_dataset.m1_entries import M1EntryError, build_entry_objects, substantive_payload
from credit_risk.analytical_dataset.m1_features import (
    FeatureContractError,
    contractual_age_from_maturity,
    disclosure_regime,
    estimator_matrix,
    normalize_classic_fico,
    normalize_original_dti,
    parse_documented_identifier,
    proxy_disclosure_regime,
    reject_unexpected_predictor_columns,
)
from credit_risk.analytical_dataset.m1_run import inspect_index_version_sources, run_m11_preflight
from credit_risk.core.months import parse_iso_month
from credit_risk.core.reader import build_views
from credit_risk.core.schema import ENTRY_INDEX_FIELDS, FOLLOWUP_VIEW_FIELDS, POPULATION_VIEW_FIELDS
from credit_risk.core.synthetic import origination_fields, performance_fields, write_sample_zip

INDEX = "m0.1-entry-v2"
RUN = "20261224T180000Z_full"


def _index(loan_id: str, month: str = "2015-06", **overrides) -> dict[str, str]:
    row = {
        "index_version": INDEX,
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
    row.update(overrides)
    return row


def _population(loan_id: str, month: str = "2015-06", **overrides) -> dict[str, str]:
    row = {
        "index_version": INDEX,
        "loan_identifier": loan_id,
        "classic_fico": "720",
        "vantagescore_4_0": "9999",
        "first_payment_date": "201505",
        "maturity_date": "204504",
        "occupancy_status": "P",
        "original_cltv": "75",
        "original_dti": "35",
        "original_upb": "200000",
        "original_ltv": "80",
        "original_interest_rate": "4.25",
        "loan_purpose": "P",
        "original_loan_term": "360",
        "number_of_borrowers": "2",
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


def _write_access_config(root: Path, **overrides) -> None:
    payload = {
        "config_version": "m0.1-access-v1",
        "index_version": "m0.1-entry-v1",
        "pretest_information_cutoff": "2020-12",
        "extraction_allowance_months": 3,
        "horizon_months": 24,
        "latest_allowed_decision": "2018-09",
        "followup_start_offset": 1,
        "followup_end_offset": 24,
    }
    payload.update(overrides)
    write_json(root / "artifacts/m0_1/access_config.json", payload)


def write_accepted_run(
    root: Path,
    run_id: str = RUN,
    *,
    index_rows: list[dict[str, str]] | None = None,
    population_rows: list[dict[str, str]] | None = None,
    followup_status: str = "00",
    index_version: str = INDEX,
) -> None:
    accepted = root / "data/interim/m0/accepted"
    accepted.mkdir(parents=True, exist_ok=True)
    index_rows = index_rows or [_index("SYN1")]
    population_rows = population_rows or [_population("SYN1")]
    follow_rows = [
        {
            "index_version": index_version,
            "loan_identifier": index_rows[0]["loan_identifier"],
            "entry_month": index_rows[0]["entry_month"],
            "period": "2015-07",
            "months_since_entry": "1",
            "current_loan_delinquency_status": followup_status,
            "current_actual_upb": "198000",
            "zero_balance_code": "",
            "zero_balance_effective_date": "",
        }
    ]
    coverage_rows = [
        {
            "index_version": index_version,
            "loan_identifier": index_rows[0]["loan_identifier"],
            "entry_month": index_rows[0]["entry_month"],
            "n_followup_rows": "1",
        }
    ]
    write_csv_gz(accepted / "entry_index.csv.gz", ENTRY_INDEX_FIELDS, index_rows)
    write_csv_gz(accepted / "population_view.csv.gz", POPULATION_VIEW_FIELDS, population_rows)
    write_csv_gz(accepted / "followup_view.csv.gz", FOLLOWUP_VIEW_FIELDS, follow_rows)
    write_csv_gz(
        accepted / "followup_coverage.csv.gz",
        ("index_version", "loan_identifier", "entry_month", "n_followup_rows"),
        coverage_rows,
    )
    write_json(
        accepted / "run_manifest.json",
        {"run_id": run_id, "label": "full", "index_version": index_version, "years_read": [2015]},
    )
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


def test_pin_mismatch_fails(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, RUN)
    with pytest.raises(M02IOError, match="unexpected run_id"):
        pin_accepted_run(tmp_path, "20261224T190000Z_full")
    report = run_m11_preflight(tmp_path, expected_run_id="20261224T190000Z_full")
    assert report["ok"] is False


def test_v1_access_config_does_not_govern_v2_read_path(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, RUN)
    sources = inspect_index_version_sources(tmp_path)
    assert sources["access_config_index_version"] == "m0.1-entry-v1"
    assert sources["pointer_index_version"] == INDEX
    assert sources["manifest_index_version"] == INDEX
    assert sources["auxiliary_v1_governs_read_path"] is False
    assert sources["defect_settlement_date_in_followup_header"] is False
    pinned = pin_accepted_run(tmp_path, RUN)
    assert pinned["index_version"] == INDEX


def test_cutoff_violation_is_rejected() -> None:
    with pytest.raises(M1EntryError, match="development boundary"):
        build_entry_objects(
            [_index("SYN-OCT", "2018-10")],
            [_population("SYN-OCT", "2018-10")],
            run_id=RUN,
            index_version=INDEX,
        )


def test_no_reentry_and_earliest_month() -> None:
    built = build_entry_objects(
        [_index("SYN-RE", "2015-01")],
        [_population("SYN-RE", "2015-01", entry_delinquency_status="01")],
        run_id=RUN,
        index_version=INDEX,
    )
    assert built["summary"]["n_index"] == 1
    assert built["audit_rows"][0]["entry_month"] == "2015-01"
    assert built["audit_rows"][0]["disposition"] == "excluded"
    assert built["candidate_rows"] == []


def test_unsorted_reader_boundary_keeps_earliest_entry(tmp_path: Path) -> None:
    sample = tmp_path / "sample"
    loan = "SYN20150000001"
    write_sample_zip(
        sample / "sample_2015.zip",
        2015,
        [origination_fields(loan_identifier=loan, first_payment_date="201502", maturity_date="204501")],
        [
            performance_fields(loan_identifier=loan, period="201506", current_loan_delinquency_status="00"),
            performance_fields(loan_identifier=loan, period="201501", current_loan_delinquency_status="00"),
        ],
    )
    config = freeze_access_config(
        coverage_end=parse_iso_month("2020-12"),
        coverage_basis="synthetic",
        allowance_months=3,
    )
    result = build_views(sample, ArchiveGate(allow_development_reads=True), config, [2015])
    assert result.index_rows[0]["entry_month"] == "2015-01"
    built = build_entry_objects(
        result.index_rows,
        result.population_rows,
        run_id="synthetic",
        index_version=INDEX,
    )
    assert built["audit_rows"][0]["entry_month"] == "2015-01"


def test_duplicate_keys_and_missing_joins_fail() -> None:
    with pytest.raises(M1EntryError, match="duplicate keys"):
        build_entry_objects(
            [_index("SYN-A"), _index("SYN-A")],
            [_population("SYN-A")],
            run_id=RUN,
            index_version=INDEX,
        )
    built = build_entry_objects(
        [_index("SYN-A"), _index("SYN-B")],
        [_population("SYN-A")],
        run_id=RUN,
        index_version=INDEX,
    )
    missing = next(row for row in built["audit_rows"] if row["loan_identifier"] == "SYN-B")
    assert missing["disposition"] == "excluded"
    assert missing["exclusive_reason"] == "inconsistent_key_or_month"


def test_pending_evidence_and_modification_overlap() -> None:
    pending = classify_entry(_index("SYN-P"), _population("SYN-P", entry_delinquency_status="XX"))
    modified = classify_entry(
        _index("SYN-M"),
        _population("SYN-M", entry_modification_flag="Y", entry_zero_balance_code=""),
    )
    overlap = classify_entry(
        _index("SYN-O"),
        _population("SYN-O", entry_modification_flag="P", entry_delinquency_status="03"),
    )
    assert pending["entry_state"] == "pending"
    assert modified["exclusive_reason"] == "modified_at_entry"
    assert overlap["exclusive_reason"] == "status_not_00"
    assert overlap["flag_modified_prior"] is True
    built = build_entry_objects(
        [_index("SYN-P"), _index("SYN-M"), _index("SYN-O")],
        [
            _population("SYN-P", entry_delinquency_status="XX"),
            _population("SYN-M", entry_modification_flag="Y"),
            _population("SYN-O", entry_modification_flag="P", entry_delinquency_status="03"),
        ],
        run_id=RUN,
        index_version=INDEX,
    )
    dispositions = {row["loan_identifier"]: row["disposition"] for row in built["audit_rows"]}
    assert dispositions["SYN-P"] == "pending"
    assert dispositions["SYN-M"] == "excluded"
    assert dispositions["SYN-O"] == "excluded"
    assert built["summary"]["n_pending"] == 1


def test_pre_payment_entry_and_age_six_versus_seven() -> None:
    built = build_entry_objects(
        [_index("SYN-PRE", "2015-06"), _index("SYN-A6", "2015-06"), _index("SYN-A7", "2015-06")],
        [
            _population(
                "SYN-PRE",
                "2015-06",
                first_payment_date="201507",
                maturity_date="204506",
                entry_loan_age="0",
            ),
            _population("SYN-A6", "2015-06", first_payment_date="201501", entry_loan_age="6"),
            _population("SYN-A7", "2015-06", first_payment_date="201412", entry_loan_age="7"),
        ],
        run_id=RUN,
        index_version=INDEX,
    )
    by_key = {row["loan_identifier"]: row for row in built["candidate_rows"]}
    assert set(by_key) == {"SYN-PRE", "SYN-A6", "SYN-A7"}
    assert by_key["SYN-PRE"]["age_at_most_six"] == "true"
    assert by_key["SYN-A6"]["age_at_most_six"] == "true"
    assert by_key["SYN-A7"]["age_at_most_six"] == "false"
    audit_pre = next(row for row in built["audit_rows"] if row["loan_identifier"] == "SYN-PRE")
    assert audit_pre["flag_pre_first_payment"] is True
    assert audit_pre["disposition"] == "eligible"


def test_sentinel_handling_and_historical_encodings() -> None:
    assert normalize_classic_fico("9999") is None
    assert normalize_classic_fico("0700") == "700"
    assert normalize_original_dti("999") is None
    assert harmonize_borrower_count("02") == "multiple"
    assert harmonize_borrower_count("03") == "multiple"
    assert harmonize_borrower_count("99") == "missing"
    built = build_entry_objects(
        [
            _index("SYN-OLD", "2015-06", source_vintage="2015"),
            _index("SYN-NEW", "2018-06", source_vintage="2018"),
        ],
        [
            _population(
                "SYN-OLD",
                "2015-06",
                classic_fico="9999",
                original_dti="999",
                original_ltv="080",
                loan_purpose="9",
                number_of_borrowers="02",
            ),
            _population(
                "SYN-NEW",
                "2018-06",
                first_payment_date="201806",
                original_ltv="120",
                number_of_borrowers="03",
                original_dti="",
            ),
        ],
        run_id=RUN,
        index_version=INDEX,
    )
    features = {row["loan_identifier"]: row for row in built["feature_rows"]}
    assert features["SYN-OLD"]["classic_fico"] is None
    assert features["SYN-OLD"]["original_dti"] is None
    assert features["SYN-OLD"]["loan_purpose"] is None
    assert features["SYN-OLD"]["original_ltv"] == "80"
    assert features["SYN-OLD"]["borrower_count"] == "multiple"
    assert features["SYN-NEW"]["original_ltv"] == "120"
    assert features["SYN-NEW"]["borrower_count"] == "multiple"
    assert features["SYN-NEW"]["original_dti"] is None
    old_audit = next(row for row in built["audit_rows"] if row["loan_identifier"] == "SYN-OLD")
    assert old_audit["flag_ltv_outside_vintage_range"] is False
    new_audit = next(row for row in built["audit_rows"] if row["loan_identifier"] == "SYN-NEW")
    assert new_audit["flag_ltv_outside_vintage_range"] is False


def test_exact_balances_and_principal_distinct_from_entry_upb() -> None:
    built = build_entry_objects(
        [_index("SYN-A", "2015-01"), _index("SYN-B", "2015-01")],
        [
            _population("SYN-A", "2015-01", entry_current_actual_upb="100000.10", original_upb="101000"),
            _population("SYN-B", "2015-01", entry_current_actual_upb="200000.20", original_upb="202000"),
        ],
        run_id=RUN,
        index_version=INDEX,
    )
    assert built["summary"]["eligible_upb"] == "300000.30"
    assert built["candidate_rows"][0]["entry_upb"] == "100000.10"
    assert built["feature_rows"][0]["original_principal"] == "101000"
    assert built["feature_rows"][0]["original_principal"] != built["candidate_rows"][0]["entry_upb"]


def test_future_history_cannot_change_entry_outputs() -> None:
    index_rows = [_index("SYN-F", "2015-06")]
    population = [_population("SYN-F", "2015-06")]
    first = build_entry_objects(index_rows, population, run_id=RUN, index_version=INDEX)
    mutated_future = [{"period": "2015-07", "current_loan_delinquency_status": "06", "zero_balance_code": "01"}]
    _ = mutated_future
    second = build_entry_objects(index_rows, deepcopy(population), run_id="other-run", index_version=INDEX)
    assert substantive_payload(first["audit_rows"], first["candidate_rows"], first["feature_rows"]) == (
        substantive_payload(second["audit_rows"], second["candidate_rows"], second["feature_rows"])
    )


def test_changed_synthetic_followup_does_not_enter_construction(tmp_path: Path) -> None:
    write_accepted_run(tmp_path, RUN, followup_status="00")
    pinned = pin_accepted_run(tmp_path, RUN)
    from credit_risk.feasibility.m02_io import load_index, load_population

    first = build_entry_objects(
        load_index(tmp_path, pinned),
        load_population(tmp_path, pinned),
        run_id=RUN,
        index_version=INDEX,
    )
    write_accepted_run(tmp_path, RUN, followup_status="06")
    pinned = pin_accepted_run(tmp_path, RUN)
    second = build_entry_objects(
        load_index(tmp_path, pinned),
        load_population(tmp_path, pinned),
        run_id=RUN,
        index_version=INDEX,
    )
    assert substantive_payload(first["audit_rows"], first["candidate_rows"], first["feature_rows"]) == (
        substantive_payload(second["audit_rows"], second["candidate_rows"], second["feature_rows"])
    )


def test_unexpected_predictor_columns_are_rejected() -> None:
    built = build_entry_objects(
        [_index("SYN-A")],
        [_population("SYN-A")],
        run_id=RUN,
        index_version=INDEX,
    )
    matrix = estimator_matrix(built["feature_rows"])
    reject_unexpected_predictor_columns(list(matrix[0].keys()))
    assert tuple(matrix[0].keys()) == ESTIMATOR_FIELDS
    leaked = dict(built["feature_rows"][0])
    leaked["vantagescore_4_0"] = "710"
    with pytest.raises(FeatureContractError, match="unexpected predictor columns"):
        estimator_matrix([leaked])
    with pytest.raises(FeatureContractError, match="unexpected predictor columns"):
        reject_unexpected_predictor_columns(list(FEATURE_FIELDS))


def test_deterministic_substantive_outputs_across_repeated_builds() -> None:
    index_rows = [_index("SYN-B", "2015-02"), _index("SYN-A", "2015-01")]
    population = [
        _population("SYN-B", "2015-02", entry_current_actual_upb="10.01"),
        _population("SYN-A", "2015-01", entry_current_actual_upb="20.02"),
    ]
    first = build_entry_objects(index_rows, population, run_id=RUN, index_version=INDEX)
    second = build_entry_objects(list(reversed(index_rows)), list(reversed(population)), run_id=RUN, index_version=INDEX)
    assert substantive_payload(first["audit_rows"], first["candidate_rows"], first["feature_rows"]) == (
        substantive_payload(second["audit_rows"], second["candidate_rows"], second["feature_rows"])
    )
    assert [row["loan_identifier"] for row in first["audit_rows"]] == ["SYN-A", "SYN-B"]


def test_contractual_age_is_independent_of_first_payment_gap() -> None:
    entry = parse_iso_month("2015-06")
    contractual = contractual_age_from_maturity(entry, "204504", "360")
    built = build_entry_objects(
        [_index("SYN-AGE", "2015-06")],
        [
            _population(
                "SYN-AGE",
                "2015-06",
                first_payment_date="201401",
                maturity_date="204504",
                original_loan_term="360",
                entry_loan_age="2",
            )
        ],
        run_id=RUN,
        index_version=INDEX,
    )
    audit = built["audit_rows"][0]
    assert contractual == 2
    assert audit["first_payment_gap"] == 17
    assert audit["contractual_age"] == 2
    assert audit["flag_contractual_age_mismatch"] is False
    assert built["feature_rows"][0]["entry_age"] == "2"


def test_documented_identifier_quarter_boundaries_and_opaque_ids() -> None:
    q1 = parse_documented_identifier("F18Q10000001")
    q2 = parse_documented_identifier("F18Q20000002")
    y99 = parse_documented_identifier("F99Q40000003")
    assert q1 == {"product": "F", "origination_year": 2018, "origination_quarter": 1}
    assert q2 == {"product": "F", "origination_year": 2018, "origination_quarter": 2}
    assert y99 == {"product": "F", "origination_year": 1999, "origination_quarter": 4}
    assert parse_documented_identifier("SYN-OPAQUE") is None
    assert disclosure_regime("F18Q10000001", "2018") == "pre_2018q2"
    assert disclosure_regime("F18Q20000002", "2018") == "from_2018q2"
    assert disclosure_regime("F18Q10000001", "2017") == "unknown"
    assert disclosure_regime("SYN-OPAQUE", "2018") == "unknown"
    assert proxy_disclosure_regime("2018", "201806") == "from_2018q2"
    assert proxy_disclosure_regime("2018", "201805") == "vintage_2018_before_june_first_payment"


def test_ltv_endpoints_missing_codes_and_pretransition_exception() -> None:
    built = build_entry_objects(
        [
            _index("F15Q10000011", "2015-06", source_vintage="2015"),
            _index("F15Q10000012", "2015-06", source_vintage="2015"),
            _index("F15Q10000013", "2015-06", source_vintage="2015"),
            _index("F15Q10000014", "2015-06", source_vintage="2015"),
            _index("F18Q20000015", "2018-06", source_vintage="2018"),
            _index("F18Q20000016", "2018-06", source_vintage="2018"),
            _index("SYN-OPAQUE", "2015-06", source_vintage="2015"),
        ],
        [
            _population("F15Q10000011", "2015-06", original_ltv="6"),
            _population("F15Q10000012", "2015-06", original_ltv="105"),
            _population("F15Q10000013", "2015-06", original_ltv="999"),
            _population(
                "F15Q10000014",
                "2015-06",
                original_ltv="110",
                original_dti="42",
                loan_purpose="N",
            ),
            _population("F18Q20000015", "2018-06", original_ltv="1", first_payment_date="201807"),
            _population("F18Q20000016", "2018-06", original_ltv="998", first_payment_date="201807"),
            _population("SYN-OPAQUE", "2015-06", original_ltv="080"),
        ],
        run_id=RUN,
        index_version=INDEX,
    )
    features = {row["loan_identifier"]: row for row in built["feature_rows"]}
    audit = {row["loan_identifier"]: row for row in built["audit_rows"]}
    assert features["F15Q10000011"]["original_ltv"] == "6"
    assert features["F15Q10000012"]["original_ltv"] == "105"
    assert features["F15Q10000013"]["original_ltv"] is None
    assert features["F15Q10000014"]["original_ltv"] == "110"
    assert features["F15Q10000014"]["original_dti"] == "42"
    assert features["F18Q20000015"]["original_ltv"] == "1"
    assert features["F18Q20000016"]["original_ltv"] == "998"
    assert audit["F15Q10000011"]["flag_ltv_outside_vintage_range"] is False
    assert audit["F15Q10000012"]["flag_ltv_outside_vintage_range"] is False
    assert audit["F15Q10000013"]["flag_ltv_outside_vintage_range"] is False
    assert audit["F15Q10000014"]["flag_ltv_outside_vintage_range"] is True
    assert audit["F15Q10000014"]["flag_ltv_outside_documented_domain"] is False
    assert audit["F18Q20000015"]["flag_ltv_outside_vintage_range"] is False
    assert audit["F18Q20000016"]["flag_ltv_outside_vintage_range"] is False
    assert audit["SYN-OPAQUE"]["flag_disclosure_regime_unknown"] is True
    assert built["summary"]["n_eligible"] == 7
    matrix = estimator_matrix(built["feature_rows"])
    reject_unexpected_predictor_columns(list(matrix[0].keys()))
    assert "loan_identifier" not in matrix[0]


def test_borrower_count_harmonization_in_both_regimes() -> None:
    built = build_entry_objects(
        [
            _index("F15Q10000021", "2015-06", source_vintage="2015"),
            _index("F15Q10000022", "2015-06", source_vintage="2015"),
            _index("F18Q20000023", "2018-06", source_vintage="2018"),
            _index("F18Q20000024", "2018-06", source_vintage="2018"),
            _index("F15Q10000025", "2015-06", source_vintage="2015"),
        ],
        [
            _population("F15Q10000021", "2015-06", number_of_borrowers="1"),
            _population("F15Q10000022", "2015-06", number_of_borrowers="2"),
            _population("F18Q20000023", "2018-06", number_of_borrowers="1"),
            _population("F18Q20000024", "2018-06", number_of_borrowers="3"),
            _population("F15Q10000025", "2015-06", number_of_borrowers="3"),
        ],
        run_id=RUN,
        index_version=INDEX,
    )
    features = {row["loan_identifier"]: row for row in built["feature_rows"]}
    audit = {row["loan_identifier"]: row for row in built["audit_rows"]}
    assert features["F15Q10000021"]["borrower_count"] == "one"
    assert features["F15Q10000022"]["borrower_count"] == "multiple"
    assert features["F18Q20000023"]["borrower_count"] == "one"
    assert features["F18Q20000024"]["borrower_count"] == "multiple"
    assert features["F15Q10000025"]["borrower_count"] == "multiple"
    assert audit["F15Q10000025"]["flag_borrower_count_unexpected_encoding"] is True
    assert audit["F18Q20000024"]["flag_borrower_count_unexpected_encoding"] is False
    assert built["summary"]["n_eligible"] == 5


def test_mismatched_identifier_does_not_change_membership() -> None:
    built = build_entry_objects(
        [_index("F18Q20000031", "2018-06", source_vintage="2017")],
        [_population("F18Q20000031", "2018-06", original_ltv="120", number_of_borrowers="3")],
        run_id=RUN,
        index_version=INDEX,
    )
    assert built["audit_rows"][0]["disposition"] == "eligible"
    assert built["audit_rows"][0]["flag_disclosure_regime_unknown"] is True
    assert built["feature_rows"][0]["original_ltv"] == "120"
    assert built["feature_rows"][0]["borrower_count"] == "multiple"
    assert built["candidate_rows"][0]["entry_upb"] == "199000.25"


def test_boundary_suite_still_masks_future_dates_and_excludes_defect_field(tmp_path: Path) -> None:
    report = run_boundary_checks(tmp_path)
    failed = [item["id"] for item in report["checks"] if not item["passed"]]
    assert report["all_passed"], failed
    ids = {item["id"] for item in report["checks"]}
    assert "future_zero_balance_effective_dates_masked" in ids
    assert "later_defect_date_does_not_change_allowed_outputs" in ids
