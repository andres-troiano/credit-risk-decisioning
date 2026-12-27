"""Synthetic tests for M0.2 population audit."""

from __future__ import annotations

import json

import pytest

from credit_risk.feasibility.m02_contract import PINNED_INDEX_VERSION, POPULATION_EVIDENCE_FIELDS
from credit_risk.feasibility.m02_population import (
    audit_population,
    audit_population_loan,
    summarize_population,
)

RUN_ID = "synthetic-run"
INDEX_VERSION = PINNED_INDEX_VERSION


def _index(
    loan_id: str,
    entry_month: str = "2015-06",
    *,
    linked: bool = True,
    conflicting: bool = False,
    duplicate_first: bool = False,
    vintage: str = "2015",
) -> dict:
    return {
        "index_version": INDEX_VERSION,
        "loan_identifier": loan_id,
        "entry_month": entry_month,
        "source_vintage": vintage,
        "n_performance_rows": 24,
        "n_entry_month_rows": 1,
        "conflicting_first_records": conflicting,
        "duplicate_first_month_rows": duplicate_first,
        "cross_file_duplicate": False,
        "origination_linked": linked,
    }


def _population(loan_id: str, entry_month: str = "2015-06", **overrides) -> dict:
    base = {
        "index_version": INDEX_VERSION,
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
        "entry_month": entry_month,
        "entry_current_actual_upb": "199000",
        "entry_delinquency_status": "00",
        "entry_loan_age": "2",
        "entry_remaining_months_to_legal_maturity": "359",
        "entry_modification_flag": "",
        "entry_zero_balance_code": "",
        "entry_zero_balance_effective_date": "",
        "origination_linked": True,
        "entry_row_count": 1,
        "conflicting_first_records": False,
        "duplicate_first_month_rows": False,
    }
    base.update(overrides)
    return base


def test_unambiguous_current_passes_basic_checks():
    idx = _index("LOAN_PASS")
    pop = _population("LOAN_PASS", first_payment_date="201505", entry_loan_age="2")
    ev = audit_population_loan(idx, pop, run_id=RUN_ID)
    assert ev["provisional_state"] == "passes_basic_checks"
    assert ev["entry_month"] == "2015-06"
    assert ev["flag_status_00"] == "true"
    assert ev["flag_delayed_entry_after_first_payment"] == "false"


def test_first_payment_same_month_needs_review():
    idx = _index("LOAN_SAME")
    pop = _population(
        "LOAN_SAME",
        entry_month="2015-06",
        first_payment_date="201506",
        entry_loan_age="1",
    )
    ev = audit_population_loan(idx, pop, run_id=RUN_ID)
    assert ev["provisional_state"] == "needs_review"
    assert ev["flag_first_payment_same_month_as_entry"] == "true"
    assert ev["provisional_state"] != "fails_basic_checks"


def test_pre_first_payment_status_00_needs_review():
    idx = _index("LOAN_PREFIRST")
    pop = _population(
        "LOAN_PREFIRST",
        entry_month="2015-06",
        first_payment_date="201507",
        entry_delinquency_status="00",
    )
    ev = audit_population_loan(idx, pop, run_id=RUN_ID)
    assert ev["provisional_state"] == "needs_review"
    assert ev["flag_pre_first_payment_entry"] == "true"
    assert ev["flag_status_00_pre_first_payment"] == "true"


def test_inactive_zero_balance_fails():
    ev = audit_population_loan(
        _index("LOAN_ZB"),
        _population("LOAN_ZB", entry_zero_balance_code="01"),
        run_id=RUN_ID,
    )
    assert ev["provisional_state"] == "fails_basic_checks"
    assert ev["flag_inactive_zero_balance_at_entry"] == "true"


def test_nonpositive_upb_fails():
    ev = audit_population_loan(
        _index("LOAN_NEG"),
        _population("LOAN_NEG", entry_current_actual_upb="0"),
        run_id=RUN_ID,
    )
    assert ev["provisional_state"] == "fails_basic_checks"
    assert ev["flag_nonpositive_entry_upb"] == "true"


def test_missing_upb_needs_review_and_summary_count():
    ev = audit_population_loan(
        _index("LOAN_NO_UPB"),
        _population("LOAN_NO_UPB", entry_current_actual_upb=""),
        run_id=RUN_ID,
    )
    assert ev["provisional_state"] == "needs_review"
    assert ev["entry_upb_missing"] is True
    summary = summarize_population([ev], [_population("LOAN_NO_UPB", entry_current_actual_upb="")])
    assert summary["n_missing_upb"] == 1


def test_delinquent_status_03_fails():
    ev = audit_population_loan(
        _index("LOAN_DQ"),
        _population("LOAN_DQ", entry_delinquency_status="03"),
        run_id=RUN_ID,
    )
    assert ev["flag_entry_status_delinquent"] == "true"
    assert ev["provisional_state"] == "fails_basic_checks"


def test_status_xx_needs_review():
    ev = audit_population_loan(
        _index("LOAN_XX"),
        _population("LOAN_XX", entry_delinquency_status="XX"),
        run_id=RUN_ID,
    )
    assert ev["flag_unknown_or_missing_status"] == "true"
    assert ev["provisional_state"] == "needs_review"


@pytest.mark.parametrize(
    "mod_flag,current,prior",
    [
        ("Y", "true", "false"),
        ("P", "false", "true"),
    ],
)
def test_modification_at_entry_needs_review(mod_flag, current, prior):
    ev = audit_population_loan(
        _index("LOAN_MOD"),
        _population("LOAN_MOD", entry_modification_flag=mod_flag),
        run_id=RUN_ID,
    )
    assert ev["provisional_state"] == "needs_review"
    assert ev[f"flag_modified_{'current' if mod_flag == 'Y' else 'prior'}"] == "true"


def test_missing_codes_on_features():
    pop = _population(
        "LOAN_MISS",
        classic_fico="9999",
        original_ltv="999",
        original_dti="999",
        occupancy_status="9",
        loan_purpose="9",
        number_of_borrowers="99",
    )
    table = summarize_population([], [pop])["feature_availability"]
    by_name = {row["feature"]: row for row in table}
    assert by_name["origination_credit_score_classic_fico"]["n_missing_code"] == 1
    assert by_name["original_ltv"]["n_missing_code"] == 1
    assert by_name["occupancy"]["n_missing_code"] == 1


def test_overlapping_modified_and_delayed_entry():
    idx = _index("LOAN_OVERLAP")
    pop = _population(
        "LOAN_OVERLAP",
        first_payment_date="201502",
        entry_loan_age="4",
        entry_modification_flag="Y",
    )
    ev = audit_population_loan(idx, pop, run_id=RUN_ID)
    assert ev["flag_modified_current"] == "true"
    assert ev["flag_delayed_entry_after_first_payment"] == "true"
    assert ev["provisional_state"] == "needs_review"


def test_conflicting_first_records_fails():
    ev = audit_population_loan(
        _index("LOAN_CONF", conflicting=True),
        _population("LOAN_CONF"),
        run_id=RUN_ID,
    )
    assert ev["provisional_state"] == "fails_basic_checks"


def test_entry_month_preserved_when_failing():
    ev = audit_population_loan(
        _index("LOAN_KEEP_MONTH", entry_month="2012-03"),
        _population("LOAN_KEEP_MONTH", entry_delinquency_status="03"),
        run_id=RUN_ID,
    )
    assert ev["entry_month"] == "2012-03"
    assert ev["provisional_state"] == "fails_basic_checks"


def test_evidence_keys_exact_contract():
    ev = audit_population_loan(_index("LOAN_KEYS"), _population("LOAN_KEYS"), run_id=RUN_ID)
    assert set(ev.keys()) == set(POPULATION_EVIDENCE_FIELDS)


def test_vantage_not_classic_fico():
    pop = _population("LOAN_VS", classic_fico="9999", vantagescore_4_0="710")
    table = summarize_population([], [pop])["feature_availability"]
    by_name = {row["feature"]: row for row in table}
    assert by_name["origination_credit_score_classic_fico"]["n_present"] == 0
    assert by_name["origination_credit_score_vantagescore_4_0"]["n_present"] == 1


def test_summary_has_no_loan_identifiers():
    rows = [
        audit_population_loan(_index(f"L{i}"), _population(f"L{i}"), run_id=RUN_ID)
        for i in range(3)
    ]
    summary = summarize_population(rows, [_population(f"L{i}") for i in range(3)])
    blob = json.dumps(summary)
    assert "LOAN_" not in blob
    assert "loan_identifier" not in blob


def test_missing_population_row_still_emits_evidence():
    idx = _index("LOAN_MISSING_POP")
    evidence, summary = audit_population([idx], [], run_id=RUN_ID)
    assert len(evidence) == 1
    assert evidence[0]["loan_identifier"] == "LOAN_MISSING_POP"
    assert summary["n"] == 1