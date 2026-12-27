"""Synthetic M0.3 feasibility checks. No private audit reports required."""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal

from credit_risk.feasibility.m03_audit import assemble_loan_rows, summarize_audit, verify_join
from credit_risk.feasibility.m03_calendar import (
    followup_end_month,
    original_2007_history_note,
    supervised_available_month,
    update_windows,
)
from credit_risk.feasibility.m03_eligibility import classify_entry, eligibility_invariant_to_outcomes
from credit_risk.feasibility.m03_labels import primary_label, sensitivity_label
from credit_risk.feasibility.m03_metrics import identification_bounds, money_bounds, parse_money


INDEX_VERSION = "m0.1-entry-v2"
RUN_ID = "synthetic-run"


def _index(loan_id: str, entry_month: str = "2015-06", **overrides) -> dict:
    row = {
        "index_version": INDEX_VERSION,
        "loan_identifier": loan_id,
        "entry_month": entry_month,
        "source_vintage": entry_month[:4],
        "n_performance_rows": "24",
        "n_entry_month_rows": "1",
        "conflicting_first_records": "false",
        "duplicate_first_month_rows": "false",
        "cross_file_duplicate": "false",
        "origination_linked": "true",
    }
    row.update(overrides)
    return row


def _population(loan_id: str, entry_month: str = "2015-06", **overrides) -> dict:
    row = {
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
        "number_of_borrowers": "2",
        "channel": "R",
        "property_type": "SF",
        "number_of_units": "1",
        "postal_code": "12345",
        "entry_month": entry_month,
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


def _followup(loan_id: str, entry_month: str = "2015-06", **overrides) -> dict:
    row = {
        "index_version": INDEX_VERSION,
        "run_id": RUN_ID,
        "audit_version": "m0.2-audit-v1",
        "loan_identifier": loan_id,
        "entry_month": entry_month,
        "provisional_state": "negative",
        "n_followup_rows": "24",
        "exit_code": "",
        "exit_verified_voluntary": "false",
        "flag_zero_history": "false",
        "flag_same_month_event_and_exit": "false",
        "flag_exit_code_01_unverified": "false",
        "flag_other_exit": "false",
        "flag_missing_months": "false",
        "flag_conflicting_duplicates": "false",
    }
    row.update(overrides)
    return row


def _pop_evidence(loan_id: str, entry_month: str = "2015-06") -> dict:
    return {
        "index_version": INDEX_VERSION,
        "run_id": RUN_ID,
        "audit_version": "m0.2-audit-v1",
        "loan_identifier": loan_id,
        "entry_month": entry_month,
        "provisional_state": "needs_review",
    }


def test_january_2008_windows_and_2007_unavailable() -> None:
    windows = update_windows(2008)
    assert windows["T"] == "2007-12"
    assert windows["m"] == "2005-09"
    assert windows["train_start"] == "1999-10"
    assert windows["train_end"] == "2004-09"
    assert windows["cal_start"] == "2004-10"
    assert windows["cal_end"] == "2005-09"
    assert len(windows["train_months"]) == 60
    assert len(windows["cal_months"]) == 12
    assert set(windows["train_months"]).isdisjoint(windows["cal_months"])
    note = original_2007_history_note()
    assert note["windows"]["train_start"] == "1998-10"
    assert note["available"] is False


def test_january_2021_and_december_2023_maturity() -> None:
    windows = update_windows(2021)
    assert windows["T"] == "2020-12"
    assert windows["m"] == "2018-09"
    assert followup_end_month("2023-12") == "2025-12"
    assert supervised_available_month("2023-12") == "2026-03"
    # Early payoff cannot make an October 2018 decision mature for January 2021.
    assert supervised_available_month("2018-10") == "2021-01"
    assert supervised_available_month("2018-10") > "2020-12"


def test_month_boundaries_and_delta_three() -> None:
    windows = update_windows(2015)
    assert windows["cal_start"] == "2011-10"
    assert windows["cal_end"] == "2012-09"
    assert windows["train_end"] == "2011-09"
    zero_lag = update_windows(2015, lag=0)
    assert zero_lag["train_start"] == "2007-01"
    assert zero_lag["cal_end"] == "2012-12"


def test_pre_first_payment_and_same_month_are_eligible() -> None:
    pre = classify_entry(
        _index("SYN-PRE", "2015-06"),
        _population("SYN-PRE", "2015-06", first_payment_date="201507", entry_loan_age="0"),
    )
    same = classify_entry(
        _index("SYN-SAME", "2015-06"),
        _population("SYN-SAME", "2015-06", first_payment_date="201506", entry_loan_age="1"),
    )
    delayed = classify_entry(
        _index("SYN-DELAY", "2015-06"),
        _population("SYN-DELAY", "2015-06", first_payment_date="201501", entry_loan_age="6"),
    )
    assert pre["entry_state"] == "eligible"
    assert same["entry_state"] == "eligible"
    assert delayed["entry_state"] == "eligible"
    assert pre["flag_pre_first_payment"] is True
    assert same["flag_first_payment_same_month"] is True


def test_eligibility_exclusions_and_pending() -> None:
    inactive = classify_entry(
        _index("SYN-INACT"),
        _population("SYN-INACT", entry_zero_balance_code="01", entry_current_actual_upb="0"),
    )
    delinquent = classify_entry(
        _index("SYN-DLQ"),
        _population("SYN-DLQ", entry_delinquency_status="03"),
    )
    modified = classify_entry(
        _index("SYN-MOD"),
        _population("SYN-MOD", entry_modification_flag="Y"),
    )
    pending = classify_entry(
        _index("SYN-PEND"),
        _population("SYN-PEND", entry_delinquency_status="XX"),
    )
    missing_upb = classify_entry(
        _index("SYN-UPB"),
        _population("SYN-UPB", entry_current_actual_upb=""),
    )
    assert inactive["exclusive_reason"] == "inactive_at_entry"
    assert delinquent["exclusive_reason"] == "status_not_00"
    assert modified["exclusive_reason"] == "modified_at_entry"
    assert pending["entry_state"] == "pending"
    assert missing_upb["entry_state"] == "pending"


def test_no_reentry_and_outcomes_do_not_change_eligibility() -> None:
    index_row = _index("SYN-RE", "2015-06")
    population = _population("SYN-RE", "2015-06", entry_delinquency_status="01")
    first = classify_entry(index_row, population)
    later_current = deepcopy(population)
    later_current["entry_delinquency_status"] = "00"
    # A later current report is not an input. The first-month status remains ineligible.
    assert first["entry_state"] == "excluded"
    followup = [{"current_loan_delinquency_status": "00", "period": "2015-07"}]
    assert eligibility_invariant_to_outcomes(index_row, population, followup)
    mutated = [{"current_loan_delinquency_status": "06", "zero_balance_code": "01"}]
    assert eligibility_invariant_to_outcomes(index_row, population, mutated)
    assert classify_entry(index_row, population)["entry_state"] == first["entry_state"]


def test_age_bins_and_exceptions_are_preserved() -> None:
    young = classify_entry(
        _index("SYN-AGE0", "2015-06"),
        _population("SYN-AGE0", first_payment_date="201507", entry_loan_age="0"),
    )
    exception = classify_entry(
        _index("SYN-AGE-EX", "2015-06"),
        _population("SYN-AGE-EX", first_payment_date="201505", entry_loan_age="9"),
    )
    missing = classify_entry(
        _index("SYN-AGE-M", "2015-06"),
        _population("SYN-AGE-M", entry_loan_age=""),
    )
    assert young["age_bin"] == "0"
    assert young["first_payment_gap"] == -1
    assert exception["flag_age_exception"] is True
    assert exception["entry_state"] == "eligible"
    assert missing["age_bin"] == "missing_or_invalid"
    assert missing["entry_state"] == "eligible"


def test_unresolved_bounds_collisions_and_zero_denominators() -> None:
    bounds = identification_bounds(2, 6, 2)
    assert bounds["resolved_incidence"] == "0.25000000"
    assert bounds["lower"] == "0.20000000"
    assert bounds["upper"] == "0.40000000"
    empty = identification_bounds(0, 0, 0)
    assert empty["resolved_incidence"] is None
    assert empty["lower"] is None
    money = money_bounds(Decimal("10.00"), Decimal("0"), Decimal("0"))
    assert money["resolved_incidence"] == "1.00000000"
    zero_money = money_bounds(Decimal("0"), Decimal("0"), Decimal("0"))
    assert zero_money["lower"] is None

    collision = _followup(
        "SYN-COL",
        provisional_state="unresolved",
        flag_same_month_event_and_exit="true",
        exit_code="09",
    )
    earlier_positive = _followup(
        "SYN-POS",
        provisional_state="positive",
        flag_same_month_event_and_exit="true",
    )
    assert primary_label(collision) == "unresolved"
    assert sensitivity_label(collision, eligible=True) == "positive"
    assert sensitivity_label(collision, eligible=False) == "unresolved"
    assert sensitivity_label(earlier_positive, eligible=True) == "positive"


def test_exact_balances_and_audit_reconciliation() -> None:
    index_rows = [
        _index("SYN-A", "2015-01"),
        _index("SYN-B", "2015-01"),
        _index("SYN-C", "2015-02"),
        _index("SYN-D", "2015-02"),
    ]
    population_view = [
        _population("SYN-A", "2015-01", entry_current_actual_upb="100000.10"),
        _population("SYN-B", "2015-01", entry_current_actual_upb="200000.20", entry_loan_age="8"),
        _population(
            "SYN-C",
            "2015-02",
            entry_current_actual_upb="300000.30",
            first_payment_date="201503",
            entry_loan_age="0",
        ),
        _population(
            "SYN-D",
            "2015-02",
            entry_current_actual_upb="0.00",
            entry_zero_balance_code="01",
        ),
    ]
    population_evidence = [_pop_evidence(row["loan_identifier"], row["entry_month"]) for row in index_rows]
    followup_evidence = [
        _followup("SYN-A", "2015-01", provisional_state="positive"),
        _followup("SYN-B", "2015-01", provisional_state="negative", exit_verified_voluntary="true"),
        _followup(
            "SYN-C",
            "2015-02",
            provisional_state="unresolved",
            flag_same_month_event_and_exit="true",
            exit_code="09",
        ),
        _followup("SYN-D", "2015-02", provisional_state="unresolved", flag_zero_history="true"),
    ]
    verify_join(
        index_rows=index_rows,
        population_view=population_view,
        population_evidence=population_evidence,
        followup_evidence=followup_evidence,
        run_id=RUN_ID,
        index_version=INDEX_VERSION,
    )
    rows = assemble_loan_rows(
        index_rows=index_rows,
        population_view=population_view,
        followup_evidence=followup_evidence,
        run_id=RUN_ID,
        index_version=INDEX_VERSION,
    )
    summary = summarize_audit(rows)
    assert summary["n_index"] == 4
    assert summary["n_eligible"] == 3
    assert summary["n_excluded"] == 1
    assert summary["index_upb"] == "600000.60"
    assert summary["eligible_upb"] == "600000.60"
    labels = summary["eligible_labels"]
    assert labels["E"] == 1
    assert labels["resolved_negatives"] == 1
    assert labels["U"] == 1
    assert labels["count_bounds"]["resolved_incidence"] == "0.50000000"
    assert labels["count_bounds"]["lower"] == "0.33333333"
    assert labels["count_bounds"]["upper"] == "0.66666667"
    assert summary["collision_sensitivity"]["collisions"]["eligible"] == 1
    sens = summary["collision_sensitivity"]["eligible_collisions_as_positive"]
    assert sens["E"] == 2
    assert sens["U"] == 0
    assert summary["monthly_reconciliation_ok"] is True
    assert summary["age"]["sensitivity_age_le_6"]["n"] == 2
    amount, missing = parse_money("100000.10")
    assert missing is False
    assert amount == Decimal("100000.10")


def test_overlapping_launches_do_not_multiply_months() -> None:
    from credit_risk.feasibility.m03_contract import LAUNCHES
    from credit_risk.feasibility.m03_calendar import scoring_months

    months_2010 = set(scoring_months("2010-01", "2014-12"))
    months_2008 = set(scoring_months("2008-01", "2012-12"))
    shared = months_2010 & months_2008
    assert "2010-01" in shared
    assert len(shared) == 36
    unique = months_2010 | months_2008
    assert len(unique) == len(months_2008) + len(months_2010) - len(shared)
    launch_2016 = next(item for item in LAUNCHES if item["launch"] == 2016)
    scored = scoring_months(launch_2016["scoring_start"], launch_2016["scoring_end"])
    assert scored[0] == "2016-01"
    assert scored[-1] == "2018-09"
    assert "2018-10" not in scored


def test_modifying_followup_states_leaves_eligibility_counts() -> None:
    index_rows = [_index("SYN-A", "2015-01"), _index("SYN-B", "2015-01")]
    population_view = [
        _population("SYN-A", "2015-01"),
        _population("SYN-B", "2015-01", entry_modification_flag="P"),
    ]
    followup_a = [
        _followup("SYN-A", "2015-01", provisional_state="positive"),
        _followup("SYN-B", "2015-01", provisional_state="negative"),
    ]
    followup_b = [
        _followup("SYN-A", "2015-01", provisional_state="unresolved", flag_other_exit="true", exit_code="02"),
        _followup("SYN-B", "2015-01", provisional_state="positive"),
    ]
    rows_a = assemble_loan_rows(
        index_rows=index_rows,
        population_view=population_view,
        followup_evidence=followup_a,
        run_id=RUN_ID,
        index_version=INDEX_VERSION,
    )
    rows_b = assemble_loan_rows(
        index_rows=index_rows,
        population_view=population_view,
        followup_evidence=followup_b,
        run_id=RUN_ID,
        index_version=INDEX_VERSION,
    )
    summary_a = summarize_audit(rows_a)
    summary_b = summarize_audit(rows_b)
    assert summary_a["n_eligible"] == summary_b["n_eligible"] == 1
    assert summary_a["n_excluded"] == summary_b["n_excluded"] == 1
    assert summary_a["eligible_labels"]["E"] != summary_b["eligible_labels"]["E"]
