"""Synthetic unit tests for M1.2 classify_loan_outcome."""

from __future__ import annotations

import copy
import itertools
import random

import pytest

from credit_risk.analytical_dataset.m1_outcomes import (
    RETURN_FIELDS,
    OutcomeValidationError,
    classify_loan_outcome,
)

ENTRY = "2015-01"
LOAN = "SYN-M12-0001"
IDX = "synthetic-index"


def _row(
    *,
    period: str,
    offset: int,
    status: str = "00",
    upb: str = "100000.00",
    zb: str = "",
    zb_date: str = "",
    loan: str = LOAN,
    entry: str = ENTRY,
) -> dict[str, str]:
    return {
        "index_version": IDX,
        "loan_identifier": loan,
        "entry_month": entry,
        "period": period,
        "months_since_entry": str(offset),
        "current_loan_delinquency_status": status,
        "current_actual_upb": upb,
        "zero_balance_code": zb,
        "zero_balance_effective_date": zb_date,
    }


def _classify(rows: list[dict[str, str]], **kwargs: object) -> dict:
    return classify_loan_outcome(
        loan_identifier=LOAN,
        decision_month=ENTRY,
        followup_rows=rows,
        **kwargs,  # type: ignore[arg-type]
    )


def _months_1_to_24(status: str = "00") -> list[dict[str, str]]:
    base = [
        ("2015-02", 1),
        ("2015-03", 2),
        ("2015-04", 3),
        ("2015-05", 4),
        ("2015-06", 5),
        ("2015-07", 6),
        ("2015-08", 7),
        ("2015-09", 8),
        ("2015-10", 9),
        ("2015-11", 10),
        ("2015-12", 11),
        ("2016-01", 12),
        ("2016-02", 13),
        ("2016-03", 14),
        ("2016-04", 15),
        ("2016-05", 16),
        ("2016-06", 17),
        ("2016-07", 18),
        ("2016-08", 19),
        ("2016-09", 20),
        ("2016-10", 21),
        ("2016-11", 22),
        ("2016-12", 23),
        ("2017-01", 24),
    ]
    return [_row(period=p, offset=o, status=status) for p, o in base]


def test_return_field_keys_exact() -> None:
    out = _classify([])
    assert tuple(out.keys()) == RETURN_FIELDS


def test_horizon_and_availability_year_boundary() -> None:
    out = classify_loan_outcome(
        loan_identifier=LOAN,
        decision_month="2015-01",
        followup_rows=[],
    )
    assert out["horizon_end_month"] == "2017-01"
    assert out["availability_month"] == "2017-04"
    dec2018 = classify_loan_outcome(
        loan_identifier=LOAN,
        decision_month="2018-09",
        followup_rows=[],
    )
    assert dec2018["horizon_end_month"] == "2020-09"
    assert dec2018["availability_month"] == "2020-12"


def test_offsets_0_1_24_25_window() -> None:
    rows = [
        _row(period="2015-01", offset=0, status="03"),
        _row(period="2015-02", offset=1, status="03"),
        _row(period="2017-01", offset=24, status="04"),
        _row(period="2017-02", offset=25, status="03"),
    ]
    out = _classify(rows)
    assert out["outcome_state"] == "E"
    assert out["binary_label"] == 1
    assert out["first_event_offset"] == "1"
    assert out["first_event_status"] == "03"
    assert out["flag_out_of_window_rows_ignored"] == "true"


def test_unsorted_rows_invariant() -> None:
    rows = _months_1_to_24()
    rows[3] = _row(period="2015-05", offset=4, status="03")
    shuffled = rows[:]
    random.Random(7).shuffle(shuffled)
    a = _classify(rows)
    b = _classify(shuffled)
    assert a == b
    assert a["outcome_state"] == "E"


def test_cure_after_event_stays_positive() -> None:
    rows = _months_1_to_24()
    rows[5] = _row(period="2015-07", offset=6, status="03")
    rows[8] = _row(period="2015-10", offset=9, status="00")
    out = _classify(rows)
    assert out["outcome_state"] == "E"
    assert out["first_event_offset"] == "6"
    assert out["flag_cure_after_event"] == "true"


def test_event_before_gap_onset_uncertain() -> None:
    rows = [
        _row(period="2015-04", offset=3, status="03"),
        _row(period="2015-06", offset=5, status="00"),
    ]
    out = _classify(rows)
    assert out["outcome_state"] == "E"
    assert out["onset_uncertain"] == "true"


def test_gap_without_event_missing_history() -> None:
    rows = _months_1_to_24()
    rows = [r for r in rows if r["months_since_entry"] != "5"]
    out = _classify(rows)
    assert out["outcome_state"] == "U"
    assert out["binary_label"] is None
    assert out["primary_reason"] == "missing_history"
    assert out["flag_missing_history"] == "true"


def test_verified_early_payoff_negative() -> None:
    rows = [
        _row(period=f"2015-{m:02d}", offset=i, status="00")
        for i, m in enumerate(range(2, 8), start=1)
    ]
    rows[-1] = _row(
        period="2015-07",
        offset=6,
        status="00",
        zb="01",
        zb_date="201507",
    )
    out = _classify(rows)
    assert out["outcome_state"] == "N"
    assert out["binary_label"] == 0
    assert out["primary_reason"] == "verified_early_payoff_or_maturity"
    assert out["early_payoff"] == "true"
    assert out["exit_code"] == "01"


def test_unverified_code_01_unresolved() -> None:
    rows = [
        _row(period=f"2015-{m:02d}", offset=i, status="00")
        for i, m in enumerate(range(2, 8), start=1)
    ]
    rows[-1] = _row(period="2015-07", offset=6, status="00", zb="01", zb_date="")
    out = _classify(rows)
    assert out["outcome_state"] == "U"
    assert out["primary_reason"] == "unverified_voluntary_exit"
    assert out["flag_unverified_voluntary_exit"] == "true"


def test_masked_effective_date_stays_stored_blank_verification() -> None:
    rows = [_row(period="2015-02", offset=1, status="00", zb="01", zb_date="$$$$$$")]
    out = _classify(rows)
    assert out["exit_effective_date"] == "$$$$$$"
    assert out["outcome_state"] == "U"
    assert out["flag_inconsistent_effective_date"] == "true"


def test_missing_history_empty_followup() -> None:
    out = _classify([])
    assert out["outcome_state"] == "U"
    assert out["binary_label"] is None
    assert out["primary_reason"] == "missing_history"
    assert out["flag_missing_history"] == "true"


def test_ra_and_xx_unresolved() -> None:
    out_ra = _classify([_row(period="2015-02", offset=1, status="RA")])
    assert out_ra["outcome_state"] == "U"
    assert out_ra["flag_special_status_ra"] == "true"
    assert out_ra["primary_reason"] == "missing_history"

    out_xx = _classify([_row(period="2015-02", offset=1, status="XX")])
    assert out_xx["flag_special_status_xx"] == "true"


def test_conflicting_duplicates_unresolved() -> None:
    rows = _months_1_to_24()
    dup = copy.deepcopy(rows[0])
    dup["current_loan_delinquency_status"] = "03"
    rows.append(dup)
    out = _classify(rows)
    assert out["flag_conflicting_duplicates"] == "true"
    assert out["outcome_state"] == "U"
    assert out["primary_reason"] == "conflicting_duplicates"


def test_status_03_vs_exit_code_03() -> None:
    event_only = [_row(period="2015-02", offset=1, status="03")]
    assert _classify(event_only)["flag_status_03_vs_exit_03"] == "false"

    both = [_row(period="2015-02", offset=1, status="03", zb="03", zb_date="201502")]
    out = _classify(both)
    assert out["flag_status_03_vs_exit_03"] == "true"
    assert out["unresolved_collision"] == "true"
    assert out["outcome_state"] == "U"


def test_same_month_collision_without_prior_positive() -> None:
    rows = [_row(period="2015-02", offset=1, status="03", zb="02", zb_date="201502")]
    out = _classify(rows)
    assert out["outcome_state"] == "U"
    assert out["primary_reason"] == "same_month_event_exit"
    assert out["unresolved_collision"] == "true"
    assert out["flag_same_month_event_and_exit"] == "true"


def test_collision_with_earlier_positive_stays_e() -> None:
    rows = [_row(period="2015-02", offset=1, status="03")]
    rows.append(
        _row(
            period="2015-08",
            offset=7,
            status="03",
            zb="01",
            zb_date="201508",
        )
    )
    out = _classify(rows)
    assert out["outcome_state"] == "E"
    assert out["binary_label"] == 1
    assert out["unresolved_collision"] == "false"
    assert out["flag_same_month_event_and_exit"] == "true"
    assert out["primary_reason"] == "confirmed_event"


def test_apparent_event_after_exit() -> None:
    rows = [
        _row(period="2015-02", offset=1, status="00"),
        _row(period="2015-03", offset=2, status="00", zb="02", zb_date="201503"),
        _row(period="2015-04", offset=3, status="03"),
    ]
    out = _classify(rows)
    assert out["flag_event_after_exit"] == "true"
    assert out["outcome_state"] == "U"


def test_complete_event_free_horizon_month_24() -> None:
    out = _classify(_months_1_to_24())
    assert out["outcome_state"] == "N"
    assert out["binary_label"] == 0
    assert out["primary_reason"] == "complete_event_free_horizon"
    assert out["early_payoff"] == "false"


def test_early_evidence_does_not_change_horizon_bounds() -> None:
    rows = [_row(period="2015-02", offset=1, status="03")]
    out = _classify(rows)
    assert out["horizon_end_month"] == "2017-01"
    assert out["availability_month"] == "2017-04"


def test_u_binary_label_is_none() -> None:
    out = _classify([])
    assert out["outcome_state"] == "U"
    assert out["binary_label"] is None


def test_zero_upb_alone_not_exit() -> None:
    rows = [_row(period="2015-02", offset=1, status="00", upb="0.00")]
    out = _classify(rows)
    assert out["exit_code"] == ""
    assert out["outcome_state"] == "U"


def test_validation_blank_loan_id() -> None:
    with pytest.raises(OutcomeValidationError):
        classify_loan_outcome(
            loan_identifier="  ",
            decision_month=ENTRY,
            followup_rows=[],
        )


def test_validation_inconsistent_months_since_entry() -> None:
    bad = [_row(period="2015-02", offset=99, status="00")]
    with pytest.raises(OutcomeValidationError):
        _classify(bad)


def test_validation_missing_required_key() -> None:
    row = _row(period="2015-02", offset=1)
    del row["period"]
    with pytest.raises(OutcomeValidationError):
        _classify([row])


def test_empty_status_cannot_complete_negative() -> None:
    rows = _months_1_to_24()
    rows[10] = _row(period="2015-12", offset=11, status="")
    out = _classify(rows)
    assert out["outcome_state"] == "U"
    assert out["binary_label"] is None
    assert out["flag_unknown_status"] == "true"
    assert out["primary_reason"] == "special_or_unknown_status"


def test_verified_exit_at_month_24_is_full_horizon_negative() -> None:
    rows = _months_1_to_24()
    rows[-1] = _row(
        period="2017-01",
        offset=24,
        status="00",
        zb="01",
        zb_date="201701",
    )
    out = _classify(rows)
    assert out["outcome_state"] == "N"
    assert out["primary_reason"] == "complete_event_free_horizon"
    assert out["early_payoff"] == "false"
    assert out["exit_offset"] == "24"


def test_month_24_exit_alone_cannot_establish_negative() -> None:
    rows = [
        _row(
            period="2017-01",
            offset=24,
            status="00",
            zb="01",
            zb_date="201701",
        )
    ]
    out = _classify(rows)
    assert out["outcome_state"] == "U"
    assert out["binary_label"] is None
    assert out["early_payoff"] == "false"
    assert out["flag_missing_history"] == "true"


def _base_months_1_to_5() -> list[dict[str, str]]:
    return [
        _row(period=period, offset=offset)
        for offset, period in enumerate(
            ["2015-02", "2015-03", "2015-04", "2015-05", "2015-06"],
            start=1,
        )
    ]


def _classify_all_orders(
    prefix: list[dict[str, str]],
    duplicates: list[dict[str, str]],
    suffix: list[dict[str, str]] | None = None,
) -> list[dict]:
    suffix = suffix or []
    results = []
    for order in itertools.permutations(duplicates):
        results.append(_classify(prefix + list(order) + suffix))
    return results


def _assert_same_full_result(results: list[dict]) -> dict:
    first = results[0]
    for other in results[1:]:
        assert other == first
    return first


def test_conflicting_exit_codes_09_and_02_are_order_independent() -> None:
    copies = [
        _row(period="2015-07", offset=6, status="00", zb="09", zb_date="201507"),
        _row(period="2015-07", offset=6, status="00", zb="02", zb_date="201507"),
    ]
    out = _assert_same_full_result(_classify_all_orders(_base_months_1_to_5(), copies))
    assert out["outcome_state"] == "U"
    assert out["binary_label"] is None
    assert out["primary_reason"] == "other_exit"
    assert out["exit_month"] == "2015-07"
    assert out["exit_offset"] == "6"
    assert out["exit_code"] == ""
    assert out["exit_effective_date"] == "201507"
    assert out["early_payoff"] == "false"
    assert out["unresolved_collision"] == "false"
    assert out["flag_duplicate_months"] == "true"
    assert out["flag_conflicting_duplicates"] == "true"
    assert out["flag_other_exit"] == "true"
    assert copies[0]["current_loan_delinquency_status"] == "00"
    assert copies[0]["zero_balance_code"] != copies[0]["current_loan_delinquency_status"]


def test_conflicting_exit_01_and_other_code_are_order_independent() -> None:
    copies = [
        _row(period="2015-07", offset=6, status="00", zb="01", zb_date="201507"),
        _row(period="2015-07", offset=6, status="00", zb="09", zb_date="201507"),
    ]
    out = _assert_same_full_result(_classify_all_orders(_base_months_1_to_5(), copies))
    assert out["outcome_state"] == "U"
    assert out["binary_label"] is None
    assert out["exit_month"] == "2015-07"
    assert out["exit_offset"] == "6"
    assert out["exit_code"] == ""
    assert out["early_payoff"] == "false"
    assert out["flag_other_exit"] == "true"
    assert out["flag_missing_history"] == "true"


def test_exit_versus_no_exit_leaves_disputed_tuple_unknown() -> None:
    copies = [
        _row(period="2015-07", offset=6, status="00"),
        _row(period="2015-07", offset=6, status="00", zb="09", zb_date="201507"),
    ]
    out = _assert_same_full_result(_classify_all_orders(_base_months_1_to_5(), copies))
    assert out["outcome_state"] == "U"
    assert out["binary_label"] is None
    assert out["primary_reason"] == "other_exit"
    assert out["exit_month"] == ""
    assert out["exit_offset"] == ""
    assert out["exit_code"] == ""
    assert out["exit_effective_date"] == ""
    assert out["early_payoff"] == "false"
    assert out["flag_conflicting_duplicates"] == "true"
    assert out["flag_other_exit"] == "true"


def test_conflicting_effective_dates_leave_date_unknown() -> None:
    copies = [
        _row(period="2015-07", offset=6, status="00", zb="09", zb_date="201507"),
        _row(period="2015-07", offset=6, status="00", zb="09", zb_date="201506"),
    ]
    out = _assert_same_full_result(_classify_all_orders(_base_months_1_to_5(), copies))
    assert out["outcome_state"] == "U"
    assert out["exit_month"] == "2015-07"
    assert out["exit_offset"] == "6"
    assert out["exit_code"] == "09"
    assert out["exit_effective_date"] == ""
    assert out["flag_conflicting_duplicates"] == "true"


def test_identical_duplicate_exits_are_one_observation() -> None:
    copies = [
        _row(period="2015-07", offset=6, status="00", zb="01", zb_date="201507"),
        _row(period="2015-07", offset=6, status="00", zb="01", zb_date="201507"),
    ]
    out = _assert_same_full_result(_classify_all_orders(_base_months_1_to_5(), copies))
    assert out["outcome_state"] == "N"
    assert out["binary_label"] == 0
    assert out["primary_reason"] == "verified_early_payoff_or_maturity"
    assert out["exit_code"] == "01"
    assert out["exit_offset"] == "6"
    assert out["early_payoff"] == "true"
    assert out["flag_duplicate_months"] == "true"
    assert out["flag_conflicting_duplicates"] == "false"


def test_confirmed_event_before_conflicting_exits_stays_positive() -> None:
    prefix = [
        _row(period="2015-02", offset=1, status="03"),
        _row(period="2015-03", offset=2),
        _row(period="2015-04", offset=3),
        _row(period="2015-05", offset=4),
        _row(period="2015-06", offset=5),
    ]
    copies = [
        _row(period="2015-07", offset=6, status="00", zb="09", zb_date="201507"),
        _row(period="2015-07", offset=6, status="00", zb="02", zb_date="201507"),
    ]
    out = _assert_same_full_result(_classify_all_orders(prefix, copies))
    assert out["outcome_state"] == "E"
    assert out["binary_label"] == 1
    assert out["primary_reason"] == "confirmed_event"
    assert out["first_event_offset"] == "1"
    assert out["exit_code"] == ""
    assert out["early_payoff"] == "false"


def test_three_row_conflicting_exit_permutations_match() -> None:
    copies = [
        _row(period="2015-07", offset=6, status="00", zb="09", zb_date="201507"),
        _row(period="2015-07", offset=6, status="00", zb="02", zb_date="201507"),
        _row(period="2015-07", offset=6, status="00", zb="09", zb_date="201507"),
    ]
    results = _classify_all_orders(_base_months_1_to_5(), copies)
    assert len(results) == 6
    out = _assert_same_full_result(results)
    assert out["exit_code"] == ""
    assert out["exit_month"] == "2015-07"
    assert out["exit_offset"] == "6"
    assert out["outcome_state"] == "U"


def test_later_status_after_disputed_exit_is_not_promoted() -> None:
    prefix = [
        _row(period="2015-02", offset=1),
        _row(period="2015-03", offset=2),
        _row(period="2015-04", offset=3),
    ]
    copies = [
        _row(period="2015-05", offset=4, status="00"),
        _row(period="2015-05", offset=4, status="00", zb="09", zb_date="201505"),
    ]
    suffix = [_row(period="2015-09", offset=8, status="03")]
    out = _assert_same_full_result(_classify_all_orders(prefix, copies, suffix))
    assert out["outcome_state"] == "U"
    assert out["binary_label"] is None
    assert out["first_event_offset"] == ""
    assert out["exit_code"] == ""
    assert out["flag_event_after_exit"] == "true"
    assert out["unresolved_collision"] == "false"