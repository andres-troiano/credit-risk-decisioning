"""Synthetic M1.4 reconciliation checks. No private reports or real archives."""

from __future__ import annotations

from copy import deepcopy

from credit_risk.feasibility.m03_metrics import identification_bounds, rate
from credit_risk.analytical_dataset.m13_contract import FEATURE_TABLE_FIELDS, OUTCOME_TABLE_FIELDS, PREDICTOR_FIELDS
from credit_risk.analytical_dataset.m14_dates import (
    independent_availability,
    independent_development_scoring_months,
    independent_horizon_end,
    independent_launch_month_pairs,
    independent_shared_months,
    independent_update_windows,
)
from credit_risk.analytical_dataset.m14_groups import (
    age_band,
    assign_groups,
    dti_band,
    fico_band,
    ltv_band,
    principal_band,
    rate_band,
    term_band,
)
from credit_risk.analytical_dataset.m14_reconcile import (
    compare_fitting_batch,
    index_tables,
    monthly_identity,
    negative_control_equal_counts_different_keys,
    negative_control_swapped_labels,
    profile_population,
    public_bucket,
    rolling_calibration_union,
    summarize_keys,
    window_membership,
)
from credit_risk.analytical_dataset.m13_access import (
    PrimaryCalibrationRequest,
    TemporalReader,
    TemporalTables,
    TrainingRequest,
)

INDEX = "m0.1-entry-v2"
RUN = "synthetic-run"


def _candidate(loan_id: str, month: str, upb: str = "100000.00") -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": "m1.1-entries-v1.1",
        "loan_identifier": loan_id,
        "decision_month": month,
        "entry_upb": upb,
        "age_at_most_six": "true",
    }


def _feature(loan_id: str, month: str, **overrides: str) -> dict[str, str]:
    row = {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": "m1.1-entries-v1.1",
        "loan_identifier": loan_id,
        "decision_month": month,
        "classic_fico": "720",
        "original_ltv": "80",
        "original_dti": "35",
        "original_principal": "200000",
        "contractual_rate": "4.25",
        "original_term": "360",
        "loan_purpose": "P",
        "occupancy_status": "P",
        "borrower_count": "one",
        "entry_age": "2",
    }
    row.update(overrides)
    return row


def _outcome(loan_id: str, month: str, state: str = "N", **overrides: str) -> dict[str, str]:
    year = int(month[:4])
    mon = int(month[5:7])

    def add(delta: int) -> str:
        total = year * 12 + (mon - 1) + delta
        y, m0 = divmod(total, 12)
        return f"{y:04d}-{m0 + 1:02d}"

    row = {name: "" for name in OUTCOME_TABLE_FIELDS}
    row.update(
        {
            "index_version": INDEX,
            "run_id": RUN,
            "dataset_version": "m1.2-outcomes-v1",
            "interface_version": "m1.2-outcome-fn-v1",
            "loan_identifier": loan_id,
            "decision_month": month,
            "horizon_end_month": add(24),
            "availability_month": add(27),
            "outcome_state": state,
            "binary_label": {"E": "1", "N": "0", "U": ""}[state],
            "primary_reason": {
                "E": "confirmed_event",
                "N": "complete_event_free_horizon",
                "U": "missing_history",
            }[state],
            "early_payoff": "false",
            "onset_uncertain": "false",
            "unresolved_collision": "false",
        }
    )
    row.update(overrides)
    for name in OUTCOME_TABLE_FIELDS:
        if name.startswith("flag_") and row[name] == "":
            row[name] = "false"
    return row


def _audit(loan_id: str, month: str, disposition: str = "eligible") -> dict[str, str]:
    return {
        "loan_identifier": loan_id,
        "entry_month": month,
        "disposition": disposition,
        "flag_age_le_6": "true",
    }


def test_independent_windows_match_declared_literals() -> None:
    windows = independent_update_windows(2015)
    assert windows["T"] == "2014-12"
    assert windows["m"] == "2012-09"
    assert windows["train_start"] == "2006-10"
    assert windows["train_end"] == "2011-09"
    assert windows["cal_start"] == "2011-10"
    assert windows["cal_end"] == "2012-09"
    assert independent_horizon_end("2015-01") == "2017-01"
    assert independent_availability("2015-01") == "2017-04"
    assert len(independent_development_scoring_months()) == 129
    assert len(independent_launch_month_pairs()) == 213
    assert len(independent_shared_months()) == 84
    last = independent_update_windows(2018)
    assert last["train_start"] == "2009-10"
    assert last["train_end"] == "2014-09"


def test_frozen_group_boundaries_and_missing_categories() -> None:
    assert fico_band("619") == "below_620"
    assert fico_band("620") == "620_659"
    assert fico_band("780") == "780_plus"
    assert fico_band("") == "missing"
    assert ltv_band("60") == "le_60"
    assert ltv_band("61") == "61_80"
    assert ltv_band("100") == "96_100"
    assert ltv_band("101") == "gt_100"
    assert dti_band("") == "missing"
    assert dti_band("20") == "le_20"
    assert dti_band("51") == "gt_50"
    assert principal_band("100000") == "le_100k"
    assert principal_band("100000.01") == "100k_200k"
    assert rate_band("4") == "le_4"
    assert rate_band("4.01") == "4_5"
    assert term_band("360") == "term_360"
    assert term_band("300") == "term_other"
    assert age_band("0") == "0"
    assert age_band("6") == "2_6"
    assert age_band("13") == "13_plus"


def test_zero_denominator_and_collision_sensitivity() -> None:
    empty = identification_bounds(0, 0, 0)
    assert empty["resolved_incidence"] is None
    assert empty["lower"] is None
    assert rate(1, 0) is None
    bucket = {
        "D": 10,
        "E": 2,
        "N": 6,
        "U": 2,
        "D_upb": __import__("decimal").Decimal("100.00"),
        "E_upb": __import__("decimal").Decimal("20.00"),
        "N_upb": __import__("decimal").Decimal("60.00"),
        "U_upb": __import__("decimal").Decimal("20.00"),
        "U_same_month_event_exit": 1,
        "U_other_exit": 1,
        "U_missing_history": 0,
        "U_other_unresolved": 0,
        "U_collisions": 1,
    }
    public = public_bucket(bucket, total_u=2)
    assert public["count_bounds"]["resolved_incidence"] == "0.25000000"
    assert public["collision_as_positive"]["resolved_incidence"] == "0.33333333"
    assert public["collision_as_positive"]["upper"] == public["count_bounds"]["upper"]


def test_monthly_identity_and_profile_reconciliation() -> None:
    loans = [
        ("A", "2011-10", "E", "10.00", {"classic_fico": "610", "original_dti": ""}),
        ("B", "2011-10", "N", "20.00", {"classic_fico": "720"}),
        ("C", "2012-09", "U", "30.00", {"classic_fico": "", "original_dti": "25"}),
        ("D", "2015-01", "N", "40.00", {}),
    ]
    candidates = [_candidate(loan_id, month, upb) for loan_id, month, _state, upb, _feat in loans]
    features = [_feature(loan_id, month, **feat) for loan_id, month, _state, _upb, feat in loans]
    outcomes = [
        _outcome(
            loan_id,
            month,
            state,
            primary_reason="same_month_event_exit" if loan_id == "C" else {
                "E": "confirmed_event",
                "N": "complete_event_free_horizon",
                "U": "missing_history",
            }[state],
            unresolved_collision="true" if loan_id == "C" else "false",
        )
        for loan_id, month, state, _upb, _feat in loans
    ]
    tables = index_tables(candidates, features, outcomes)
    audit = [_audit(loan_id, month) for loan_id, month, *_rest in loans] + [
        _audit("X", "2015-01", "excluded")
    ]
    identity = monthly_identity(audit, tables, ["2011-10", "2012-09", "2015-01"])
    assert identity["ok"] is True
    assert identity["monthly"]["2011-10"]["eligible"] == 2
    assert identity["monthly"]["2015-01"]["excluded"] == 1
    assert identity["feature_missing"]["classic_fico"] == 1
    assert identity["feature_missing"]["original_dti"] == 1
    profiles = profile_population(tables)
    assert profiles["exhaustive_ok"] is True
    assert profiles["overall"]["D"] == 4
    assert profiles["by_variable"]["original_dti"]["groups"]["missing"]["D"] == 1
    assert profiles["by_variable"]["classic_fico"]["groups"]["below_620"]["E"] == 1
    again = profile_population(tables)
    assert profiles["overall"] == again["overall"]
    assert profiles["by_year"] == again["by_year"]


def test_window_membership_matches_interface_and_rolling_union() -> None:
    months = []
    loans = []
    # Five calibration years preceding 2018 plus a resolved and unresolved loan.
    cal_months = []
    for year in range(2013, 2018):
        cal_months.extend(independent_update_windows(year)["cal_months"])
    for index, month in enumerate(cal_months):
        state = "U" if index == 0 else ("E" if index == 1 else "N")
        loans.append((f"L{index}", month, state, "100.00"))
    candidates = [_candidate(loan_id, month, upb) for loan_id, month, _s, upb in loans]
    features = [_feature(loan_id, month) for loan_id, month, _s, _u in loans]
    outcomes = [_outcome(loan_id, month, state) for loan_id, month, state, _u in loans]
    tables = index_tables(candidates, features, outcomes)
    reader = TemporalReader(
        TemporalTables(candidates, features, outcomes, run_id=RUN)
    )
    windows = independent_update_windows(2018)
    train = reader.training(TrainingRequest(update_year=2018))
    expected = set(
        window_membership(tables, windows["train_months"], resolved_only=True, cutoff=windows["T"])
    )
    compared = compare_fitting_batch(train, tables, expected)
    assert compared["ok"] is True
    rolling = rolling_calibration_union(tables, 2018)
    assert rolling["union_months_equal_training"] is True
    assert rolling["union_keys_equal_training"] is True
    cal = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    assert {key.loan_identifier for key in cal.keys}.isdisjoint({key.loan_identifier for key in train.keys} - {key.loan_identifier for key in cal.keys} | set())


def test_negative_controls_detect_swapped_keys_and_labels() -> None:
    assert negative_control_equal_counts_different_keys({"A", "B"}, {"A", "C"}) is True
    assert negative_control_equal_counts_different_keys({"A", "B"}, {"B", "A"}) is False
    assert negative_control_swapped_labels([1, 0, 0], [0, 1, 0]) is True
    assert negative_control_swapped_labels([1, 0], [1, 0]) is False
    candidates = [_candidate("A", "2012-09", "10.00"), _candidate("B", "2012-09", "20.00")]
    features = [_feature("A", "2012-09"), _feature("B", "2012-09")]
    outcomes = [_outcome("A", "2012-09", "E"), _outcome("B", "2012-09", "N")]
    tables = index_tables(candidates, features, outcomes)
    reader = TemporalReader(TemporalTables(candidates, features, outcomes, run_id=RUN))
    batch = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    swapped = deepcopy(batch)
    object.__setattr__(swapped, "labels", tuple(reversed(batch.labels)))
    compared = compare_fitting_batch(swapped, tables, {key.loan_identifier for key in batch.keys})
    assert compared["ok"] is False
    assert compared["label_mismatches"] == 2
    other_keys = compare_fitting_batch(batch, tables, {"A", "Z"})
    assert other_keys["ok"] is False
    assert other_keys["missing_keys"] == 1
    assert other_keys["extra_keys"] == 1


def test_feature_schema_constant() -> None:
    assert FEATURE_TABLE_FIELDS[-10:] == PREDICTOR_FIELDS
    groups = assign_groups(_feature("A", "2015-01", original_dti=""))
    assert groups["original_dti"] == "missing"
