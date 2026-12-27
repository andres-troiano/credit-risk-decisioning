"""Named synthetic M5.1 state, mapping and safeguard checks."""

from __future__ import annotations

import pytest

from credit_risk.held_out_evaluation.m51_contract import PRIMARY_ALIASES, SAFEGUARD_EPS, StateError
from credit_risk.held_out_evaluation.m51_state import (
    apply_update,
    diagnostic_unavailable_does_not_change_prediction,
    initial_state,
    launch_equality,
    score_arms,
)


PREDICTORS = [
    {
        "classic_fico": "710",
        "original_ltv": "80",
        "original_dti": "30",
        "original_principal": "180000",
        "contractual_rate": "4.2",
        "original_term": "360",
        "loan_purpose": "P",
        "occupancy_status": "P",
        "borrower_count": "1",
        "entry_age": "2",
    }
]


def test_three_aliases_launch_equality_and_safeguard() -> None:
    for recipe in PRIMARY_ALIASES:
        state = initial_state(recipe, launch_margins=[-1.0, 0.5, 1.0], launch_labels=[0, 1, 0])
        scored = score_arms(state, PREDICTORS)
        launch_equality(scored)
        for arm in ("F", "C", "R"):
            probability = scored[arm][0][1]
            assert SAFEGUARD_EPS <= probability <= 1 - SAFEGUARD_EPS


def test_paired_carry_forward_and_retry_token() -> None:
    state = initial_state("RCS-01", launch_margins=[-1.0, 1.0], launch_labels=[0, 1])
    carried = apply_update(
        state,
        update_year=2020,
        train_labels=[0, 1, 0],
        cal_margins_original=[-0.2, 0.3],
        cal_margins_retrained=[-0.1, 0.4],
        cal_labels=[0, 1],
        cal_keys_c=["SYN-A", "SYN-B"],
        cal_keys_r=["SYN-A", "SYN-B"],
        fail_c=True,
    )
    assert carried.last_valid_update == 2019
    assert carried.recalibrated is state.recalibrated
    assert carried.retrained is state.retrained
    assert carried.carry_forwards[-1]["retry"] == "next_january"
    single = apply_update(
        state,
        update_year=2020,
        train_labels=[1, 1, 1],
        cal_margins_original=[-0.2, 0.3],
        cal_margins_retrained=[-0.1, 0.4],
        cal_labels=[0, 1],
        cal_keys_c=["SYN-A", "SYN-B"],
        cal_keys_r=["SYN-A", "SYN-B"],
    )
    assert single.carry_forwards[-1]["cause"] == "proven_single_class_R_training"


def test_stale_mapping_and_fail_closed_errors() -> None:
    state = initial_state("WOE-01", launch_margins=[-1.0, 1.0], launch_labels=[0, 1])
    updated = apply_update(
        state,
        update_year=2020,
        train_labels=[0, 1],
        cal_margins_original=[-0.2, 0.3],
        cal_margins_retrained=[-0.1, 0.4],
        cal_labels=[0, 1],
        cal_keys_c=["SYN-A", "SYN-B"],
        cal_keys_r=["SYN-A", "SYN-B"],
    )
    stale = updated.retrained
    object.__setattr__(stale.mapping, "score_fingerprint", "stale") if False else None
    stale.mapping = type(stale.mapping)(
        intercept=stale.mapping.intercept,
        slope=stale.mapping.slope,
        fingerprint=stale.mapping.fingerprint,
        score_fingerprint="stale",
    )
    with pytest.raises(StateError):
        stale.score(PREDICTORS[0])
    with pytest.raises(StateError):
        apply_update(
            state,
            update_year=2020,
            train_labels=[0, 1],
            cal_margins_original=[-0.2, 0.3],
            cal_margins_retrained=[-0.1, 0.4],
            cal_labels=[0, 1],
            cal_keys_c=["SYN-A", "SYN-B"],
            cal_keys_r=["SYN-B", "SYN-A"],
        )
    with pytest.raises(StateError):
        apply_update(
            state,
            update_year=2020,
            train_labels=[0, 1],
            cal_margins_original=[-0.2, 0.3],
            cal_margins_retrained=[-0.1, 0.4],
            cal_labels=[0, 1],
            cal_keys_c=["SYN-A", "SYN-B"],
            cal_keys_r=["SYN-A", "SYN-B"],
            incomplete_evidence=True,
        )
    with pytest.raises(StateError):
        initial_state("LGB-04", launch_margins=[-1.0, 1.0], launch_labels=[0, 1], fail_launch=True)
    kept = diagnostic_unavailable_does_not_change_prediction(0.01, False)
    assert kept == 0.01
