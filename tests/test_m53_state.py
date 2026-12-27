"""Named M5.3 carry-forward and recovery checks on production adapters."""

from __future__ import annotations

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.temporal_robustness.m32_fit import StatisticalFitError
from credit_risk.held_out_evaluation.m53_fit import lineage_for
from credit_risk.held_out_evaluation.m53_state import apply_update, initial_state, score_arms


def _rows(n: int, *, events_every: int = 5) -> tuple[list[KeyRow], list[dict[str, str]], list[int]]:
    keys = []
    predictors = []
    labels = []
    for i in range(n):
        keys.append(KeyRow(f"F15Q1{i:07d}", "2015-06"))
        predictors.append(
            {
                "classic_fico": str(640 + (i % 160)),
                "original_ltv": str(70 + (i % 20)),
                "original_dti": "" if i % 9 == 0 else str(25 + (i % 15)),
                "original_principal": str(150000 + i * 10),
                "contractual_rate": f"{3.5 + (i % 8) * 0.125:.3f}",
                "original_term": "360",
                "loan_purpose": "P" if i % 2 == 0 else "C",
                "occupancy_status": "P",
                "borrower_count": "one" if i % 3 else "multiple",
                "entry_age": "1",
            }
        )
        labels.append(1 if i % events_every == 0 else 0)
    return keys, predictors, labels


def test_recognized_mapping_failure_carries_c_and_r_forward_then_recovers() -> None:
    train_keys, train_x, train_y = _rows(800)
    cal_keys, cal_x, cal_y = _rows(200, events_every=4)
    lineage = lineage_for("m53-state-synth")
    state = initial_state(
        "RCS-01",
        lineage=lineage,
        train_keys=train_keys,
        train_predictors=train_x,
        train_labels=train_y,
        cal_keys=cal_keys,
        cal_predictors=cal_x,
        cal_labels=cal_y,
    )
    previous_c = state.recalibrated.mapping_ref
    previous_r = state.retrained.mapping_ref

    def fail_mapping(margins, labels, role="C"):
        raise StatisticalFitError("complete_separation", (("mapping_reason", "complete_separation"),))

    carried = apply_update(
        state,
        lineage=lineage,
        update_year=2020,
        train_keys=train_keys,
        train_predictors=train_x,
        train_labels=train_y,
        cal_keys_c=cal_keys,
        cal_keys_r=cal_keys,
        cal_predictors=cal_x,
        cal_labels=cal_y,
        mapping_fitter=fail_mapping,
    )
    assert carried.gaps[-1]["cause"] == "recognized_calibration_failure"
    assert carried.recalibrated.mapping_ref == previous_c
    assert carried.retrained.mapping_ref == previous_r
    recovered = apply_update(
        carried,
        lineage=lineage,
        update_year=2021,
        train_keys=train_keys,
        train_predictors=train_x,
        train_labels=train_y,
        cal_keys_c=cal_keys,
        cal_keys_r=cal_keys,
        cal_predictors=cal_x,
        cal_labels=cal_y,
    )
    assert recovered.last_valid_update == 2021
    scored = score_arms(recovered, cal_keys[:5], cal_x[:5])
    assert scored["F"][0][0] == scored["C"][0][0]


def test_single_class_training_carries_joint_state() -> None:
    train_keys, train_x, train_y = _rows(800)
    cal_keys, cal_x, cal_y = _rows(200, events_every=4)
    lineage = lineage_for("m53-state-single")
    state = initial_state(
        "RCS-01",
        lineage=lineage,
        train_keys=train_keys,
        train_predictors=train_x,
        train_labels=train_y,
        cal_keys=cal_keys,
        cal_predictors=cal_x,
        cal_labels=cal_y,
    )
    carried = apply_update(
        state,
        lineage=lineage,
        update_year=2020,
        train_keys=train_keys,
        train_predictors=train_x,
        train_labels=[0] * len(train_y),
        cal_keys_c=cal_keys,
        cal_keys_r=cal_keys,
        cal_predictors=cal_x,
        cal_labels=cal_y,
    )
    assert carried.gaps[-1]["cause"] == "proven_single_class_R_training"
    assert carried.last_valid_update == 2019
