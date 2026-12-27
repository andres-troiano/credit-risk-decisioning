"""Temporal isolation regressions for M5.3 annual scoring states."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.temporal_robustness.m32_fit import StatisticalFitError
from credit_risk.held_out_evaluation.m53_contract import IntegrityFailure, PREDICTOR_FIELDS, PRIMARY_ALIASES
from credit_risk.held_out_evaluation.m53_fit import lineage_for
from credit_risk.held_out_evaluation.m53_run import run_replay
from credit_risk.held_out_evaluation.m53_state import (
    apply_update,
    freeze_state,
    initial_state,
    launch_equality,
    require_year_state,
    score_arms,
    state_digest,
)
from m53_support import AUTH, REPO_ROOT, write_synthetic_tree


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


def test_shared_reference_negative_control_fails_after_later_update() -> None:
    train_keys, train_x, train_y = _rows(800)
    cal_keys, cal_x, cal_y = _rows(200, events_every=4)
    lineage = lineage_for("m53-isolation-negative")
    latest = initial_state(
        "RCS-01",
        lineage=lineage,
        train_keys=train_keys,
        train_predictors=train_x,
        train_labels=train_y,
        cal_keys=cal_keys,
        cal_predictors=cal_x,
        cal_labels=cal_y,
    )
    captured = score_arms(freeze_state(latest), cal_keys[:8], cal_x[:8])
    launch_equality(captured)
    shared_year_slot = latest
    later_labels = [1 if i % 3 == 0 else 0 for i in range(len(train_y))]
    updated = apply_update(
        latest,
        lineage=lineage,
        update_year=2020,
        train_keys=train_keys,
        train_predictors=train_x,
        train_labels=later_labels,
        cal_keys_c=cal_keys,
        cal_keys_r=cal_keys,
        cal_predictors=cal_x,
        cal_labels=cal_y,
    )
    shared_year_slot.recalibrated = updated.recalibrated
    shared_year_slot.retrained = updated.retrained
    shared_year_slot.last_valid_update = updated.last_valid_update
    leaked = score_arms(shared_year_slot, cal_keys[:8], cal_x[:8])
    with pytest.raises(Exception, match="launch-year F/C/R predictions must be identical"):
        launch_equality(leaked)
    preserved = score_arms(freeze_state(initial_state(
        "RCS-01",
        lineage=lineage,
        train_keys=train_keys,
        train_predictors=train_x,
        train_labels=train_y,
        cal_keys=cal_keys,
        cal_predictors=cal_x,
        cal_labels=cal_y,
    )), cal_keys[:8], cal_x[:8])
    assert preserved == captured


def test_mutable_nested_carry_forward_does_not_rewrite_prior_snapshot() -> None:
    train_keys, train_x, train_y = _rows(800)
    cal_keys, cal_x, cal_y = _rows(200, events_every=4)
    lineage = lineage_for("m53-isolation-carry")
    launch = initial_state(
        "RCS-01",
        lineage=lineage,
        train_keys=train_keys,
        train_predictors=train_x,
        train_labels=train_y,
        cal_keys=cal_keys,
        cal_predictors=cal_x,
        cal_labels=cal_y,
    )
    snapshot_2019 = freeze_state(launch)
    digest_2019 = state_digest(snapshot_2019)

    def fail_mapping(margins, labels, role="C"):
        raise StatisticalFitError("complete_separation", (("mapping_reason", "complete_separation"),))

    carried = apply_update(
        launch,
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
    carried.gaps.append({"update_year": 2099, "cause": "mutated", "retry": "next_january"})
    assert snapshot_2019.gaps == []
    assert state_digest(snapshot_2019) == digest_2019
    require_year_state(carried, recipe="RCS-01", year=2020)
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
    assert snapshot_2019.last_valid_update == 2019


def test_wrong_year_assignment_is_rejected_after_launch() -> None:
    train_keys, train_x, train_y = _rows(800)
    cal_keys, cal_x, cal_y = _rows(200, events_every=4)
    lineage = lineage_for("m53-isolation-wrong-year")
    launch = initial_state(
        "RCS-01",
        lineage=lineage,
        train_keys=train_keys,
        train_predictors=train_x,
        train_labels=train_y,
        cal_keys=cal_keys,
        cal_predictors=cal_x,
        cal_labels=cal_y,
    )
    scored = score_arms(launch, cal_keys[:6], cal_x[:6])
    assert all(
        scored["F"][i][0] == scored["C"][i][0]
        for i in range(6)
    )
    with pytest.raises(IntegrityFailure, match="wrong-year state assigned after launch"):
        require_year_state(launch, recipe="RCS-01", year=2020)


def test_january_snapshots_match_partitions_after_later_updates(tmp_path: Path) -> None:
    tree = write_synthetic_tree(tmp_path / "src")
    dest = tmp_path / "out"
    retained = tmp_path / "retained"
    result = run_replay(
        repo_root=REPO_ROOT,
        source_root=tree["sample"],
        destination=dest,
        retained_dir=retained,
        authorization_identity=AUTH,
        live=False,
        pins=tree["pins"],
    )
    assert result["complete"] is True
    monthly = {}
    predictors = {}
    for line in (dest / "eligible_keys.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        monthly.setdefault(row["decision_month"], []).append(row["loan_identifier"])
        predictors[row["loan_identifier"]] = {name: row["predictors"][name] for name in PREDICTOR_FIELDS}
    for month in monthly:
        monthly[month] = sorted(monthly[month])
    pins = json.loads((retained / "external_pins.json").read_text(encoding="utf-8"))
    for recipe in PRIMARY_ALIASES:
        for year in (2019, 2020, 2021, 2022, 2023):
            state = pickle.loads((dest / "states" / f"{recipe}_{year}.pkl").read_bytes())
            require_year_state(state, recipe=recipe, year=year)
            month = f"{year}-01"
            keys = monthly[month]
            key_rows = tuple(KeyRow(key, month) for key in keys)
            pred = tuple(predictors[key] for key in keys)
            scored = score_arms(state, key_rows, pred)
            partition = json.loads((dest / "seal" / "partitions" / f"{month}_{recipe}.json").read_text(encoding="utf-8"))
            assert partition["state_digest"] == pins["state_digests"][f"{recipe}|{year}"]
            for index, key in enumerate(keys):
                for arm in ("F", "C", "R"):
                    assert partition["rows"][index]["arms"][arm]["oriented_margin"] == scored[arm][index][0]
                    assert partition["rows"][index]["arms"][arm]["predicted_probability"] == scored[arm][index][1]
            if year == 2019:
                launch_equality(scored)
            else:
                assert state_digest(state) != pins["state_digests"][f"{recipe}|2019"]


def test_later_fitting_label_perturbation_preserves_earlier_outputs(tmp_path: Path) -> None:
    baseline = write_synthetic_tree(tmp_path / "base")
    dest_a = tmp_path / "out-a"
    run_replay(
        repo_root=REPO_ROOT,
        source_root=baseline["sample"],
        destination=dest_a,
        retained_dir=tmp_path / "retained-a",
        authorization_identity=AUTH,
        live=False,
        pins=baseline["pins"],
    )
    perturbed = write_synthetic_tree(tmp_path / "later", perturb_later_fitting=True)
    dest_b = tmp_path / "out-b"
    run_replay(
        repo_root=REPO_ROOT,
        source_root=perturbed["sample"],
        destination=dest_b,
        retained_dir=tmp_path / "retained-b",
        authorization_identity=AUTH,
        live=False,
        pins=perturbed["pins"],
    )
    early = json.loads((dest_a / "seal" / "partitions" / "2019-06_RCS-01.json").read_text(encoding="utf-8"))
    early_b = json.loads((dest_b / "seal" / "partitions" / "2019-06_RCS-01.json").read_text(encoding="utf-8"))
    assert early["rows"] == early_b["rows"]
    assert early["decisions"] == early_b["decisions"]
    assert early["h6"] == early_b["h6"]
    later_a = json.loads((dest_a / "seal" / "partitions" / "2023-01_RCS-01.json").read_text(encoding="utf-8"))
    later_b = json.loads((dest_b / "seal" / "partitions" / "2023-01_RCS-01.json").read_text(encoding="utf-8"))
    assert later_a["state_digest"] != later_b["state_digest"]


def test_injected_scoring_failure_retains_prior_evidence(tmp_path: Path) -> None:
    tree = write_synthetic_tree(tmp_path / "src")
    dest = tmp_path / "out"
    with pytest.raises(IntegrityFailure, match="injected scoring failure"):
        run_replay(
            repo_root=REPO_ROOT,
            source_root=tree["sample"],
            destination=dest,
            retained_dir=tmp_path / "retained",
            authorization_identity=AUTH,
            live=False,
            pins=tree["pins"],
            inject_scoring_failure=True,
        )
    assert (dest / "fitting_support.json").is_file()
    assert (dest / "january_records.json").is_file()
    assert (dest / "progress.jsonl").is_file()
    assert (dest / "failure.json").is_file()
    assert (dest / "quarantine" / "incomplete.json").is_file()
    assert not (dest / "seal" / "inventory.json").exists()
    failure = json.loads((dest / "failure.json").read_text(encoding="utf-8"))
    assert failure["complete"] is False
    assert failure["error"] == "injected scoring failure"
    assert failure["peak_rss_bytes"] > 0
    progress = (dest / "progress.jsonl").read_text(encoding="utf-8")
    assert "fitting_window" in progress
    assert "accepted_state" in progress
    assert "failed" in progress
    assert "loan_identifier" not in progress
    support = json.loads((dest / "fitting_support.json").read_text(encoding="utf-8"))
    assert support["windows"][0]["train_class_support"] == "both_classes"
