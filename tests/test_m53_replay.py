"""Named M5.3 synthetic production-path replay tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m51_calendar import update_schedule
from credit_risk.held_out_evaluation.m53_contract import IntegrityFailure, PermissionDenied
from credit_risk.held_out_evaluation.m53_fit import load_and_validate_handoff
from credit_risk.held_out_evaluation.m53_labels import candidate_keys_for_window, validate_candidate_window
from credit_risk.held_out_evaluation.m53_run import run_replay
from credit_risk.held_out_evaluation.m53_verify import verify_snapshot
from m53_support import AUTH, REPO_ROOT, write_synthetic_tree


def test_handoff_and_manifest_match_frozen_pins() -> None:
    info = load_and_validate_handoff(
        handoff_path=REPO_ROOT / "artifacts/m2_6/20261224T165250Z_full/recipe_handoff_20261226T002332Z/handoff.json",
        sidecar_path=REPO_ROOT / "artifacts/m2_6/20261224T165250Z_full/recipe_handoff_20261226T002332Z/digest.sha256",
        manifest_path=REPO_ROOT / "artifacts/m2_6/20261224T165250Z_full/manifest_20261225T212658Z/manifest.json",
    )
    assert set(info["recipes"]) == {"RCS-01", "WOE-01", "LGB-04"}


def test_five_windows_match_protocol_table() -> None:
    expected = {
        2019: ("2010-10", "2015-09", "2015-10", "2016-09"),
        2020: ("2011-10", "2016-09", "2016-10", "2017-09"),
        2021: ("2012-10", "2017-09", "2017-10", "2018-09"),
        2022: ("2013-10", "2018-09", "2018-10", "2019-09"),
        2023: ("2014-10", "2019-09", "2019-10", "2020-09"),
    }
    for year, windows in expected.items():
        schedule = update_schedule(year)
        assert (schedule.train_start, schedule.train_end, schedule.cal_start, schedule.cal_end) == windows
        assert schedule.m == windows[3]


def test_maturity_boundary_rejects_october_2020() -> None:
    class Loan:
        def __init__(self, month: str) -> None:
            self.loan_identifier = "F20Q40000001"
            self.decision_month = month
            self.uses = "fitting_history"

    with pytest.raises(Exception):
        validate_candidate_window(
            [Loan("2020-10")],
            start="2019-10",
            end="2020-10",
            cutoff="2022-12",
            update_year=2023,
        )


@pytest.fixture(scope="module")
def synthetic_replay(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("m53-synth")
    tree = write_synthetic_tree(root / "src")
    dest = root / "out"
    retained = root / "retained"
    result = run_replay(
        repo_root=REPO_ROOT,
        source_root=tree["sample"],
        destination=dest,
        retained_dir=retained,
        authorization_identity=AUTH,
        live=False,
        pins=tree["pins"],
    )
    result["dest"] = dest
    result["retained"] = retained
    result["tree"] = tree
    return result


def test_production_path_seals_sixty_months_and_stops_before_assessment(synthetic_replay: dict) -> None:
    result = synthetic_replay
    assert result["complete"] is True
    assert result["n_partitions"] == 180
    assert result["assessment_dispatches"] == 0
    assert result["inert_assessment_requests"] == 108
    assert result["assessment_callbacks"] == 0
    assert result["label_loads"] == 5
    dest = result["dest"]
    ledger = (dest / "ledger.jsonl").read_text(encoding="utf-8")
    assert "loan_identifier" not in ledger
    assert "F15Q" not in ledger
    summary = json.loads((dest / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["physical_file_passes"] != summary["logical_requests"]
    pins = json.loads((result["retained"] / "external_pins.json").read_text(encoding="utf-8"))
    monthly = {}
    for line in (dest / "eligible_keys.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        monthly.setdefault(row["decision_month"], []).append(row["loan_identifier"])
    for month in monthly:
        monthly[month] = sorted(monthly[month])
    verified = verify_snapshot(
        seal_root=dest / "seal",
        monthly_keys=monthly,
        external_inventory_digest=pins["inventory_digest"],
        external_partition_digests=pins["partition_digests"],
        external_state_digests=pins["state_digests"],
    )
    assert verified["verified"] is True
    first = json.loads((dest / "seal" / "partitions" / "2019-01_RCS-01.json").read_text(encoding="utf-8"))
    assert first["outcomes_included"] is False
    assert first["state_digest"] == pins["state_digests"]["RCS-01|2019"]
    row = first["rows"][0]
    assert row["arms"]["F"] == row["arms"]["C"] == row["arms"]["R"]
    later = json.loads((dest / "seal" / "partitions" / "2021-01_RCS-01.json").read_text(encoding="utf-8"))
    assert later["state_digest"] == pins["state_digests"]["RCS-01|2021"]
    assert later["state_digest"] != first["state_digest"]
    assert all(
        row["arms"]["F"]["oriented_margin"] == row["arms"]["C"]["oriented_margin"]
        for row in later["rows"]
    )
    assert any(
        row["arms"]["F"]["predicted_probability"] != row["arms"]["C"]["predicted_probability"]
        for row in later["rows"]
    )
    import pickle
    launch_state = pickle.loads((dest / "states" / "RCS-01_2019.pkl").read_bytes())
    later_state = pickle.loads((dest / "states" / "RCS-01_2021.pkl").read_bytes())
    assert launch_state.last_valid_update == 2019
    assert later_state.last_valid_update == 2021
    assert launch_state.recalibrated.mapping_ref != later_state.recalibrated.mapping_ref
    reserved = json.loads((dest / "seal" / "partitions" / "2023-10_WOE-01.json").read_text(encoding="utf-8"))
    assert reserved["a1_periods"]["reserved_final_quarter"] is True
    assert "h6_sums" in reserved


def test_future_perturbation_cannot_change_earlier_partition(tmp_path: Path, synthetic_replay: dict) -> None:
    original = synthetic_replay["dest"] / "seal" / "partitions" / "2019-06_RCS-01.json"
    before = original.read_bytes()
    tree = write_synthetic_tree(tmp_path / "src", perturb_future=True)
    dest = tmp_path / "out"
    run_replay(
        repo_root=REPO_ROOT,
        source_root=tree["sample"],
        destination=dest,
        retained_dir=tmp_path / "retained",
        authorization_identity=AUTH,
        live=False,
        pins=tree["pins"],
    )
    after = (dest / "seal" / "partitions" / "2019-06_RCS-01.json").read_bytes()
    assert after == before


def test_late_partition_corruption_fails_verification(synthetic_replay: dict, tmp_path: Path) -> None:
    dest = synthetic_replay["dest"]
    pins = json.loads((synthetic_replay["retained"] / "external_pins.json").read_text(encoding="utf-8"))
    path = dest / "seal" / "partitions" / "2023-12_LGB-04.json"
    original = path.read_bytes()
    path.write_bytes(original + b" ")
    monthly = {}
    for line in (dest / "eligible_keys.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        monthly.setdefault(row["decision_month"], []).append(row["loan_identifier"])
    for month in monthly:
        monthly[month] = sorted(monthly[month])
    with pytest.raises(IntegrityFailure):
        verify_snapshot(
            seal_root=dest / "seal",
            monthly_keys=monthly,
            external_inventory_digest=pins["inventory_digest"],
            external_partition_digests=pins["partition_digests"],
            external_state_digests=pins["state_digests"],
        )
    path.write_bytes(original)


def test_missing_skips_fail_verification() -> None:
    from credit_risk.held_out_evaluation.m53_seal import build_partition
    from credit_risk.held_out_evaluation.m53_verify import verify_partition_payload

    keys = ["A", "B", "C", "D", "E"]
    scores = {arm: [(-1.0 + i * 0.2, 0.005 + i * 0.001) for i in range(5)] for arm in ("F", "C", "R")}
    exposure = [{"entry_upb": "100.00", "entry_age": "2", "dti_missing": False} for _ in keys]
    partition = build_partition(
        month="2020-02",
        recipe="WOE-01",
        keys=keys,
        scores=scores,
        exposure=exposure,
        state_digest="synthetic-state",
        update_year=2020,
    )
    partition["decisions"]["absolute_risk_limit"]["F"][0].pop("skipped")
    with pytest.raises(IntegrityFailure):
        verify_partition_payload(partition, expected_keys=keys)


_ = candidate_keys_for_window
_ = PermissionDenied
