"""Full synthetic calendar through baseline verification, delayed seal and assessment."""

from __future__ import annotations

import csv
import gzip
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.temporal_robustness.m31_access import M31Access
from credit_risk.temporal_robustness.m31_seal import SealIntegrityError, verify_and_release
from credit_risk.temporal_robustness.m34_access import load_synthetic_tables
from credit_risk.temporal_robustness.m34_runner import prepare_replay, stage_replay
from credit_risk.analytical_dataset.m13_access import TemporalReader
from credit_risk.temporal_robustness.m36_contract import PRIMARY_ALIASES
from credit_risk.temporal_robustness.m36_runner import (
    DelayRunnerStop,
    prepare_delayed,
    stage_delayed,
    verify_and_assess_delayed,
)
from credit_risk.temporal_robustness.m31_contract import PREDICTION_FIELDS
from credit_risk.temporal_robustness.m36_eval import DelayEvaluationError, assess_delayed_unit_month
from credit_risk.temporal_robustness.m36_seal import DelaySealIntegrityError, consume_delayed_partition, verify_delayed_seal
from m34_fixtures import RUN, recipe_pins, write_synthetic_root


@pytest.fixture(scope="module")
def delayed_replay(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("m36-connected")
    pins = write_synthetic_root(root)
    config_path = root / "retained" / "m3_config.json"
    prepared = prepare_replay(
        root=root,
        expected_run_id=RUN,
        source_kind="synthetic",
        handoff_path=Path(pins["handoff_path"]),
        expected_handoff_digest=pins["handoff_digest"],
        expected_manifest_digest=pins["manifest_digest"],
        expected_ranking_digest=pins["ranking_digest"],
        expected_m2_seal_digest=pins["m2_seal_digest"],
        recipe_pins=recipe_pins(),
        config_out=config_path,
    )
    stage_dir = root / "baseline_stage"
    staged = stage_replay(
        root=root,
        expected_run_id=RUN,
        source_kind="synthetic",
        config_path=config_path,
        expected_config_digest=prepared["summary"]["config_digest"],
        out_dir=stage_dir,
    )
    delayed_config = root / "retained" / "m36_config.json"
    delayed_prepared = prepare_delayed(
        root=root,
        expected_run_id=RUN,
        source_kind="synthetic",
        baseline_run_dir=stage_dir,
        expected_baseline_config_digest=staged["summary"]["config_digest"],
        expected_baseline_seal_digest=staged["summary"]["seal_digest"],
        config_out=delayed_config,
    )
    delayed_stage = root / "delayed_stage"
    delayed_staged = stage_delayed(
        root=root,
        expected_run_id=RUN,
        source_kind="synthetic",
        config_path=delayed_config,
        expected_config_digest=delayed_prepared["summary"]["config_digest"],
        baseline_run_dir=stage_dir,
        expected_baseline_config_digest=staged["summary"]["config_digest"],
        expected_baseline_seal_digest=staged["summary"]["seal_digest"],
        out_dir=delayed_stage,
    )
    assess_dir = root / "delayed_assess"
    assessed = verify_and_assess_delayed(
        root=root,
        expected_run_id=RUN,
        source_kind="synthetic",
        delayed_config_path=delayed_stage / "m36_config.json",
        expected_delayed_config_digest=delayed_staged["summary"]["config_digest"],
        delayed_run_dir=delayed_stage,
        expected_delayed_seal_digest=delayed_staged["summary"]["seal_digest"],
        expected_delayed_bind_digest=delayed_staged["summary"]["stage_bind_digest"],
        baseline_run_dir=stage_dir,
        expected_baseline_config_digest=staged["summary"]["config_digest"],
        expected_baseline_seal_digest=staged["summary"]["seal_digest"],
        assess_out=assess_dir,
    )
    return {
        "root": root,
        "pins": pins,
        "prepared": prepared,
        "staged": staged,
        "stage_dir": stage_dir,
        "delayed_prepared": delayed_prepared,
        "delayed_staged": delayed_staged,
        "delayed_stage": delayed_stage,
        "assessed": assessed,
        "assess_dir": assess_dir,
    }


def test_baseline_sixteen_unit_verifier_precedes_delayed_recipes(delayed_replay: dict) -> None:
    tables = load_synthetic_tables(delayed_replay["root"] / "synthetic_m1", include_outcomes=False)
    reader = TemporalReader(tables, development=True)
    verified = verify_and_release(
        out_dir=delayed_replay["stage_dir"],
        access=M31Access(reader),
        expected_config_digest=delayed_replay["staged"]["summary"]["config_digest"],
        expected_seal_digest=delayed_replay["staged"]["summary"]["seal_digest"],
    )
    seal = json.loads((delayed_replay["stage_dir"] / "replay_seal.json").read_text())
    units = {(int(item["launch"]), item["recipe"]) for item in seal["expected_units"]}
    assert len(units) == 16
    assert (2008, "LIN-01") in units
    assert delayed_replay["delayed_prepared"]["summary"]["recipes_selected_after_baseline_verification"] == list(
        PRIMARY_ALIASES
    )
    assert verified.n_unit_records == 129


def test_connected_delay_path_covers_three_procedures(delayed_replay: dict) -> None:
    evaluation = delayed_replay["assessed"]["evaluation"]
    assert evaluation["n_units"] == 12
    recipes = {item["recipe"] for item in evaluation["units"]}
    assert recipes == set(PRIMARY_ALIASES)
    later = [
        item
        for item in evaluation["units"]
        if item["months_25_onward"]["n_loans"] > 0
        and item["months_25_onward"]["contrasts"]["G15"]["resolved_mean"] is not None
    ]
    assert later
    distinct = False
    for item in evaluation["units"]:
        first = item["months_13_24"]["contrasts"]["H"]
        g3 = item["months_13_24"]["contrasts"]["G3"]
        if first["lower"] is not None and g3["lower"] is not None:
            assert abs(first["lower"] + g3["upper"]) <= 1e-12
        later_g = item["months_25_onward"]["contrasts"]
        if later_g["G15"]["resolved_mean"] not in {None, 0.0}:
            distinct = True
        h = item["maintenance"]["contrasts"]["H"]
        g15 = item["maintenance"]["contrasts"]["G15"]
        g3m = item["maintenance"]["contrasts"]["G3"]
        if None not in {h["resolved_sum"], g15["resolved_sum"], g3m["resolved_sum"]}:
            assert abs((g15["resolved_sum"] - g3m["resolved_sum"]) - h["resolved_sum"]) <= 1e-12
    assert distinct
    assert delayed_replay["delayed_staged"]["summary"]["assessment_called"] is False
    assert delayed_replay["assessed"]["summary"]["rescored"] is False
    n_rows = delayed_replay["delayed_staged"]["summary"]["n_logical_maintenance_rows"]
    assert n_rows > 0
    assert n_rows % 6 == 0


def test_late_corruption_and_replacement_are_rejected(delayed_replay: dict) -> None:
    tables = load_synthetic_tables(delayed_replay["root"] / "synthetic_m1", include_outcomes=False)
    reader = TemporalReader(tables, development=True)
    access = M31Access(reader)
    baseline = verify_and_release(
        out_dir=delayed_replay["stage_dir"],
        access=access,
        expected_config_digest=delayed_replay["staged"]["summary"]["config_digest"],
        expected_seal_digest=delayed_replay["staged"]["summary"]["seal_digest"],
    )
    verified = verify_delayed_seal(
        out_dir=delayed_replay["delayed_stage"],
        access=access,
        expected_config_digest=delayed_replay["delayed_staged"]["summary"]["config_digest"],
        expected_seal_digest=delayed_replay["delayed_staged"]["summary"]["seal_digest"],
        expected_baseline_seal_digest=delayed_replay["staged"]["summary"]["seal_digest"],
        baseline=baseline,
    )
    path = delayed_replay["delayed_stage"] / "partitions" / "2011-01.csv.gz"
    original = path.read_bytes()
    path.write_bytes(original + b"\x00")
    with pytest.raises(DelaySealIntegrityError, match="changed after verification"):
        consume_delayed_partition(verified, "2011-01")
    path.write_bytes(original)
    with pytest.raises((DelaySealIntegrityError, SealIntegrityError, DelayRunnerStop)):
        verify_delayed_seal(
            out_dir=delayed_replay["delayed_stage"],
            access=access,
            expected_config_digest=delayed_replay["delayed_staged"]["summary"]["config_digest"],
            expected_seal_digest="0" * 64,
            expected_baseline_seal_digest=delayed_replay["staged"]["summary"]["seal_digest"],
            baseline=baseline,
        )


def test_missing_scoring_key_fails_closed(delayed_replay: dict) -> None:
    tables = load_synthetic_tables(delayed_replay["root"] / "synthetic_m1", include_outcomes=True)
    reader = TemporalReader(tables, development=True)
    access = M31Access(reader)
    baseline = verify_and_release(
        out_dir=delayed_replay["stage_dir"],
        access=access,
        expected_config_digest=delayed_replay["staged"]["summary"]["config_digest"],
        expected_seal_digest=delayed_replay["staged"]["summary"]["seal_digest"],
    )
    verified = verify_delayed_seal(
        out_dir=delayed_replay["delayed_stage"],
        access=access,
        expected_config_digest=delayed_replay["delayed_staged"]["summary"]["config_digest"],
        expected_seal_digest=delayed_replay["delayed_staged"]["summary"]["seal_digest"],
        expected_baseline_seal_digest=delayed_replay["staged"]["summary"]["seal_digest"],
        baseline=baseline,
    )
    path = delayed_replay["delayed_stage"] / "partitions" / "2011-01.csv.gz"
    original = path.read_bytes()
    rows = list(consume_delayed_partition(verified, "2011-01"))
    assert rows
    dropped = rows[1:]
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb") as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(PREDICTION_FIELDS))
            writer.writeheader()
            for row in dropped:
                writer.writerow({name: row[name] for name in PREDICTION_FIELDS})
    path.write_bytes(buffer.getvalue())
    try:
        with pytest.raises(DelaySealIntegrityError, match="changed after verification|coverage"):
            consume_delayed_partition(verified, "2011-01")
        with pytest.raises((DelaySealIntegrityError, DelayRunnerStop)):
            verify_delayed_seal(
                out_dir=delayed_replay["delayed_stage"],
                access=access,
                expected_config_digest=delayed_replay["delayed_staged"]["summary"]["config_digest"],
                expected_seal_digest=delayed_replay["delayed_staged"]["summary"]["seal_digest"],
                expected_baseline_seal_digest=delayed_replay["staged"]["summary"]["seal_digest"],
                baseline=baseline,
            )
        from credit_risk.temporal_robustness.m31_seal import AssessmentSpy

        with pytest.raises((DelaySealIntegrityError, DelayEvaluationError)):
            assess_delayed_unit_month(
                baseline=baseline,
                delayed=verified,
                reader=reader,
                spy=AssessmentSpy(reader),
                launch=2008,
                recipe="RCS-01",
                scoring_month="2011-01",
            )
    finally:
        path.write_bytes(original)


def test_january_2010_mixed_role_overlap_is_launch_specific(delayed_replay: dict) -> None:
    tables = load_synthetic_tables(delayed_replay["root"] / "synthetic_m1", include_outcomes=False)
    reader = TemporalReader(tables, development=True)
    access = M31Access(reader)
    baseline = verify_and_release(
        out_dir=delayed_replay["stage_dir"],
        access=access,
        expected_config_digest=delayed_replay["staged"]["summary"]["config_digest"],
        expected_seal_digest=delayed_replay["staged"]["summary"]["seal_digest"],
    )
    verified = verify_delayed_seal(
        out_dir=delayed_replay["delayed_stage"],
        access=access,
        expected_config_digest=delayed_replay["delayed_staged"]["summary"]["config_digest"],
        expected_seal_digest=delayed_replay["delayed_staged"]["summary"]["seal_digest"],
        expected_baseline_seal_digest=delayed_replay["staged"]["summary"]["seal_digest"],
        baseline=baseline,
    )
    delayed_rows = consume_delayed_partition(verified, "2010-01")
    launches = {int(row["launch"]) for row in delayed_rows}
    assert 2008 in launches
    assert 2010 not in launches
    tables_out = load_synthetic_tables(delayed_replay["root"] / "synthetic_m1", include_outcomes=True)
    reader_out = TemporalReader(tables_out, development=True)
    from credit_risk.temporal_robustness.m31_seal import AssessmentSpy

    older = assess_delayed_unit_month(
        baseline=baseline,
        delayed=verified,
        reader=reader_out,
        spy=AssessmentSpy(reader_out),
        launch=2008,
        recipe="RCS-01",
        scoring_month="2010-01",
    )
    newer = assess_delayed_unit_month(
        baseline=baseline,
        delayed=verified,
        reader=reader_out,
        spy=AssessmentSpy(reader_out),
        launch=2010,
        recipe="RCS-01",
        scoring_month="2010-01",
    )
    older_keys = {(row["loan_identifier"], row["decision_month"]) for row in older["rows"]}
    newer_keys = {(row["loan_identifier"], row["decision_month"]) for row in newer["rows"]}
    assert older_keys == newer_keys
    assert older["control"] is False
    assert newer["control"] is True
    assert all(row["C15"] == row["F"] and row["R15"] == row["F"] for row in newer["rows"])
    assert any(row["C15"] != row["C3"] or row["R15"] != row["R3"] for row in older["rows"])
