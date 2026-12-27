"""Full-calendar synthetic M3.4 replay through the actual runner."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_seal import AssessmentSpy, SealIntegrityError, consume_verified_partition, verify_and_release
from credit_risk.temporal_robustness.m31_access import M31Access
from credit_risk.analytical_dataset.m13_access import TemporalReader
from credit_risk.temporal_robustness.m34_access import load_synthetic_tables
from credit_risk.temporal_robustness.m34_runner import (
    RunnerError,
    RunnerStop,
    prepare_replay,
    stage_replay,
    verify_and_assess,
)
from m34_fixtures import GAP_MONTH, RUN, recipe_pins, write_synthetic_root


@pytest.fixture(scope="module")
def staged_replay(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("m34-replay")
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
    stage_dir = root / "stage"
    staged = stage_replay(
        root=root,
        expected_run_id=RUN,
        source_kind="synthetic",
        config_path=config_path,
        expected_config_digest=prepared["summary"]["config_digest"],
        out_dir=stage_dir,
    )
    assess_dir = root / "assess"
    assessed = verify_and_assess(
        root=root,
        expected_run_id=RUN,
        source_kind="synthetic",
        config_path=config_path,
        expected_prepared_config_digest=prepared["summary"]["config_digest"],
        expected_config_digest=staged["summary"]["config_digest"],
        run_dir=stage_dir,
        expected_seal_digest=staged["summary"]["seal_digest"],
        expected_stage_bind_digest=staged["summary"]["stage_bind_digest"],
        assess_out=assess_dir,
    )
    return {
        "root": root,
        "pins": pins,
        "config_path": config_path,
        "prepared": prepared,
        "staged": staged,
        "assessed": assessed,
        "stage_dir": stage_dir,
        "assess_dir": assess_dir,
    }


def test_full_calendar_replay_covers_four_fitted_procedures(staged_replay: dict) -> None:
    staged = staged_replay["staged"]["summary"]
    evaluation = staged_replay["assessed"]["evaluation"]
    assert staged["n_declared_units"] == 16
    assert staged["n_scheduled_slots"] == 72
    assert staged["n_base_fits_attempted"] == 72
    assert staged["n_mapping_attempts"] == 128
    assert staged["n_gaps"] == 0
    assert staged["assessment_called"] is False
    assert evaluation["calendar"]["n_launch_months"] == 213
    assert evaluation["calendar"]["n_distinct_months"] == 129
    assert evaluation["calendar"]["n_post_control_slots"] == 165
    assert evaluation["calendar"]["n_post_control_distinct_months"] == 117
    assert evaluation["rescored"] is False
    recipes = {unit["recipe"] for unit in evaluation["units"] if unit["supported"]}
    assert recipes == {"RCS-01", "WOE-01", "LGB-04", "LIN-01"}
    unit = next(item for item in evaluation["units"] if item["launch"] == 2008 and item["recipe"] == "RCS-01")
    assert unit["control_equal"] is True
    assert unit["n_control_months"] == 12
    assert unit["n_maintenance_months"] == 48
    assert unit["decision_reference"]["reference"] == "launch_january_scoring_pool"
    assert unit["decision_reference"]["launch"] == 2008
    maintenance = unit["maintenance_loan_weighted"]["C_minus_R"]
    assert maintenance["resolved_mean"] is not None
    assert unit["maintenance_age_partition"]["reconciled"] is True
    assert unit["maintenance_dti_partition"]["reconciled"] is True
    overlap_2010 = next(
        month for month in unit["maintenance_months"] if month["decision_month"] == "2010-01"
    )
    launch_2010 = next(item for item in evaluation["units"] if item["launch"] == 2010 and item["recipe"] == "RCS-01")
    control_2010 = next(month for month in launch_2010["control"] if month["decision_month"] == "2010-01")
    assert overlap_2010["decision_month"] == control_2010["decision_month"]
    assert unit["launch"] != launch_2010["launch"]
    ranking_months = [month for month in unit["maintenance_months"] if month.get("fc_ranking")]
    assert ranking_months
    assert all(month["fc_ranking"]["auc_equal_when_valid"] for month in ranking_months)
    gap = next(month for month in unit["maintenance_months"] if month["decision_month"] == GAP_MONTH)
    assert gap["C_minus_R"]["resolved_mean"]["available"] is False
    rolling = unit["rolling_blocks"]["6"]
    assert rolling["bridged_gaps"] is False
    assert all(GAP_MONTH not in block["months"] for block in rolling["blocks"])
    assert rolling["n_valid_blocks"] < (unit["n_maintenance_months"] - 6 + 1)
    assert unit["undefined_diagnostics"]
    assert any(row["reason"] for row in unit["undefined_diagnostics"])
    assert evaluation["pooling"].startswith("Launch effects")
    active = staged_replay["staged"]["summary"]["active_fit_counts"]
    assert active
    assert max(item["active_fitted_objects"] for item in active) <= 32


def test_stage_and_assess_phase_isolation(staged_replay: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"fit": 0, "score": 0}

    def _fit(*_args, **_kwargs):
        calls["fit"] += 1
        raise AssertionError("assessment must not fit")

    def _score(*_args, **_kwargs):
        calls["score"] += 1
        raise AssertionError("assessment must not score models")

    monkeypatch.setattr("credit_risk.temporal_robustness.m32_engine.fit_authorized_base", _fit)
    monkeypatch.setattr("credit_risk.temporal_robustness.m32_engine.score_margins", _score)
    assess_dir = staged_replay["root"] / "assess-repeat"
    payload = verify_and_assess(
        root=staged_replay["root"],
        expected_run_id=RUN,
        source_kind="synthetic",
        config_path=staged_replay["config_path"],
        expected_prepared_config_digest=staged_replay["prepared"]["summary"]["config_digest"],
        expected_config_digest=staged_replay["staged"]["summary"]["config_digest"],
        run_dir=staged_replay["stage_dir"],
        expected_seal_digest=staged_replay["staged"]["summary"]["seal_digest"],
        expected_stage_bind_digest=staged_replay["staged"]["summary"]["stage_bind_digest"],
        assess_out=assess_dir,
    )
    assert calls["fit"] == 0
    assert calls["score"] == 0
    assert payload["summary"]["rescored"] is False
    assert payload["summary"]["refitted"] is False


def test_stage_does_not_assess(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pins = write_synthetic_root(tmp_path)
    config_path = tmp_path / "retained" / "m3_config.json"
    prepared = prepare_replay(
        root=tmp_path,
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
    calls = {"assess": 0}

    def _blocked(*_args, **_kwargs):
        calls["assess"] += 1
        raise AssertionError("staging must not assess")

    monkeypatch.setattr("credit_risk.analytical_dataset.m13_access.TemporalReader.later_assessment", _blocked)
    monkeypatch.setattr("credit_risk.temporal_robustness.m34_access.RecheckingReader.later_assessment", _blocked)
    with pytest.raises(RunnerStop, match="injected staging interruption"):
        stage_replay(
            root=tmp_path,
            expected_run_id=RUN,
            source_kind="synthetic",
            config_path=config_path,
            expected_config_digest=prepared["summary"]["config_digest"],
            out_dir=tmp_path / "interrupted",
            interrupt_after_months=1,
        )
    assert calls["assess"] == 0
    assert not (tmp_path / "interrupted" / "replay_seal.json").exists()
    with pytest.raises(RunnerStop):
        verify_and_assess(
            root=tmp_path,
            expected_run_id=RUN,
            source_kind="synthetic",
            config_path=config_path,
            expected_prepared_config_digest=prepared["summary"]["config_digest"],
            expected_config_digest=prepared["summary"]["config_digest"],
            run_dir=tmp_path / "interrupted",
            expected_seal_digest="0" * 64,
            expected_stage_bind_digest="1" * 64,
            assess_out=tmp_path / "interrupted-assess",
        )


def test_bad_pin_corruption_replacement_and_overwrite(staged_replay: dict, tmp_path: Path) -> None:
    tables = load_synthetic_tables(staged_replay["root"] / "synthetic_m1", include_outcomes=True)
    reader = TemporalReader(tables)
    access = M31Access(reader)
    with pytest.raises(SealIntegrityError):
        verify_and_release(
            out_dir=staged_replay["stage_dir"],
            access=access,
            expected_config_digest=staged_replay["staged"]["summary"]["config_digest"],
            expected_seal_digest="0" * 64,
        )
    spy = AssessmentSpy(reader)
    assert spy.calls == 0

    corrupted = tmp_path / "corrupt"
    shutil.copytree(staged_replay["stage_dir"], corrupted)
    last = corrupted / "partitions" / "2018-09.csv.gz"
    data = bytearray(last.read_bytes())
    data[-1] ^= 0x01
    last.write_bytes(bytes(data))
    with pytest.raises(SealIntegrityError):
        verify_and_release(
            out_dir=corrupted,
            access=access,
            expected_config_digest=staged_replay["staged"]["summary"]["config_digest"],
            expected_seal_digest=staged_replay["staged"]["summary"]["seal_digest"],
        )

    verified = verify_and_release(
        out_dir=staged_replay["stage_dir"],
        access=access,
        expected_config_digest=staged_replay["staged"]["summary"]["config_digest"],
        expected_seal_digest=staged_replay["staged"]["summary"]["seal_digest"],
    )
    replacement = tmp_path / "replaced"
    shutil.copytree(staged_replay["stage_dir"], replacement)
    verified_copy = verify_and_release(
        out_dir=replacement,
        access=access,
        expected_config_digest=staged_replay["staged"]["summary"]["config_digest"],
        expected_seal_digest=staged_replay["staged"]["summary"]["seal_digest"],
    )
    target = replacement / "partitions" / "2008-01.csv.gz"
    original = target.read_bytes()
    target.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
    with pytest.raises(SealIntegrityError):
        consume_verified_partition(verified_copy, "2008-01")
    consume_verified_partition(verified, "2008-01")

    with pytest.raises(RunnerError, match="already exists"):
        stage_replay(
            root=staged_replay["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            config_path=staged_replay["config_path"],
            expected_config_digest=staged_replay["prepared"]["summary"]["config_digest"],
            out_dir=staged_replay["stage_dir"],
        )
    assert (staged_replay["stage_dir"] / "replay_seal.json").is_file()
    summary = json.loads((staged_replay["stage_dir"] / "replay_seal.json").read_text())
    assert summary["digest"] == staged_replay["staged"]["summary"]["seal_digest"]
    with pytest.raises(RunnerError, match="already exists"):
        verify_and_assess(
            root=staged_replay["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            config_path=staged_replay["config_path"],
            expected_prepared_config_digest=staged_replay["prepared"]["summary"]["config_digest"],
            expected_config_digest=staged_replay["staged"]["summary"]["config_digest"],
            run_dir=staged_replay["stage_dir"],
            expected_seal_digest=staged_replay["staged"]["summary"]["seal_digest"],
            expected_stage_bind_digest=staged_replay["staged"]["summary"]["stage_bind_digest"],
            assess_out=staged_replay["assess_dir"],
        )
    assert (staged_replay["assess_dir"] / "evaluation.json").is_file()

    other_config = tmp_path / "other-config.json"
    payload = json.loads(staged_replay["config_path"].read_text())
    payload["seed"] = 43
    body = {key: value for key, value in payload.items() if key != "content_digest"}
    payload["content_digest"] = digest_payload(json.loads(json.dumps(body, sort_keys=True)))
    other_config.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with pytest.raises(RunnerStop, match="prepared configuration"):
        verify_and_assess(
            root=staged_replay["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            config_path=other_config,
            expected_prepared_config_digest=payload["content_digest"],
            expected_config_digest=staged_replay["staged"]["summary"]["config_digest"],
            run_dir=staged_replay["stage_dir"],
            expected_seal_digest=staged_replay["staged"]["summary"]["seal_digest"],
            expected_stage_bind_digest=staged_replay["staged"]["summary"]["stage_bind_digest"],
            assess_out=tmp_path / "cross-assess",
        )
