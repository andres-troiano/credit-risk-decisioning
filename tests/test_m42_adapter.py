"""Synthetic M3.4b verification-to-profile adapter checks."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from credit_risk.core.inventory import sha256_file
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m32_engine import ReplayEngine
from credit_risk.temporal_robustness.m32_fit import fit_authorized_base, score_margins
from credit_risk.temporal_robustness.m34_runner import verify_and_assess
from credit_risk.portfolio_decisioning.m42_adapter import AdapterError, hash_compressed_identity_file, profile_verified_m34b_stage
from credit_risk.portfolio_decisioning.m42_entry import main as entry_main
from m42_m34_fixtures import write_m34b_fixture


@pytest.fixture(scope="module")
def staged(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("m42-m34b")
    return write_m34b_fixture(root)


def _profile(staged: dict, **overrides):
    payload = {
        "root": staged["root"],
        "expected_run_id": staged["run_id"],
        "source_kind": "synthetic",
        "stage_dir": staged["stage_dir"],
        "expected_pins": staged["pins"],
        "expected_unique_scoring_loans": staged["n_unique_scoring_loans"],
        "outcome_identity_path": staged["outcome_path"],
        "prepared_config_path": staged["prepared_config_path"],
    }
    payload.update(overrides)
    return profile_verified_m34b_stage(**payload)


def test_verified_raw_margin_partitions_profile_without_entry_upb(staged: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    original_gzip = gzip.open

    def _guarded_gzip(path, *args, **kwargs):
        text = str(path)
        opened.append(text)
        if text.endswith("outcomes.csv.gz"):
            raise AssertionError("outcome payload was decompressed")
        return original_gzip(path, *args, **kwargs)

    monkeypatch.setattr(gzip, "open", _guarded_gzip)
    monkeypatch.setattr("credit_risk.feasibility.m02_io.gzip.open", _guarded_gzip)

    def _blocked_fit(*_args, **_kwargs):
        raise AssertionError("model fitting was called")

    def _blocked_score(*_args, **_kwargs):
        raise AssertionError("model scoring was called")

    def _blocked_assess(*_args, **_kwargs):
        raise AssertionError("assessment path was called")

    monkeypatch.setattr("credit_risk.temporal_robustness.m32_fit.fit_authorized_base", _blocked_fit)
    monkeypatch.setattr("credit_risk.temporal_robustness.m32_engine.fit_authorized_base", _blocked_fit)
    monkeypatch.setattr("credit_risk.temporal_robustness.m32_fit.score_margins", _blocked_score)
    monkeypatch.setattr("credit_risk.temporal_robustness.m32_engine.score_margins", _blocked_score)
    monkeypatch.setattr("credit_risk.temporal_robustness.m34_runner.verify_and_assess", _blocked_assess)

    result = _profile(staged)
    assert result["n_upstream_units_verified"] == 16
    assert result["filtered_after_verification"] is True
    assert result["calendar"]["n_launch_months"] == 213
    assert result["calendar"]["n_distinct_months"] == 129
    assert result["support"]["n_cells"] == 144
    assert result["support"]["n_control_months"] == 48
    assert result["support"]["n_unique_scoring_loans"] == staged["n_unique_scoring_loans"]
    assert result["reads"]["include_outcomes"] is False
    assert result["reads"]["outcome_rows_loaded"] is False
    assert result["reads"]["assessment_calls"] == 0
    assert result["reads"]["verify_and_assess"] is False
    assert result["reads"]["refitted"] is False
    assert result["reads"]["rescored"] is False
    assert result["reads"]["identity_outcome_hash"] == hash_compressed_identity_file(staged["outcome_path"])
    assert result["memory"]["peak_cells_resident"] == 1
    assert result["memory"]["loan_threshold_matrix_entries"] == 0
    assert result["proposal"]["tau"]
    assert result["frozen"] is False
    sample = next((staged["stage_dir"] / "partitions").glob("2008-01.csv.gz"))
    with original_gzip(sample, "rt", encoding="utf-8") as handle:
        header = handle.readline()
    assert "raw_margin" in header
    assert "entry_upb" not in header
    assert "oriented_margin" not in header
    assert not any(path.endswith("outcomes.csv.gz") for path in opened)


def test_identity_hash_allows_compressed_mock_file(staged: dict) -> None:
    digest = hash_compressed_identity_file(staged["outcome_path"])
    assert len(digest) == 64
    result = _profile(staged)
    assert result["reads"]["identity_outcome_hash"] == digest


def test_outcome_rows_assessment_and_live_default_are_refused(staged: dict) -> None:
    with pytest.raises(AdapterError):
        _profile(staged, include_outcomes=True)
    with pytest.raises(AdapterError):
        profile_verified_m34b_stage(
            root=staged["root"],
            expected_run_id=staged["run_id"],
            source_kind="live",
            stage_dir=staged["stage_dir"],
            expected_pins=staged["pins"],
            allow_live=False,
        )
    assert entry_main(
        [
            "--root",
            str(staged["root"]),
            "--source",
            "live",
            "--expected-run-id",
            staged["run_id"],
            "--stage-dir",
            str(staged["stage_dir"]),
            "--expected-prepared-config-digest",
            staged["pins"]["prepared_config"],
            "--expected-seal-config-digest",
            staged["pins"]["seal_config"],
            "--expected-prediction-seal-digest",
            staged["pins"]["prediction_seal"],
            "--expected-stage-bind-digest",
            staged["pins"]["stage_bind"],
            "--out",
            str(staged["root"] / "live_out.json"),
        ]
    ) == 1


def _reseal_after_partition_edit(stage_dir: Path, month: str, pins: dict) -> dict:
    partition = stage_dir / "partitions" / f"{month}.csv.gz"
    seal_path = stage_dir / "replay_seal.json"
    bind_path = stage_dir / "stage_bind.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    for item in seal["payload_inventory"]:
        if item["path"] == f"partitions/{month}.csv.gz":
            item["sha256"] = sha256_file(partition)
    seal["digest"] = digest_payload({key: value for key, value in seal.items() if key != "digest"})
    seal_path.write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bind = json.loads(bind_path.read_text(encoding="utf-8"))
    bind["seal_digest"] = seal["digest"]
    bind["digest"] = digest_payload({key: value for key, value in bind.items() if key != "digest"})
    bind_path.write_text(json.dumps(bind, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    updated = dict(pins)
    updated["prediction_seal"] = seal["digest"]
    updated["stage_bind"] = bind["digest"]
    return updated


def test_pin_mismatch_corrupted_lin01_missing_controls_and_altered_bytes_block_profile(
    staged: dict, tmp_path: Path
) -> None:
    for role in ("prepared_config", "seal_config", "prediction_seal", "stage_bind"):
        bad = dict(staged["pins"])
        bad[role] = "0" * 64
        with pytest.raises(AdapterError):
            _profile(staged, expected_pins=bad)

    partition = staged["stage_dir"] / "partitions" / "2008-01.csv.gz"
    original = partition.read_bytes()
    partition.write_bytes(original + b"\x00")
    with pytest.raises(AdapterError):
        _profile(staged)
    partition.write_bytes(original)

    seal_path = staged["stage_dir"] / "replay_seal.json"
    bind_path = staged["stage_dir"] / "stage_bind.json"
    original_seal = seal_path.read_bytes()
    original_bind = bind_path.read_bytes()
    raw = gzip.open(partition, "rt", encoding="utf-8").read()
    lines = raw.splitlines()
    rewritten = [lines[0]]
    changed = False
    for line in lines[1:]:
        if (not changed) and ",LIN-01," in line:
            parts = line.split(",")
            # predicted_probability is the second-to-last field in the sealed schema.
            parts[-2] = "nan"
            rewritten.append(",".join(parts))
            changed = True
        else:
            rewritten.append(line)
    assert changed
    with gzip.open(partition, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(rewritten) + "\n")
    resealed_pins = _reseal_after_partition_edit(staged["stage_dir"], "2008-01", staged["pins"])
    with pytest.raises(AdapterError, match="safeguarded domain"):
        _profile(staged, expected_pins=resealed_pins)
    partition.write_bytes(original)
    seal_path.write_bytes(original_seal)
    bind_path.write_bytes(original_bind)

    missing_root = tmp_path / "missing-controls"
    missing = write_m34b_fixture(missing_root, missing_month="2008-01")
    with pytest.raises(AdapterError):
        profile_verified_m34b_stage(
            root=missing["root"],
            expected_run_id=missing["run_id"],
            source_kind="synthetic",
            stage_dir=missing["stage_dir"],
            expected_pins=missing["pins"],
            prepared_config_path=missing["prepared_config_path"],
        )


def test_profile_does_not_reconstruct_probability_from_margin(staged: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*_args, **_kwargs):
        raise AssertionError("probability was reconstructed from the margin")

    monkeypatch.setattr("credit_risk.predictive_benchmark.m24_calibration.apply_primary_mapping", _blocked)
    monkeypatch.setattr("credit_risk.temporal_robustness.m31_state.fake_probability", _blocked)
    result = _profile(staged)
    assert result["support"]["n_cells"] == 144
    _ = (ReplayEngine, fit_authorized_base, score_margins, verify_and_assess)
