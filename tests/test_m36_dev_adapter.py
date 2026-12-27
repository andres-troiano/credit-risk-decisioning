"""Synthetic dispatch, pin and identity checks for the delayed adapter."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_access import TemporalReader, TrainingRequest
from credit_risk.temporal_robustness.m31_access import M31Access
from credit_risk.temporal_robustness.m31_seal import verify_and_release
from credit_risk.temporal_robustness.m34_access import AccessError, open_pinned_session
from credit_risk.temporal_robustness.m34_runner import prepare_replay, stage_replay
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_contract import PREDICTION_FIELDS
from credit_risk.temporal_robustness.m36_access import DelayAccessError, DelayedAccess, DelayedTrainingRequest
from credit_risk.temporal_robustness.m36_dev import main as adapter_main
from credit_risk.temporal_robustness.m36_runner import (
    DelayRunnerError,
    DelayRunnerStop,
    prepare_delayed,
    stage_delayed,
    verify_delayed_stage,
)
from credit_risk.temporal_robustness.m36_seal import DelaySealIntegrityError, consume_delayed_partition, verify_delayed_seal
from m34_fixtures import RUN, recipe_pins, write_synthetic_root


@pytest.fixture(scope="module")
def staged_baseline(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("m36b-adapter")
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
    return {
        "root": root,
        "pins": pins,
        "prepared": prepared,
        "config_path": config_path,
        "staged": staged,
        "stage_dir": stage_dir,
    }


def test_adapter_refuses_unauthorized_live_and_assessment() -> None:
    assert (
        adapter_main(
            [
                "--root",
                ".",
                "--source",
                "live",
                "prepare",
                "--expected-run-id",
                RUN,
                "--baseline-run-dir",
                ".",
                "--baseline-prepared-config",
                "missing.json",
                "--expected-baseline-prepared-config-digest",
                "a" * 64,
                "--expected-baseline-config-digest",
                "b" * 64,
                "--expected-baseline-seal-digest",
                "c" * 64,
                "--expected-baseline-bind-digest",
                "d" * 64,
                "--expected-handoff-digest",
                "e" * 64,
                "--expected-lockfile-digest",
                "f" * 64,
                "--config-out",
                "unused.json",
            ]
        )
        == 1
    )
    with pytest.raises(SystemExit):
        adapter_main(["--root", ".", "--source", "live", "--authorize-development", "assess"])
    assert not hasattr(__import__("credit_risk.temporal_robustness.m36_dev", fromlist=["verify_and_assess"]), "verify_and_assess")
    with pytest.raises(DelayRunnerError, match="live source is not authorized"):
        prepare_delayed(
            root=Path("."),
            expected_run_id=RUN,
            source_kind="live",
            baseline_run_dir=Path("."),
            expected_baseline_config_digest="a" * 64,
            expected_baseline_seal_digest="b" * 64,
            config_out=Path("unused.json"),
        )
    with pytest.raises(AccessError, match="synthetic fixture is missing"):
        open_pinned_session(
            Path("."),
            expected_run_id=RUN,
            source_kind="synthetic",
            include_outcomes=False,
            allow_live=False,
        )


def test_wrong_baseline_pins_fail_before_delayed_prepare(staged_baseline: dict) -> None:
    with pytest.raises(DelayRunnerStop, match="independent pin|does not match"):
        prepare_delayed(
            root=staged_baseline["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            baseline_run_dir=staged_baseline["stage_dir"],
            expected_baseline_config_digest=staged_baseline["staged"]["summary"]["config_digest"],
            expected_baseline_seal_digest="0" * 64,
            config_out=staged_baseline["root"] / "bad_seal" / "m36_config.json",
        )
    with pytest.raises(DelayRunnerStop, match="independent pin|does not match"):
        prepare_delayed(
            root=staged_baseline["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            baseline_run_dir=staged_baseline["stage_dir"],
            expected_baseline_config_digest="1" * 64,
            expected_baseline_seal_digest=staged_baseline["staged"]["summary"]["seal_digest"],
            config_out=staged_baseline["root"] / "bad_config" / "m36_config.json",
        )


def test_current_year_training_windows_are_rejected(staged_baseline: dict) -> None:
    session = open_pinned_session(
        staged_baseline["root"],
        expected_run_id=RUN,
        source_kind="synthetic",
        include_outcomes=True,
        allow_live=False,
    )
    access = DelayedAccess(session.reader)
    delayed = access.training(DelayedTrainingRequest(launch=2008, scheduled_year=2011))
    assert delayed.m13_request_year == 2010
    current = session.reader.training(TrainingRequest(update_year=2011))
    assert current.window_start != delayed.batch.window_start
    assert delayed.batch.update_year == 2010
    original = session.reader.training

    def _substituted(request):
        if getattr(request, "update_year", None) == 2010:
            return original(TrainingRequest(update_year=2011))
        return original(request)

    session.reader.training = _substituted  # type: ignore[method-assign]
    with pytest.raises(DelayAccessError, match="windows do not match|request year|cutoff"):
        DelayedAccess(session.reader).training(DelayedTrainingRequest(launch=2008, scheduled_year=2011))
    session.reader.training = original  # type: ignore[method-assign]


@pytest.fixture(scope="module")
def staged_delayed(staged_baseline: dict) -> dict:
    delayed_config = staged_baseline["root"] / "retained" / "m36_config.json"
    prepared = prepare_delayed(
        root=staged_baseline["root"],
        expected_run_id=RUN,
        source_kind="synthetic",
        baseline_run_dir=staged_baseline["stage_dir"],
        expected_baseline_config_digest=staged_baseline["staged"]["summary"]["config_digest"],
        expected_baseline_seal_digest=staged_baseline["staged"]["summary"]["seal_digest"],
        expected_baseline_bind_digest=staged_baseline["staged"]["summary"]["stage_bind_digest"],
        expected_baseline_prepared_config_digest=staged_baseline["prepared"]["summary"]["config_digest"],
        baseline_prepared_config_path=staged_baseline["config_path"],
        config_out=delayed_config,
    )
    delayed_stage = staged_baseline["root"] / "delayed_stage"
    staged = stage_delayed(
        root=staged_baseline["root"],
        expected_run_id=RUN,
        source_kind="synthetic",
        config_path=delayed_config,
        expected_config_digest=prepared["summary"]["config_digest"],
        baseline_run_dir=staged_baseline["stage_dir"],
        expected_baseline_config_digest=staged_baseline["staged"]["summary"]["config_digest"],
        expected_baseline_seal_digest=staged_baseline["staged"]["summary"]["seal_digest"],
        expected_baseline_bind_digest=staged_baseline["staged"]["summary"]["stage_bind_digest"],
        expected_baseline_prepared_config_digest=staged_baseline["prepared"]["summary"]["config_digest"],
        baseline_prepared_config_path=staged_baseline["config_path"],
        out_dir=delayed_stage,
    )
    return {
        **staged_baseline,
        "delayed_prepared": prepared,
        "delayed_config": delayed_config,
        "delayed_staged": staged,
        "delayed_stage": delayed_stage,
    }


def test_incorrect_lag_scope_and_stale_extension_digest_fail(staged_delayed: dict) -> None:
    config = json.loads(staged_delayed["delayed_config"].read_text())
    config["delayed_lag_months"] = 3
    config["content_digest"] = digest_payload({key: value for key, value in config.items() if key != "content_digest"})
    bad = staged_delayed["root"] / "bad_lag.json"
    bad.write_text(json.dumps(config))
    with pytest.raises(DelayRunnerStop, match="lag"):
        stage_delayed(
            root=staged_delayed["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            config_path=bad,
            expected_config_digest=config["content_digest"],
            baseline_run_dir=staged_delayed["stage_dir"],
            expected_baseline_config_digest=staged_delayed["staged"]["summary"]["config_digest"],
            expected_baseline_seal_digest=staged_delayed["staged"]["summary"]["seal_digest"],
            out_dir=staged_delayed["root"] / "lag_stage",
        )
    recipes = json.loads(staged_delayed["delayed_config"].read_text())
    recipes["recipes"] = ["RCS-01", "WOE-01", "LIN-01"]
    recipes["content_digest"] = digest_payload({key: value for key, value in recipes.items() if key != "content_digest"})
    bad_scope = staged_delayed["root"] / "bad_scope.json"
    bad_scope.write_text(json.dumps(recipes))
    with pytest.raises(DelayRunnerStop, match="recipes"):
        stage_delayed(
            root=staged_delayed["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            config_path=bad_scope,
            expected_config_digest=recipes["content_digest"],
            baseline_run_dir=staged_delayed["stage_dir"],
            expected_baseline_config_digest=staged_delayed["staged"]["summary"]["config_digest"],
            expected_baseline_seal_digest=staged_delayed["staged"]["summary"]["seal_digest"],
            out_dir=staged_delayed["root"] / "scope_stage",
        )
    stale = json.loads(staged_delayed["delayed_config"].read_text())
    stale["extension_code_fingerprints"] = {
        key: "0" * 64 for key in stale["extension_code_fingerprints"]
    }
    stale["content_digest"] = digest_payload({key: value for key, value in stale.items() if key != "content_digest"})
    bad_ext = staged_delayed["root"] / "bad_extension.json"
    bad_ext.write_text(json.dumps(stale))
    with pytest.raises(DelayRunnerStop, match="extension fingerprints"):
        stage_delayed(
            root=staged_delayed["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            config_path=bad_ext,
            expected_config_digest=stale["content_digest"],
            baseline_run_dir=staged_delayed["stage_dir"],
            expected_baseline_config_digest=staged_delayed["staged"]["summary"]["config_digest"],
            expected_baseline_seal_digest=staged_delayed["staged"]["summary"]["seal_digest"],
            out_dir=staged_delayed["root"] / "stale_stage",
        )


def test_interruption_and_overwrite_do_not_publish_or_replace(staged_delayed: dict) -> None:
    interrupted = staged_delayed["root"] / "interrupted"
    with pytest.raises(DelayRunnerStop, match="interruption"):
        stage_delayed(
            root=staged_delayed["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            config_path=staged_delayed["delayed_config"],
            expected_config_digest=staged_delayed["delayed_prepared"]["summary"]["config_digest"],
            baseline_run_dir=staged_delayed["stage_dir"],
            expected_baseline_config_digest=staged_delayed["staged"]["summary"]["config_digest"],
            expected_baseline_seal_digest=staged_delayed["staged"]["summary"]["seal_digest"],
            out_dir=interrupted,
            interrupt_after_months=1,
        )
    assert not (interrupted / "delayed_seal.json").exists()
    with pytest.raises(Exception, match="already exists"):
        stage_delayed(
            root=staged_delayed["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            config_path=staged_delayed["delayed_config"],
            expected_config_digest=staged_delayed["delayed_prepared"]["summary"]["config_digest"],
            baseline_run_dir=staged_delayed["stage_dir"],
            expected_baseline_config_digest=staged_delayed["staged"]["summary"]["config_digest"],
            expected_baseline_seal_digest=staged_delayed["staged"]["summary"]["seal_digest"],
            out_dir=staged_delayed["delayed_stage"],
        )


def test_changed_bytes_and_omitted_rows_fail_closed(staged_delayed: dict) -> None:
    session = open_pinned_session(
        staged_delayed["root"],
        expected_run_id=RUN,
        source_kind="synthetic",
        include_outcomes=False,
        allow_live=False,
    )
    access = M31Access(session.reader)
    baseline = verify_and_release(
        out_dir=staged_delayed["stage_dir"],
        access=access,
        expected_config_digest=staged_delayed["staged"]["summary"]["config_digest"],
        expected_seal_digest=staged_delayed["staged"]["summary"]["seal_digest"],
    )
    verified = verify_delayed_seal(
        out_dir=staged_delayed["delayed_stage"],
        access=access,
        expected_config_digest=staged_delayed["delayed_staged"]["summary"]["config_digest"],
        expected_seal_digest=staged_delayed["delayed_staged"]["summary"]["seal_digest"],
        expected_baseline_seal_digest=staged_delayed["staged"]["summary"]["seal_digest"],
        baseline=baseline,
    )
    path = staged_delayed["delayed_stage"] / "partitions" / "2011-01.csv.gz"
    original = path.read_bytes()
    path.write_bytes(original + b"\x00")
    with pytest.raises(DelaySealIntegrityError, match="changed after verification"):
        consume_delayed_partition(verified, "2011-01")
    path.write_bytes(original)
    omitted = staged_delayed["root"] / "omitted_stage"
    shutil.copytree(staged_delayed["delayed_stage"], omitted)
    omitted_path = omitted / "partitions" / "2011-01.csv.gz"
    with gzip.open(omitted_path, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb") as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(PREDICTION_FIELDS))
            writer.writeheader()
            for row in rows[1:]:
                writer.writerow({name: row[name] for name in PREDICTION_FIELDS})
    omitted_bytes = buffer.getvalue()
    omitted_path.write_bytes(omitted_bytes)
    seal = json.loads((omitted / "delayed_seal.json").read_text())
    for item in seal["payload_inventory"]:
        if item["path"] == "partitions/2011-01.csv.gz":
            item["sha256"] = hashlib.sha256(omitted_bytes).hexdigest()
    seal["digest"] = digest_payload({key: value for key, value in seal.items() if key != "digest"})
    (omitted / "delayed_seal.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    with pytest.raises(DelaySealIntegrityError, match="coverage is incomplete or substituted"):
        verify_delayed_seal(
            out_dir=omitted,
            access=access,
            expected_config_digest=staged_delayed["delayed_staged"]["summary"]["config_digest"],
            expected_seal_digest=seal["digest"],
            expected_baseline_seal_digest=staged_delayed["staged"]["summary"]["seal_digest"],
            baseline=baseline,
        )


def test_outcome_free_verify_consumes_both_seals(staged_delayed: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"assess": 0}

    def _blocked(*_args, **_kwargs):
        calls["assess"] += 1
        raise AssertionError("verification must not assess")

    monkeypatch.setattr("credit_risk.analytical_dataset.m13_access.TemporalReader.later_assessment", _blocked)
    monkeypatch.setattr("credit_risk.temporal_robustness.m34_access.RecheckingReader.later_assessment", _blocked)
    verified = verify_delayed_stage(
        root=staged_delayed["root"],
        expected_run_id=RUN,
        source_kind="synthetic",
        delayed_config_path=staged_delayed["delayed_config"],
        expected_delayed_config_digest=staged_delayed["delayed_staged"]["summary"]["config_digest"],
        delayed_run_dir=staged_delayed["delayed_stage"],
        expected_delayed_seal_digest=staged_delayed["delayed_staged"]["summary"]["seal_digest"],
        expected_delayed_bind_digest=staged_delayed["delayed_staged"]["summary"]["stage_bind_digest"],
        baseline_run_dir=staged_delayed["stage_dir"],
        expected_baseline_config_digest=staged_delayed["staged"]["summary"]["config_digest"],
        expected_baseline_seal_digest=staged_delayed["staged"]["summary"]["seal_digest"],
        expected_baseline_bind_digest=staged_delayed["staged"]["summary"]["stage_bind_digest"],
        expected_baseline_prepared_config_digest=staged_delayed["prepared"]["summary"]["config_digest"],
        baseline_prepared_config_path=staged_delayed["config_path"],
    )
    assert calls["assess"] == 0
    assert verified["summary"]["assessment_called"] is False
    assert verified["summary"]["consumed_delayed_rows"] > 0
    assert verified["summary"]["consumed_baseline_rows"] > 0
    tables_reader = TemporalReader
    del tables_reader
    index = json.loads((staged_delayed["delayed_stage"] / "fits" / "index.json").read_text())
    assert any(item.get("c_margin_checks", 0) > 0 for item in index["identity_months"])
    assert any(item.get("first_year_checks", 0) > 0 for item in index["identity_months"])
    assert any(item.get("base_ref_match") is True for item in index["state_checks"] if item.get("supported"))


def test_prepare_refuses_existing_configuration_output(staged_delayed: dict) -> None:
    with pytest.raises(DelayRunnerError, match="already exists"):
        prepare_delayed(
            root=staged_delayed["root"],
            expected_run_id=RUN,
            source_kind="synthetic",
            baseline_run_dir=staged_delayed["stage_dir"],
            expected_baseline_config_digest=staged_delayed["staged"]["summary"]["config_digest"],
            expected_baseline_seal_digest=staged_delayed["staged"]["summary"]["seal_digest"],
            expected_baseline_bind_digest=staged_delayed["staged"]["summary"]["stage_bind_digest"],
            expected_baseline_prepared_config_digest=staged_delayed["prepared"]["summary"]["config_digest"],
            baseline_prepared_config_path=staged_delayed["config_path"],
            config_out=staged_delayed["delayed_config"],
        )
