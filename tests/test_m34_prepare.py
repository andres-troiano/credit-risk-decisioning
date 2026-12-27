"""M3.4 prepare/pin checks on invented synthetic identity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.temporal_robustness.m31_identity import handoff_digest
from credit_risk.temporal_robustness.m32_fit import fit_authorized_base
from credit_risk.temporal_robustness.m34 import main
from credit_risk.temporal_robustness.m34_access import AccessError, open_pinned_session
from credit_risk.temporal_robustness.m34_runner import RunnerError, RunnerStop, prepare_replay
from m34_fixtures import RUN, recipe_pins, write_synthetic_root


def test_prepare_validates_pins_and_does_not_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pins = write_synthetic_root(tmp_path)
    calls = {"fit": 0}

    def _blocked(*_args, **_kwargs):
        calls["fit"] += 1
        raise AssertionError("prepare must not fit")

    monkeypatch.setattr("credit_risk.temporal_robustness.m32_fit.fit_authorized_base", _blocked)
    monkeypatch.setattr("credit_risk.temporal_robustness.m32_engine.fit_authorized_base", _blocked)
    config_out = tmp_path / "pins" / "m3_config.json"
    payload = prepare_replay(
        root=tmp_path,
        expected_run_id=RUN,
        source_kind="synthetic",
        handoff_path=Path(pins["handoff_path"]),
        expected_handoff_digest=pins["handoff_digest"],
        expected_manifest_digest=pins["manifest_digest"],
        expected_ranking_digest=pins["ranking_digest"],
        expected_m2_seal_digest=pins["m2_seal_digest"],
        recipe_pins=recipe_pins(),
        config_out=config_out,
    )
    assert calls["fit"] == 0
    assert payload["summary"]["fitting_called"] is False
    assert payload["config"]["reuse_historical_fits"] is False
    assert payload["config"]["m2_seal_payload_verified"] is False
    assert payload["config"]["primary_recipes"] == ["RCS-01", "WOE-01", "LGB-04"]
    assert payload["config"]["sensitivity_recipes"] == ["LIN-01"]
    assert payload["summary"]["retain_config_digest_outside_output_tree"] is True
    assert config_out.is_file()
    assert fit_authorized_base is not None


def test_prepare_rejects_bad_handoff_pin(tmp_path: Path) -> None:
    pins = write_synthetic_root(tmp_path)
    with pytest.raises(RunnerStop, match="handoff digest"):
        prepare_replay(
            root=tmp_path,
            expected_run_id=RUN,
            source_kind="synthetic",
            handoff_path=Path(pins["handoff_path"]),
            expected_handoff_digest="0" * 64,
            expected_manifest_digest=pins["manifest_digest"],
            expected_ranking_digest=pins["ranking_digest"],
            expected_m2_seal_digest=pins["m2_seal_digest"],
            recipe_pins=recipe_pins(),
            config_out=tmp_path / "m3_config.json",
        )


def test_prepare_rejects_mismatched_recipe_identity(tmp_path: Path) -> None:
    pins = write_synthetic_root(tmp_path)
    bad = recipe_pins()
    bad["RCS-01"] = dict(bad["RCS-01"])
    bad["RCS-01"]["candidate_id"] = "a" * 64
    with pytest.raises(RunnerStop, match="candidate identity"):
        prepare_replay(
            root=tmp_path,
            expected_run_id=RUN,
            source_kind="synthetic",
            handoff_path=Path(pins["handoff_path"]),
            expected_handoff_digest=pins["handoff_digest"],
            expected_manifest_digest=pins["manifest_digest"],
            expected_ranking_digest=pins["ranking_digest"],
            expected_m2_seal_digest=pins["m2_seal_digest"],
            recipe_pins=bad,
            config_out=tmp_path / "m3_config.json",
        )


def test_synthetic_session_does_not_fall_through_to_live(tmp_path: Path) -> None:
    with pytest.raises(AccessError, match="live inputs are not used as a fallback"):
        open_pinned_session(
            tmp_path,
            expected_run_id=RUN,
            source_kind="synthetic",
            include_outcomes=False,
        )


def test_live_source_is_not_authorized(tmp_path: Path) -> None:
    with pytest.raises(AccessError, match="live source is not authorized"):
        open_pinned_session(
            tmp_path,
            expected_run_id=RUN,
            source_kind="live",
            include_outcomes=False,
            allow_live=False,
        )


def test_cli_requires_explicit_root_and_source() -> None:
    with pytest.raises(SystemExit):
        main(["prepare"])
    assert RunnerError is not None


def test_prepare_rejects_missing_m2_seal_identity(tmp_path: Path) -> None:
    pins = write_synthetic_root(tmp_path)
    handoff_path = Path(pins["handoff_path"])
    payload = json.loads(handoff_path.read_text())
    payload["provenance"].pop("corrected_seal_digest", None)
    payload["provenance"].pop("prediction_seal_digest", None)
    payload["content_digest"] = handoff_digest(payload)
    handoff_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (handoff_path.parent / "digest.sha256").write_text(payload["content_digest"] + "\n")
    with pytest.raises(RunnerStop, match="missing the recorded M2 seal identity"):
        prepare_replay(
            root=tmp_path,
            expected_run_id=RUN,
            source_kind="synthetic",
            handoff_path=handoff_path,
            expected_handoff_digest=payload["content_digest"],
            expected_manifest_digest=pins["manifest_digest"],
            expected_ranking_digest=pins["ranking_digest"],
            expected_m2_seal_digest=pins["m2_seal_digest"],
            recipe_pins=recipe_pins(),
            config_out=tmp_path / "m3_config.json",
        )


def test_prepare_rejects_mismatched_settings_digest(tmp_path: Path) -> None:
    pins = write_synthetic_root(tmp_path)
    bad = recipe_pins()
    bad["LGB-04"] = dict(bad["LGB-04"])
    bad["LGB-04"]["settings_digest"] = "b" * 64
    with pytest.raises(RunnerStop, match="settings"):
        prepare_replay(
            root=tmp_path,
            expected_run_id=RUN,
            source_kind="synthetic",
            handoff_path=Path(pins["handoff_path"]),
            expected_handoff_digest=pins["handoff_digest"],
            expected_manifest_digest=pins["manifest_digest"],
            expected_ranking_digest=pins["ranking_digest"],
            expected_m2_seal_digest=pins["m2_seal_digest"],
            recipe_pins=bad,
            config_out=tmp_path / "m3_config.json",
        )


def test_prepare_cannot_overwrite_retained_configuration(tmp_path: Path) -> None:
    pins = write_synthetic_root(tmp_path)
    config_out = tmp_path / "pins" / "m3_config.json"
    kwargs = dict(
        root=tmp_path,
        expected_run_id=RUN,
        source_kind="synthetic",
        handoff_path=Path(pins["handoff_path"]),
        expected_handoff_digest=pins["handoff_digest"],
        expected_manifest_digest=pins["manifest_digest"],
        expected_ranking_digest=pins["ranking_digest"],
        expected_m2_seal_digest=pins["m2_seal_digest"],
        recipe_pins=recipe_pins(),
        config_out=config_out,
    )
    prepare_replay(**kwargs)
    with pytest.raises(RunnerError, match="already exists"):
        prepare_replay(**kwargs)
