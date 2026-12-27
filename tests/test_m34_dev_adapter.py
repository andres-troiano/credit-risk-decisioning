"""Development-adapter dispatch checks on invented live-layout substitutes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_io import write_csv_gz, write_json
from credit_risk.analytical_dataset.m13_access import TemporalTables
from credit_risk.analytical_dataset.m13_contract import CANDIDATE_TABLE_FIELDS, FEATURE_TABLE_FIELDS, OUTCOME_TABLE_FIELDS
from credit_risk.predictive_benchmark.m21_identity import DataLineage, expected_historical_lineage
from credit_risk.temporal_robustness.m31_access import M31Access
from credit_risk.temporal_robustness.m31_seal import verify_and_release
from credit_risk.temporal_robustness.m32_recipes import bind_recipe_to_lineage, source_recipe
from credit_risk.temporal_robustness.m34 import main as synthetic_main
from credit_risk.temporal_robustness.m34_access import AccessError, RecheckingReader, open_pinned_session
from credit_risk.temporal_robustness.m34_dev import main as adapter_main
from credit_risk.temporal_robustness.m34_dev import prepare_development, stage_development
from credit_risk.temporal_robustness.m34_runner import RunnerError, RunnerStop, prepare_replay, stage_replay
from credit_risk.core.schema import ENTRY_INDEX_FIELDS, FOLLOWUP_VIEW_FIELDS, POPULATION_VIEW_FIELDS
from m34_fixtures import full_calendar_tables, invented_digest, recipe_pins
from credit_risk.temporal_robustness.m31_identity import handoff_digest
from credit_risk.temporal_robustness.m32_recipes import synthetic_handoff_payload

ADAPTER_RUN = "20261225T010101Z_full"
INDEX = "m0.1-entry-v2"


def _rewrite_run(tables: TemporalTables, run_id: str) -> TemporalTables:
    def _rows(rows: list[dict[str, str]] | None) -> list[dict[str, str]] | None:
        if rows is None:
            return None
        rewritten = []
        for row in rows:
            item = dict(row)
            item["run_id"] = run_id
            rewritten.append(item)
        return rewritten

    return TemporalTables(
        candidates=_rows(tables.candidates) or [],
        features=_rows(tables.features) or [],
        outcomes=_rows(tables.outcomes),
        run_id=run_id,
        index_version=tables.index_version,
        m11_dataset_version=tables.m11_dataset_version,
        m12_dataset_version=tables.m12_dataset_version,
    )


def _write_m0_pin(root: Path, run_id: str) -> None:
    accepted = root / "data/interim/m0/accepted"
    accepted.mkdir(parents=True, exist_ok=True)
    index_row = {name: "" for name in ENTRY_INDEX_FIELDS}
    index_row.update(
        {
            "index_version": INDEX,
            "loan_identifier": "PIN1",
            "entry_month": "2015-01",
            "source_vintage": "2015",
        }
    )
    pop_row = {name: "" for name in POPULATION_VIEW_FIELDS}
    pop_row.update({"index_version": INDEX, "loan_identifier": "PIN1", "entry_month": "2015-01"})
    follow_row = {name: "" for name in FOLLOWUP_VIEW_FIELDS}
    follow_row.update(
        {
            "index_version": INDEX,
            "loan_identifier": "PIN1",
            "entry_month": "2015-01",
            "period": "2015-02",
            "months_since_entry": "1",
        }
    )
    write_csv_gz(accepted / "entry_index.csv.gz", ENTRY_INDEX_FIELDS, [index_row])
    write_csv_gz(accepted / "population_view.csv.gz", POPULATION_VIEW_FIELDS, [pop_row])
    write_csv_gz(accepted / "followup_view.csv.gz", FOLLOWUP_VIEW_FIELDS, [follow_row])
    write_csv_gz(
        accepted / "followup_coverage.csv.gz",
        ("index_version", "loan_identifier", "entry_month", "n_followup_rows"),
        [
            {
                "index_version": INDEX,
                "loan_identifier": "PIN1",
                "entry_month": "2015-01",
                "n_followup_rows": "1",
            }
        ],
    )
    write_json(
        accepted / "run_manifest.json",
        {"run_id": run_id, "label": "full", "index_version": INDEX, "years_read": [2015]},
    )
    write_json(
        root / "data/interim/m0/CURRENT.json",
        {
            "accepted_path": "data/interim/m0/accepted",
            "run_id": run_id,
            "index_version": INDEX,
            "files": {
                name: sha256_file(accepted / name)
                for name in (
                    "entry_index.csv.gz",
                    "population_view.csv.gz",
                    "followup_view.csv.gz",
                    "followup_coverage.csv.gz",
                    "run_manifest.json",
                )
            },
        },
    )
    write_json(
        root / "artifacts/m0_1/access_config.json",
        {
            "pretest_information_cutoff": "2020-12",
            "extraction_allowance_months": 3,
            "horizon_months": 24,
            "latest_allowed_decision": "2018-09",
            "followup_start_offset": 1,
            "followup_end_offset": 24,
        },
    )


def _write_m1_artifacts(root: Path, tables: TemporalTables) -> None:
    interim = root / "data/interim/m1" / tables.run_id
    write_csv_gz(interim / "candidates.csv.gz", CANDIDATE_TABLE_FIELDS, tables.candidates)
    write_csv_gz(interim / "features.csv.gz", FEATURE_TABLE_FIELDS, tables.features)
    write_csv_gz(interim / "outcomes.csv.gz", OUTCOME_TABLE_FIELDS, tables.outcomes or [])
    write_json(
        interim / "run_manifest.json",
        {
            "dataset_version": "m1.1-entries-v1.1",
            "run_id": tables.run_id,
            "index_version": INDEX,
        },
    )
    write_json(
        interim / "outcomes_manifest.json",
        {
            "dataset_version": "m1.2-outcomes-v1",
            "interface_version": "m1.2-outcome-fn-v1",
            "m11_dataset_version": "m1.1-entries-v1.1",
            "run_id": tables.run_id,
            "index_version": INDEX,
            "files": {
                "m11_candidates_sha256": sha256_file(interim / "candidates.csv.gz"),
                "m11_features_sha256": sha256_file(interim / "features.csv.gz"),
            },
        },
    )


def write_adapter_root(root: Path, *, run_id: str = ADAPTER_RUN) -> dict[str, str]:
    tables = _rewrite_run(full_calendar_tables(), run_id)
    _write_m0_pin(root, run_id)
    _write_m1_artifacts(root, tables)
    manifest = invented_digest("adapter-manifest")
    ranking = invented_digest("adapter-ranking")
    seal = invented_digest("adapter-m2-seal")
    handoff = synthetic_handoff_payload(run_id=run_id, manifest_digest=manifest, ranking_digest=ranking)
    handoff["provenance"]["corrected_seal_digest"] = seal
    handoff["content_digest"] = handoff_digest(handoff)
    handoff_dir = root / "handoff"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    (handoff_dir / "handoff.json").write_text(json.dumps(handoff, indent=2, sort_keys=True) + "\n")
    (handoff_dir / "digest.sha256").write_text(handoff["content_digest"] + "\n")
    pins = recipe_pins()
    (root / "recipe_pins.json").write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    return {
        "run_id": run_id,
        "handoff_digest": handoff["content_digest"],
        "manifest_digest": manifest,
        "ranking_digest": ranking,
        "m2_seal_digest": seal,
        "handoff_path": str(handoff_dir / "handoff.json"),
        "recipe_pins_path": str(root / "recipe_pins.json"),
    }


def _prepare_kwargs(root: Path, pins: dict[str, str], config_out: Path) -> dict:
    return dict(
        root=root,
        expected_run_id=pins["run_id"],
        source_kind="live",
        handoff_path=Path(pins["handoff_path"]),
        expected_handoff_digest=pins["handoff_digest"],
        expected_manifest_digest=pins["manifest_digest"],
        expected_ranking_digest=pins["ranking_digest"],
        expected_m2_seal_digest=pins["m2_seal_digest"],
        recipe_pins=recipe_pins(),
        config_out=config_out,
        development_authorized=True,
    )


def test_historical_lineage_preserves_frozen_candidate_ids() -> None:
    historical = expected_historical_lineage()
    invented = DataLineage(run_id=ADAPTER_RUN)
    for alias in ("RCS-01", "WOE-01", "LGB-04", "LIN-01"):
        source = source_recipe(alias)
        rebound_live = bind_recipe_to_lineage(source, historical)
        rebound_invented = bind_recipe_to_lineage(source, invented)
        assert rebound_live["candidate_id"] == source["candidate_id"]
        assert rebound_invented["candidate_id"] != source["candidate_id"]
        assert rebound_live["settings_digest"] == source["settings_digest"]


def test_adapter_refuses_without_explicit_authorization(tmp_path: Path) -> None:
    with pytest.raises(RunnerError, match="not authorized"):
        prepare_development(
            root=tmp_path,
            expected_run_id=ADAPTER_RUN,
            source_kind="live",
            handoff_path=tmp_path / "handoff.json",
            expected_handoff_digest="0" * 64,
            expected_manifest_digest="1" * 64,
            expected_ranking_digest="2" * 64,
            expected_m2_seal_digest="3" * 64,
            recipe_pins=recipe_pins(),
            config_out=tmp_path / "m3_config.json",
        )


def test_adapter_refuses_synthetic_source(tmp_path: Path) -> None:
    with pytest.raises(RunnerError, match="explicit live source"):
        prepare_development(
            root=tmp_path,
            expected_run_id=ADAPTER_RUN,
            source_kind="synthetic",
            handoff_path=tmp_path / "handoff.json",
            expected_handoff_digest="0" * 64,
            expected_manifest_digest="1" * 64,
            expected_ranking_digest="2" * 64,
            expected_m2_seal_digest="3" * 64,
            recipe_pins=recipe_pins(),
            config_out=tmp_path / "m3_config.json",
            development_authorized=True,
        )


def test_default_live_session_and_cli_remain_refused(tmp_path: Path) -> None:
    with pytest.raises(AccessError, match="live source is not authorized"):
        open_pinned_session(
            tmp_path,
            expected_run_id=ADAPTER_RUN,
            source_kind="live",
            include_outcomes=False,
        )
    live_prepare = [
        "--root",
        str(tmp_path),
        "--source",
        "live",
        "prepare",
        "--expected-run-id",
        ADAPTER_RUN,
        "--handoff",
        "handoff.json",
        "--expected-handoff-digest",
        "0" * 64,
        "--expected-manifest-digest",
        "1" * 64,
        "--expected-ranking-digest",
        "2" * 64,
        "--expected-m2-seal-digest",
        "3" * 64,
        "--recipe-pins",
        "recipe_pins.json",
        "--config-out",
        str(tmp_path / "m3_config.json"),
    ]
    assert synthetic_main(live_prepare) == 1
    assert adapter_main(live_prepare) == 1


def test_live_layout_does_not_fall_back_from_synthetic(tmp_path: Path) -> None:
    write_adapter_root(tmp_path)
    with pytest.raises(AccessError, match="live inputs are not used as a fallback"):
        open_pinned_session(
            tmp_path,
            expected_run_id=ADAPTER_RUN,
            source_kind="synthetic",
            include_outcomes=False,
        )


def test_adapter_prepare_uses_pinned_reader_and_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pins = write_adapter_root(tmp_path)
    calls = {"fit": 0}

    def _blocked(*_args, **_kwargs):
        calls["fit"] += 1
        raise AssertionError("prepare must not fit")

    monkeypatch.setattr("credit_risk.temporal_robustness.m32_fit.fit_authorized_base", _blocked)
    monkeypatch.setattr("credit_risk.temporal_robustness.m32_engine.fit_authorized_base", _blocked)
    payload = prepare_development(**_prepare_kwargs(tmp_path, pins, tmp_path / "retained" / "m3_config.json"))
    session = open_pinned_session(
        tmp_path,
        expected_run_id=ADAPTER_RUN,
        source_kind="live",
        include_outcomes=False,
        allow_live=True,
    )
    assert calls["fit"] == 0
    assert payload["summary"]["fitting_called"] is False
    assert payload["config"]["source_kind"] == "live"
    assert payload["config"]["input_identity"]["identity_digest"]
    assert payload["config"]["input_identity"]["outcome_sha256"]
    assert payload["config"]["input_identity"]["access_version"] == "m1.3-temporal-access-v1"
    assert payload["config"]["input_identity"]["calendar_version"] == "m1.3-calendar-v1"
    assert payload["config"]["reuse_historical_fits"] is False
    assert isinstance(session.reader, RecheckingReader)
    assert session.live_access is not None
    recorded = {item["alias"]: item["candidate_id"] for item in payload["config"]["recipe_records"]}
    assert recorded["RCS-01"] == recipe_pins()["RCS-01"]["candidate_id"]


def test_adapter_rejects_wrong_run_role_config_and_identity(tmp_path: Path) -> None:
    pins = write_adapter_root(tmp_path)
    config_out = tmp_path / "retained" / "m3_config.json"
    with pytest.raises((AccessError, RunnerError, RunnerStop)):
        prepare_development(
            **{
                **_prepare_kwargs(tmp_path, pins, tmp_path / "wrong-run.json"),
                "expected_run_id": "20261225T020202Z_full",
            }
        )
    bad_pins = recipe_pins()
    bad_pins["WOE-01"] = dict(bad_pins["WOE-01"])
    bad_pins["WOE-01"]["candidate_id"] = "a" * 64
    with pytest.raises(RunnerStop, match="candidate identity"):
        prepare_development(**{**_prepare_kwargs(tmp_path, pins, tmp_path / "bad-role.json"), "recipe_pins": bad_pins})
    prepared = prepare_development(**_prepare_kwargs(tmp_path, pins, config_out))
    with pytest.raises(RunnerStop, match="configuration digest"):
        stage_development(
            root=tmp_path,
            expected_run_id=ADAPTER_RUN,
            source_kind="live",
            config_path=config_out,
            expected_config_digest="0" * 64,
            out_dir=tmp_path / "bad-config-stage",
            development_authorized=True,
        )
    candidate_path = tmp_path / "data/interim/m1" / ADAPTER_RUN / "candidates.csv.gz"
    original = candidate_path.read_bytes()
    candidate_path.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
    with pytest.raises((AccessError, RunnerStop)):
        stage_development(
            root=tmp_path,
            expected_run_id=ADAPTER_RUN,
            source_kind="live",
            config_path=config_out,
            expected_config_digest=prepared["summary"]["config_digest"],
            out_dir=tmp_path / "changed-identity-stage",
            development_authorized=True,
        )


def test_adapter_stage_cannot_assess_and_failed_stage_cannot_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pins = write_adapter_root(tmp_path)
    config_out = tmp_path / "retained" / "m3_config.json"
    prepared = prepare_development(**_prepare_kwargs(tmp_path, pins, config_out))
    calls = {"assess": 0}

    def _blocked(*_args, **_kwargs):
        calls["assess"] += 1
        raise AssertionError("staging must not assess")

    monkeypatch.setattr("credit_risk.analytical_dataset.m13_access.TemporalReader.later_assessment", _blocked)
    monkeypatch.setattr("credit_risk.temporal_robustness.m34_access.RecheckingReader.later_assessment", _blocked)
    with pytest.raises(RunnerStop, match="injected staging interruption"):
        stage_development(
            root=tmp_path,
            expected_run_id=ADAPTER_RUN,
            source_kind="live",
            config_path=config_out,
            expected_config_digest=prepared["summary"]["config_digest"],
            out_dir=tmp_path / "interrupted",
            development_authorized=True,
            interrupt_after_months=1,
        )
    assert calls["assess"] == 0
    assert not (tmp_path / "interrupted" / "replay_seal.json").exists()
    with pytest.raises(SystemExit):
        adapter_main(["--root", str(tmp_path), "--source", "live", "--authorize-development", "assess"])
    assert not hasattr(__import__("credit_risk.temporal_robustness.m34_dev", fromlist=["verify_and_assess"]), "verify_and_assess")


@pytest.fixture(scope="module")
def staged_adapter(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("m34-adapter")
    pins = write_adapter_root(root)
    config_path = root / "retained" / "m3_config.json"
    prepared = prepare_development(**_prepare_kwargs(root, pins, config_path))
    stage_dir = root / "stage"
    staged = stage_development(
        root=root,
        expected_run_id=ADAPTER_RUN,
        source_kind="live",
        config_path=config_path,
        expected_config_digest=prepared["summary"]["config_digest"],
        out_dir=stage_dir,
        development_authorized=True,
    )
    return {
        "root": root,
        "pins": pins,
        "config_path": config_path,
        "prepared": prepared,
        "staged": staged,
        "stage_dir": stage_dir,
    }


def test_adapter_stage_format_is_consumable_without_assessment(staged_adapter: dict) -> None:
    staged = staged_adapter["staged"]["summary"]
    assert staged["assessment_called"] is False
    assert staged["n_declared_units"] == 16
    assert staged["n_scheduled_slots"] == 72
    session = open_pinned_session(
        staged_adapter["root"],
        expected_run_id=ADAPTER_RUN,
        source_kind="live",
        include_outcomes=True,
        allow_live=True,
    )
    verified = verify_and_release(
        out_dir=staged_adapter["stage_dir"],
        access=M31Access(session.reader),
        expected_config_digest=staged["config_digest"],
        expected_seal_digest=staged["seal_digest"],
    )
    assert verified.seal_digest == staged["seal_digest"]
    bind = json.loads((staged_adapter["stage_dir"] / "stage_bind.json").read_text())
    assert bind["prepared_config_digest"] == staged_adapter["prepared"]["summary"]["config_digest"]
    assert bind["assessment_authorized"] is False
    assert prepare_replay is not None
    assert stage_replay is not None
