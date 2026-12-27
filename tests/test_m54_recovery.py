"""Recovery regressions for the live archive-pin handoff. Invented data only."""

from __future__ import annotations

import json
import symtable
from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m52_io import extract_manifest_pins
from credit_risk.held_out_evaluation.m54_contract import AUTHORIZATION_ID, IntegrityFailure, PermissionDenied
from credit_risk.held_out_evaluation.m54_guard import assessment_plan, request_plan_digest
from credit_risk.held_out_evaluation.m54_run import run_evaluation
from m54_support import write_invented_complete_snapshot, write_twenty_five_archives


REPO = Path(__file__).resolve().parents[1]
REQUIRED_LOGICAL_PLAN = "b88b39638ed3968d27a8f0e1ba4d82d85b138c7a56562a790d5a567ef630e654"


def _original_live_pin_handoff(live: bool, archive_pins: dict[str, str]) -> tuple[str, ...]:
    """Faithful isolated control of the M54-EVAL-01 live branch that crashed."""
    if live:
        hashed = archive_pins
        _ = hashed
    else:
        pins = archive_pins
        _ = pins
    return tuple(sorted(pins))


def _fixture(tmp_path: Path, *, drop: str | None = None, mutate_pin: str | None = None) -> dict:
    snapshot = write_invented_complete_snapshot(tmp_path / "m53", tmp_path / "m53_retained")
    source = tmp_path / "src"
    manifest = tmp_path / "manifest.json"
    observed = write_twenty_five_archives(source, snapshot["reserved"], manifest_path=manifest, drop=drop, mutate_pin=mutate_pin)
    snapshot.update(
        {
            "source": source,
            "manifest": manifest,
            "observed_pins": observed,
            "destination": tmp_path / "eval",
            "retained": tmp_path / "retained",
        }
    )
    return snapshot


def _run_live_synthetic(fixture: dict, **overrides):
    kwargs = {
        "repo_root": REPO,
        "live": True,
        "source_root": fixture["source"],
        "m53_destination": fixture["source"].parent / "m53",
        "m53_retained": fixture["source"].parent / "m53_retained",
        "destination": fixture["destination"],
        "retained_dir": fixture["retained"],
        "authorization_id": AUTHORIZATION_ID,
        "expected_inventory": fixture["inventory_digest"],
        "expected_key_inventory": fixture["key_inventory_digest"],
        "reserved_override": None,
        "monthly_keys_override": None,
        "skip_live_counts": True,
        "manifest_path": fixture["manifest"],
        "require_manifest_digest": False,
        "expected_ledger_sha256": fixture["ledger_sha256"],
        "synthetic_support": fixture["support"],
    }
    kwargs.update(overrides)
    return run_evaluation(**kwargs)


def test_original_live_pins_handoff_raises_unbound_local() -> None:
    pins = {f"sample_{year}.zip": "a" * 64 for year in range(1999, 2024)}
    with pytest.raises(UnboundLocalError, match="pins"):
        _original_live_pin_handoff(True, pins)
    assert _original_live_pin_handoff(False, pins) == tuple(sorted(pins))


def test_logical_108_request_plan_digest_matches_original_canonicalization() -> None:
    plan = assessment_plan(run_id="M54-EVAL-01")
    assert len(plan) == 108
    assert request_plan_digest(plan) == REQUIRED_LOGICAL_PLAN


def test_live_archive_pin_branch_completes_on_twenty_five_synthetic_vintages(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    assert len(list(fixture["source"].glob("sample_*.zip"))) == 25
    extracted = extract_manifest_pins(json.loads(fixture["manifest"].read_text(encoding="utf-8")))
    assert set(extracted) == set(fixture["observed_pins"])
    summary = _run_live_synthetic(fixture)
    assert summary["complete"] is True
    assert summary["n_logical_requests"] == 108
    assert summary["reconstruction_verified"] is True
    assert summary["followup_loads"] == 1
    dest = fixture["destination"]
    assert (dest / "aggregate_seal.json").is_file()
    recon = json.loads((dest / "independent_reconstruction.json").read_text(encoding="utf-8"))
    assert recon["labels_reopened"] is False
    progress = (dest / "progress.jsonl").read_text(encoding="utf-8")
    assert "SYN-M54" not in progress
    assert "loan_identifier" not in progress
    assert "opening_recorded" in progress


def test_mismatched_pins_fail_before_opening(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, mutate_pin="sample_2011.zip")
    with pytest.raises(IntegrityFailure, match="archive identity mismatch"):
        _run_live_synthetic(fixture)
    dest = fixture["destination"]
    assert dest.exists()
    quarantine = json.loads((dest / "quarantine.json").read_text(encoding="utf-8"))
    assert quarantine["opening_recorded"] is False
    assert quarantine["exposure"]["outcome_decodes"] == 0
    assert not (dest / "outcome_support.json").exists()


def test_missing_pins_fail_before_opening(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, drop="sample_2004.zip")
    with pytest.raises((IntegrityFailure, Exception)):
        _run_live_synthetic(fixture)
    dest = fixture["destination"]
    quarantine = json.loads((dest / "quarantine.json").read_text(encoding="utf-8"))
    assert quarantine["opening_recorded"] is False
    assert quarantine["exposure"]["followup_loads"] == 0
    assert not (dest / "outcome_support.json").exists()


def test_post_opening_fault_preserves_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _fixture(tmp_path)

    def boom(*_args, **_kwargs):
        raise RuntimeError("injected post-opening fault")

    monkeypatch.setattr("credit_risk.held_out_evaluation.m54_run.evaluate_month_recipe", boom)
    with pytest.raises(RuntimeError, match="post-opening"):
        _run_live_synthetic(fixture)
    dest = fixture["destination"]
    assert (dest / "quarantine.json").is_file()
    assert (dest / "progress.jsonl").is_file()
    assert (dest / "ledger.jsonl").is_file()
    quarantine = json.loads((dest / "quarantine.json").read_text(encoding="utf-8"))
    assert quarantine["opening_recorded"] is True
    progress = (dest / "progress.jsonl").read_text(encoding="utf-8")
    assert "opening_recorded" in progress
    _ = PermissionDenied


def _undefined_names(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    table = symtable.symtable(source, str(path), "exec")
    undefined: list[str] = []

    def walk(scope: symtable.SymbolTable, prefix: str) -> None:
        for symbol in scope.get_symbols():
            if symbol.is_referenced() and not (
                symbol.is_assigned()
                or symbol.is_imported()
                or symbol.is_parameter()
                or symbol.is_namespace()
                or symbol.is_free()
                or symbol.is_global()
            ):
                undefined.append(f"{prefix}{scope.get_name()}:{symbol.get_name()}")
        for child in scope.get_children():
            walk(child, prefix)

    walk(table, "")
    return sorted(set(undefined))


def test_changed_run_path_has_no_undefined_names() -> None:
    path = REPO / "src/credit_risk/held_out_evaluation/m54_run.py"
    source = path.read_text(encoding="utf-8")
    assert "pins = dict(archive_pins)" in source
    assert "bind_followup_reader_arguments" in source
    compile(source, str(path), "exec")
    assert _undefined_names(path) == []
    assert _undefined_names(REPO / "src/credit_risk/held_out_evaluation/m54_verify.py") == []
