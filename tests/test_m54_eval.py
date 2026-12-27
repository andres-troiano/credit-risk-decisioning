"""Named isolated M5.4 end-to-end synthetic evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m51_calendar import RESERVED_MONTHS
from credit_risk.held_out_evaluation.m53_verify import verify_partition_payload
from credit_risk.held_out_evaluation.m54_contract import PermissionDenied
from credit_risk.held_out_evaluation.m54_reader import GuardedEvaluationReader
from credit_risk.held_out_evaluation.m54_run import run_evaluation
from credit_risk.held_out_evaluation.m54_guard import Ledger, M54Guard, assessment_plan, expected_permit, request_plan_digest
from credit_risk.held_out_evaluation.m54_contract import AMENDMENT_SHA256
from m54_support import AUTH, write_followup_zip, write_seal


def test_altered_last_partition_reads_zero_outcomes(tmp_path: Path) -> None:
    seal = tmp_path / "seal"
    keys = write_seal(seal, ["2021-01"], n=5)
    last = seal / "partitions" / "2021-01_LGB-04.json"
    payload = json.loads(last.read_text(encoding="utf-8"))
    payload["n"] = payload["n"] + 1
    last.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(Exception):
        verify_partition_payload(payload, expected_keys=keys["2021-01"])


def test_reader_filters_key_and_date_before_decode(tmp_path: Path) -> None:
    dest = tmp_path / "run"
    dest.mkdir()
    guard = M54Guard(run_id=AUTH, destination=dest, ledger=Ledger(path=dest / "ledger.jsonl"), allow_live=False)
    plan = assessment_plan(run_id=AUTH)
    guard.authorize(
        expected_permit(
            run_id=AUTH,
            destination=dest,
            inventory_digest="inv",
            request_plan_digest=request_plan_digest(plan),
            amendment_sha256=AMENDMENT_SHA256,
            live=False,
        )
    )
    source = tmp_path / "src"
    reserved = {"SYN-M54-0001": "2021-01"}
    path = write_followup_zip(source, reserved)
    reader = GuardedEvaluationReader(guard, source, allow_live=False)
    reader.hash_archives({"sample_2021.zip": __import__("hashlib").sha256(path.read_bytes()).hexdigest()})
    guard.record_opening()
    followup = reader.collect_reserved_followup(("sample_2021.zip",), authorized=reserved, cutoff="2025-12")
    offsets = [int(row["months_since_entry"]) for row in followup["SYN-M54-0001"]]
    assert offsets
    assert min(offsets) >= 1
    assert max(offsets) <= 24
    guard.release()


def test_end_to_end_synthetic_evaluation_and_reconstruction(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    m53 = tmp_path / "m53"
    seal = m53 / "seal"
    keys_by_month = write_seal(seal, list(RESERVED_MONTHS), n=5)
    reserved = {key: month for month, keys in keys_by_month.items() for key in keys}
    monthly = {month: tuple(keys) for month, keys in keys_by_month.items()}
    source = tmp_path / "src"
    write_followup_zip(source, reserved)
    dest = tmp_path / "eval"
    retained = tmp_path / "retained"
    summary = run_evaluation(
        repo_root=repo,
        live=False,
        source_root=source,
        m53_destination=m53,
        m53_retained=tmp_path / "m53_retained",
        destination=dest,
        retained_dir=retained,
        authorization_id=AUTH,
        reserved_override=reserved,
        monthly_keys_override=monthly,
        skip_live_counts=True,
    )
    assert summary["complete"] is True
    assert summary["n_logical_requests"] == 108
    assert summary["n_unique_loans"] == 36 * 5
    assert summary["reconstruction_verified"] is True
    recon = json.loads((dest / "independent_reconstruction.json").read_text(encoding="utf-8"))
    assert recon["labels_reopened"] is False
    assert recon["periods"]["primary"]["predictive_count"] == 9
    report = dest / "progress.jsonl"
    text = report.read_text(encoding="utf-8")
    assert "SYN-M54" not in text
    assert "loan_identifier" not in text


def test_midstream_fault_persists_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = Path(__file__).resolve().parents[1]
    m53 = tmp_path / "m53"
    keys_by_month = write_seal(m53 / "seal", list(RESERVED_MONTHS), n=5)
    reserved = {key: month for month, keys in keys_by_month.items() for key in keys}
    monthly = {month: tuple(keys) for month, keys in keys_by_month.items()}
    source = tmp_path / "src"
    write_followup_zip(source, reserved)
    dest = tmp_path / "eval"

    def boom(*_args, **_kwargs):
        raise RuntimeError("injected midstream fault")

    monkeypatch.setattr("credit_risk.held_out_evaluation.m54_run.evaluate_month_recipe", boom)
    with pytest.raises(RuntimeError, match="midstream"):
        run_evaluation(
            repo_root=repo,
            live=False,
            source_root=source,
            m53_destination=m53,
            destination=dest,
            retained_dir=tmp_path / "retained",
            authorization_id=AUTH,
            reserved_override=reserved,
            monthly_keys_override=monthly,
            skip_live_counts=True,
        )
    assert (dest / "quarantine.json").is_file()
    assert (dest / "progress.jsonl").is_file()
    quarantine = json.loads((dest / "quarantine.json").read_text(encoding="utf-8"))
    assert quarantine["opening_recorded"] is True
    _ = PermissionDenied
