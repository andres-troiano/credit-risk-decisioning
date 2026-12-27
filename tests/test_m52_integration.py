"""Named synthetic M5.2 integration checks for the authorized structural path."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m52_contract import AUTHORIZED_RUN_ID, IntegrityFailure, PermissionDenied
from credit_risk.held_out_evaluation.m52_io import confine_path
from credit_risk.held_out_evaluation.m52_run import run_structural_validation
from m52_support import (
    AUTH,
    make_live_permit,
    make_permit,
    orig_row,
    perf_row,
    write_authorized_tree,
    write_docs,
    write_invented_archives,
)


def test_digest_mismatch_stops_before_member_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir()
    write_invented_archives(source)
    guide, notes = write_docs(tmp_path)
    permit = make_permit(dest, source)
    (source / "sample_2019.zip").write_bytes((source / "sample_2019.zip").read_bytes() + b"x")
    opened = {"zip": 0}
    original = zipfile.ZipFile

    def wrapped(*args, **kwargs):
        opened["zip"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(zipfile, "ZipFile", wrapped)
    with pytest.raises(IntegrityFailure):
        run_structural_validation(
            permit=permit,
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )
    assert opened["zip"] == 0
    ledger = (dest / "ledger.jsonl").read_text(encoding="utf-8")
    assert "integrity" in ledger
    assert "F09Q" not in ledger


def test_path_escape_and_wrong_authority_fail_before_open(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir()
    write_invented_archives(source)
    guide, notes = write_docs(tmp_path)
    with pytest.raises(PermissionDenied):
        confine_path(source, "../secret.zip")
    with pytest.raises(PermissionDenied):
        run_structural_validation(
            permit=make_permit(dest, source, authorization_identity="other-auth"),
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )
    with pytest.raises(PermissionDenied):
        run_structural_validation(
            permit=make_permit(dest, source, operations=("authorize", "scoring")),
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )


def test_unsorted_later_row_first_uses_earliest_key_and_date(tmp_path: Path) -> None:
    extra_orig = {2019: [orig_row("F19Q10000021", first_payment="201902")]}
    extra_perf = {
        2019: [
            perf_row("F19Q10000021", "201904", upb="1.00", status="09", loss="50.00"),
            perf_row("F19Q10000021", "201902", upb="160000.00", status="00", age="000"),
            perf_row("F19Q10000021", "201903", upb="159000.00", status="01"),
        ]
    }
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir()
    write_invented_archives(source, extra_orig=extra_orig, extra_perf=extra_perf)
    guide, notes = write_docs(tmp_path)
    first = run_structural_validation(
        permit=make_permit(dest, source),
        authorization_identity=AUTH,
        source_root=source,
        destination=dest,
        guide_path=guide,
        notes_path=notes,
    )
    mutated_perf = {
        2019: [
            perf_row("F19Q10000021", "201904", upb="9.00", status="03", loss="99.00"),
            perf_row("F19Q10000021", "201902", upb="160000.00", status="00", age="000"),
            perf_row("F19Q10000021", "201903", upb="2.00", status="08", zb="01", zb_date="201903"),
        ]
    }
    source2 = tmp_path / "src2"
    dest2 = tmp_path / "out2"
    source2.mkdir()
    write_invented_archives(source2, extra_orig=extra_orig, extra_perf=mutated_perf)
    second = run_structural_validation(
        permit=make_permit(dest2, source2),
        authorization_identity=AUTH,
        source_root=source2,
        destination=dest2,
        guide_path=guide,
        notes_path=notes,
    )
    assert first["index"]["monthly"]["2019-02"]["eligible_upb"] == "160000.00"
    assert first["eligible_fingerprint"] == second["eligible_fingerprint"]
    assert "individual_missing_months" not in first["support"]
    assert first["later_outcome_fields_materialized"] is False


def test_stale_pins_and_missing_pins_fail_closed(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir()
    write_invented_archives(source)
    guide, notes = write_docs(tmp_path)
    stale = dict(make_permit(dest, source).pin_map())
    stale["sample_2018.zip"] = "0" * 64
    with pytest.raises(IntegrityFailure):
        run_structural_validation(
            permit=make_permit(dest, source, archive_pins=tuple(sorted(stale.items()))),
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )
    dest2 = tmp_path / "out2"
    with pytest.raises(IntegrityFailure):
        run_structural_validation(
            permit=make_permit(dest2),
            authorization_identity=AUTH,
            source_root=source,
            destination=dest2,
            guide_path=guide,
            notes_path=notes,
        )


def test_authorized_invented_path_records_call_chain(tmp_path: Path) -> None:
    paths = write_authorized_tree(tmp_path)
    permit = make_live_permit(tmp_path)
    result = run_structural_validation(
        permit=permit,
        authorization_identity=AUTHORIZED_RUN_ID,
        source_root=tmp_path,
        destination=paths["destination"],
        guide_path=paths["guide"],
        notes_path=paths["notes"],
        live_root=tmp_path,
        layout_path=paths["layout"],
        headers_path=paths["headers"],
        manifest_path=paths["manifest"],
    )
    assert result["complete"] is True
    assert result["invoked"] == {"training": 0, "calibration": 0, "scoring": 0, "assessment": 0}
    chain = result["guard_to_reader_call_chain"]
    assert chain[0] == "authorize"
    assert "hash_archives_opaque" in chain
    assert "lookback_key_dates" in chain
    assert "project_entry_fields" in chain
    assert chain.index("hash_archives_opaque") < chain.index("lookback_key_dates")
    ledger = (paths["destination"] / "ledger.jsonl").read_text(encoding="utf-8")
    assert "F09Q" not in ledger
    assert "loan_identifier" not in ledger
    assert (tmp_path / "artifacts/m5_2/M52-STRUCT-01/ledger.jsonl").exists()
    assert not (tmp_path / "out" / "ledger.jsonl").exists()


def test_live_permit_without_binding_is_denied(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir()
    write_invented_archives(source)
    guide, notes = write_docs(tmp_path)
    with pytest.raises(PermissionDenied):
        run_structural_validation(
            permit=make_permit(dest, source, live=True, authorization_identity=AUTHORIZED_RUN_ID),
            authorization_identity=AUTHORIZED_RUN_ID,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )


def test_authorization_does_not_preflight_archives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir()
    write_invented_archives(source)
    guide, notes = write_docs(tmp_path)
    seen = {"source_open": 0}
    original = Path.open

    def wrapped(self, *args, **kwargs):
        if self.parent == source:
            seen["source_open"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", wrapped)
    with pytest.raises(PermissionDenied):
        run_structural_validation(
            permit=None,
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )
    assert seen["source_open"] == 0
