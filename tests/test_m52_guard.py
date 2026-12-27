"""Named synthetic M5.2 guard and fail-closed checks."""

from __future__ import annotations

import builtins
from pathlib import Path

import pytest

from credit_risk.analytical_dataset.m1_entries import M1EntryError, build_entry_objects
from credit_risk.held_out_evaluation.m51_contract import LIVE_BINDING_ENABLED
from credit_risk.held_out_evaluation.m52_contract import IntegrityFailure, PermissionDenied, StructuralStop
from credit_risk.held_out_evaluation.m52_guard import FileLock
from credit_risk.held_out_evaluation.m52_run import run_structural_validation
from m52_support import AUTH, make_permit, write_docs, write_invented_archives


class AccessSpy:
    def __init__(self) -> None:
        self.hits: list[str] = []
        self.opens = 0
        self._open = builtins.open

    def __enter__(self) -> "AccessSpy":
        spy = self

        def wrapped(file, *args, **kwargs):
            path = str(file)
            spy.opens += 1
            if any(marker in path for marker in ("/data/", "/artifacts/", "CURRENT.json", "freddie_mac")):
                spy.hits.append(path)
                raise AssertionError("forbidden path access")
            return spy._open(file, *args, **kwargs)

        builtins.open = wrapped  # type: ignore[assignment]
        return self

    def __exit__(self, *args) -> None:
        builtins.open = self._open  # type: ignore[assignment]


def _ready(tmp_path: Path):
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir()
    write_invented_archives(source)
    guide, notes = write_docs(tmp_path)
    return source, dest, guide, notes


def _permit(dest: Path, source: Path, **overrides):
    return make_permit(dest, source, **overrides)


def test_m1_development_cutoff_is_not_lifted() -> None:
    with pytest.raises(M1EntryError):
        build_entry_objects(
            [
                {
                    "loan_identifier": "F19Q10000001",
                    "entry_month": "2019-01",
                    "source_vintage": "2019",
                    "origination_linked": "true",
                }
            ],
            [
                {
                    "loan_identifier": "F19Q10000001",
                    "entry_month": "2019-01",
                    "origination_linked": "true",
                    "entry_current_actual_upb": "100.00",
                    "entry_delinquency_status": "00",
                    "entry_loan_age": "1",
                    "first_payment_date": "201902",
                    "maturity_date": "204901",
                }
            ],
            run_id="m52",
            index_version="x",
        )
    assert LIVE_BINDING_ENABLED is False


def test_missing_permit_opens_nothing(tmp_path: Path) -> None:
    source, dest, guide, notes = _ready(tmp_path)
    with AccessSpy() as spy:
        with pytest.raises(PermissionDenied):
            run_structural_validation(
                permit=None,
                authorization_identity=AUTH,
                source_root=source,
                destination=dest,
                guide_path=guide,
                notes_path=notes,
            )
    assert spy.hits == []
    assert not any(str(source) in str(dest) for _ in [0])
    summary = dest / "quarantine" / "incomplete.json"
    assert summary.exists()


@pytest.mark.parametrize(
    "mutator",
    [
        lambda dest, source: make_permit(dest, source, protocol_sha256="0" * 64),
        lambda dest, source: make_permit(dest, source, sources=("sample_2019.zip",)),
        lambda dest, source: make_permit(dest, source, members=("sample_perf_2019.txt",)),
        lambda dest, source: make_permit(dest, source, operations=("structural_validation", "scoring")),
        lambda dest, source: make_permit(dest, source, dates=(("scoring_start", "2018-01"),)),
        lambda dest, source: make_permit(dest, source, destination=str(dest / "elsewhere")),
        lambda dest, source: make_permit(dest, source, purpose="assessment"),
        lambda dest, source: make_permit(dest, source, live=True),
    ],
)
def test_bad_permits_fail_closed_before_archive_open(tmp_path: Path, mutator) -> None:
    source, dest, guide, notes = _ready(tmp_path)
    permit = mutator(dest, source)
    with pytest.raises(PermissionDenied):
        run_structural_validation(
            permit=permit,
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )
    ledger = (dest / "ledger.jsonl").read_text(encoding="utf-8")
    assert "authorized" not in ledger or '"status":"denied"' in ledger or '"status": "denied"' in ledger
    assert "F09Q" not in ledger


def test_ledger_failure_fails_closed(tmp_path: Path) -> None:
    source, dest, guide, notes = _ready(tmp_path)
    with pytest.raises(PermissionDenied):
        run_structural_validation(
            permit=make_permit(dest, source),
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
            ledger_fail_writes=True,
        )


def test_restart_and_concurrent_reuse_rejected(tmp_path: Path) -> None:
    source, dest, guide, notes = _ready(tmp_path)
    permit = make_permit(dest, source)
    run_structural_validation(
        permit=permit,
        authorization_identity=AUTH,
        source_root=source,
        destination=dest,
        guide_path=guide,
        notes_path=notes,
    )
    with pytest.raises(PermissionDenied):
        run_structural_validation(
            permit=permit,
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )
    other = tmp_path / "conc"
    other.mkdir()
    lock = FileLock(other / "session.lock")
    lock.acquire()
    try:
        with pytest.raises(PermissionDenied):
            run_structural_validation(
                permit=make_permit(other, source),
                authorization_identity=AUTH,
                source_root=source,
                destination=other,
                guide_path=guide,
                notes_path=notes,
            )
    finally:
        lock.release()


def test_unexpected_member_is_permission_and_truncated_zip_is_integrity(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir()
    write_invented_archives(source, extra_member_year=2019)
    guide, notes = write_docs(tmp_path)
    with pytest.raises(PermissionDenied):
        run_structural_validation(
            permit=make_permit(dest, source),
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )
    source2 = tmp_path / "src2"
    dest2 = tmp_path / "out2"
    source2.mkdir()
    write_invented_archives(source2, truncate_year=2019)
    with pytest.raises(IntegrityFailure):
        run_structural_validation(
            permit=make_permit(dest2, source2),
            authorization_identity=AUTH,
            source_root=source2,
            destination=dest2,
            guide_path=guide,
            notes_path=notes,
        )


def test_missing_archive_and_real_locator_fail_closed(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "out"
    source.mkdir()
    write_invented_archives(source, omit_year=2021)
    guide, notes = write_docs(tmp_path)
    with pytest.raises(StructuralStop):
        run_structural_validation(
            permit=make_permit(dest, source),
            authorization_identity=AUTH,
            source_root=source,
            destination=dest,
            guide_path=guide,
            notes_path=notes,
        )
    with pytest.raises(PermissionDenied):
        run_structural_validation(
            permit=make_permit(tmp_path / "realout"),
            authorization_identity=AUTH,
            source_root=Path("data/raw/freddie_mac/sample"),
            destination=tmp_path / "realout",
            guide_path=guide,
            notes_path=notes,
        )
