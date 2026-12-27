from pathlib import Path

from credit_risk.core.boundary import run_boundary_checks
from credit_risk.core.isolation import ArchiveGate, IsolationError


def test_boundary_suite(tmp_path: Path) -> None:
    report = run_boundary_checks(tmp_path)
    failed = [item["id"] for item in report["checks"] if not item["passed"]]
    assert report["all_passed"], failed


def test_reserved_archive_member_open_is_refused(tmp_path: Path) -> None:
    archive = tmp_path / "sample_2019.zip"
    archive.write_bytes(b"not-a-real-zip")
    gate = ArchiveGate(allow_development_reads=True)
    try:
        with gate.open_member(archive, "sample_perf_2019.txt"):
            raise AssertionError("reserved member should not open")
    except IsolationError:
        pass
    assert gate.opened_members == []
