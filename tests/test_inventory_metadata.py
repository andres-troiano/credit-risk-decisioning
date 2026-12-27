import zipfile
from pathlib import Path

from credit_risk.core.inventory import inventory_samples
from credit_risk.core.isolation import ArchiveGate


def test_reserved_inventory_uses_central_directory_only(tmp_path: Path) -> None:
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    path = sample_dir / "sample_2019.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("sample_orig_2019.txt", "SHOULD_NOT_BE_READ")
        zf.writestr("sample_perf_2019.txt", "SHOULD_NOT_BE_READ")
    gate = ArchiveGate(allow_development_reads=False)
    summary = inventory_samples(sample_dir, gate)
    assert summary["archives"][0]["year"] == 2019
    assert summary["archives"][0]["access_class"] == "reserved_metadata_only"
    assert gate.opened_members == []
    names = [member["name"] for member in summary["archives"][0]["members"]]
    assert names == ["sample_orig_2019.txt", "sample_perf_2019.txt"]
