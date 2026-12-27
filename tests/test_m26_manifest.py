"""Synthetic M2.6 manifest freeze tests. No private files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from credit_risk.predictive_benchmark.m25_manifest import N_BASE_RECIPES, N_SCHEDULED_FITS, SPECIFICATION_ORDER, build_manifest
from credit_risk.predictive_benchmark.m26_calibration import MAPPING_SETTINGS_VERSION, SOLVER_NAME
from credit_risk.predictive_benchmark.m26_manifest import (
    ALLOWED_DELTA_KEYS,
    INVARIANT_KEYS,
    MANIFEST_VERSION,
    ManifestError,
    ManifestIntegrityError,
    build_corrected_manifest,
    compare_with_parent,
    freeze_corrected_manifest,
    load_corrected_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def test_corrected_manifest_preserves_parent_invariants() -> None:
    parent = build_manifest(ROOT, require_lineage_files=False)
    child = build_corrected_manifest(ROOT, parent, parent_digest=parent["content_digest"])
    delta = compare_with_parent(parent, child)
    assert child["manifest_version"] == MANIFEST_VERSION
    assert child["n_base_recipes"] == N_BASE_RECIPES
    assert child["n_scheduled_fits"] == N_SCHEDULED_FITS
    aliases = [item["alias"] for specification in SPECIFICATION_ORDER for item in child["grid"][specification]]
    parent_aliases = [item["alias"] for specification in SPECIFICATION_ORDER for item in parent["grid"][specification]]
    assert aliases == parent_aliases
    assert child["grid"] == parent["grid"]
    assert child["selection"] == parent["selection"]
    assert child["calendar"] == parent["calendar"]
    assert child["seed"] == parent["seed"]
    assert child["additive_solver"]["max_iter"] == 5000
    assert child["mapping"]["settings_version"] == MAPPING_SETTINGS_VERSION
    assert child["mapping"]["solver"] == SOLVER_NAME
    assert child["mapping"]["safeguard_version"] == parent["mapping"]["safeguard_version"]
    assert child["correction"]["never_choose_between_versions_using_their_results"] is True
    assert "mapping" in delta["changed_keys"]
    for key in INVARIANT_KEYS:
        assert child[key] == parent[key]
    assert set(delta["changed_keys"]).issubset(set(ALLOWED_DELTA_KEYS) | {"content_digest"})


def test_parent_delta_rejects_recipe_change() -> None:
    parent = build_manifest(ROOT, require_lineage_files=False)
    child = build_corrected_manifest(ROOT, parent, parent_digest=parent["content_digest"])
    child["seed"] = 7
    with pytest.raises(ManifestIntegrityError, match="allowlist"):
        compare_with_parent(parent, child)


def test_wrong_parent_digest_cannot_freeze(tmp_path: Path) -> None:
    with pytest.raises(ManifestIntegrityError, match="parent digest"):
        freeze_corrected_manifest(
            tmp_path,
            expected_run_id="20261224T165250Z_full",
            parent_manifest_path=tmp_path / "missing.json",
            expected_parent_digest="0" * 64,
        )


def test_validate_requires_external_digest(tmp_path: Path) -> None:
    parent = build_manifest(ROOT, require_lineage_files=False)
    child = build_corrected_manifest(ROOT, parent, parent_digest=parent["content_digest"])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(child, indent=2, sort_keys=True) + "\n")
    loaded = load_corrected_manifest(path, expected_digest=child["content_digest"], parent=parent, root=ROOT)
    assert loaded["content_digest"] == child["content_digest"]
    with pytest.raises(ManifestIntegrityError, match="digest"):
        load_corrected_manifest(path, expected_digest="a" * 64, parent=parent, root=ROOT)


def test_existing_corrected_freeze_is_not_replaced(tmp_path: Path) -> None:
    from credit_risk.predictive_benchmark.m26_manifest import existing_freeze_dirs

    freeze_dir = tmp_path / "artifacts" / "m2_6" / "synthetic-run" / "manifest_existing"
    freeze_dir.mkdir(parents=True)
    assert existing_freeze_dirs(tmp_path, "synthetic-run") == [freeze_dir]
