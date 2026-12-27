"""Corrected M2.6 development manifest derived from the validated M2.5 freeze.

The original ranking was already observed. This freeze records a documented
development correction. It does not restore historical evidence.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_io import write_json
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION
from credit_risk.predictive_benchmark.m25_manifest import (
    ADDITIVE_MAX_ITER,
    BENCHMARK_SEED,
    MANIFEST_VERSION as PARENT_MANIFEST_VERSION,
    N_BASE_RECIPES,
    N_SCHEDULED_FITS,
    RECIPE_VERSION,
    SELECTION_ABS_TOL,
    SELECTION_VERSION,
    SPECIFICATION_ORDER,
    environment_versions,
    load_frozen_manifest,
    lockfile_fingerprint,
)
from credit_risk.predictive_benchmark.m25_preflight import REQUIRED_DEVELOPMENT_RUN_ID
from credit_risk.predictive_benchmark.m26_calibration import (
    INFO_REL_RCOND,
    MAPPING_SETTINGS_VERSION,
    SOLVER_NAME,
    mapping_settings,
)

MANIFEST_VERSION = "m2.6-candidate-manifest-v1"
EXECUTOR_VERSION = "m2.6-benchmark-executor-v1"
SEAL_VERSION = "m2.6-prediction-seal-v1"
PARENT_MANIFEST_DIGEST = "b5170e7ff02022319552be1f65eda7c1802ce141b653c0c81cae298342acfe18"
PARENT_SEAL_DIGEST = "05cca578b0f984d4b2a50da5a96e16e5e9959e6a00920b7d710968b2c93f1a40"
PARENT_RANKING_DIGEST = "71b6848c4df654b7c5b01f9ee28ddb51c732e6766ba3aea5a8d64e51c41a6915"
PARENT_MANIFEST_RELATIVE = (
    "artifacts/m2_5/20261224T165250Z_full/manifest_20261225T181610Z/manifest.json"
)

RUNTIME_SOURCE_FILES: tuple[str, ...] = (
    "src/credit_risk/analytical_dataset/m13_calendar.py",
    "src/credit_risk/predictive_benchmark/m21_access.py",
    "src/credit_risk/predictive_benchmark/m21_contract.py",
    "src/credit_risk/predictive_benchmark/m21_identity.py",
    "src/credit_risk/predictive_benchmark/m21_predictions.py",
    "src/credit_risk/predictive_benchmark/m21_schedule.py",
    "src/credit_risk/predictive_benchmark/m22_logit.py",
    "src/credit_risk/predictive_benchmark/m22_logistic.py",
    "src/credit_risk/predictive_benchmark/m22_scorecard.py",
    "src/credit_risk/predictive_benchmark/m23_lightgbm.py",
    "src/credit_risk/predictive_benchmark/m23_lightgbm_features.py",
    "src/credit_risk/predictive_benchmark/m24_calibration.py",
    "src/credit_risk/predictive_benchmark/m24_calibration_fit.py",
    "src/credit_risk/predictive_benchmark/m24_calibration_run.py",
    "src/credit_risk/predictive_benchmark/m24_metrics.py",
    "src/credit_risk/predictive_benchmark/m25_fitted.py",
    "src/credit_risk/predictive_benchmark/m25_manifest.py",
    "src/credit_risk/predictive_benchmark/m25_preflight.py",
    "src/credit_risk/predictive_benchmark/m26_benchmark.py",
    "src/credit_risk/predictive_benchmark/m26_calibration.py",
    "src/credit_risk/predictive_benchmark/m26_calibration_fit.py",
    "src/credit_risk/predictive_benchmark/m26_calibration_run.py",
    "src/credit_risk/predictive_benchmark/m26_manifest.py",
    "src/credit_risk/predictive_benchmark/m26_seal.py",
)

INVARIANT_KEYS: tuple[str, ...] = (
    "recipe_version",
    "selection_version",
    "lineage",
    "predictors",
    "labels",
    "prevalence",
    "sample_weighting",
    "class_weighting",
    "seed",
    "term_vocabulary",
    "term_products",
    "term_levels",
    "calendar",
    "cross_checks",
    "additive_solver",
    "selection",
    "grid",
    "n_base_recipes",
    "n_scheduled_fits",
    "scheduled_fits",
    "pilot_differences",
    "lockfile_fingerprint",
)

ALLOWED_DELTA_KEYS: tuple[str, ...] = (
    "manifest_version",
    "status",
    "mapping",
    "failure_policy",
    "implementation_fingerprints",
    "environment",
    "content_digest",
    "output_dir",
    "frozen_at",
    "parent_manifest_digest",
    "parent_manifest_version",
    "parent_seal_digest",
    "parent_ranking_digest",
    "correction",
    "executor_version",
    "seal_version",
    "runtime_source_files",
)

CORRECTION_RECORD = {
    "status": "documented_development_correction_after_outcome_exposure",
    "original_ranking_observed": True,
    "historical_results_remain_qualified": True,
    "cannot_restore_historical_evidence": True,
    "cannot_provide_independent_confirmation": True,
    "original_primary_failures": 8,
    "original_diagnostic_failures": 1,
    "original_excluded_candidates": 8,
    "original_seal_omitted_successful_variants_in_failed_primary_units": True,
    "original_seal_bound_prediction_bytes": False,
    "corrected_run_supplies_m3_recipes_regardless_of_loss_or_winner_comparison": True,
    "never_choose_between_versions_using_their_results": True,
    "report_both_histories": True,
    "m5_untouched": True,
    "historical_lomo_failed_omissions": 10,
    "historical_lomo_attempted": 528,
    "historical_lomo_causes_not_assumed": True,
    "scenario_and_retrospective_diagnostic_causes_not_assumed": True,
}


class ManifestError(Exception):
    """Safe M2.6 manifest failure."""


class ManifestIntegrityError(ManifestError):
    """Digest, parent-delta or fingerprint failure."""


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ManifestError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ManifestError(f"{label} must be a JSON object")
    return payload


def runtime_fingerprints(root: Path) -> dict[str, str]:
    fingerprints = {}
    for relative in RUNTIME_SOURCE_FILES:
        path = root / relative
        if not path.is_file():
            raise ManifestError(f"runtime source file is missing: {relative}")
        fingerprints[relative] = sha256_file(path)
    return fingerprints


def frozen_mapping_settings() -> dict[str, Any]:
    settings = dict(mapping_settings())
    settings["review_before_m26_freeze"] = False
    settings["accepted_for_m26_freeze"] = True
    settings["safeguard_eps"] = SAFEGUARD_EPS
    settings["safeguard_version"] = SAFEGUARD_VERSION
    settings["failure_reasons"] = [
        "one_class",
        "constant_score",
        "complete_separation",
        "quasi_complete_separation",
        "nonpositive_slope",
        "nonconvergence",
        "nonfinite_coefficients",
        "singular_information",
        "score_dispersion",
    ]
    settings["upper_slope_cutoff"] = None
    settings["substitution_or_carry_forward"] = False
    settings["fit_unpenalized_resolved_only_on_frozen_margins"] = True
    settings["relative_information_conditioning"] = {
        "rule": "min_eigenvalue > info_rel_rcond * max_eigenvalue",
        "info_rel_rcond": INFO_REL_RCOND,
        "rejection_reason": "singular_information",
        "distinct_from_absent_finite_mle": True,
        "absent_finite_mle_reasons": [
            "one_class",
            "constant_score",
            "complete_separation",
            "quasi_complete_separation",
            "nonpositive_slope",
            "nonfinite_coefficients",
            "score_dispersion",
        ],
    }
    settings["retrospective_diagnostics"] = "m24_metrics_bfgs_unchanged"
    return settings


def substantive_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {"content_digest", "output_dir", "frozen_at"}
    return {key: value for key, value in payload.items() if key not in excluded}


def manifest_digest(payload: Mapping[str, Any]) -> str:
    return digest_payload(substantive_manifest(payload))


def _aliases(payload: Mapping[str, Any]) -> list[str]:
    grid = payload.get("grid") or {}
    return [item["alias"] for specification in SPECIFICATION_ORDER for item in grid.get(specification) or []]


def compare_with_parent(parent: Mapping[str, Any], child: Mapping[str, Any]) -> dict[str, Any]:
    unexpected = []
    for key in INVARIANT_KEYS:
        if parent.get(key) != child.get(key):
            unexpected.append(key)
    parent_mapping = dict(parent.get("mapping") or {})
    child_mapping = dict(child.get("mapping") or {})
    for field in ("safeguard_version", "safeguard_eps"):
        if parent_mapping.get(field) != child_mapping.get(field) and field in parent_mapping:
            unexpected.append(f"mapping.{field}")
    if child_mapping.get("safeguard_version") != SAFEGUARD_VERSION:
        unexpected.append("mapping.safeguard_version")
    if child_mapping.get("settings_version") != MAPPING_SETTINGS_VERSION:
        unexpected.append("mapping.settings_version")
    if child_mapping.get("solver") != SOLVER_NAME:
        unexpected.append("mapping.solver")
    parent_failure = dict(parent.get("failure_policy") or {})
    child_failure = dict(child.get("failure_policy") or {})
    for field, value in parent_failure.items():
        if child_failure.get(field) != value:
            unexpected.append(f"failure_policy.{field}")
    if _aliases(parent) != _aliases(child):
        unexpected.append("aliases")
    extra = sorted(set(child) - set(parent) - set(ALLOWED_DELTA_KEYS) - set(INVARIANT_KEYS))
    if extra:
        unexpected.extend(extra)
    if unexpected:
        raise ManifestIntegrityError("corrected manifest differs from the parent outside the allowlist")
    return {
        "invariant_keys": list(INVARIANT_KEYS),
        "allowed_delta_keys": list(ALLOWED_DELTA_KEYS),
        "changed_keys": sorted(key for key in set(parent) | set(child) if parent.get(key) != child.get(key)),
    }


def build_corrected_manifest(
    root: Path,
    parent: Mapping[str, Any],
    *,
    parent_digest: str,
    parent_seal_digest: str = PARENT_SEAL_DIGEST,
    parent_ranking_digest: str = PARENT_RANKING_DIGEST,
) -> dict[str, Any]:
    if parent.get("content_digest") != parent_digest:
        raise ManifestIntegrityError("parent manifest digest mismatch")
    if parent.get("manifest_version") != PARENT_MANIFEST_VERSION:
        raise ManifestIntegrityError("parent manifest version mismatch")
    payload = {key: parent[key] for key in INVARIANT_KEYS if key in parent}
    payload.update(
        {
            "manifest_version": MANIFEST_VERSION,
            "status": "FROZEN FOR CORRECTED STAGING REVIEW",
            "parent_manifest_digest": parent_digest,
            "parent_manifest_version": PARENT_MANIFEST_VERSION,
            "parent_seal_digest": parent_seal_digest,
            "parent_ranking_digest": parent_ranking_digest,
            "executor_version": EXECUTOR_VERSION,
            "seal_version": SEAL_VERSION,
            "mapping": frozen_mapping_settings(),
            "failure_policy": {
                **dict(parent.get("failure_policy") or {}),
                "complete_variant_accounting": True,
                "failed_primary_keeps_successful_diagnostics": True,
                "failed_diagnostic_does_not_exclude_primary": True,
            },
            "correction": dict(CORRECTION_RECORD),
            "runtime_source_files": list(RUNTIME_SOURCE_FILES),
            "environment": environment_versions(),
            "implementation_fingerprints": runtime_fingerprints(root),
            "lockfile_fingerprint": lockfile_fingerprint(root),
        }
    )
    if int(payload.get("seed") or 0) != BENCHMARK_SEED:
        raise ManifestIntegrityError("benchmark seed mismatch")
    if int((payload.get("additive_solver") or {}).get("max_iter") or 0) != ADDITIVE_MAX_ITER:
        raise ManifestIntegrityError("additive iteration budget mismatch")
    if payload.get("recipe_version") != RECIPE_VERSION or payload.get("selection_version") != SELECTION_VERSION:
        raise ManifestIntegrityError("recipe or selection version mismatch")
    if float((payload.get("selection") or {}).get("tie_abs_tol") or 0) != SELECTION_ABS_TOL:
        raise ManifestIntegrityError("selection tolerance mismatch")
    compare_with_parent(parent, payload)
    payload["content_digest"] = manifest_digest(payload)
    return payload


def validate_corrected_manifest(
    payload: Mapping[str, Any],
    *,
    expected_digest: str,
    parent: Mapping[str, Any] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    if not isinstance(expected_digest, str) or len(expected_digest) != 64:
        raise ManifestIntegrityError("expected manifest digest is required")
    observed = manifest_digest(payload)
    recorded = payload.get("content_digest")
    if observed != expected_digest or recorded != expected_digest:
        raise ManifestIntegrityError("manifest digest does not match the expected freeze")
    if payload.get("manifest_version") != MANIFEST_VERSION:
        raise ManifestIntegrityError("manifest version mismatch")
    if payload.get("n_base_recipes") != N_BASE_RECIPES or payload.get("n_scheduled_fits") != N_SCHEDULED_FITS:
        raise ManifestIntegrityError("manifest cardinality mismatch")
    aliases = _aliases(payload)
    ids = [
        item["candidate_id"]
        for specification in SPECIFICATION_ORDER
        for item in (payload.get("grid") or {}).get(specification) or []
    ]
    if len(aliases) != N_BASE_RECIPES or len(set(aliases)) != N_BASE_RECIPES or len(set(ids)) != N_BASE_RECIPES:
        raise ManifestIntegrityError("manifest recipes are not unique")
    calendar = payload.get("calendar") or {}
    if calendar.get("scoring_end") != "2018-09" or calendar.get("n_unique_scoring_months") != 129:
        raise ManifestIntegrityError("manifest calendar bounds mismatch")
    if payload.get("additive_solver", {}).get("max_iter") != ADDITIVE_MAX_ITER:
        raise ManifestIntegrityError("manifest iteration budget mismatch")
    mapping = payload.get("mapping") or {}
    if mapping.get("settings_version") != MAPPING_SETTINGS_VERSION or mapping.get("solver") != SOLVER_NAME:
        raise ManifestIntegrityError("corrected mapping settings mismatch")
    if mapping.get("safeguard_version") != SAFEGUARD_VERSION:
        raise ManifestIntegrityError("probability safeguard version mismatch")
    correction = payload.get("correction") or {}
    if correction.get("corrected_run_supplies_m3_recipes_regardless_of_loss_or_winner_comparison") is not True:
        raise ManifestIntegrityError("correction record is missing the M3 recipe decision")
    if correction.get("never_choose_between_versions_using_their_results") is not True:
        raise ManifestIntegrityError("correction record does not forbid result-based version choice")
    if parent is not None:
        compare_with_parent(parent, payload)
        if payload.get("parent_manifest_digest") != parent.get("content_digest"):
            raise ManifestIntegrityError("parent digest is not bound")
    if root is not None:
        if runtime_fingerprints(root) != dict(payload.get("implementation_fingerprints") or {}):
            raise ManifestIntegrityError("runtime fingerprints do not match the freeze")
        if lockfile_fingerprint(root) != payload.get("lockfile_fingerprint"):
            raise ManifestIntegrityError("lockfile fingerprint does not match the freeze")
        if environment_versions() != dict(payload.get("environment") or {}):
            raise ManifestIntegrityError("environment versions do not match the freeze")
    return dict(payload)


def load_corrected_manifest(
    path: Path,
    *,
    expected_digest: str,
    parent: Mapping[str, Any] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    return validate_corrected_manifest(
        _read_json(path, "corrected manifest"),
        expected_digest=expected_digest,
        parent=parent,
        root=root,
    )


def existing_freeze_dirs(root: Path, run_id: str) -> list[Path]:
    base = root / "artifacts" / "m2_6" / run_id
    if not base.exists():
        return []
    return sorted(path for path in base.glob("manifest_*") if path.is_dir())


def freeze_corrected_manifest(
    root: Path,
    *,
    expected_run_id: str,
    parent_manifest_path: Path,
    expected_parent_digest: str,
    stamp: str | None = None,
) -> dict[str, Any]:
    if expected_run_id != REQUIRED_DEVELOPMENT_RUN_ID:
        raise ManifestError("expected run id does not match the authorized development run")
    if expected_parent_digest != PARENT_MANIFEST_DIGEST:
        raise ManifestIntegrityError("parent digest is not the original freeze pin")
    if existing_freeze_dirs(root, expected_run_id):
        raise ManifestError("an existing corrected freeze cannot be overwritten")
    parent = load_frozen_manifest(parent_manifest_path, expected_digest=expected_parent_digest)
    payload = build_corrected_manifest(root, parent, parent_digest=expected_parent_digest)
    token = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = root / "artifacts" / "m2_6" / expected_run_id / f"manifest_{token}"
    if out_dir.exists():
        raise ManifestError("manifest output path already exists")
    out_dir.mkdir(parents=True, exist_ok=False)
    payload["output_dir"] = str(out_dir)
    payload["frozen_at"] = token
    write_json(out_dir / "manifest.json", payload)
    (out_dir / "digest.sha256").write_text(payload["content_digest"] + "\n")
    loaded = load_corrected_manifest(
        out_dir / "manifest.json",
        expected_digest=payload["content_digest"],
        parent=parent,
        root=root,
    )
    if loaded["content_digest"] != payload["content_digest"]:
        raise ManifestIntegrityError("corrected manifest failed round-trip validation")
    return payload
