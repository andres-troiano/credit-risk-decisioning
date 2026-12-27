"""Path confinement, opaque hashing and M0.1 pin extraction. No member decompression."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from credit_risk.held_out_evaluation.m52_contract import (
    REQUIRED_SAMPLE_YEARS,
    IntegrityFailure,
    PermissionDenied,
    StructuralStop,
    archive_name,
    required_sources,
)


def confine_path(root: Path, relative: str) -> Path:
    token = str(relative or "").strip()
    if not token or token.startswith("/") or token.startswith("\\"):
        raise PermissionDenied("path escape is rejected")
    parts = Path(token).parts
    if any(part in {"..", ""} for part in parts):
        raise PermissionDenied("path escape is rejected")
    root_resolved = root.resolve()
    candidate = (root / token).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise PermissionDenied("path escape is rejected") from exc
    return candidate


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def pins_from_mapping(raw: Mapping[str, str] | None) -> dict[str, str]:
    if not raw:
        raise IntegrityFailure("required archive pin is missing")
    pins = {str(name): str(digest) for name, digest in raw.items()}
    missing = [name for name in required_sources() if name not in pins or not pins[name]]
    extra = [name for name in pins if name not in required_sources()]
    if missing:
        raise IntegrityFailure("required archive pin is missing")
    if extra:
        raise IntegrityFailure("archive pin set is ambiguous")
    if len(set(pins.values())) != len(pins) and len(pins) != len(set(pins)):
        pass
    return {name: pins[name] for name in required_sources()}


def extract_manifest_pins(payload: Mapping[str, Any]) -> dict[str, str]:
    samples = payload.get("samples")
    if not isinstance(samples, Mapping):
        raise StructuralStop("manifest sample inventory is missing")
    archives = samples.get("archives")
    if not isinstance(archives, list):
        raise StructuralStop("manifest archive inventory is missing")
    found: dict[int, list[str]] = {}
    for item in archives:
        if not isinstance(item, Mapping):
            raise StructuralStop("manifest archive inventory is malformed")
        try:
            year = int(item.get("year"))
        except (TypeError, ValueError) as exc:
            raise StructuralStop("manifest archive year is malformed") from exc
        digest = str(item.get("sha256") or "").strip().lower()
        if year in REQUIRED_SAMPLE_YEARS:
            found.setdefault(year, []).append(digest)
    pins: dict[str, str] = {}
    for year in REQUIRED_SAMPLE_YEARS:
        values = [value for value in found.get(year, []) if value]
        unique = sorted(set(values))
        if not unique:
            raise IntegrityFailure("required archive pin is missing")
        if len(unique) != 1 or len(values) != 1:
            raise IntegrityFailure("archive pin set is ambiguous")
        if len(unique[0]) != 64:
            raise IntegrityFailure("required archive pin is missing")
        pins[archive_name(year)] = unique[0]
    return pins


def load_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IntegrityFailure("manifest could not be read") from exc
    if not isinstance(payload, dict):
        raise IntegrityFailure("manifest could not be read")
    return payload
