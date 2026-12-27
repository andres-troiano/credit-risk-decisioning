"""Path confinement, hashing and pin checks for M5.4."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from credit_risk.held_out_evaluation.m52_io import confine_path, extract_manifest_pins, load_json_object, sha256_file
from credit_risk.held_out_evaluation.m54_contract import (
    AMENDMENT_BYTES,
    AMENDMENT_PATH,
    AMENDMENT_SHA256,
    FAILED_ATTEMPT_MARKERS,
    IDENTIFYING_MARKERS,
    IntegrityFailure,
    PermissionDenied,
    PROTOCOL_BYTES,
    PROTOCOL_PATH,
    PROTOCOL_SHA256,
    digest_bytes,
)


def refuse_failed_attempt(path: Path) -> None:
    text = str(path)
    if any(marker in text for marker in FAILED_ATTEMPT_MARKERS):
        raise PermissionDenied("failed-attempt private artifacts are closed")


def refuse_real_locator(path: Path, *, allow_live: bool = False) -> None:
    refuse_failed_attempt(path)
    if allow_live:
        return
    text = str(path)
    if any(marker in text for marker in ("/data/", "/artifacts/", "freddie_mac", "CURRENT.json")):
        raise PermissionDenied("real source locator is not authorized")


def read_bytes(path: Path) -> bytes:
    refuse_failed_attempt(path)
    try:
        return path.read_bytes()
    except OSError as exc:
        raise IntegrityFailure("required file could not be read") from exc


def sha256_path(path: Path) -> str:
    refuse_failed_attempt(path)
    return sha256_file(path)


def verify_exact_file(path: Path, *, expected_bytes: int, expected_sha256: str, label: str) -> str:
    data = read_bytes(path)
    if len(data) != expected_bytes:
        raise IntegrityFailure(f"{label} byte length does not match the pin")
    digest = digest_bytes(data)
    if digest != expected_sha256:
        raise IntegrityFailure(f"{label} digest does not match the pin")
    return digest


def verify_protocol_pins(repo_root: Path) -> dict[str, str]:
    protocol = verify_exact_file(
        repo_root / PROTOCOL_PATH,
        expected_bytes=PROTOCOL_BYTES,
        expected_sha256=PROTOCOL_SHA256,
        label="protocol",
    )
    amendment = verify_exact_file(
        repo_root / AMENDMENT_PATH,
        expected_bytes=AMENDMENT_BYTES,
        expected_sha256=AMENDMENT_SHA256,
        label="amendment",
    )
    return {"protocol_sha256": protocol, "amendment_sha256": amendment}


def load_json(path: Path) -> dict[str, Any]:
    refuse_failed_attempt(path)
    return load_json_object(path)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_journal(path: Path, payload: Mapping[str, Any]) -> None:
    from credit_risk.held_out_evaluation.m54_contract import canonical_json

    blob = canonical_json(dict(payload))
    if any(marker in blob for marker in IDENTIFYING_MARKERS):
        raise PermissionDenied("journal record is identifying")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(blob + "\n")


def write_canonical(path: Path, payload: Mapping[str, Any]) -> bytes:
    from credit_risk.held_out_evaluation.m54_contract import canonical_json

    blob = canonical_json(payload).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return blob


__all__ = [
    "confine_path",
    "extract_manifest_pins",
    "load_json",
    "refuse_failed_attempt",
    "refuse_real_locator",
    "sha256_path",
    "verify_protocol_pins",
    "append_journal",
    "write_canonical",
    "write_json",
]
