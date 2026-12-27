"""Companion delayed seal. References the immutable baseline; does not weaken it."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping, launch_scoring_months, update_year_for_scoring_month
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_access import is_control_month, scoring_keys_for_month, M31Access
from credit_risk.temporal_robustness.m31_seal import (
    SealIntegrityError,
    VerifiedReplay,
    canonical_prediction_row,
    consume_verified_partition,
    prediction_key,
)
from credit_risk.temporal_robustness.m36_calendar import launch_period_months
from credit_risk.temporal_robustness.m36_contract import (
    ALIAS_FAMILY,
    ALIAS_SPECIFICATION,
    BIND_FILENAME,
    CONFIG_FILENAME,
    DECLARED_LAUNCHES,
    DELAYED_STRATEGIES,
    FIT_INDEX_FILENAME,
    PREDICTION_FIELDS,
    PRIMARY_ALIASES,
    SEAL_FILENAME,
    SEAL_VERSION,
    SIDECAR_FILENAME,
)
from credit_risk.temporal_robustness.m36_state import DelayedReplayBook, delayed_recipe_key


class DelaySealError(Exception):
    """Safe delayed-seal failure. Messages never include row contents."""


class DelaySealIntegrityError(DelaySealError):
    """Tamper, coverage or inventory failure. Fail closed."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require_digest(value: Any, label: str) -> str:
    token = str(value or "").strip().lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise DelaySealError(f"{label} is missing or malformed")
    return token


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise DelaySealIntegrityError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise DelaySealIntegrityError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise DelaySealIntegrityError(f"{label} must be a JSON object")
    return payload


def _write_partition(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PREDICTION_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in PREDICTION_FIELDS})


def _iter_partition_bytes(data: bytes) -> list[dict[str, Any]]:
    rows = []
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for raw in reader:
                row = canonical_prediction_row(raw)
                if row["recipe"] not in PRIMARY_ALIASES:
                    raise DelaySealIntegrityError("delayed payload contains a recipe outside the extension")
                if row["strategy"] not in DELAYED_STRATEGIES:
                    raise DelaySealIntegrityError("delayed payload strategy is not C or R")
                rows.append(row)
    return rows


def delayed_scope() -> dict[str, Any]:
    months = []
    seen: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    return {
        "launches": list(DECLARED_LAUNCHES),
        "recipes": list(PRIMARY_ALIASES),
        "strategies": list(DELAYED_STRATEGIES),
        "scoring_months": months,
        "stored_rows": "maintenance_months_delayed_C_and_R",
        "referenced_rows": "baseline_F_and_control_year_predictions",
    }


@dataclass(frozen=True)
class VerifiedDelayedSeal:
    seal_digest: str
    config_digest: str
    out_dir: Path
    baseline_seal_digest: str
    payload_pins: tuple[dict[str, str], ...]
    n_logical_maintenance_rows: int


class IncrementalDelayedSeal:
    def __init__(
        self,
        *,
        out_dir: Path,
        access: M31Access,
        config: Mapping[str, Any],
        baseline: VerifiedReplay,
        baseline_seal_digest: str,
    ) -> None:
        self.out_dir = Path(out_dir)
        if self.out_dir.exists() and any(self.out_dir.iterdir()):
            raise DelaySealError("delayed stage output directory already exists")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.access = access
        self.config = dict(config)
        self.baseline = baseline
        self.baseline_seal_digest = _require_digest(baseline_seal_digest, "baseline seal digest")
        if baseline.seal_digest != self.baseline_seal_digest:
            raise DelaySealIntegrityError("baseline verified digest does not match the independent pin")
        self.payload_inventory: list[dict[str, str]] = []
        self.record_inventory: list[dict[str, str]] = []
        self.logical_rows = 0
        config_payload = {key: value for key, value in self.config.items() if key != "content_digest"}
        config_payload["content_digest"] = digest_payload(config_payload)
        _write_json(self.out_dir / CONFIG_FILENAME, config_payload)
        self.config_digest = config_payload["content_digest"]

    def write_month(self, *, month: str, rows: Sequence[Mapping[str, Any]], book: DelayedReplayBook) -> None:
        canonical = [canonical_prediction_row(row) for row in rows]
        for row in canonical:
            if row["recipe"] not in PRIMARY_ALIASES or row["strategy"] not in DELAYED_STRATEGIES:
                raise DelaySealIntegrityError("delayed partition contains an undeclared recipe or strategy")
            if is_control_month(int(row["launch"]), month):
                raise DelaySealIntegrityError("control-year delayed rows must be referenced from the baseline")
        payload_path = self.out_dir / "partitions" / f"{month}.csv.gz"
        _write_partition(payload_path, canonical)
        record = {
            "decision_month": month,
            "n_rows": len(canonical),
            "units": [],
        }
        for launch in sorted({int(item["launch"]) for item in launch_month_mapping() if item["scoring_month"] == month}):
            if is_control_month(launch, month):
                continue
            for recipe in PRIMARY_ALIASES:
                key = delayed_recipe_key(launch, recipe)
                if key not in book.units:
                    raise DelaySealError("delayed book is missing a declared unit")
                state = book.unit_at(key, update_year_for_scoring_month(month))
                record["units"].append(
                    {
                        "launch": launch,
                        "recipe": recipe,
                        "supported": state.supported,
                        "strategies": None
                        if not state.supported
                        else {
                            "C": {
                                "mapping_ref": state.recalibrated.mapping_ref,
                                "base_ref": state.recalibrated.base_ref,
                                "scheduled_update": state.recalibrated.scheduled_update,
                                "effective_mapping_update": state.recalibrated.effective_mapping_update,
                            },
                            "R": {
                                "mapping_ref": state.retrained.mapping_ref,
                                "base_ref": state.retrained.base_ref,
                                "scheduled_update": state.retrained.scheduled_update,
                                "effective_base_update": state.retrained.effective_base_update,
                            },
                        },
                    }
                )
        record_path = self.out_dir / "units" / f"{month}.json"
        _write_json(record_path, record)
        self.payload_inventory.append({"path": f"partitions/{month}.csv.gz", "sha256": _sha256_bytes(payload_path.read_bytes())})
        self.record_inventory.append({"path": f"units/{month}.json", "sha256": _sha256_bytes(record_path.read_bytes())})
        self.logical_rows += len(canonical)

    def finalize(self, book: DelayedReplayBook) -> dict[str, Any]:
        expected_months = []
        seen: set[str] = set()
        for row in launch_month_mapping():
            month = str(row["scoring_month"])
            if month not in seen:
                seen.add(month)
                expected_months.append(month)
        if [item["path"] for item in self.payload_inventory] != [f"partitions/{month}.csv.gz" for month in expected_months]:
            raise DelaySealError("delayed payload inventory is incomplete")
        history = []
        for launch in DECLARED_LAUNCHES:
            for recipe in PRIMARY_ALIASES:
                key = delayed_recipe_key(launch, recipe)
                state = book.units.get(key)
                if state is None:
                    raise DelaySealError("delayed book is missing a declared unit")
                history.append(
                    {
                        "launch": launch,
                        "recipe": recipe,
                        "supported": state.supported,
                        "gap_reason": state.gap_reason,
                        "updates": sorted((book.snapshots.get(key) or {})),
                    }
                )
        body = {
            "seal_version": SEAL_VERSION,
            "assessment_authorized": False,
            "config_digest": self.config_digest,
            "baseline_seal_digest": self.baseline_seal_digest,
            "baseline_config_digest": self.baseline.config_digest,
            "scope": delayed_scope(),
            "state_history": history,
            "payload_inventory": self.payload_inventory,
            "record_inventory": self.record_inventory,
            "n_logical_maintenance_rows": self.logical_rows,
            "control_and_f_reference": "immutable_baseline_seal",
        }
        body["digest"] = digest_payload({key: value for key, value in body.items() if key != "digest"})
        _write_json(self.out_dir / SEAL_FILENAME, body)
        (self.out_dir / SIDECAR_FILENAME).write_text(body["digest"] + "\n")
        return body

    def abort(self) -> None:
        for name in (SEAL_FILENAME, SIDECAR_FILENAME, BIND_FILENAME):
            path = self.out_dir / name
            if path.exists():
                path.unlink()


def verify_delayed_seal(
    *,
    out_dir: Path,
    access: M31Access,
    expected_config_digest: str,
    expected_seal_digest: str,
    expected_baseline_seal_digest: str,
    baseline: VerifiedReplay,
) -> VerifiedDelayedSeal:
    expected_config = _require_digest(expected_config_digest, "expected delayed configuration digest")
    expected_seal = _require_digest(expected_seal_digest, "expected delayed seal digest")
    expected_baseline = _require_digest(expected_baseline_seal_digest, "expected baseline seal digest")
    if baseline.seal_digest != expected_baseline:
        raise DelaySealIntegrityError("verified baseline digest does not match the delayed pin")
    recorded = _read_json(Path(out_dir) / SEAL_FILENAME, "delayed seal")
    if recorded.get("seal_version") != SEAL_VERSION:
        raise DelaySealIntegrityError("delayed seal version mismatch")
    if recorded.get("assessment_authorized") is True:
        raise DelaySealIntegrityError("seal boolean cannot authorize assessment")
    digest = digest_payload({key: value for key, value in recorded.items() if key != "digest"})
    if recorded.get("digest") != digest or digest != expected_seal:
        raise DelaySealIntegrityError("delayed seal digest does not match the independent pin")
    config = _read_json(Path(out_dir) / CONFIG_FILENAME, "delayed configuration")
    observed_config = digest_payload({key: value for key, value in config.items() if key != "content_digest"})
    if config.get("content_digest") != observed_config or observed_config != expected_config:
        raise DelaySealIntegrityError("delayed configuration digest does not match the independent pin")
    if recorded.get("config_digest") != expected_config:
        raise DelaySealIntegrityError("sealed delayed configuration digest mismatch")
    if recorded.get("baseline_seal_digest") != expected_baseline:
        raise DelaySealIntegrityError("delayed seal is not bound to the baseline pin")
    if recorded.get("scope") != delayed_scope():
        raise DelaySealIntegrityError("delayed scope does not match the declared extension")
    expected_months = delayed_scope()["scoring_months"]
    payload_inventory = list(recorded.get("payload_inventory") or [])
    record_inventory = list(recorded.get("record_inventory") or [])
    if [item["path"] for item in payload_inventory] != [f"partitions/{month}.csv.gz" for month in expected_months]:
        raise DelaySealIntegrityError("delayed payload inventory is incomplete")
    logical = 0
    pins = []
    for month, payload_item, record_item in zip(expected_months, payload_inventory, record_inventory, strict=True):
        payload_path = Path(out_dir) / payload_item["path"]
        data = payload_path.read_bytes()
        if _sha256_bytes(data) != payload_item["sha256"]:
            raise DelaySealIntegrityError("delayed payload bytes do not match the pinned inventory")
        record_path = Path(out_dir) / record_item["path"]
        record_bytes = record_path.read_bytes()
        if _sha256_bytes(record_bytes) != record_item["sha256"]:
            raise DelaySealIntegrityError("delayed unit-record bytes do not match the pinned inventory")
        rows = _iter_partition_bytes(data)
        expected_keys = set(scoring_keys_for_month(access, month))
        expected_rows = set()
        for launch in sorted({int(item["launch"]) for item in launch_month_mapping() if item["scoring_month"] == month}):
            if is_control_month(launch, month):
                continue
            for recipe in PRIMARY_ALIASES:
                for strategy in DELAYED_STRATEGIES:
                    for loan_identifier, decision_month in expected_keys:
                        expected_rows.add(
                            (
                                loan_identifier,
                                decision_month,
                                launch,
                                ALIAS_FAMILY[recipe],
                                ALIAS_SPECIFICATION[recipe],
                                recipe,
                                strategy,
                            )
                        )
        observed = {prediction_key(row) for row in rows}
        if observed != expected_rows:
            raise DelaySealIntegrityError("delayed prediction coverage is incomplete or substituted")
        logical += len(rows)
        pins.append({"path": payload_item["path"], "sha256": payload_item["sha256"]})
        del rows
        del data
    if int(recorded.get("n_logical_maintenance_rows") or -1) != logical:
        raise DelaySealIntegrityError("logical delayed row count does not match stored maintenance rows")
    return VerifiedDelayedSeal(
        seal_digest=expected_seal,
        config_digest=expected_config,
        out_dir=Path(out_dir),
        baseline_seal_digest=expected_baseline,
        payload_pins=tuple(pins),
        n_logical_maintenance_rows=logical,
    )


def consume_delayed_partition(verified: VerifiedDelayedSeal, month: str) -> tuple[dict[str, Any], ...]:
    if not isinstance(verified, VerifiedDelayedSeal):
        raise DelaySealIntegrityError("assessment requires a verified delayed seal")
    match = next((item for item in verified.payload_pins if item["path"] == f"partitions/{month}.csv.gz"), None)
    if match is None:
        raise DelaySealIntegrityError("verified delayed inventory is missing the requested partition")
    data = (verified.out_dir / match["path"]).read_bytes()
    if _sha256_bytes(data) != match["sha256"]:
        raise DelaySealIntegrityError("verified delayed payload changed after verification")
    return tuple(_iter_partition_bytes(data))


def referenced_baseline_rows(baseline: VerifiedReplay, month: str) -> tuple[dict[str, Any], ...]:
    try:
        return consume_verified_partition(baseline, month)
    except SealIntegrityError as exc:
        raise DelaySealIntegrityError(str(exc)) from exc
