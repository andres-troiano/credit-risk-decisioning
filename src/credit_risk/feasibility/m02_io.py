"""Bounded-memory I/O for M0.2 audits. Never prints loan-level rows."""

from __future__ import annotations

import csv
import gzip
import json
import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_contract import (
    FOLLOWUP_INDEX_FIELDS,
    PINNED_ACCEPTED_PATH,
    PINNED_INDEX_VERSION,
    PINNED_RUN_ID,
)
from credit_risk.core.schema import (
    ENTRY_INDEX_FIELDS,
    FOLLOWUP_VIEW_FIELDS,
    POPULATION_VIEW_FIELDS,
)

COVERAGE_FIELDS: tuple[str, ...] = (
    "index_version",
    "loan_identifier",
    "entry_month",
    "n_followup_rows",
)


class M02IOError(Exception):
    """Safe I/O or boundary failure. Messages never include row contents."""


REQUIRED_POINTER_FIELDS: tuple[str, ...] = (
    "accepted_path",
    "run_id",
    "index_version",
    "files",
)


def load_pointer(root: Path) -> dict[str, Any]:
    path = root / "data/interim/m0/CURRENT.json"
    if not path.exists():
        raise M02IOError("CURRENT.json is missing")
    try:
        pointer = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise M02IOError("CURRENT.json is not valid JSON") from exc
    if not isinstance(pointer, dict):
        raise M02IOError("CURRENT.json must be a JSON object")
    missing = [name for name in REQUIRED_POINTER_FIELDS if name not in pointer]
    if missing:
        raise M02IOError("CURRENT.json is missing required fields: " + ",".join(missing))
    if not isinstance(pointer.get("files"), dict):
        raise M02IOError("CURRENT.json files must be an object of accepted hashes")
    return pointer


REQUIRED_ACCEPTED_FILES: tuple[str, ...] = (
    "entry_index.csv.gz",
    "population_view.csv.gz",
    "followup_view.csv.gz",
    "followup_coverage.csv.gz",
    "run_manifest.json",
)


def resolve_expected_run_id(expected_run_id: str | None) -> str:
    """Return the independently expected full-run identifier. Default is the historical run."""
    run_id = PINNED_RUN_ID if expected_run_id in (None, "") else str(expected_run_id).strip()
    if not run_id:
        raise M02IOError("expected run id is empty")
    if any(token in run_id for token in ("/", "\\", "..")):
        raise M02IOError("expected run id must not be a path")
    if not run_id.endswith("_full"):
        raise M02IOError("expected run id must identify a full development run")
    return run_id


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise M02IOError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise M02IOError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise M02IOError(f"{label} must be a JSON object")
    return payload


def _require_view_headers(accepted: Path) -> None:
    expected = {
        "entry_index.csv.gz": ENTRY_INDEX_FIELDS,
        "population_view.csv.gz": POPULATION_VIEW_FIELDS,
        "followup_view.csv.gz": FOLLOWUP_VIEW_FIELDS,
        "followup_coverage.csv.gz": COVERAGE_FIELDS,
    }
    for name, fields in expected.items():
        path = accepted / name
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = tuple(reader.fieldnames or ())
        if fieldnames != fields:
            raise M02IOError(f"unexpected schema in {name}")
        if "defect_settlement_date" in fieldnames:
            raise M02IOError("defect_settlement_date present in released inputs")


def _require_access_boundaries(root: Path) -> dict[str, Any]:
    from credit_risk.feasibility.m02_contract import (
        HORIZON_MONTHS,
        PINNED_ENTRY_MAX,
        PINNED_EXTRACTION_ALLOWANCE_MONTHS,
        PINNED_PRETEST_CUTOFF,
    )

    config = _load_json(root / "artifacts/m0_1/access_config.json", "access configuration")
    expected = {
        "pretest_information_cutoff": PINNED_PRETEST_CUTOFF,
        "extraction_allowance_months": PINNED_EXTRACTION_ALLOWANCE_MONTHS,
        "horizon_months": HORIZON_MONTHS,
        "latest_allowed_decision": PINNED_ENTRY_MAX,
        "followup_start_offset": 1,
        "followup_end_offset": HORIZON_MONTHS,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise M02IOError(
                f"access configuration {key} mismatch: expected {value}, observed {config.get(key)}"
            )
    return config


def pin_accepted_run(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    """Resolve CURRENT.json once and verify the accepted full run.

    The historical identifier remains the default. A different accepted full run
    is used only when the caller supplies that independently expected identifier.
    """
    expected = resolve_expected_run_id(expected_run_id)
    pointer = load_pointer(root)
    if pointer.get("run_id") != expected:
        raise M02IOError(
            f"unexpected run_id: expected {expected}, observed {pointer.get('run_id')}"
        )
    if pointer.get("index_version") != PINNED_INDEX_VERSION:
        raise M02IOError(
            "unexpected index_version: "
            f"expected {PINNED_INDEX_VERSION}, observed {pointer.get('index_version')}"
        )
    accepted_rel = pointer.get("accepted_path")
    if accepted_rel != PINNED_ACCEPTED_PATH:
        raise M02IOError(
            f"unexpected accepted_path: expected {PINNED_ACCEPTED_PATH}, observed {accepted_rel}"
        )
    accepted = root / accepted_rel
    files = pointer.get("files") or {}
    for name in REQUIRED_ACCEPTED_FILES:
        path = accepted / name
        if not path.exists():
            raise M02IOError(f"accepted file missing: {name}")
        recorded = files.get(name)
        observed = sha256_file(path)
        if recorded != observed:
            raise M02IOError(f"hash mismatch for {name}")
    _require_view_headers(accepted)
    manifest = _load_json(accepted / "run_manifest.json", "accepted run manifest")
    if files.get("run_manifest.json") != sha256_file(accepted / "run_manifest.json"):
        raise M02IOError("accepted manifest hash does not match CURRENT.json")
    if manifest.get("run_id") != pointer["run_id"]:
        raise M02IOError("accepted manifest run_id does not match CURRENT.json")
    if manifest.get("index_version") != PINNED_INDEX_VERSION:
        raise M02IOError("accepted manifest index_version is not the required development index")
    if manifest.get("label") != "full":
        raise M02IOError("accepted manifest is not a full development run")
    years_read = manifest.get("years_read")
    if not isinstance(years_read, list) or not years_read:
        raise M02IOError("accepted manifest years_read must list development vintages")
    if any(int(year) >= 2019 for year in years_read):
        raise M02IOError("accepted manifest includes reserved vintages")
    _require_access_boundaries(root)
    return {
        "run_id": pointer["run_id"],
        "index_version": pointer["index_version"],
        "accepted_path": accepted_rel,
        "accepted_dir": str(accepted),
        "files": dict(files),
        "expected_run_id": expected,
        "manifest_label": manifest.get("label"),
    }


def recheck_pointer(root: Path, pinned: dict[str, Any]) -> None:
    current = load_pointer(root)
    if current.get("run_id") != pinned["run_id"]:
        raise M02IOError("CURRENT.json run_id changed after pin")
    if current.get("index_version") != pinned["index_version"]:
        raise M02IOError("CURRENT.json index_version changed after pin")
    if current.get("accepted_path") != pinned["accepted_path"]:
        raise M02IOError("CURRENT.json accepted_path changed after pin")
    if current.get("files") != pinned["files"]:
        raise M02IOError("CURRENT.json file hashes changed after pin")
    accepted = root / pinned["accepted_path"]
    for name in REQUIRED_ACCEPTED_FILES:
        observed = sha256_file(accepted / name)
        if pinned["files"].get(name) != observed:
            raise M02IOError(f"accepted file hash changed after pin: {name}")
    manifest = _load_json(accepted / "run_manifest.json", "accepted run manifest")
    if manifest.get("run_id") != pinned["run_id"]:
        raise M02IOError("accepted manifest run_id changed after pin")
    if manifest.get("index_version") != pinned["index_version"]:
        raise M02IOError("accepted manifest index_version changed after pin")
    if manifest.get("label") != "full":
        raise M02IOError("accepted manifest is no longer a full development run")
    _require_access_boundaries(root)


def iter_csv_gz(path: Path, expected_fields: tuple[str, ...] | None = None) -> Iterator[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        if expected_fields is not None and fieldnames != expected_fields:
            raise M02IOError(f"unexpected schema in {path.name}")
        if "defect_settlement_date" in fieldnames:
            raise M02IOError("defect_settlement_date present in released inputs")
        for row in reader:
            yield row


def read_csv_gz(path: Path, expected_fields: tuple[str, ...] | None = None) -> list[dict[str, str]]:
    return list(iter_csv_gz(path, expected_fields))


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def write_csv_gz(path: Path, fieldnames: tuple[str, ...] | list[str], rows: Iterable[dict[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _csv_cell(row.get(name, "")) for name in fieldnames})
            n += 1
    return n


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def accepted_paths(root: Path, pinned: dict[str, Any]) -> dict[str, Path]:
    accepted = root / pinned["accepted_path"]
    return {
        "index": accepted / "entry_index.csv.gz",
        "population": accepted / "population_view.csv.gz",
        "followup": accepted / "followup_view.csv.gz",
        "coverage": accepted / "followup_coverage.csv.gz",
        "manifest": accepted / "run_manifest.json",
    }


def load_index(root: Path, pinned: dict[str, Any]) -> list[dict[str, str]]:
    return read_csv_gz(accepted_paths(root, pinned)["index"], ENTRY_INDEX_FIELDS)


def load_population(root: Path, pinned: dict[str, Any]) -> list[dict[str, str]]:
    return read_csv_gz(accepted_paths(root, pinned)["population"], POPULATION_VIEW_FIELDS)


def load_coverage(root: Path, pinned: dict[str, Any]) -> list[dict[str, str]]:
    return read_csv_gz(accepted_paths(root, pinned)["coverage"], COVERAGE_FIELDS)


def followup_index_view(index_rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    return [{name: row[name] for name in FOLLOWUP_INDEX_FIELDS} for row in index_rows]


def output_root(root: Path, run_id: str) -> Path:
    return root / "artifacts" / "m0_2" / run_id


def _sqlite_connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


def group_followup_to_sqlite(followup_path: Path, sqlite_path: Path) -> int:
    """Load follow-up rows into a local SQLite table keyed by loan. No row printing."""
    if sqlite_path.exists():
        sqlite_path.unlink()
    conn = _sqlite_connect(sqlite_path)
    try:
        conn.execute(
            """
            CREATE TABLE followup (
                loan_identifier TEXT NOT NULL,
                entry_month TEXT NOT NULL,
                period TEXT NOT NULL,
                months_since_entry TEXT NOT NULL,
                current_loan_delinquency_status TEXT NOT NULL,
                current_actual_upb TEXT NOT NULL,
                zero_balance_code TEXT NOT NULL,
                zero_balance_effective_date TEXT NOT NULL,
                index_version TEXT NOT NULL
            )
            """
        )
        insert_sql = (
            "INSERT INTO followup VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        batch: list[tuple[str, ...]] = []
        n = 0
        for row in iter_csv_gz(followup_path, FOLLOWUP_VIEW_FIELDS):
            batch.append(
                (
                    row["loan_identifier"],
                    row["entry_month"],
                    row["period"],
                    row["months_since_entry"],
                    row["current_loan_delinquency_status"],
                    row["current_actual_upb"],
                    row["zero_balance_code"],
                    row["zero_balance_effective_date"],
                    row["index_version"],
                )
            )
            n += 1
            if len(batch) >= 50_000:
                conn.executemany(insert_sql, batch)
                batch.clear()
        if batch:
            conn.executemany(insert_sql, batch)
        conn.execute("CREATE INDEX followup_loan_idx ON followup (loan_identifier)")
        conn.commit()
        return n
    finally:
        conn.close()


def iter_followup_histories(
    sqlite_path: Path,
    index_rows: Iterable[dict[str, str]],
) -> Iterator[tuple[dict[str, str], list[dict[str, str]]]]:
    """Yield one index key and its follow-up rows. Memory is bounded by one history."""
    conn = sqlite3.connect(sqlite_path)
    conn.row_factory = sqlite3.Row
    try:
        query = (
            "SELECT index_version, loan_identifier, entry_month, period, months_since_entry, "
            "current_loan_delinquency_status, current_actual_upb, zero_balance_code, "
            "zero_balance_effective_date FROM followup WHERE loan_identifier = ? "
            "ORDER BY months_since_entry, period"
        )
        for index_row in index_rows:
            fetched = conn.execute(query, (index_row["loan_identifier"],)).fetchall()
            rows = [dict(item) for item in fetched]
            yield index_row, rows
    finally:
        conn.close()
