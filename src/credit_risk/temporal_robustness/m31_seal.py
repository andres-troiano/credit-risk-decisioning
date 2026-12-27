"""M3.1 streaming prediction seal and delayed-assessment gate."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from credit_risk.analytical_dataset.m13_access import AssessmentRequest, TemporalAccessError, TemporalReader
from credit_risk.analytical_dataset.m13_calendar import (
    is_mature_at,
    launch_month_mapping,
    launch_spec,
    update_year_for_scoring_month,
)
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.predictive_benchmark.m24_calibration import CalibrationRequestError, require_m24_probability
from credit_risk.temporal_robustness.m31_access import (
    M31Access,
    is_control_month,
    reject_decision_month_before_read,
    scoring_keys_for_month,
)
from credit_risk.temporal_robustness.m31_contract import (
    ALIAS_FAMILY,
    ALIAS_SPECIFICATION,
    CONTRACT_VERSION,
    DECLARED_LAUNCHES,
    MEMORY_BOUND,
    OUTER_ASSESSMENT_CUTOFF,
    PREDICTION_FIELDS,
    REPLAY_ALIASES,
    SAFEGUARD_VERSION,
    SCOPE_CONFIG_FIELDS,
    SEAL_VERSION,
    STRATEGIES,
    UNMEASURED_MEMORY,
)
from credit_risk.temporal_robustness.m31_state import ReplayBook, recipe_key


class SealError(Exception):
    """Safe seal failure. Messages never include row contents."""


class SealIntegrityError(SealError):
    """Tamper, coverage or inventory failure. Fail closed."""


SEAL_FILENAME = "replay_seal.json"
SIDECAR_FILENAME = "replay_seal.sha256"
CONFIG_FILENAME = "replay_config.json"


def _require_digest(value: Any, label: str) -> str:
    token = str(value or "").strip().lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise SealError(f"{label} is missing or malformed")
    return token


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finite_margin(value: Any) -> float:
    try:
        margin = float(value)
    except (TypeError, ValueError) as exc:
        raise SealIntegrityError("margin is not numeric") from exc
    if not math.isfinite(margin):
        raise SealIntegrityError("margin is not finite")
    return margin


def require_alias_identity(*, recipe: str, family: str, specification: str) -> None:
    if recipe not in REPLAY_ALIASES:
        raise SealIntegrityError("prediction recipe is not declared")
    if family != ALIAS_FAMILY[recipe] or specification != ALIAS_SPECIFICATION[recipe]:
        raise SealIntegrityError("prediction family or specification does not match the recipe")


def canonical_prediction_row(row: Mapping[str, Any]) -> dict[str, Any]:
    missing = [name for name in PREDICTION_FIELDS if name not in row]
    if missing:
        raise SealIntegrityError("prediction row is missing required fields")
    strategy = str(row["strategy"])
    if strategy not in STRATEGIES:
        raise SealIntegrityError("prediction strategy is not declared")
    recipe = str(row["recipe"])
    family = str(row["family"])
    specification = str(row["specification"])
    require_alias_identity(recipe=recipe, family=family, specification=specification)
    month = reject_decision_month_before_read(str(row["decision_month"]))
    margin = _finite_margin(row["raw_margin"])
    try:
        probability = require_m24_probability(row["predicted_probability"])
    except CalibrationRequestError as exc:
        raise SealIntegrityError("predicted probability is outside the safeguarded domain") from exc
    if str(row.get("safeguard_version") or "") != SAFEGUARD_VERSION:
        raise SealIntegrityError("prediction safeguard version mismatch")
    return {
        "loan_identifier": str(row["loan_identifier"]),
        "decision_month": month,
        "launch": int(row["launch"]),
        "family": family,
        "specification": specification,
        "recipe": recipe,
        "strategy": strategy,
        "scheduled_update": int(row["scheduled_update"]),
        "effective_base_update": int(row["effective_base_update"]),
        "effective_mapping_update": int(row["effective_mapping_update"]),
        "preprocessing_ref": str(row["preprocessing_ref"]),
        "base_ref": str(row["base_ref"]),
        "mapping_ref": str(row["mapping_ref"]),
        "raw_margin": margin,
        "predicted_probability": probability,
        "safeguard_version": SAFEGUARD_VERSION,
    }


def prediction_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(row["loan_identifier"]),
        str(row["decision_month"]),
        int(row["launch"]),
        str(row["family"]),
        str(row["specification"]),
        str(row["recipe"]),
        str(row["strategy"]),
    )


def _write_partition(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PREDICTION_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _iter_partition_bytes(data: bytes) -> Iterator[dict[str, Any]]:
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for raw in reader:
                yield canonical_prediction_row(raw)


def _iter_partition(path: Path) -> Iterator[dict[str, Any]]:
    yield from _iter_partition_bytes(path.read_bytes())


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _read_json_bytes(data: bytes, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SealIntegrityError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise SealIntegrityError(f"{label} must be a JSON object")
    return payload


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise SealIntegrityError(f"{label} is missing")
    return _read_json_bytes(path.read_bytes(), label)


def _read_pinned_bytes(path: Path, expected: str, label: str) -> bytes:
    if not path.is_file():
        raise SealIntegrityError(f"{label} is missing")
    data = path.read_bytes()
    if _sha256_bytes(data) != expected:
        raise SealIntegrityError(f"{label} bytes do not match the pinned inventory")
    return data


@dataclass(frozen=True)
class InventoryPin:
    path: str
    sha256: str


@dataclass(frozen=True)
class VerifiedReplay:
    seal_digest: str
    config_digest: str
    out_dir: Path
    membership_digest: str
    n_payload_files: int
    n_unit_records: int
    payload_pins: tuple[InventoryPin, ...]
    record_pins: tuple[InventoryPin, ...]


class AssessmentSpy:
    """Counts delayed-assessment calls. Assessment must stay closed on invalid seals."""

    def __init__(self, reader: TemporalReader) -> None:
        self.reader = reader
        self.calls = 0

    def later_assessment(self, request: AssessmentRequest) -> Any:
        self.calls += 1
        return self.reader.later_assessment(request)


def expected_units(book: ReplayBook) -> tuple[dict[str, Any], ...]:
    units = []
    for launch, recipe in ((row_launch, alias) for row_launch in DECLARED_LAUNCHES for alias in REPLAY_ALIASES):
        key = recipe_key(launch, recipe)
        state = book.units.get(key)
        if state is None:
            raise SealError("replay book is missing a declared unit")
        units.append(
            {
                "launch": launch,
                "family": key.family,
                "specification": key.specification,
                "recipe": recipe,
                "supported": state.supported,
                "gap_reason": state.gap_reason,
            }
        )
    return tuple(units)


def _canonical_schedule() -> list[dict[str, Any]]:
    return [
        {"launch": int(row["launch"]), "scoring_month": row["scoring_month"], "update_year": int(row["update_year"])}
        for row in launch_month_mapping()
    ]


def _canonical_scope() -> dict[str, Any]:
    months = []
    seen: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    return {
        "launches": list(DECLARED_LAUNCHES),
        "recipes": list(REPLAY_ALIASES),
        "specifications": [ALIAS_SPECIFICATION[alias] for alias in REPLAY_ALIASES],
        "families": [ALIAS_FAMILY[alias] for alias in REPLAY_ALIASES],
        "schedule": _canonical_schedule(),
        "scoring_months": months,
        "strategies": list(STRATEGIES),
    }


def assert_config_scope(config: Mapping[str, Any]) -> None:
    """Descriptive config fields do not define replay scope. Claimed scope must match."""
    expected = _canonical_scope()
    for field in SCOPE_CONFIG_FIELDS:
        if field not in config:
            continue
        claimed = config[field]
        if field in {"launches", "recipes", "specifications", "families", "scoring_months", "strategies"}:
            if list(claimed) != list(expected[field]):
                raise SealIntegrityError("configuration replay scope conflicts with the declared schedule")
        elif claimed != expected[field]:
            raise SealIntegrityError("configuration replay scope conflicts with the declared schedule")


def _membership_digest(access: M31Access) -> str:
    hasher_payload: list[dict[str, Any]] = []
    seen_months: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month in seen_months:
            continue
        seen_months.add(month)
        keys = scoring_keys_for_month(access, month)
        hasher_payload.append({"month": month, "n": len(keys), "digest": digest_payload(list(keys))})
    return digest_payload(hasher_payload)


def _active_launches(month: str) -> list[int]:
    return sorted({int(item["launch"]) for item in launch_month_mapping() if item["scoring_month"] == month})


def _pipeline_payload(pipeline: Any) -> dict[str, Any]:
    return {
        "preprocessing_ref": pipeline.preprocessing_ref,
        "base_ref": pipeline.base_ref,
        "mapping_ref": pipeline.mapping_ref,
        "scheduled_update": pipeline.scheduled_update,
        "effective_base_update": pipeline.effective_base_update,
        "effective_mapping_update": pipeline.effective_mapping_update,
    }


def _assert_contiguous_book(book: ReplayBook) -> None:
    for launch in DECLARED_LAUNCHES:
        for recipe in REPLAY_ALIASES:
            key = recipe_key(launch, recipe)
            state = book.units.get(key)
            if state is None:
                raise SealError("replay book is missing a declared unit")
            years = sorted((book.snapshots.get(key) or {}))
            if not years:
                raise SealIntegrityError("replay unit has no scheduled history")
            if years[0] != launch:
                raise SealIntegrityError("replay history does not start at launch")
            if any(right != left + 1 for left, right in zip(years, years[1:])):
                raise SealIntegrityError("scheduled updates must be contiguous annual transitions")
            allowed = set(launch_spec(launch).updates)
            if any(year not in allowed for year in years):
                raise SealIntegrityError("update year is outside the launch schedule")
            if not state.supported:
                if tuple(years) != launch_spec(launch).updates:
                    raise SealIntegrityError("unsupported unit cannot carry later updates")
                continue
            if tuple(years) != launch_spec(launch).updates:
                raise SealIntegrityError("supported unit is missing a scheduled annual transition")
            scheduled = [item.scheduled_update for item in state.history]
            if scheduled[0] != launch or any(year not in allowed for year in scheduled):
                raise SealIntegrityError("state history contains an out-of-range update")
            later = scheduled[1:]
            expected_later = [year for year in launch_spec(launch).updates if year != launch for _ in ("C", "R")]
            if later != expected_later:
                raise SealIntegrityError("state history is missing, duplicated or out of order")


def _assert_contiguous_history(state_history: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str], Mapping[str, Any]]:
    indexed: dict[tuple[int, str], Mapping[str, Any]] = {}
    for item in state_history:
        recipe = str(item.get("recipe") or "")
        family = str(item.get("family") or "")
        specification = str(item.get("specification") or "")
        require_alias_identity(recipe=recipe, family=family, specification=specification)
        launch = int(item["launch"])
        key = (launch, recipe)
        if key in indexed:
            raise SealIntegrityError("state history contains a duplicate unit")
        indexed[key] = item
        updates = list(item.get("updates") or [])
        years = [int(entry["update_year"]) for entry in updates]
        if not years or years[0] != launch:
            raise SealIntegrityError("replay history does not start at launch")
        if any(right != left + 1 for left, right in zip(years, years[1:])):
            raise SealIntegrityError("scheduled updates must be contiguous annual transitions")
        allowed = set(launch_spec(launch).updates)
        if any(year not in allowed for year in years):
            raise SealIntegrityError("update year is outside the launch schedule")
        if tuple(years) != launch_spec(launch).updates:
            if item.get("supported"):
                raise SealIntegrityError("supported unit is missing a scheduled annual transition")
            raise SealIntegrityError("unsupported unit cannot carry later updates")
    expected = {(launch, recipe) for launch in DECLARED_LAUNCHES for recipe in REPLAY_ALIASES}
    if set(indexed) != expected:
        raise SealIntegrityError("state history does not match the declared units")
    return indexed


def _expected_row_keys(
    *,
    month: str,
    expected_keys: set[tuple[str, str]],
    supported: Mapping[tuple[int, str], bool],
) -> set[tuple[Any, ...]]:
    expected: set[tuple[Any, ...]] = set()
    for launch in _active_launches(month):
        for recipe in REPLAY_ALIASES:
            if not supported.get((launch, recipe), False):
                continue
            family = ALIAS_FAMILY[recipe]
            specification = ALIAS_SPECIFICATION[recipe]
            for strategy in STRATEGIES:
                for loan_identifier, decision_month in expected_keys:
                    expected.add(
                        (loan_identifier, decision_month, launch, family, specification, recipe, strategy)
                    )
    return expected


def _assert_row_coverage(rows: Sequence[Mapping[str, Any]], expected: set[tuple[Any, ...]]) -> dict[tuple[Any, ...], Mapping[str, Any]]:
    observed: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for row in rows:
        key = prediction_key(row)
        if key in observed:
            raise SealIntegrityError("duplicate prediction key")
        observed[key] = row
    observed_keys = set(observed)
    if observed_keys - expected:
        raise SealIntegrityError("prediction contains an unexpected group or extra key")
    if expected - observed_keys:
        raise SealIntegrityError("prediction coverage is incomplete")
    return observed


def _assert_row_state(row: Mapping[str, Any], pipeline: Mapping[str, Any], update_year: int) -> None:
    if int(row["scheduled_update"]) != update_year or int(pipeline["scheduled_update"]) != update_year:
        raise SealIntegrityError("prediction scheduled update is stale or mismatched")
    for field in (
        "preprocessing_ref",
        "base_ref",
        "mapping_ref",
        "effective_base_update",
        "effective_mapping_update",
    ):
        if row[field] != pipeline[field]:
            raise SealIntegrityError("prediction state reference is stale or mismatched")


def _check_shared_fc(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    by_strategy: dict[str, list[Mapping[str, Any]]] = {strategy: [] for strategy in STRATEGIES}
    for row in rows:
        by_strategy[str(row["strategy"])].append(row)
    f_rows = {(row["loan_identifier"], row["launch"], row["recipe"]): row for row in by_strategy["F"]}
    c_rows = {(row["loan_identifier"], row["launch"], row["recipe"]): row for row in by_strategy["C"]}
    r_rows = {(row["loan_identifier"], row["launch"], row["recipe"]): row for row in by_strategy["R"]}
    if set(f_rows) != set(c_rows):
        raise SealIntegrityError("F and C membership does not match")
    order_ties = 0
    probability_ties = 0
    grouped: dict[tuple[Any, ...], list[tuple[float, float, float, float]]] = {}
    for key, f_row in f_rows.items():
        c_row = c_rows[key]
        if f_row["raw_margin"] != c_row["raw_margin"]:
            raise SealIntegrityError("F and C raw margins must match")
        if is_control_month(int(f_row["launch"]), str(f_row["decision_month"])):
            r_row = r_rows.get(key)
            if r_row is None:
                raise SealIntegrityError("control month is missing an R prediction")
            if not (
                f_row["raw_margin"] == c_row["raw_margin"] == r_row["raw_margin"]
                and f_row["predicted_probability"] == c_row["predicted_probability"] == r_row["predicted_probability"]
                and f_row["preprocessing_ref"] == c_row["preprocessing_ref"] == r_row["preprocessing_ref"]
                and f_row["base_ref"] == c_row["base_ref"] == r_row["base_ref"]
                and f_row["mapping_ref"] == c_row["mapping_ref"] == r_row["mapping_ref"]
            ):
                raise SealIntegrityError("control-month F/C/R predictions must be identical")
        group = (f_row["decision_month"], f_row["launch"], f_row["recipe"])
        grouped.setdefault(group, []).append(
            (
                float(f_row["raw_margin"]),
                float(c_row["raw_margin"]),
                float(f_row["predicted_probability"]),
                float(c_row["predicted_probability"]),
            )
        )
    for pairs in grouped.values():
        for index, left in enumerate(pairs):
            for right in pairs[index + 1 :]:
                if (left[0] - right[0]) * (left[1] - right[1]) < 0:
                    raise SealIntegrityError("F and C raw-margin ordering diverged")
                if left[0] == right[0]:
                    order_ties += 1
                if left[2] == right[2] and left[0] != right[0]:
                    probability_ties += 1
    return {"raw_margin_ties": order_ties, "safeguard_probability_ties": probability_ties}


def _state_history_payload(book: ReplayBook) -> list[dict[str, Any]]:
    payload = []
    for key, state in sorted(book.units.items(), key=lambda item: item[0].as_tuple()):
        updates = []
        for year in sorted(book.snapshots.get(key) or {}):
            snapshot = book.unit_at(key, year)
            entry: dict[str, Any] = {"update_year": year, "supported": snapshot.supported}
            if snapshot.supported:
                entry["strategies"] = {
                    strategy: _pipeline_payload(book.strategy_pipeline(key, strategy, year))
                    for strategy in STRATEGIES
                }
            updates.append(entry)
        payload.append(
            {
                "launch": key.launch,
                "family": key.family,
                "specification": key.specification,
                "recipe": key.recipe,
                "supported": state.supported,
                "gap_reason": state.gap_reason,
                "history": [
                    {
                        "scheduled_update": item.scheduled_update,
                        "strategy": item.strategy,
                        "accepted": item.accepted,
                        "reason": item.reason,
                        "base_ref": item.base_ref,
                        "mapping_ref": item.mapping_ref,
                    }
                    for item in state.history
                ],
                "updates": updates,
            }
        )
    return payload


def _clear_unusable_seal(out_dir: Path) -> None:
    for name in (SEAL_FILENAME, SIDECAR_FILENAME):
        path = out_dir / name
        if path.exists():
            path.unlink()


def stage_and_seal(
    *,
    out_dir: Path,
    access: M31Access,
    book: ReplayBook,
    partitions: Iterable[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Stream monthly partitions and write a content seal. Does not assess."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SealError("seal output directory already exists")
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _stage_and_seal(out_dir=out_dir, access=access, book=book, partitions=partitions, config=config)
    except Exception:
        _clear_unusable_seal(out_dir)
        raise


def _stage_and_seal(
    *,
    out_dir: Path,
    access: M31Access,
    book: ReplayBook,
    partitions: Iterable[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    config_payload = dict(config)
    config_payload["contract_version"] = CONTRACT_VERSION
    config_payload["seal_version"] = SEAL_VERSION
    assert_config_scope(config_payload)
    config_digest = digest_payload(config_payload)
    config_payload["content_digest"] = config_digest
    _write_json(out_dir / CONFIG_FILENAME, config_payload)

    _assert_contiguous_book(book)
    expected = expected_units(book)
    supported = {(item["launch"], item["recipe"]): bool(item["supported"]) for item in expected}
    membership_digest = _membership_digest(access)
    payload_files: list[dict[str, Any]] = []
    unit_records: list[dict[str, Any]] = []
    live_partition_peak = 0
    seen_months: set[str] = set()

    for partition in partitions:
        live_partition_peak = max(live_partition_peak, 1)
        month = reject_decision_month_before_read(str(partition["decision_month"]))
        if month in seen_months:
            raise SealIntegrityError("monthly partition is duplicated")
        seen_months.add(month)
        raw_rows = list(partition.get("rows") or [])
        canonical_rows = [canonical_prediction_row(row) for row in raw_rows]
        expected_keys = set(scoring_keys_for_month(access, month))
        expected_rows = _expected_row_keys(month=month, expected_keys=expected_keys, supported=supported)
        observed = _assert_row_coverage(canonical_rows, expected_rows)
        update_year = update_year_for_scoring_month(month)
        for launch in _active_launches(month):
            for recipe in REPLAY_ALIASES:
                unit_key = recipe_key(launch, recipe)
                state = book.unit_at(unit_key, update_year)
                record: dict[str, Any] = {
                    "decision_month": month,
                    "launch": launch,
                    "family": unit_key.family,
                    "specification": unit_key.specification,
                    "recipe": recipe,
                    "supported": state.supported,
                    "gap_reason": state.gap_reason,
                    "n_rows": 0 if not state.supported else len(expected_keys) * len(STRATEGIES),
                    "scheduled_update": update_year,
                }
                if not state.supported:
                    unit_records.append(record)
                    continue
                strategies = {}
                for strategy in STRATEGIES:
                    pipeline = _pipeline_payload(book.strategy_pipeline(unit_key, strategy, update_year))
                    strategies[strategy] = pipeline
                    for loan_identifier, decision_month in expected_keys:
                        row = observed[
                            (
                                loan_identifier,
                                decision_month,
                                launch,
                                unit_key.family,
                                unit_key.specification,
                                recipe,
                                strategy,
                            )
                        ]
                        _assert_row_state(row, pipeline, update_year)
                record["strategies"] = strategies
                unit_records.append(record)
        tie_counts = _check_shared_fc(canonical_rows) if canonical_rows else {
            "raw_margin_ties": 0,
            "safeguard_probability_ties": 0,
        }
        relative = f"partitions/{month}.csv.gz"
        path = out_dir / relative
        _write_partition(path, canonical_rows)
        payload_bytes = path.read_bytes()
        payload_files.append({"path": relative, "sha256": _sha256_bytes(payload_bytes), "n_rows": len(canonical_rows)})
        unit_path = out_dir / f"units/{month}.json"
        unit_path.parent.mkdir(parents=True, exist_ok=True)
        month_units = [item for item in unit_records if item["decision_month"] == month]
        unit_payload = {"decision_month": month, "units": month_units, "ties": tie_counts}
        _write_json(unit_path, unit_payload)
        del raw_rows
        del canonical_rows
        del observed

    expected_months = sorted({str(row["scoring_month"]) for row in launch_month_mapping()})
    if sorted(seen_months) != expected_months:
        raise SealIntegrityError("seal is missing a scheduled monthly partition")

    unit_inventory = []
    for month in expected_months:
        unit_path = out_dir / f"units/{month}.json"
        unit_bytes = unit_path.read_bytes()
        unit_inventory.append({"path": f"units/{month}.json", "sha256": _sha256_bytes(unit_bytes)})
    seal = {
        "seal_version": SEAL_VERSION,
        "contract_version": CONTRACT_VERSION,
        "config_digest": config_digest,
        "membership_digest": membership_digest,
        "schedule": _canonical_schedule(),
        "expected_units": list(expected),
        "state_history": _state_history_payload(book),
        "record_inventory": unit_inventory,
        "payload_inventory": payload_files,
        "assessment_authorized": False,
        "memory_bound": MEMORY_BOUND,
        "unmeasured_memory": UNMEASURED_MEMORY,
        "live_partition_peak": live_partition_peak,
    }
    seal["digest"] = digest_payload({key: value for key, value in seal.items() if key != "digest"})
    _write_json(out_dir / SEAL_FILENAME, seal)
    (out_dir / SIDECAR_FILENAME).write_text(seal["digest"] + "\n")
    return seal


def _prepare_config_payload(config: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    config_payload = dict(config)
    config_payload["contract_version"] = CONTRACT_VERSION
    config_payload["seal_version"] = SEAL_VERSION
    assert_config_scope(config_payload)
    config_digest = digest_payload(config_payload)
    config_payload["content_digest"] = config_digest
    return config_payload, config_digest


def _current_supported(book: ReplayBook, month: str) -> dict[tuple[int, str], bool]:
    supported: dict[tuple[int, str], bool] = {}
    update_year = update_year_for_scoring_month(month)
    for launch in _active_launches(month):
        for recipe in REPLAY_ALIASES:
            key = recipe_key(launch, recipe)
            if key not in book.units:
                raise SealError("replay book is missing an active declared unit")
            supported[(launch, recipe)] = bool(book.unit_at(key, update_year).supported)
    return supported


def _write_month_partition(
    *,
    out_dir: Path,
    access: M31Access,
    book: ReplayBook,
    partition: Mapping[str, Any],
    supported: Mapping[tuple[int, str], bool],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    month = reject_decision_month_before_read(str(partition["decision_month"]))
    raw_rows = list(partition.get("rows") or [])
    canonical_rows = [canonical_prediction_row(row) for row in raw_rows]
    expected_keys = set(scoring_keys_for_month(access, month))
    expected_rows = _expected_row_keys(month=month, expected_keys=expected_keys, supported=supported)
    observed = _assert_row_coverage(canonical_rows, expected_rows)
    update_year = update_year_for_scoring_month(month)
    month_units: list[dict[str, Any]] = []
    for launch in _active_launches(month):
        for recipe in REPLAY_ALIASES:
            unit_key = recipe_key(launch, recipe)
            state = book.unit_at(unit_key, update_year)
            record: dict[str, Any] = {
                "decision_month": month,
                "launch": launch,
                "family": unit_key.family,
                "specification": unit_key.specification,
                "recipe": recipe,
                "supported": state.supported,
                "gap_reason": state.gap_reason,
                "n_rows": 0 if not state.supported else len(expected_keys) * len(STRATEGIES),
                "scheduled_update": update_year,
            }
            if not state.supported:
                month_units.append(record)
                continue
            strategies = {}
            for strategy in STRATEGIES:
                pipeline = _pipeline_payload(book.strategy_pipeline(unit_key, strategy, update_year))
                strategies[strategy] = pipeline
                for loan_identifier, decision_month in expected_keys:
                    row = observed[
                        (
                            loan_identifier,
                            decision_month,
                            launch,
                            unit_key.family,
                            unit_key.specification,
                            recipe,
                            strategy,
                        )
                    ]
                    _assert_row_state(row, pipeline, update_year)
            record["strategies"] = strategies
            month_units.append(record)
    tie_counts = _check_shared_fc(canonical_rows) if canonical_rows else {
        "raw_margin_ties": 0,
        "safeguard_probability_ties": 0,
    }
    relative = f"partitions/{month}.csv.gz"
    path = out_dir / relative
    _write_partition(path, canonical_rows)
    payload_bytes = path.read_bytes()
    payload_item = {"path": relative, "sha256": _sha256_bytes(payload_bytes), "n_rows": len(canonical_rows)}
    unit_path = out_dir / f"units/{month}.json"
    unit_path.parent.mkdir(parents=True, exist_ok=True)
    unit_payload = {"decision_month": month, "units": month_units, "ties": tie_counts}
    _write_json(unit_path, unit_payload)
    return payload_item, month_units


class IncrementalReplaySeal:
    """Collect monthly partitions during a forward replay, then publish a complete seal.

    The M3.1 writer still requires a contiguous book before the seal is published.
    Future states are never fabricated. An interrupted directory remains unassessable.
    """

    def __init__(self, *, out_dir: Path, access: M31Access, config: Mapping[str, Any]) -> None:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise SealError("seal output directory already exists")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        self.access = access
        self.config_payload, self.config_digest = _prepare_config_payload(config)
        _write_json(out_dir / CONFIG_FILENAME, self.config_payload)
        self.payload_files: list[dict[str, Any]] = []
        self.seen_months: set[str] = set()
        self.live_partition_peak = 0
        self.finalized = False

    def write_partition(self, partition: Mapping[str, Any], book: ReplayBook) -> None:
        if self.finalized:
            raise SealError("cannot write a partition after the seal is published")
        try:
            self.live_partition_peak = max(self.live_partition_peak, 1)
            month = reject_decision_month_before_read(str(partition["decision_month"]))
            if month in self.seen_months:
                raise SealIntegrityError("monthly partition is duplicated")
            supported = _current_supported(book, month)
            payload_item, _units = _write_month_partition(
                out_dir=self.out_dir,
                access=self.access,
                book=book,
                partition=partition,
                supported=supported,
            )
            self.seen_months.add(month)
            self.payload_files.append(payload_item)
        except Exception:
            _clear_unusable_seal(self.out_dir)
            raise

    def finalize(self, book: ReplayBook) -> dict[str, Any]:
        if self.finalized:
            raise SealError("seal is already published")
        try:
            _assert_contiguous_book(book)
            expected = expected_units(book)
            expected_months = sorted({str(row["scoring_month"]) for row in launch_month_mapping()})
            if sorted(self.seen_months) != expected_months:
                raise SealIntegrityError("seal is missing a scheduled monthly partition")
            membership_digest = _membership_digest(self.access)
            unit_inventory = []
            for month in expected_months:
                unit_path = self.out_dir / f"units/{month}.json"
                unit_bytes = unit_path.read_bytes()
                unit_inventory.append({"path": f"units/{month}.json", "sha256": _sha256_bytes(unit_bytes)})
            seal = {
                "seal_version": SEAL_VERSION,
                "contract_version": CONTRACT_VERSION,
                "config_digest": self.config_digest,
                "membership_digest": membership_digest,
                "schedule": _canonical_schedule(),
                "expected_units": list(expected),
                "state_history": _state_history_payload(book),
                "record_inventory": unit_inventory,
                "payload_inventory": self.payload_files,
                "assessment_authorized": False,
                "memory_bound": MEMORY_BOUND,
                "unmeasured_memory": UNMEASURED_MEMORY,
                "live_partition_peak": self.live_partition_peak,
            }
            seal["digest"] = digest_payload({key: value for key, value in seal.items() if key != "digest"})
            _write_json(self.out_dir / SEAL_FILENAME, seal)
            (self.out_dir / SIDECAR_FILENAME).write_text(seal["digest"] + "\n")
            self.finalized = True
            return seal
        except Exception:
            _clear_unusable_seal(self.out_dir)
            raise


def _declared_support(expected_units_payload: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str], bool]:
    supported: dict[tuple[int, str], bool] = {}
    seen: set[tuple[int, str]] = set()
    for item in expected_units_payload:
        recipe = str(item.get("recipe") or "")
        family = str(item.get("family") or "")
        specification = str(item.get("specification") or "")
        require_alias_identity(recipe=recipe, family=family, specification=specification)
        key = (int(item["launch"]), recipe)
        if key in seen:
            raise SealIntegrityError("expected units contain a duplicate")
        seen.add(key)
        supported[key] = bool(item.get("supported"))
    declared = {(launch, recipe) for launch in DECLARED_LAUNCHES for recipe in REPLAY_ALIASES}
    if seen != declared:
        raise SealIntegrityError("expected units do not match the declared schedule")
    return supported


def verify_and_release(
    *,
    out_dir: Path,
    access: M31Access,
    expected_config_digest: str,
    expected_seal_digest: str,
) -> VerifiedReplay:
    expected_config = _require_digest(expected_config_digest, "expected configuration digest")
    expected_seal = _require_digest(expected_seal_digest, "expected seal digest")
    recorded = _read_json(out_dir / SEAL_FILENAME, "replay seal")
    if recorded.get("seal_version") != SEAL_VERSION:
        raise SealIntegrityError("replay seal version mismatch")
    if recorded.get("assessment_authorized") is True:
        raise SealIntegrityError("seal boolean cannot authorize assessment")
    recorded_digest = digest_payload({key: value for key, value in recorded.items() if key != "digest"})
    if recorded.get("digest") != recorded_digest:
        raise SealIntegrityError("recorded seal digest does not match the seal body")
    if recorded_digest != expected_seal or recorded.get("digest") != expected_seal:
        raise SealIntegrityError("recomputed seal digest does not match the expected staging digest")
    config = _read_json(out_dir / CONFIG_FILENAME, "replay configuration")
    observed_config = digest_payload({key: value for key, value in config.items() if key != "content_digest"})
    if config.get("content_digest") != observed_config or observed_config != expected_config:
        raise SealIntegrityError("configuration digest does not match the independent pin")
    if recorded.get("config_digest") != expected_config:
        raise SealIntegrityError("sealed configuration digest mismatch")
    assert_config_scope(config)
    if recorded.get("schedule") != _canonical_schedule():
        raise SealIntegrityError("sealed schedule does not match the M1.3 calendar")
    membership = _membership_digest(access)
    if recorded.get("membership_digest") != membership:
        raise SealIntegrityError("sealed membership digest mismatch")
    supported = _declared_support(recorded.get("expected_units") or [])
    history = _assert_contiguous_history(recorded.get("state_history") or [])
    expected_months = sorted({str(row["scoring_month"]) for row in launch_month_mapping()})
    payload_inventory = list(recorded.get("payload_inventory") or [])
    record_inventory = list(recorded.get("record_inventory") or [])
    payload_paths = [item["path"] for item in payload_inventory]
    record_paths = [item["path"] for item in record_inventory]
    if payload_paths != [f"partitions/{month}.csv.gz" for month in expected_months]:
        raise SealIntegrityError("payload inventory is incomplete")
    if record_paths != [f"units/{month}.json" for month in expected_months]:
        raise SealIntegrityError("record inventory is incomplete")
    payload_pins = []
    record_pins = []
    for month, payload_item, record_item in zip(expected_months, payload_inventory, record_inventory, strict=True):
        payload_digest = _require_digest(payload_item.get("sha256"), "payload digest")
        record_digest = _require_digest(record_item.get("sha256"), "unit-record digest")
        payload_bytes = _read_pinned_bytes(out_dir / str(payload_item["path"]), payload_digest, "sealed payload")
        record_bytes = _read_pinned_bytes(out_dir / str(record_item["path"]), record_digest, "sealed unit record")
        rows = list(_iter_partition_bytes(payload_bytes))
        unit_payload = _read_json_bytes(record_bytes, "unit record")
        expected_keys = set(scoring_keys_for_month(access, month))
        expected_rows = _expected_row_keys(month=month, expected_keys=expected_keys, supported=supported)
        observed = _assert_row_coverage(rows, expected_rows)
        update_year = update_year_for_scoring_month(month)
        unit_index = {
            (int(item["launch"]), str(item["recipe"])): item for item in unit_payload.get("units") or []
        }
        for launch in _active_launches(month):
            for recipe in REPLAY_ALIASES:
                unit = unit_index.get((launch, recipe))
                if unit is None:
                    raise SealIntegrityError("unit record is missing a declared unit")
                require_alias_identity(
                    recipe=recipe,
                    family=str(unit.get("family") or ""),
                    specification=str(unit.get("specification") or ""),
                )
                if bool(unit.get("supported")) != supported[(launch, recipe)]:
                    raise SealIntegrityError("unit record support does not match the declared units")
                history_unit = history[(launch, recipe)]
                snapshot = next(
                    (entry for entry in history_unit.get("updates") or [] if int(entry["update_year"]) == update_year),
                    None,
                )
                if snapshot is None:
                    raise SealIntegrityError("supported unit is missing a scheduled annual transition")
                if not supported[(launch, recipe)]:
                    continue
                strategies = unit.get("strategies") or {}
                snapshot_strategies = snapshot.get("strategies") or {}
                for strategy in STRATEGIES:
                    pipeline = strategies.get(strategy) or {}
                    expected_pipeline = snapshot_strategies.get(strategy) or {}
                    if pipeline != expected_pipeline:
                        raise SealIntegrityError("unit record state does not match sealed history")
                    for loan_identifier, decision_month in expected_keys:
                        row = observed[
                            (
                                loan_identifier,
                                decision_month,
                                launch,
                                ALIAS_FAMILY[recipe],
                                ALIAS_SPECIFICATION[recipe],
                                recipe,
                                strategy,
                            )
                        ]
                        _assert_row_state(row, pipeline, update_year)
        extra_units = set(unit_index) - {(launch, recipe) for launch in _active_launches(month) for recipe in REPLAY_ALIASES}
        if extra_units:
            raise SealIntegrityError("unit record contains an unexpected group")
        _check_shared_fc(rows)
        payload_pins.append(InventoryPin(path=str(payload_item["path"]), sha256=payload_digest))
        record_pins.append(InventoryPin(path=str(record_item["path"]), sha256=record_digest))
        del rows
        del payload_bytes
        del record_bytes
    return VerifiedReplay(
        seal_digest=expected_seal,
        config_digest=expected_config,
        out_dir=out_dir,
        membership_digest=membership,
        n_payload_files=len(payload_pins),
        n_unit_records=len(record_pins),
        payload_pins=tuple(payload_pins),
        record_pins=tuple(record_pins),
    )


def consume_verified_partition(verified: VerifiedReplay, month: str) -> tuple[dict[str, Any], ...]:
    if not isinstance(verified, VerifiedReplay):
        raise SealIntegrityError("assessment requires a verified seal")
    month = reject_decision_month_before_read(month)
    match = next((item for item in verified.payload_pins if item.path == f"partitions/{month}.csv.gz"), None)
    if match is None:
        raise SealIntegrityError("verified inventory is missing the requested partition")
    data = _read_pinned_bytes(
        verified.out_dir / match.path,
        match.sha256,
        "verified payload",
    )
    return tuple(_iter_partition_bytes(data))


def assess_verified_unit(
    verified: VerifiedReplay,
    spy: AssessmentSpy,
    *,
    launch: int,
    scoring_month: str,
    family: str,
    specification: str,
    recipe: str,
    assessment_cutoff: str = OUTER_ASSESSMENT_CUTOFF,
) -> Any:
    if not isinstance(verified, VerifiedReplay):
        raise SealIntegrityError("assessment requires a verified seal")
    require_alias_identity(recipe=recipe, family=family, specification=specification)
    month = reject_decision_month_before_read(scoring_month)
    if launch not in _active_launches(month):
        raise SealIntegrityError("assessment launch is not active in the requested month")
    if not is_mature_at(month, assessment_cutoff):
        raise SealIntegrityError("requested assessment cohort is immature at the cutoff")
    rows = consume_verified_partition(verified, month)
    selected = [
        row
        for row in rows
        if int(row["launch"]) == launch
        and row["family"] == family
        and row["specification"] == specification
        and row["recipe"] == recipe
    ]
    if not selected:
        raise SealIntegrityError("verified predictions are missing the requested unit")
    if any(
        row["family"] != family or row["specification"] != specification or row["recipe"] != recipe
        for row in selected
    ):
        raise SealIntegrityError("assessment rows do not match the requested specification")
    if {row["specification"] for row in selected} != {specification}:
        raise SealIntegrityError("M1.3 assessment received mixed specifications")
    predictions = tuple(
        {
            "loan_identifier": row["loan_identifier"],
            "decision_month": row["decision_month"],
            "launch": row["launch"],
            "scoring_month": row["decision_month"],
            "family": row["family"],
            "strategy": row["strategy"],
            "predicted_probability": row["predicted_probability"],
        }
        for row in selected
    )
    request = AssessmentRequest(
        launch=launch,
        scoring_month=month,
        family=family,
        strategies=STRATEGIES,
        assessment_cutoff=assessment_cutoff,
        predictions=predictions,
    )
    try:
        return spy.later_assessment(request)
    except TemporalAccessError as exc:
        raise SealIntegrityError(str(exc)) from exc


def authorize_assessment_join(verified: VerifiedReplay, join: Callable[[VerifiedReplay], Any]) -> Any:
    if not isinstance(verified, VerifiedReplay):
        raise SealIntegrityError("assessment join requires a verified seal inventory")
    return join(verified)
