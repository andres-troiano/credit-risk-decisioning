"""Synthetic M3.1 seal, coverage and delayed-assessment tests."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_access import TemporalReader
from credit_risk.temporal_robustness.m31_access import M31Access
from credit_risk.temporal_robustness.m31_replay import (
    apply_successful_synthetic_update,
    iter_monthly_prediction_partitions,
    launch_declared_units,
    stage_synthetic_replay,
    synthetic_calibration_pairs,
)
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_seal import (
    AssessmentSpy,
    SealError,
    SealIntegrityError,
    assess_verified_unit,
    verify_and_release,
)
from credit_risk.core.inventory import sha256_file
from credit_risk.temporal_robustness.m31_state import (
    ReplayBook,
    StateError,
    calibration_window_from_pairs,
    failed_mapping_proposal,
    recipe_key,
    successful_base_proposal,
    successful_mapping_proposal,
)
from m31_fixtures import replay_fixture


CONFIG = {"run_id": "synthetic-m31", "purpose": "m3.1-contract"}


class GuardedPartitions:
    def __init__(self, inner):
        self.inner = inner
        self.consumed = 0
        self.listed = False

    def __iter__(self):
        for item in self.inner:
            self.consumed += 1
            yield item

    def __len__(self):
        self.listed = True
        raise AssertionError("replay-wide partition list is forbidden")


def _staged(tmp_path: Path, *, unsupported=None):
    reader = TemporalReader(replay_fixture())
    access = M31Access(reader)
    book = launch_declared_units(ReplayBook(), unsupported=unsupported)
    out_dir = tmp_path / "replay"
    partitions = GuardedPartitions(iter_monthly_prediction_partitions(access, book))
    seal = stage_synthetic_replay(
        out_dir=out_dir,
        reader=reader,
        book=book,
        config=CONFIG,
        partitions=partitions,
    )
    return reader, access, book, out_dir, seal, partitions


def test_successful_round_trip_includes_enu_and_lazy_partitions(tmp_path: Path) -> None:
    reader, access, book, out_dir, seal, partitions = _staged(tmp_path)
    assert partitions.consumed == 129
    assert partitions.listed is False
    assert seal["assessment_authorized"] is False
    assert seal["live_partition_peak"] == 1
    verified = verify_and_release(
        out_dir=out_dir,
        access=access,
        expected_config_digest=seal["config_digest"],
        expected_seal_digest=seal["digest"],
    )
    spy = AssessmentSpy(reader)
    batch = assess_verified_unit(
        verified,
        spy,
        launch=2016,
        scoring_month="2016-01",
        family="logistic",
        specification="spline",
        recipe="RCS-01",
        assessment_cutoff="2020-12",
    )
    assert spy.calls == 1
    states = {row["outcome_state"] for row in batch.outcomes}
    assert states == {"E", "N", "U"}
    unresolved = [row for row in batch.outcomes if row["outcome_state"] == "U"]
    assert unresolved and unresolved[0]["binary_label"] is None
    assert all("binary_label" not in row for row in batch.predictions)


def test_invalid_seal_never_calls_assessment(tmp_path: Path) -> None:
    reader, access, _book, out_dir, seal, _partitions = _staged(tmp_path)
    spy = AssessmentSpy(reader)

    def _reject(**kwargs):
        with pytest.raises((SealError, SealIntegrityError)):
            verify_and_release(out_dir=out_dir, access=access, **kwargs)
        assert spy.calls == 0

    _reject(expected_config_digest=seal["config_digest"], expected_seal_digest="")
    last = out_dir / "partitions" / "2018-09.csv.gz"
    original = last.read_bytes()
    last.write_bytes(original + b"\x00")
    _reject(expected_config_digest=seal["config_digest"], expected_seal_digest=seal["digest"])
    last.write_bytes(original)
    unit = out_dir / "units" / "2018-09.json"
    payload = json.loads(unit.read_text())
    payload["units"][0]["n_rows"] = 999
    unit.write_text(json.dumps(payload) + "\n")
    _reject(expected_config_digest=seal["config_digest"], expected_seal_digest=seal["digest"])


def test_tampered_payload_count_and_forged_digest(tmp_path: Path) -> None:
    reader, access, book, out_dir, seal, _partitions = _staged(tmp_path)
    path = out_dir / "partitions" / "2016-01.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    header, rows = lines[0], lines[1:]
    changed = rows[0].replace(",0.0,", ",0.1,", 1) if ",0.0," in rows[0] else rows[0][:-1] + "1"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("\n".join([header, changed, *rows[1:]]) + "\n")
    with pytest.raises(SealIntegrityError):
        verify_and_release(
            out_dir=out_dir,
            access=access,
            expected_config_digest=seal["config_digest"],
            expected_seal_digest=seal["digest"],
        )
    recorded = json.loads((out_dir / "replay_seal.json").read_text())
    recorded["digest"] = "ab" * 32
    (out_dir / "replay_seal.json").write_text(json.dumps(recorded) + "\n")
    with pytest.raises(SealIntegrityError, match="seal"):
        verify_and_release(
            out_dir=out_dir,
            access=access,
            expected_config_digest=seal["config_digest"],
            expected_seal_digest=seal["digest"],
        )


def test_missing_duplicate_extra_and_wrong_strategy_keys_fail_before_seal(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    access = M31Access(reader)
    book = launch_declared_units(ReplayBook())
    partitions = list(iter_monthly_prediction_partitions(access, book))

    def _stage(mutator, name: str):
        cloned = [{"decision_month": item["decision_month"], "rows": [dict(row) for row in item["rows"]]} for item in partitions]
        mutator(cloned)
        with pytest.raises(SealIntegrityError):
            stage_synthetic_replay(
                out_dir=tmp_path / name,
                reader=reader,
                book=book,
                config=CONFIG,
                partitions=cloned,
            )

    def drop_row(items):
        items[0]["rows"] = items[0]["rows"][1:]

    def duplicate_row(items):
        items[0]["rows"].append(dict(items[0]["rows"][0]))

    def extra_row(items):
        extra = dict(items[0]["rows"][0])
        extra["loan_identifier"] = "EXTRA"
        items[0]["rows"].append(extra)

    def wrong_strategy(items):
        items[0]["rows"][0]["strategy"] = "Z"

    _stage(drop_row, "missing")
    _stage(duplicate_row, "duplicate")
    _stage(extra_row, "extra")
    _stage(wrong_strategy, "wrong-strategy")


def test_unsupported_unit_is_declared_and_immature_or_missing_outcomes_fail(tmp_path: Path) -> None:
    reader, access, book, out_dir, seal, _partitions = _staged(
        tmp_path, unsupported={(2016, "LGB-04"): "unsupported_launch"}
    )
    unit = json.loads((out_dir / "units" / "2016-01.json").read_text())
    declared = [item for item in unit["units"] if item["recipe"] == "LGB-04" and item["launch"] == 2016]
    assert declared and declared[0]["supported"] is False
    verified = verify_and_release(
        out_dir=out_dir,
        access=access,
        expected_config_digest=seal["config_digest"],
        expected_seal_digest=seal["digest"],
    )
    spy = AssessmentSpy(reader)
    with pytest.raises(SealIntegrityError, match="immature"):
        assess_verified_unit(
            verified,
            spy,
            launch=2016,
            scoring_month="2018-09",
            family="logistic",
            specification="spline",
            recipe="RCS-01",
            assessment_cutoff="2020-11",
        )
    assert spy.calls == 0
    broken = TemporalReader(replay_fixture())
    broken._verified_outcomes.pop("E16")
    spy_missing = AssessmentSpy(broken)
    with pytest.raises(SealIntegrityError, match="missing an outcome"):
        assess_verified_unit(
            verified,
            spy_missing,
            launch=2016,
            scoring_month="2016-01",
            family="logistic",
            specification="spline",
            recipe="RCS-01",
        )
    assert spy_missing.calls == 1


def _clone_partitions(access, book):
    return [
        {"decision_month": item["decision_month"], "rows": [dict(row) for row in item["rows"]]}
        for item in iter_monthly_prediction_partitions(access, book)
    ]


def test_relabeled_logistic_specifications_are_rejected_before_seal(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    access = M31Access(reader)
    book = launch_declared_units(ReplayBook())
    partitions = _clone_partitions(access, book)
    for partition in partitions:
        for row in partition["rows"]:
            if row["recipe"] == "RCS-01":
                row["specification"] = "linear"
            elif row["recipe"] == "LIN-01":
                row["specification"] = "spline"
    out_dir = tmp_path / "relabeled"
    with pytest.raises(SealIntegrityError):
        stage_synthetic_replay(
            out_dir=out_dir,
            reader=reader,
            book=book,
            config=CONFIG,
            partitions=partitions,
        )
    assert not (out_dir / "replay_seal.json").exists()


def test_wrong_family_is_rejected_before_seal(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    access = M31Access(reader)
    book = launch_declared_units(ReplayBook())
    partitions = _clone_partitions(access, book)
    for row in partitions[0]["rows"]:
        if row["recipe"] == "RCS-01":
            row["family"] = "scorecard"
    with pytest.raises(SealIntegrityError):
        stage_synthetic_replay(
            out_dir=tmp_path / "wrong-family",
            reader=reader,
            book=book,
            config=CONFIG,
            partitions=partitions,
        )


def test_inconsistent_assessment_request_never_calls_m13(tmp_path: Path) -> None:
    reader, access, _book, out_dir, seal, _partitions = _staged(tmp_path)
    verified = verify_and_release(
        out_dir=out_dir,
        access=access,
        expected_config_digest=seal["config_digest"],
        expected_seal_digest=seal["digest"],
    )
    spy = AssessmentSpy(reader)
    with pytest.raises(SealIntegrityError):
        assess_verified_unit(
            verified,
            spy,
            launch=2016,
            scoring_month="2016-01",
            family="logistic",
            specification="linear",
            recipe="RCS-01",
        )
    assert spy.calls == 0


def test_replacement_after_verification_is_rejected_without_reverify(tmp_path: Path) -> None:
    reader, access, _book, out_dir, seal, _partitions = _staged(tmp_path)
    retained_config = seal["config_digest"]
    retained_seal = seal["digest"]
    verified = verify_and_release(
        out_dir=out_dir,
        access=access,
        expected_config_digest=retained_config,
        expected_seal_digest=retained_seal,
    )
    path = out_dir / "partitions" / "2016-01.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    header = lines[0].split(",")
    body = [line.split(",") for line in lines[1:]]
    index = header.index("predicted_probability")
    original = float(body[0][index])
    body[0][index] = repr(min(0.9, max(0.1, original + 0.01)))
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write(",".join(header) + "\n")
        for row in body:
            handle.write(",".join(row) + "\n")
    recorded = json.loads((out_dir / "replay_seal.json").read_text())
    new_hash = sha256_file(path)
    for item in recorded["payload_inventory"]:
        if item["path"] == "partitions/2016-01.csv.gz":
            item["sha256"] = new_hash
    recorded["digest"] = digest_payload({key: value for key, value in recorded.items() if key != "digest"})
    (out_dir / "replay_seal.json").write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n")
    spy = AssessmentSpy(reader)
    with pytest.raises(SealIntegrityError):
        assess_verified_unit(
            verified,
            spy,
            launch=2016,
            scoring_month="2016-01",
            family="logistic",
            specification="spline",
            recipe="RCS-01",
        )
    assert spy.calls == 0
    restored = tmp_path / "unchanged"
    reader2, access2, _book2, out_dir2, seal2, _ = _staged(restored)
    verified2 = verify_and_release(
        out_dir=out_dir2,
        access=access2,
        expected_config_digest=seal2["config_digest"],
        expected_seal_digest=seal2["digest"],
    )
    spy2 = AssessmentSpy(reader2)
    batch = assess_verified_unit(
        verified2,
        spy2,
        launch=2016,
        scoring_month="2016-01",
        family="logistic",
        specification="spline",
        recipe="RCS-01",
    )
    assert spy2.calls == 1
    assert {row["outcome_state"] for row in batch.outcomes} == {"E", "N", "U"}


def _reseal_with_test_digests(out_dir: Path) -> str:
    recorded = json.loads((out_dir / "replay_seal.json").read_text())
    for item in recorded["payload_inventory"]:
        item["sha256"] = sha256_file(out_dir / item["path"])
    for item in recorded["record_inventory"]:
        item["sha256"] = sha256_file(out_dir / item["path"])
    recorded["digest"] = digest_payload({key: value for key, value in recorded.items() if key != "digest"})
    (out_dir / "replay_seal.json").write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n")
    return recorded["digest"]


def test_inserted_2016_rows_in_january_2010_fail_during_staging(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    access = M31Access(reader)
    book = launch_declared_units(ReplayBook())
    partitions = _clone_partitions(access, book)
    january = next(item for item in partitions if item["decision_month"] == "2010-01")
    extras = [dict(row) for row in january["rows"] if row["launch"] == 2010 and row["recipe"] == "RCS-01"]
    for row in extras:
        row["launch"] = 2016
        january["rows"].append(row)
    out_dir = tmp_path / "inactive-launch"
    with pytest.raises(SealIntegrityError, match="unexpected group"):
        stage_synthetic_replay(
            out_dir=out_dir,
            reader=reader,
            book=book,
            config=CONFIG,
            partitions=partitions,
        )
    assert not (out_dir / "replay_seal.json").exists()


def test_conflicting_config_scope_is_rejected(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    book = launch_declared_units(ReplayBook())
    config = dict(CONFIG)
    config["launches"] = [2008]
    with pytest.raises(SealIntegrityError, match="configuration replay scope"):
        stage_synthetic_replay(
            out_dir=tmp_path / "scope",
            reader=reader,
            book=book,
            config=config,
        )


def test_launch_only_history_cannot_seal_a_complete_replay(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    book = launch_declared_units(ReplayBook(), complete_history=False)
    with pytest.raises((SealIntegrityError, StateError), match="missing a scheduled annual transition|no snapshot"):
        stage_synthetic_replay(
            out_dir=tmp_path / "launch-only",
            reader=reader,
            book=book,
            config=CONFIG,
        )


def test_control_month_r_mutation_and_later_fc_requirement(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    access = M31Access(reader)
    book = launch_declared_units(ReplayBook())
    partitions = _clone_partitions(access, book)

    june = next(item for item in partitions if item["decision_month"] == "2010-06")
    for row in june["rows"]:
        if row["launch"] == 2010 and row["recipe"] == "RCS-01" and row["strategy"] == "R":
            row["raw_margin"] = float(row["raw_margin"]) + 0.25
    with pytest.raises(SealIntegrityError, match="control-month"):
        stage_synthetic_replay(
            out_dir=tmp_path / "control-r",
            reader=reader,
            book=book,
            config=CONFIG,
            partitions=partitions,
        )

    partitions = _clone_partitions(access, book)
    later = next(item for item in partitions if item["decision_month"] == "2011-01")
    for row in later["rows"]:
        if row["launch"] == 2010 and row["recipe"] == "RCS-01" and row["strategy"] == "C":
            row["raw_margin"] = float(row["raw_margin"]) + 0.25
    with pytest.raises(SealIntegrityError, match="F and C raw margins"):
        stage_synthetic_replay(
            out_dir=tmp_path / "later-c",
            reader=reader,
            book=book,
            config=CONFIG,
            partitions=partitions,
        )


def test_january_2010_overlap_keeps_control_and_maintenance_distinct(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    access = M31Access(reader)
    book = launch_declared_units(ReplayBook(), complete_history=False)
    for launch in (2008, 2010, 2013, 2016):
        for recipe in ("RCS-01", "LIN-01", "WOE-01", "LGB-04"):
            if launch == 2008:
                apply_successful_synthetic_update(book, launch=2008, recipe=recipe, update_year=2009)
                key = recipe_key(2008, recipe)
                state = book.unit(key)
                pairs = synthetic_calibration_pairs(2010)
                window = calibration_window_from_pairs(2010, pairs)
                r_base = successful_base_proposal(key=key, update_year=2010)
                book.apply_update(
                    launch=2008,
                    recipe=recipe,
                    update_year=2010,
                    calibration_pairs=pairs,
                    c_proposal=failed_mapping_proposal(
                        base_ref=state.frozen.base_ref, window=window, reason="one_class"
                    ),
                    r_base=r_base,
                    r_proposal=successful_mapping_proposal(
                        base_ref=r_base.base_ref, window=window, intercept=0.4, slope=1.2, role="R"
                    ),
                )
                for year in (2011, 2012):
                    apply_successful_synthetic_update(book, launch=2008, recipe=recipe, update_year=year)
            else:
                for year in range(launch + 1, {2010: 2015, 2013: 2018, 2016: 2019}[launch]):
                    apply_successful_synthetic_update(book, launch=launch, recipe=recipe, update_year=year)
    out_dir = tmp_path / "overlap"
    seal = stage_synthetic_replay(out_dir=out_dir, reader=reader, book=book, config=CONFIG)
    rows = []
    path = out_dir / "partitions" / "2010-01.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        import csv

        rows = list(csv.DictReader(handle))
    older = [row for row in rows if row["launch"] == "2008" and row["recipe"] == "RCS-01"]
    newer = [row for row in rows if row["launch"] == "2010" and row["recipe"] == "RCS-01"]
    older_f = next(row for row in older if row["strategy"] == "F")
    older_c = next(row for row in older if row["strategy"] == "C")
    newer_f = next(row for row in newer if row["strategy"] == "F")
    newer_r = next(row for row in newer if row["strategy"] == "R")
    assert older_f["raw_margin"] == older_c["raw_margin"]
    assert older_c["effective_mapping_update"] == "2009"
    assert older_f["scheduled_update"] == "2010"
    assert newer_f["raw_margin"] == newer_r["raw_margin"]
    assert newer_f["mapping_ref"] == newer_r["mapping_ref"]
    verified = verify_and_release(
        out_dir=out_dir,
        access=access,
        expected_config_digest=seal["config_digest"],
        expected_seal_digest=seal["digest"],
    )
    assert verified.seal_digest == seal["digest"]


def test_stale_scheduled_update_is_rejected(tmp_path: Path) -> None:
    reader = TemporalReader(replay_fixture())
    access = M31Access(reader)
    book = launch_declared_units(ReplayBook())
    partitions = _clone_partitions(access, book)
    january = next(item for item in partitions if item["decision_month"] == "2010-01")
    for row in january["rows"]:
        row["scheduled_update"] = 2008
    with pytest.raises(SealIntegrityError, match="scheduled update"):
        stage_synthetic_replay(
            out_dir=tmp_path / "stale",
            reader=reader,
            book=book,
            config=CONFIG,
            partitions=partitions,
        )


def test_verifier_rejects_relabeled_specs_even_with_consistent_test_digests(tmp_path: Path) -> None:
    reader, access, _book, out_dir, seal, _partitions = _staged(tmp_path)
    path = out_dir / "partitions" / "2016-01.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    header = lines[0].split(",")
    spec_index = header.index("specification")
    recipe_index = header.index("recipe")
    rewritten = [lines[0]]
    for line in lines[1:]:
        cols = line.split(",")
        if cols[recipe_index] == "RCS-01":
            cols[spec_index] = "linear"
        elif cols[recipe_index] == "LIN-01":
            cols[spec_index] = "spline"
        rewritten.append(",".join(cols))
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(rewritten) + "\n")
    forged = _reseal_with_test_digests(out_dir)
    with pytest.raises(SealIntegrityError, match="specification"):
        verify_and_release(
            out_dir=out_dir,
            access=access,
            expected_config_digest=seal["config_digest"],
            expected_seal_digest=forged,
        )
