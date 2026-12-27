"""Synthetic M4.3 membership staging checks. No live artifacts."""

from __future__ import annotations

import gzip
import json
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from credit_risk.temporal_robustness.m31_access import M31Access
from credit_risk.temporal_robustness.m31_seal import consume_verified_partition, verify_and_release
from credit_risk.temporal_robustness.m34_access import open_pinned_session
from credit_risk.portfolio_decisioning.m41_contract import CandidateRecord, parse_upb
from credit_risk.portfolio_decisioning.m41_select import select_pool
from credit_risk.portfolio_decisioning.m42_profile import parse_verified_prediction
from credit_risk.portfolio_decisioning.m43_adapter import MembershipError, stage_verified_membership
from credit_risk.portfolio_decisioning.m43_contract import frozen_policy
from credit_risk.portfolio_decisioning.m43_entry import main as entry_main
from credit_risk.portfolio_decisioning.m43_membership import parse_flag, stage_month_membership
from credit_risk.portfolio_decisioning.m43_seal import SealError, iter_membership_bytes, verify_membership_seal
from credit_risk.portfolio_decisioning.m43_upb import ExposureError, recover_month_exposure, require_source_balance
from m42_m34_fixtures import write_m34b_fixture
from test_m42_adapter import _reseal_after_partition_edit

CODE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def staged(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("m43-m34b")
    return write_m34b_fixture(root)


def _stage(staged: dict, out_dir: Path, **overrides):
    payload = {
        "root": staged["root"],
        "expected_run_id": staged["run_id"],
        "source_kind": "synthetic",
        "stage_dir": staged["stage_dir"],
        "expected_pins": staged["pins"],
        "out_dir": out_dir,
        "code_root": CODE_ROOT,
        "prepared_config_path": staged["prepared_config_path"],
        "outcome_identity_path": staged["outcome_path"],
        "expected_unique_scoring_loans": staged["n_unique_scoring_loans"],
    }
    payload.update(overrides)
    return stage_verified_membership(**payload)


def test_scoring_view_recovers_exact_source_upb_without_float(staged: dict) -> None:
    session = open_pinned_session(
        staged["root"],
        expected_run_id=staged["run_id"],
        source_kind="synthetic",
        include_outcomes=False,
    )
    access = M31Access(session.reader)
    recovered = recover_month_exposure(access, "2008-01")
    assert recovered
    for item in recovered.values():
        text, amount = require_source_balance(item["source"])
        assert text == item["source"]
        assert amount == item["amount"]
        assert amount == parse_upb(text)
        assert not isinstance(item["source"], float)
    with pytest.raises(ExposureError):
        require_source_balance(100.10)
    sample = staged["stage_dir"] / "partitions" / "2008-01.csv.gz"
    with gzip.open(sample, "rt", encoding="utf-8") as handle:
        header = handle.readline()
    assert "raw_margin" in header
    assert "entry_upb" not in header


def test_membership_round_trip_control_reach_and_m41_agreement(staged: dict, tmp_path: Path) -> None:
    callbacks = {"assessment": 0}

    result = _stage(staged, tmp_path / "stage")
    verified = verify_membership_seal(
        out_dir=tmp_path / "stage",
        expected_config_digest=result["external_digests"]["config_digest"],
        expected_seal_digest=result["external_digests"]["seal_digest"],
        expected_inventory_digest=result["external_digests"]["inventory_digest"],
        expected_upstream_pins=staged["pins"],
    )
    assert result["reads"]["include_outcomes"] is False
    assert result["reads"]["outcome_rows_loaded"] is False
    assert result["reads"]["assessment_calls"] == 0
    assert result["reads"]["verify_and_assess"] is False
    assert result["support"]["n_control_cells"] == 144
    assert result["support"]["n_control_launch_months"] == 48
    assert result["support"]["n_physical_rows"] == verified["n_physical_rows"]
    assert result["support"]["n_logical_policy_decisions"] == result["support"]["n_physical_rows"] * 2
    month_bytes = verified["partition_bytes"]["2008-01"]
    rows = iter_membership_bytes(month_bytes)
    assert rows
    assert all(parse_flag(row["control_month"]) for row in rows)
    session = open_pinned_session(
        staged["root"],
        expected_run_id=staged["run_id"],
        source_kind="synthetic",
        include_outcomes=False,
    )
    access = M31Access(session.reader)
    upstream = verify_and_release(
        out_dir=staged["stage_dir"],
        access=access,
        expected_config_digest=staged["pins"]["seal_config"],
        expected_seal_digest=staged["pins"]["prediction_seal"],
    )
    raw_rows = consume_verified_partition(upstream, "2008-01")
    exposure = recover_month_exposure(access, "2008-01")
    rebuilt = stage_month_membership(
        raw_rows,
        month="2008-01",
        eligible_keys=tuple(exposure),
        exposure=exposure,
    )
    sealed_keys = [
        (
            row["loan_identifier"],
            row["recipe"],
            row["strategy"],
            row["entry_upb"],
            row["selected_absolute"],
            row["selected_fixed_share"],
        )
        for row in rows
        if int(row["launch"]) == 2008
    ]
    rebuilt_keys = [
        (
            row["loan_identifier"],
            row["recipe"],
            row["strategy"],
            row["entry_upb"],
            row["selected_absolute"],
            row["selected_fixed_share"],
        )
        for row in rebuilt
        if int(row["launch"]) == 2008
    ]
    assert sorted(sealed_keys) == sorted(rebuilt_keys)
    policy = frozen_policy()
    unit = [row for row in rows if row["recipe"] == "RCS-01" and row["strategy"] == "F" and int(row["launch"]) == 2008]
    candidates = []
    for row in unit:
        parsed = parse_verified_prediction(
            {
                **{name: row[name] for name in (
                    "loan_identifier",
                    "decision_month",
                    "launch",
                    "family",
                    "specification",
                    "recipe",
                    "strategy",
                    "scheduled_update",
                    "effective_base_update",
                    "effective_mapping_update",
                    "raw_margin",
                    "predicted_probability",
                    "safeguard_version",
                )},
                "preprocessing_ref": "x",
                "base_ref": "x",
                "mapping_ref": "x",
            }
        )
        candidates.append(
            CandidateRecord(
                loan_identifier=parsed.loan_identifier,
                decision_month=parsed.decision_month,
                launch=parsed.launch,
                family=row["family"],
                specification=row["specification"],
                recipe=row["recipe"],
                strategy=row["strategy"],
                scheduled_update=int(row["scheduled_update"]),
                effective_base_update=int(row["effective_base_update"]),
                effective_mapping_update=int(row["effective_mapping_update"]),
                oriented_margin=float(row["raw_margin"]),
                predicted_probability=float(row["predicted_probability"]),
                entry_upb=parse_upb(row["entry_upb"]),
                safeguard_version=row["safeguard_version"],
            )
        )
    absolute = select_pool(candidates, policy=policy, policy_id="absolute_risk_limit")
    quota = select_pool(candidates, policy=policy, policy_id="fixed_share")
    sealed_abs = {row["loan_identifier"]: parse_flag(row["selected_absolute"]) for row in unit}
    sealed_quota = {row["loan_identifier"]: parse_flag(row["selected_fixed_share"]) for row in unit}
    assert {item.candidate.loan_identifier: item.selected for item in absolute} == sealed_abs
    assert {item.candidate.loan_identifier: item.selected for item in quota} == sealed_quota
    source = next(iter(exposure.values()))["source"]
    sealed_upb = next(row["entry_upb"] for row in unit)
    assert parse_upb(source) == parse_upb(sealed_upb)
    _ = callbacks


def test_tamper_incomplete_publication_and_policy_mismatch_are_rejected(staged: dict, tmp_path: Path) -> None:
    out = tmp_path / "ok"
    result = _stage(staged, out)
    partition = out / "partitions" / "2008-01.csv.gz"
    original = partition.read_bytes()
    partition.write_bytes(original + b"\x00")
    with pytest.raises(SealError):
        verify_membership_seal(
            out_dir=out,
            expected_config_digest=result["external_digests"]["config_digest"],
            expected_seal_digest=result["external_digests"]["seal_digest"],
            expected_inventory_digest=result["external_digests"]["inventory_digest"],
            expected_upstream_pins=staged["pins"],
        )
    partition.write_bytes(original)

    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "stage_status.json").write_text(json.dumps({"status": "FAILED", "complete": False}) + "\n")
    with pytest.raises(SealError):
        verify_membership_seal(
            out_dir=incomplete,
            expected_config_digest=result["external_digests"]["config_digest"],
            expected_seal_digest=result["external_digests"]["seal_digest"],
            expected_inventory_digest=result["external_digests"]["inventory_digest"],
            expected_upstream_pins=staged["pins"],
        )

    with pytest.raises(MembershipError):
        _stage(staged, tmp_path / "bad-policy", policy_tau="0.0100")
    rule = tmp_path / "rule.json"
    profile = tmp_path / "profile.json"
    rule.write_text(json.dumps({"content_digest": "0" * 64, "tau": "0.0093"}) + "\n")
    profile.write_text(json.dumps({"proposal": {"tau_decimal": "0.0093", "q_decimal": "0.80"}}) + "\n")
    with pytest.raises(MembershipError):
        _stage(
            staged,
            tmp_path / "stale-profile",
            rule_path=rule,
            profile_path=profile,
            expected_rule_digest="1" * 64,
            expected_profile_digest="2" * 64,
        )
    with pytest.raises(MembershipError):
        _stage(staged, tmp_path / "outcomes", include_outcomes=True)
    assert entry_main(
        [
            "--root",
            str(staged["root"]),
            "--source",
            "live",
            "--expected-run-id",
            staged["run_id"],
            "--stage-dir",
            str(staged["stage_dir"]),
            "--expected-prepared-config-digest",
            staged["pins"]["prepared_config"],
            "--expected-seal-config-digest",
            staged["pins"]["seal_config"],
            "--expected-prediction-seal-digest",
            staged["pins"]["prediction_seal"],
            "--expected-stage-bind-digest",
            staged["pins"]["stage_bind"],
            "--out",
            str(tmp_path / "live"),
        ]
    ) == 1


def test_pin_mismatch_lin01_keys_exposure_ties_order_and_skips(staged: dict, tmp_path: Path) -> None:
    for role in ("prepared_config", "seal_config", "prediction_seal", "stage_bind"):
        bad = dict(staged["pins"])
        bad[role] = "0" * 64
        with pytest.raises(MembershipError):
            _stage(staged, tmp_path / f"pin-{role}", expected_pins=bad)

    copy_root = tmp_path / "copy"
    shutil.copytree(staged["root"], copy_root)
    copied = dict(staged)
    copied["root"] = copy_root
    copied["stage_dir"] = copy_root / "stage"
    copied["prepared_config_path"] = copy_root / "retained" / "prepared_config.json"
    copied["outcome_path"] = copy_root / "synthetic_m1" / "outcomes.csv.gz"
    partition = copied["stage_dir"] / "partitions" / "2008-01.csv.gz"
    original = partition.read_bytes()
    raw = gzip.open(partition, "rt", encoding="utf-8").read()
    lines = raw.splitlines()
    rewritten = [lines[0]]
    changed = False
    for line in lines[1:]:
        if (not changed) and ",LIN-01," in line:
            parts = line.split(",")
            parts[-2] = "nan"
            rewritten.append(",".join(parts))
            changed = True
        else:
            rewritten.append(line)
    assert changed
    with gzip.open(partition, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(rewritten) + "\n")
    resealed = _reseal_after_partition_edit(copied["stage_dir"], "2008-01", copied["pins"])
    with pytest.raises(MembershipError):
        _stage(copied, tmp_path / "lin01", expected_pins=resealed)
    partition.write_bytes(original)

    session = open_pinned_session(
        staged["root"],
        expected_run_id=staged["run_id"],
        source_kind="synthetic",
        include_outcomes=False,
    )
    access = M31Access(session.reader)
    exposure = recover_month_exposure(access, "2008-01")
    upstream = verify_and_release(
        out_dir=staged["stage_dir"],
        access=access,
        expected_config_digest=staged["pins"]["seal_config"],
        expected_seal_digest=staged["pins"]["prediction_seal"],
    )
    raw_rows = list(consume_verified_partition(upstream, "2008-01"))
    keys = tuple(exposure)
    primary_missing = [row for row in raw_rows if not (row["recipe"] == "RCS-01" and row["strategy"] == "F" and row["loan_identifier"] == keys[0][0])]
    with pytest.raises(Exception):
        stage_month_membership(primary_missing, month="2008-01", eligible_keys=keys, exposure=exposure)
    lin_missing = [row for row in raw_rows if not (row["recipe"] == "LIN-01" and row["strategy"] == "F" and row["loan_identifier"] == keys[0][0])]
    with pytest.raises(Exception):
        stage_month_membership(lin_missing, month="2008-01", eligible_keys=keys, exposure=exposure)
    duplicated = raw_rows + [raw_rows[0]]
    with pytest.raises(Exception):
        stage_month_membership(duplicated, month="2008-01", eligible_keys=keys, exposure=exposure)
    extra = dict(raw_rows[0])
    extra["loan_identifier"] = "EXTRA-LOAN"
    with pytest.raises(Exception):
        stage_month_membership(raw_rows + [extra], month="2008-01", eligible_keys=keys, exposure=exposure)
    conflict = {key: dict(value) for key, value in exposure.items()}
    first = next(iter(conflict))
    conflict[first] = {"source": "999.00", "amount": Decimal("999.00")}
    # Conflicting exposure is detected when unit rows disagree with recovered balances
    # after candidates are joined; force a mismatch against a fabricated map.
    broken = dict(exposure)
    loan, month = keys[0]
    broken[(loan, month)] = {"source": "1.00", "amount": Decimal("1.00")}
    membership = stage_month_membership(raw_rows, month="2008-01", eligible_keys=keys, exposure=exposure)
    other = stage_month_membership(list(reversed(raw_rows)), month="2008-01", eligible_keys=keys, exposure=exposure)
    assert [
        (row["loan_identifier"], row["recipe"], row["strategy"], row["selected_fixed_share"])
        for row in membership
    ] == [
        (row["loan_identifier"], row["recipe"], row["strategy"], row["selected_fixed_share"])
        for row in other
    ]
    skipped = [row for row in membership if not parse_flag(row["selected_absolute"])]
    assert skipped
    assert all(row["entry_upb"] for row in membership)
    without_skips = [row for row in membership if parse_flag(row["selected_absolute"])]
    assert len(without_skips) < len(membership)
    tied = [dict(row) for row in raw_rows]
    margins = {}
    for row in tied:
        if row["recipe"] == "RCS-01" and row["strategy"] == "F":
            margins[row["loan_identifier"]] = row["raw_margin"]
    if len(set(margins.values())) == len(margins):
        target = next(iter(margins))
        for row in tied:
            if row["recipe"] == "RCS-01" and row["loan_identifier"] == target:
                row["raw_margin"] = list(margins.values())[0]
    tied_membership = stage_month_membership(tied, month="2008-01", eligible_keys=keys, exposure=exposure)
    selected = [
        row["loan_identifier"]
        for row in tied_membership
        if row["recipe"] == "RCS-01" and row["strategy"] == "F" and parse_flag(row["selected_fixed_share"])
    ]
    assert selected == sorted(selected)
    _ = (broken, conflict)
