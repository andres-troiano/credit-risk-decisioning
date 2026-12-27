"""Synthetic M4.4 gated evaluation, compact membership and integrity checks."""

from __future__ import annotations

import json
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from credit_risk.analytical_dataset.m13_access import AssessmentRequest
from credit_risk.temporal_robustness.m31_contract import STRATEGIES
from credit_risk.temporal_robustness.m31_access import M31Access, scoring_keys_for_month
from credit_risk.temporal_robustness.m34_access import open_pinned_session
from credit_risk.portfolio_decisioning.m44_eval import _calendar_months
from credit_risk.portfolio_decisioning.m41_contract import DecisionRecord, parse_upb
from credit_risk.portfolio_decisioning.m41_metrics import accumulate_month, bind_outcomes, finalize_pair, pool_pair_months
from credit_risk.portfolio_decisioning.m41_select import select_pool
from credit_risk.portfolio_decisioning.m43_adapter import stage_verified_membership
from credit_risk.portfolio_decisioning.m43_seal import membership_bytes, sha256_bytes
from credit_risk.portfolio_decisioning import m44_adapter as assess_mod
from credit_risk.portfolio_decisioning.m44_adapter import AssessmentError, assess_verified_stage
from credit_risk.portfolio_decisioning.m44_eval import EvaluationError, OutcomeSpy, evaluate_or_withhold, evaluate_verified_membership
from credit_risk.portfolio_decisioning.m44_membership import decision_from_compact, parse_compact_row, reconcile_pre_outcome
from credit_risk.portfolio_decisioning.m44_verify import consume_verified_partition, verify_membership_stage
from credit_risk.analytical_dataset.m13_contract import OUTER_ASSESSMENT_CUTOFF
from m41_fixtures import parse_rows, tiny_pool_rows
from m42_m34_fixtures import write_m34b_fixture
from test_m41_metrics import BASE_LOANS, _outcomes

CODE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def staged_membership(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("m44-m34b")
    fixture = write_m34b_fixture(root)
    out_dir = root / "membership"
    staged = stage_verified_membership(
        root=fixture["root"],
        expected_run_id=fixture["run_id"],
        source_kind="synthetic",
        stage_dir=fixture["stage_dir"],
        expected_pins=fixture["pins"],
        out_dir=out_dir,
        code_root=CODE_ROOT,
        prepared_config_path=fixture["prepared_config_path"],
        outcome_identity_path=fixture["outcome_path"],
        expected_unique_scoring_loans=fixture["n_unique_scoring_loans"],
    )
    return {"fixture": fixture, "staged": staged, "stage_dir": out_dir}


def _pins(staged_membership: dict) -> dict:
    staged = staged_membership["staged"]
    fixture = staged_membership["fixture"]
    return {
        "stage_dir": staged_membership["stage_dir"],
        "out_dir": staged_membership["stage_dir"],
        "expected_config_digest": staged["external_digests"]["config_digest"],
        "expected_seal_digest": staged["external_digests"]["seal_digest"],
        "expected_inventory_digest": staged["external_digests"]["inventory_digest"],
        "expected_summary_digest": staged["external_digests"]["summary_digest"],
        "expected_upstream_pins": fixture["pins"],
    }


def _session_callback(staged_membership: dict):
    fixture = staged_membership["fixture"]
    session = open_pinned_session(
        fixture["root"],
        expected_run_id=fixture["run_id"],
        source_kind="synthetic",
        include_outcomes=True,
    )

    def _callback(launch, month, recipe, predictions):
        family = {"RCS-01": "logistic", "WOE-01": "scorecard", "LGB-04": "lightgbm"}[recipe]
        batch = session.reader.later_assessment(
            AssessmentRequest(
                launch=launch,
                scoring_month=month,
                family=family,
                strategies=STRATEGIES,
                assessment_cutoff=OUTER_ASSESSMENT_CUTOFF,
                predictions=tuple(predictions),
            )
        )
        return [
            {
                "loan_identifier": row["loan_identifier"],
                "decision_month": row["decision_month"],
                "outcome_state": row["outcome_state"],
                "binary_label": row["binary_label"],
                "mature": True,
            }
            for row in batch.outcomes
        ]

    return _callback


def test_compact_format_includes_skips_and_pre_outcome_recon(staged_membership: dict) -> None:
    pins = _pins(staged_membership)
    verify_pins = {key: value for key, value in pins.items() if key != "stage_dir"}
    verified = verify_membership_stage(**verify_pins)
    rows = consume_verified_partition(verified, "2008-01")
    assert any(row["selected_absolute"] == "false" or row["selected_fixed_share"] == "false" for row in rows)
    months = []
    for month in _calendar_months():
        months.append((month, consume_verified_partition(verified, month)))
    recon = reconcile_pre_outcome(months)
    assert recon["outcome_calls"] == 0
    assert len(recon["cr_rows"]) == 24
    assert recon["support"]["fc_quota_identity"] is True
    assert recon["support"]["control_equality"] is True
    for row in recon["cr_rows"]:
        if row["policy_id"] == "fixed_share":
            assert row["net_count"] == 0
            assert row["added"] == row["dropped"]


def test_delayed_m13_assessment_streams_and_shares_labels(staged_membership: dict) -> None:
    spy = OutcomeSpy(_session_callback(staged_membership))
    eval_pins = {key: value for key, value in _pins(staged_membership).items() if key != "out_dir"}
    result = evaluate_verified_membership(**eval_pins, outcomes=spy, expected_joins=639)
    assert spy.calls == 639
    assert result["outcome_calls"] == 639
    assert result["rescored"] is False
    assert result["reselected"] is False
    assert result["memory"]["months_consumed"] == 129
    assert result["maintenance"]
    assert result["controls"]
    assert result["calendar_year"]
    cr = [
        row
        for row in result["maintenance"]
        if row["pair"] == "C_R" and row["scenario_id"] == "base" and row["policy_id"] == "absolute_risk_limit"
    ]
    assert len(cr) == 12
    for row in cr:
        decomp = row["metrics"]["base_decomposition"]
        assert decomp["identity_holds"] is True
    fc_quota = [
        row
        for row in result["maintenance"]
        if row["pair"] == "F_C" and row["policy_id"] == "fixed_share" and row["scenario_id"] == "base"
    ]
    for row in fc_quota:
        assert Decimal(row["metrics"]["value_b_minus_a"]["contrast_resolved"]) == 0
        assert row["metrics"]["gross_switches"] == 0
    before = {
        path.name: sha256_bytes(path.read_bytes())
        for path in (staged_membership["stage_dir"] / "partitions").glob("*.csv.gz")
    }
    spy_again = OutcomeSpy(_session_callback(staged_membership))
    evaluate_verified_membership(**eval_pins, outcomes=spy_again, expected_joins=639)
    after = {
        path.name: sha256_bytes(path.read_bytes())
        for path in (staged_membership["stage_dir"] / "partitions").glob("*.csv.gz")
    }
    assert before == after


@pytest.mark.parametrize(
    "mutate",
    ["changed_last_partition", "swapped_pins", "altered_economics", "missing_skips", "incomplete_coverage"],
)
def test_integrity_failures_make_zero_outcome_calls(staged_membership: dict, tmp_path: Path, mutate: str) -> None:
    source = staged_membership["stage_dir"]
    target = tmp_path / "stage"
    shutil.copytree(source, target)
    pins = {key: value for key, value in _pins(staged_membership).items() if key != "out_dir"}
    pins["stage_dir"] = target
    if mutate == "changed_last_partition":
        last = target / "partitions" / "2018-09.csv.gz"
        last.write_bytes(last.read_bytes() + b"\x00")
    elif mutate == "swapped_pins":
        pins["expected_upstream_pins"] = {**pins["expected_upstream_pins"], "prediction_seal": "0" * 64}
    elif mutate == "altered_economics":
        config_path = target / "membership_config.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        payload["policy"]["gain_per_upb"] = "0.00094"
        config_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif mutate == "missing_skips":
        from credit_risk.portfolio_decisioning.m43_seal import iter_membership_bytes

        last = target / "partitions" / "2018-09.csv.gz"
        original = list(iter_membership_bytes(last.read_bytes()))
        skipped_ids = {
            row["loan_identifier"]
            for row in original
            if row["selected_absolute"] == "false" or row["selected_fixed_share"] == "false"
        }
        if not skipped_ids:
            skipped_ids = {original[0]["loan_identifier"]}
        rows = [row for row in original if row["loan_identifier"] not in skipped_ids]
        last.write_bytes(membership_bytes(rows))
    elif mutate == "incomplete_coverage":
        from credit_risk.portfolio_decisioning.m43_seal import iter_membership_bytes

        last = target / "partitions" / "2018-09.csv.gz"
        rows = [row for row in iter_membership_bytes(last.read_bytes()) if row["recipe"] != "LGB-04"]
        last.write_bytes(membership_bytes(rows))
    session = open_pinned_session(
        staged_membership["fixture"]["root"],
        expected_run_id=staged_membership["fixture"]["run_id"],
        source_kind="synthetic",
        include_outcomes=False,
    )
    access = M31Access(session.reader)
    expected_keys = {month: scoring_keys_for_month(access, month) for month in _calendar_months()}
    spy = OutcomeSpy(lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("outcomes opened")))
    withheld = evaluate_or_withhold(**pins, outcomes=spy, expected_keys_by_month=expected_keys)
    assert spy.calls == 0
    assert withheld["status"] == "WITHHELD"


def test_mutation_after_verification_withholds(staged_membership: dict, tmp_path: Path) -> None:
    source = staged_membership["stage_dir"]
    target = tmp_path / "stage"
    shutil.copytree(source, target)
    pins = {key: value for key, value in _pins(staged_membership).items() if key not in {"stage_dir"}}
    pins["out_dir"] = target
    verified = verify_membership_stage(**pins)

    last = target / "partitions" / "2018-09.csv.gz"
    last.write_bytes(last.read_bytes() + b"\x00")
    with pytest.raises(Exception):
        consume_verified_partition(verified, "2018-09")


def _decisions(strategy: str, loans, policy_id: str, scenario_id: str = "base"):
    from credit_risk.portfolio_decisioning.m41_contract import build_policy_config

    policy = build_policy_config(tau=0.25, q=0.5)
    rows = parse_rows(tiny_pool_rows(strategy=strategy, loans=loans))
    selected = select_pool(rows, policy=policy, policy_id=policy_id)
    converted = []
    for item in selected:
        compact = {
            "loan_identifier": item.candidate.loan_identifier,
            "decision_month": item.candidate.decision_month,
            "launch": item.candidate.launch,
            "family": item.candidate.family,
            "specification": item.candidate.specification,
            "recipe": item.candidate.recipe,
            "strategy": item.candidate.strategy,
            "scheduled_update": item.candidate.scheduled_update,
            "effective_base_update": item.candidate.effective_base_update,
            "effective_mapping_update": item.candidate.effective_mapping_update,
            "raw_margin": item.candidate.oriented_margin,
            "predicted_probability": item.candidate.predicted_probability,
            "entry_upb": item.candidate.entry_upb,
            "safeguard_version": item.candidate.safeguard_version,
            "selected_absolute": item.selected if policy_id == "absolute_risk_limit" else False,
            "selected_fixed_share": item.selected if policy_id == "fixed_share" else False,
            "quota_k": item.quota_k,
            "boundary_tie": item.boundary_tie,
            "safeguard_probability_tie": item.safeguard_probability_tie,
            "near_band": item.near_band,
            "below_tau": item.below_tau,
            "control_month": item.control_month,
            "carry_forward": item.carry_forward,
            "maintenance_month": not item.control_month,
        }
        converted.append(decision_from_compact(compact, policy_id=policy_id, scenario_id=scenario_id))
    return converted, selected


def test_m41_metric_agreement_and_edge_cases() -> None:
    decisions_a, original_a = _decisions("C", BASE_LOANS, "absolute_risk_limit")
    c_loans = [dict(item, predicted_probability=min(0.8, item["predicted_probability"] + 0.05)) for item in BASE_LOANS]
    decisions_b, original_b = _decisions("R", c_loans, "absolute_risk_limit")
    month = decisions_a[0].candidate.decision_month
    outcomes = bind_outcomes(
        tuple(item.candidate.key() for item in original_a),
        _outcomes(
            month,
            {"SYN-A": ("E", 1), "SYN-B": ("N", 0), "SYN-C": ("U", None), "SYN-D": ("N", 0)},
        ),
    )
    prod = accumulate_month(decisions_a=original_a, decisions_b=original_b, outcomes=outcomes)
    compact = accumulate_month(decisions_a=decisions_a, decisions_b=decisions_b, outcomes=outcomes)
    left = finalize_pair(prod[2], prod[0], prod[1])
    compact_same_payoff = accumulate_month(decisions_a=original_a, decisions_b=original_b, outcomes=outcomes)
    right = finalize_pair(compact_same_payoff[2], compact_same_payoff[0], compact_same_payoff[1])
    assert left["groups"] == right["groups"]
    compact_metrics = finalize_pair(compact[2], compact[0], compact[1])
    assert compact_metrics["groups"] == left["groups"]
    assert compact[0].selected.n_eligible == prod[0].selected.n_eligible

    all_u = bind_outcomes(
        tuple(item.candidate.key() for item in original_a),
        _outcomes(month, {key: ("U", None) for key in ("SYN-A", "SYN-B", "SYN-C", "SYN-D")}),
    )
    stats = accumulate_month(decisions_a=original_a, decisions_b=original_b, outcomes=all_u)
    metrics = finalize_pair(stats[2], stats[0], stats[1])
    assert metrics["arm_a"]["resolved_rate_count"]["available"] is False if "arm_a" in metrics else True
    assert finalize_pair(stats[2], stats[0], stats[1])["eligible_incidence_count"]["resolved"]["available"] is False

    empty_loans = [dict(item, predicted_probability=0.9) for item in BASE_LOANS]
    empty_a, empty_orig = _decisions("F", empty_loans, "absolute_risk_limit")
    empty_out = bind_outcomes(
        tuple(item.candidate.key() for item in empty_orig),
        _outcomes(month, {key: ("N", 0) for key in ("SYN-A", "SYN-B", "SYN-C", "SYN-D")}),
    )
    empty_stats = accumulate_month(decisions_a=empty_orig, decisions_b=empty_orig, outcomes=empty_out)
    empty_metrics = finalize_pair(empty_stats[2], empty_stats[0], empty_stats[1])
    assert empty_metrics["rate_count_a_minus_b"]["available"] is False
    assert empty_metrics["rate_count_a_minus_b"]["reason"] == "empty_portfolio"


def test_pooled_rates_recompute_denominators() -> None:
    month = "2009-03"
    loans_a = [
        {"loan_identifier": "SYN-A", "oriented_margin": -0.8, "predicted_probability": 0.10, "entry_upb": "100.00"},
        {"loan_identifier": "SYN-B", "oriented_margin": -0.2, "predicted_probability": 0.18, "entry_upb": "150.25"},
        {"loan_identifier": "SYN-C", "oriented_margin": 0.4, "predicted_probability": 0.30, "entry_upb": "80.50"},
        {"loan_identifier": "SYN-D", "oriented_margin": 0.9, "predicted_probability": 0.45, "entry_upb": "70.00"},
    ]
    loans_b = [
        {"loan_identifier": "SYN-A", "oriented_margin": -0.8, "predicted_probability": 0.10, "entry_upb": "100.00"},
        {"loan_identifier": "SYN-B", "oriented_margin": 0.4, "predicted_probability": 0.30, "entry_upb": "150.25"},
        {"loan_identifier": "SYN-C", "oriented_margin": -0.2, "predicted_probability": 0.18, "entry_upb": "80.50"},
        {"loan_identifier": "SYN-D", "oriented_margin": 0.9, "predicted_probability": 0.45, "entry_upb": "70.00"},
    ]
    a, orig_a = _decisions("C", loans_a, "absolute_risk_limit")
    b, orig_b = _decisions("R", loans_b, "absolute_risk_limit")
    outcomes = bind_outcomes(
        tuple(item.candidate.key() for item in orig_a),
        _outcomes(orig_a[0].candidate.decision_month, {"SYN-A": ("E", 1), "SYN-B": ("E", 1), "SYN-C": ("U", None), "SYN-D": ("N", 0)}),
    )
    month_stats = accumulate_month(decisions_a=orig_a, decisions_b=orig_b, outcomes=outcomes)
    pooled = pool_pair_months([month_stats, month_stats])
    metrics = finalize_pair(pooled[2], pooled[0], pooled[1])
    monthly = finalize_pair(month_stats[2], month_stats[0], month_stats[1])
    assert metrics["rate_count_a_minus_b"]["full_W_a"] == monthly["rate_count_a_minus_b"]["full_W_a"] * 2
    _ = (a, b, parse_upb, DecisionRecord, parse_compact_row)


def test_adapter_preflight_and_assessment_share_one_outcome_pass(staged_membership: dict, tmp_path: Path) -> None:
    fixture = staged_membership["fixture"]
    pins = _pins(staged_membership)
    preflight = assess_mod.preflight_verified_stage(
        root=fixture["root"],
        expected_run_id=fixture["run_id"],
        source_kind="synthetic",
        stage_dir=pins["stage_dir"],
        expected_config_digest=pins["expected_config_digest"],
        expected_seal_digest=pins["expected_seal_digest"],
        expected_inventory_digest=pins["expected_inventory_digest"],
        expected_summary_digest=pins["expected_summary_digest"],
        expected_upstream_pins=pins["expected_upstream_pins"],
        outcome_identity_path=fixture["outcome_path"],
        out_dir=tmp_path / "preflight",
    )
    assert preflight["reads"]["assessment_calls"] == 0
    assert preflight["reads"]["include_outcomes_before_verification"] is False
    assert preflight["pre_outcome"]["outcome_calls"] == 0
    assessed = assess_verified_stage(
        root=fixture["root"],
        expected_run_id=fixture["run_id"],
        source_kind="synthetic",
        stage_dir=pins["stage_dir"],
        expected_config_digest=pins["expected_config_digest"],
        expected_seal_digest=pins["expected_seal_digest"],
        expected_inventory_digest=pins["expected_inventory_digest"],
        expected_summary_digest=pins["expected_summary_digest"],
        expected_upstream_pins=pins["expected_upstream_pins"],
        authorize_assessment=True,
        expected_joins=639,
        outcome_identity_path=fixture["outcome_path"],
        out_dir=tmp_path / "assess",
    )
    assert assessed["result"]["outcome_calls"] == 639
    assert (tmp_path / "assess" / "assessment_cells.json").is_file()
    cells = json.loads((tmp_path / "assess" / "assessment_cells.json").read_text(encoding="utf-8"))
    assert cells["maintenance"]
    assert cells["monthly"]


def test_adapter_integrity_failure_keeps_outcomes_closed(staged_membership: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = staged_membership["stage_dir"]
    target = tmp_path / "stage"
    shutil.copytree(source, target)
    last = target / "partitions" / "2018-09.csv.gz"
    last.write_bytes(last.read_bytes() + b"\x00")
    fixture = staged_membership["fixture"]
    pins = _pins(staged_membership)
    opened = {"include_outcomes": []}
    original = assess_mod.open_pinned_session

    def _spy(*args, **kwargs):
        opened["include_outcomes"].append(bool(kwargs.get("include_outcomes")))
        return original(*args, **kwargs)

    monkeypatch.setattr(assess_mod, "open_pinned_session", _spy)
    with pytest.raises(AssessmentError):
        assess_verified_stage(
            root=fixture["root"],
            expected_run_id=fixture["run_id"],
            source_kind="synthetic",
            stage_dir=target,
            expected_config_digest=pins["expected_config_digest"],
            expected_seal_digest=pins["expected_seal_digest"],
            expected_inventory_digest=pins["expected_inventory_digest"],
            expected_summary_digest=pins["expected_summary_digest"],
            expected_upstream_pins=pins["expected_upstream_pins"],
            authorize_assessment=True,
            out_dir=tmp_path / "out",
        )
    assert opened["include_outcomes"] == [False]


def test_adapter_refuses_unauthorized_assessment(staged_membership: dict, tmp_path: Path) -> None:
    fixture = staged_membership["fixture"]
    pins = _pins(staged_membership)
    with pytest.raises(AssessmentError):
        assess_verified_stage(
            root=fixture["root"],
            expected_run_id=fixture["run_id"],
            source_kind="synthetic",
            stage_dir=pins["stage_dir"],
            expected_config_digest=pins["expected_config_digest"],
            expected_seal_digest=pins["expected_seal_digest"],
            expected_inventory_digest=pins["expected_inventory_digest"],
            expected_summary_digest=pins["expected_summary_digest"],
            expected_upstream_pins=pins["expected_upstream_pins"],
            authorize_assessment=False,
            out_dir=tmp_path / "out",
        )
