"""Named synthetic M5.1 close-review checks. Invented fixtures only."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m51_access import FakeReader, index_from_tables
from credit_risk.held_out_evaluation.m51_calendar import RESERVED_MONTHS, RUN_IN_MONTHS, evaluation_requests, scoring_requests
from credit_risk.held_out_evaluation.m51_contract import GuardError, LIVE_BINDING_ENABLED
from credit_risk.held_out_evaluation.m51_engine import run_synthetic_path
from credit_risk.held_out_evaluation.m51_eval import evaluate_verified_request
from credit_risk.held_out_evaluation.m51_guard import Ledger, M51Dispatch, M51Guard, SyntheticIndex, permitted_requests
from credit_risk.held_out_evaluation.m51_metrics import (
    age_le_six_rows,
    brier_score,
    close,
    collision_as_event_rows,
    evaluate_pool,
    observed_expected,
    reconcile_periods,
    reliability_table,
    stub_calibration_diagnostic,
    within_month_margin_auc,
)
from credit_risk.held_out_evaluation.m51_select import h6_band
from credit_risk.held_out_evaluation.m51_seal import (
    SealStore,
    build_partition,
    consume_verified,
    finalize_inventory,
    publish_partition,
    verify_seal,
)
from credit_risk.held_out_evaluation.m51_state import apply_update, initial_state, score_arms
from m51_support import REPORTING_EVIDENCE, build_tables, tiny_metric_row

INDEPENDENT = Path(__file__).resolve().parent / "m51_independent"
if str(INDEPENDENT) not in sys.path:
    sys.path.insert(0, str(INDEPENDENT))

from reconstruct import ReconstructionError, reconstruct_h6 as independent_h6  # noqa: E402
from reconstruct import reconstruct_predictive as independent_predictive  # noqa: E402

HASHES = json.loads((INDEPENDENT / "HASHES.json").read_text(encoding="utf-8"))
PREDICTORS = [
    {
        "classic_fico": "710",
        "original_ltv": "80",
        "original_dti": "30",
        "original_principal": "180000",
        "contractual_rate": "4.2",
        "original_term": "360",
        "loan_purpose": "P",
        "occupancy_status": "P",
        "borrower_count": "1",
        "entry_age": "2",
    }
]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rebuild(tmp_path: Path, tables, run_id: str = "m51-synthetic"):
    index = SyntheticIndex(index_from_tables(tables))
    reader = FakeReader(tables)
    guard = M51Guard(run_id=run_id, index=index, ledger=Ledger(path=tmp_path / "ledger.jsonl"))
    return index, reader, M51Dispatch(guard, reader), guard


def _independent_predictive_cell(metrics: dict) -> dict:
    prim = metrics["primitives"]
    return {
        "n_eligible": prim["n_eligible"],
        "n_resolved": prim["n_resolved"],
        "n_unresolved": prim["n_unresolved"],
        "n_event": prim["n_event"],
        "n_negative": prim["n_negative"],
        "upb_eligible": prim["upb_eligible"],
        "upb_resolved": prim["upb_resolved"],
        "upb_unresolved": prim["upb_unresolved"],
        "upb_event": prim["upb_event"],
        "upb_negative": prim["upb_negative"],
        "loss_sum_A_resolved": prim["loss_sum_A_resolved"],
        "loss_sum_B_resolved": prim["loss_sum_B_resolved"],
        "loss_sum_U_min": prim["loss_sum_U_min"],
        "loss_sum_U_max": prim["loss_sum_U_max"],
        "logit_abs_diff_sum_U": prim["logit_abs_diff_sum_U"],
    }


def _independent_h6_cell(cell: dict) -> dict:
    metrics = cell["metrics"]
    bands = {band: {} for band in ("far_below", "near_below", "near_at_or_above", "far_above")}
    for key, payload in metrics["h6"].items():
        band, joint = key.split("|")
        bands[band][joint] = {
            "w_count": payload["n"],
            "w_upb": payload["upb"],
            "sum_w_pA": payload["sum_pA"],
            "sum_w_pB": payload["sum_pB"],
            "sum_w_abs_p_diff": payload["sum_abs_p"],
            "sum_w_upb_pA": payload["sum_upb_pA"],
            "sum_w_upb_pB": payload["sum_upb_pB"],
            "sum_w_upb_abs_p_diff": payload["sum_upb_abs_p"],
            "by_outcome": {
                state: {
                    "w_count": payload["by_outcome"][state]["n"],
                    "w_upb": payload["by_outcome"][state]["upb"],
                    "sum_w_pA": payload["by_outcome"][state]["sum_pA"],
                    "sum_w_pB": payload["by_outcome"][state]["sum_pB"],
                    "sum_w_abs_p_diff": payload["by_outcome"][state]["sum_abs_p"],
                    "sum_w_upb_pA": payload["by_outcome"][state]["sum_upb_pA"],
                    "sum_w_upb_pB": payload["by_outcome"][state]["sum_upb_pB"],
                    "sum_w_upb_abs_p_diff": payload["by_outcome"][state]["sum_upb_abs_p"],
                }
                for state in ("E", "N", "U")
            },
        }
    return {
        "launch": 2019,
        "recipe": cell["recipe"],
        "pair": ["C", "R"],
        "policy": "absolute_risk_limit",
        "decision_month": cell["month"],
        "bands": bands,
    }


def test_independent_hashes_match_before_comparison() -> None:
    for name, expected in HASHES["files"].items():
        assert _digest(INDEPENDENT / name) == expected
    assert HASHES["production_code_consulted"] is False


def test_full_synthetic_path_ledger_run_in_and_windows(tmp_path: Path) -> None:
    tables = build_tables()
    result = run_synthetic_path(tables=tables, root=tmp_path, reporting_evidence=REPORTING_EVIDENCE)
    assert len(scoring_requests()) == 180
    assert len(evaluation_requests()) == 108
    assert result["n_partitions"] == 180
    assert result["n_evaluation_requests"] == 108
    assert result["n_scoring_requests"] == 180
    assert result["reader_calls_by_purpose"]["scoring"] == 180
    assert result["reader_calls_by_purpose"]["assessment"] == 108
    assert result["reader_calls_by_purpose"].get("structural_validation") == 1
    assert result["label_loads_by_purpose"].get("assessment") == 36 * 2 * 3
    assert result["run_in_assessment_callbacks"] == 0
    assert set(result["assessment_months"]).isdisjoint(RUN_IN_MONTHS)
    assert result["assessment_months"] == list(RESERVED_MONTHS)
    windows = {item["update_year"]: item for item in result["fitting_windows"]}
    assert windows[2022]["run_in_cal_months"][0] == "2019-01"
    assert "2019-09" in windows[2022]["run_in_cal_months"]
    assert "2019-01" in windows[2023]["run_in_train_months"]
    assert windows[2023]["calibration"].endswith("2020-09")
    assert result["live_binding"] is False
    assert LIVE_BINDING_ENABLED is False
    blob = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8")
    assert "SYN-" not in blob
    assert "loan_identifier" not in blob
    extra = set(result["reader_calls_by_purpose"]) - {
        "structural_validation",
        "training",
        "calibration",
        "scoring",
        "seal_verification",
        "assessment",
    }
    assert extra == set()


def test_malformed_final_request_blocks_first_evaluation_label_including_eager(
    tmp_path: Path,
) -> None:
    tables = build_tables()
    result = run_synthetic_path(
        tables=tables,
        root=tmp_path,
        reporting_evidence=REPORTING_EVIDENCE,
        preload_reader=True,
        malform_final_assessment=True,
    )
    assert result["failed_before_assessment"] is True
    assert result["label_loads_assessment"] == 0
    assert result["preloaded"] is False
    assert result["reader_calls_by_purpose"].get("assessment", 0) == 0
    assert result["ledger_identifying"] is False


def test_damaged_final_partition_blocks_first_evaluation_label(tmp_path: Path) -> None:
    tables = build_tables()
    result = run_synthetic_path(
        tables=tables,
        root=tmp_path,
        reporting_evidence=REPORTING_EVIDENCE,
        preload_reader=True,
        damage_final_partition=True,
    )
    assert result["failed_before_assessment"] is True
    assert result["label_loads_assessment"] == 0
    assert result["preloaded"] is False
    assert result["reader_calls_by_purpose"].get("assessment", 0) == 0


def test_durable_restart_after_completion_and_midstream_failure(tmp_path: Path) -> None:
    tables = build_tables()
    completed = tmp_path / "done"
    run_synthetic_path(tables=tables, root=completed, reporting_evidence=REPORTING_EVIDENCE)
    _, reader, dispatch, guard = _rebuild(completed, tables)
    with pytest.raises(GuardError):
        dispatch.open_plan(
            "structural_validation",
            permitted_requests("structural_validation", run_id="m51-synthetic", index=guard.index),
        )
    assert reader.label_loads == 0
    assert reader.calls == 0
    blob = (completed / "ledger.jsonl").read_text(encoding="utf-8")
    assert "SYN-" not in blob

    failed_root = tmp_path / "fail"
    failed_root.mkdir()
    index = SyntheticIndex(index_from_tables(tables))
    first_reader = FakeReader(tables)
    first_guard = M51Guard(
        run_id="m51-synthetic",
        index=index,
        ledger=Ledger(path=failed_root / "ledger.jsonl"),
    )
    first = M51Dispatch(first_guard, first_reader)
    plan = permitted_requests("structural_validation", run_id="m51-synthetic", index=index)
    permit = first.open_plan("structural_validation", plan)

    def boom(request):
        raise RuntimeError("synthetic failure")

    first_reader.handle = boom  # type: ignore[method-assign]
    with pytest.raises(GuardError):
        first.dispatch(plan[0], permit)
    _, reader2, dispatch2, _ = _rebuild(failed_root, tables)
    with pytest.raises(GuardError):
        dispatch2.open_plan("training", permitted_requests("training", run_id="m51-synthetic", index=index))
    assert reader2.label_loads == 0
    assert reader2.calls == 0


def test_annual_state_tokens_and_later_perturbation() -> None:
    launch = initial_state("RCS-01", launch_margins=[-1.0, 1.0], launch_labels=[0, 1])
    year_2020 = apply_update(
        launch,
        update_year=2020,
        train_labels=[0, 1, 0],
        cal_margins_original=[-0.2, 0.3],
        cal_margins_retrained=[-0.1, 0.4],
        cal_labels=[0, 1],
        cal_keys_c=["SYN-A", "SYN-B"],
        cal_keys_r=["SYN-A", "SYN-B"],
    )
    year_2021 = apply_update(
        year_2020,
        update_year=2021,
        train_labels=[0, 1, 0],
        cal_margins_original=[-0.2, 0.3],
        cal_margins_retrained=[-0.1, 0.4],
        cal_labels=[0, 1],
        cal_keys_c=["SYN-A", "SYN-B"],
        cal_keys_r=["SYN-A", "SYN-B"],
    )
    scored_2019 = score_arms(launch, PREDICTORS)
    scored_2021 = score_arms(year_2021, PREDICTORS)
    assert launch.retrained.pipeline.update_year == 2019
    assert year_2021.retrained.pipeline.update_year == 2021
    assert scored_2019["R"] != scored_2021["R"]
    assert scored_2019["F"] == scored_2021["F"]
    perturbed = deepcopy(year_2021)
    object.__setattr__(perturbed.retrained.pipeline, "update_year", 2099)
    rescored_2019 = score_arms(launch, PREDICTORS)
    assert rescored_2019 == scored_2019
    carried = apply_update(
        launch,
        update_year=2020,
        train_labels=[0, 1, 0],
        cal_margins_original=[-0.2, 0.3],
        cal_margins_retrained=[-0.1, 0.4],
        cal_labels=[0, 1],
        cal_keys_c=["SYN-A", "SYN-B"],
        cal_keys_r=["SYN-A", "SYN-B"],
        fail_c=True,
    )
    assert score_arms(carried, PREDICTORS) == scored_2019
    later = apply_update(
        carried,
        update_year=2021,
        train_labels=[0, 1, 0],
        cal_margins_original=[-0.2, 0.3],
        cal_margins_retrained=[-0.1, 0.4],
        cal_labels=[0, 1],
        cal_keys_c=["SYN-A", "SYN-B"],
        cal_keys_r=["SYN-A", "SYN-B"],
    )
    assert score_arms(carried, PREDICTORS) == scored_2019
    assert score_arms(later, PREDICTORS)["R"] != scored_2019["R"]


def test_seal_consume_keeps_keys_arms_balances_flags_and_h6(tmp_path: Path) -> None:
    keys = ["SYN-A", "SYN-B", "SYN-C", "SYN-D"]
    scores = {
        "F": [(-1.2, 0.004), (-0.4, 0.0093), (0.2, 0.020), (0.8, 0.040)],
        "C": [(-1.2, 0.004), (-0.4, 0.0093), (0.2, 0.020), (0.8, 0.040)],
        "R": [(-1.1, 0.005), (-0.3, 0.008), (0.1, 0.015), (0.7, 0.030)],
    }
    exposure = [
        {"entry_upb": "100000.00", "entry_age": "4"},
        {"entry_upb": "250000.50", "entry_age": "6"},
        {"entry_upb": "75000.00", "entry_age": "7"},
        {"entry_upb": "125000.25", "entry_age": "5"},
    ]
    store = SealStore(root=tmp_path / "seal")
    partition = build_partition(
        month="2021-01",
        recipe="RCS-01",
        launch=2019,
        keys=keys,
        scores=scores,
        exposure=exposure,
    )
    digest = publish_partition(store, partition)
    inventory = finalize_inventory(
        store,
        input_identity="in",
        code_identity="code",
        recipe_fingerprint="recipe",
        settings_fingerprint="settings",
        calendar_fingerprint="cal",
        seed=42,
        request_plan_digest="plan",
        policy_fingerprint="policy",
        payoffs_fingerprint="pay",
    )
    verify_seal(
        store,
        external_inventory_digest=inventory["digest"],
        external_partition_digests={"2021-01|RCS-01": digest},
        expected_config_digest=inventory["digest"],
        observed_config_digest=inventory["digest"],
    )
    payload = json.loads(consume_verified(store, "2021-01|RCS-01", digest).decode("utf-8"))
    assert payload["keys"] == keys
    selected_seen = False
    skipped_seen = False
    for index, key in enumerate(keys):
        row = payload["rows"][index]
        assert row["loan_identifier"] == key
        assert row["entry_upb"] == exposure[index]["entry_upb"]
        for arm in ("F", "C", "R"):
            assert row["arms"][arm]["loan_identifier"] == key
            assert row["arms"][arm]["entry_upb"] == exposure[index]["entry_upb"]
            assert row["arms"][arm]["predicted_probability"] == scores[arm][index][1]
        for policy in ("absolute_risk_limit", "fixed_share"):
            for arm in ("F", "C", "R"):
                decision = next(item for item in payload["decisions"][policy][arm] if item["loan_identifier"] == key)
                assert decision["skipped"] is (not decision["selected"])
                selected_seen = selected_seen or decision["selected"]
                skipped_seen = skipped_seen or decision["skipped"]
            for pair in ("C_R", "F_C", "F_R"):
                assignment = payload["h6"][policy][pair][index]
                assert assignment["band"] in {"far_below", "near_below", "near_at_or_above", "far_above"}
                assert assignment["joint"] in {"both", "added", "dropped", "neither"}
    assert selected_seen and skipped_seen
    abs_f = {item["loan_identifier"]: item["selected"] for item in payload["decisions"]["absolute_risk_limit"]["F"]}
    assert abs_f["SYN-A"] is True
    assert abs_f["SYN-B"] is False
    assert payload["h6"]["absolute_risk_limit"]["F_C"][1]["band"] == "near_at_or_above"


def test_memory_scales_with_partition_rows_not_two_row_rss(tmp_path: Path) -> None:
    small = run_synthetic_path(
        tables=build_tables(loans_per_month=2),
        root=tmp_path / "small",
        reporting_evidence=REPORTING_EVIDENCE,
    )
    large = run_synthetic_path(
        tables=build_tables(loans_per_month=5),
        root=tmp_path / "large",
        reporting_evidence=REPORTING_EVIDENCE,
    )
    assert small["memory"]["peak_partition_rows"] == 2
    assert large["memory"]["peak_partition_rows"] == 5
    assert small["memory"]["total_scored_rows"] == 180 * 2
    assert large["memory"]["total_scored_rows"] == 180 * 5
    assert small["memory"]["verified_partitions"] == large["memory"]["verified_partitions"] == 180
    assert large["memory"]["index_keys"] > small["memory"]["index_keys"]
    assert large["memory"]["verified_bytes"] > small["memory"]["verified_bytes"]
    assert small["memory"]["current_partition_rows_after_loop"] == 0
    assert small["memory"]["monthly_aggregate_cells"] == 108
    assert large["memory"]["ledger_records"] == small["memory"]["ledger_records"]
    assert small["peak_partition_rows"] != small["memory"]["total_scored_rows"]


def test_age_and_collision_sensitivities_preserve_primary() -> None:
    rows = [
        {**tiny_metric_row("SYN-AGE6", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="E"), "entry_age": "6"},
        {**tiny_metric_row("SYN-AGE7", p_a=0.02, p_b=0.01, a_a=True, a_b=False, state="N"), "entry_age": "7"},
        {
            **tiny_metric_row(
                "SYN-COL", p_a=0.004, p_b=0.005, a_a=False, a_b=True, state="U", collision=True
            ),
            "entry_age": "5",
        },
        {**tiny_metric_row("SYN-OTH", p_a=0.003, p_b=0.004, a_a=True, a_b=True, state="U"), "entry_age": "4"},
    ]
    primary = evaluate_pool(rows, scenario="base")
    age_rows = age_le_six_rows(rows)
    assert {row["loan_identifier"] for row in age_rows} == {"SYN-AGE6", "SYN-COL", "SYN-OTH"}
    age = evaluate_pool(age_rows, scenario="base")
    assert age["n_eligible"] == 3
    assert age["n_resolved"] == 1
    collision_rows = collision_as_event_rows(rows)
    by_key = {row["loan_identifier"]: row for row in collision_rows}
    assert by_key["SYN-COL"]["outcome_state"] == "E"
    assert by_key["SYN-OTH"]["outcome_state"] == "U"
    collision = evaluate_pool(collision_rows, scenario="base")
    assert primary["n_unresolved"] == 2
    assert collision["n_unresolved"] == 1
    assert collision["n_event"] == 2
    assert primary["resolved_selected_n"]["A"] == 2
    assert collision["resolved_selected_n"]["B"] == 2
    assert collision["loss_resolved"] is not None
    assert collision["rate_count_resolved"] is not None
    assert collision["value_resolved"] != primary["value_resolved"]
    again = evaluate_pool(rows, scenario="base")
    assert again["loss_resolved"] == primary["loss_resolved"]
    assert again["value_resolved"] == primary["value_resolved"]
    loss_a = (-math.log(0.02) - math.log(0.98) - math.log(0.004)) / 3
    loss_b = (-math.log(0.01) - math.log(0.99) - math.log(0.005)) / 3
    assert close(collision["loss_resolved"], loss_a - loss_b)


def test_period_reconciliation_unequal_and_undefined() -> None:
    month_a = evaluate_pool(
        [
            tiny_metric_row("SYN-1", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="E"),
            tiny_metric_row("SYN-2", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="N"),
        ]
    )
    month_b = evaluate_pool(
        [
            tiny_metric_row("SYN-3", p_a=0.03, p_b=0.02, a_a=True, a_b=False, state="N"),
            tiny_metric_row("SYN-4", p_a=0.03, p_b=0.02, a_a=False, a_b=True, state="E"),
            tiny_metric_row("SYN-5", p_a=0.03, p_b=0.02, a_a=True, a_b=True, state="N"),
        ]
    )
    undefined = evaluate_pool(
        [tiny_metric_row("SYN-U", p_a=0.02, p_b=0.01, a_a=True, a_b=True, state="U")]
    )
    monthly = [
        {"month": "2021-01", **month_a},
        {"month": "2021-02", **month_b},
        {"month": "2021-07", **undefined},
        {"month": "2022-01", **month_a},
    ]
    monthly_rec = reconcile_periods(monthly, kind="monthly")
    half = reconcile_periods(monthly, kind="half_year")
    annual = reconcile_periods(monthly, kind="annual")
    pooled = reconcile_periods(monthly, kind="pooled")
    assert monthly_rec["2021-07"]["loss_resolved"] is None
    assert half["2021H1"]["n_eligible"] == 5
    assert half["2021H2"]["n_eligible"] == 1
    assert annual["2021"]["n_eligible"] == 6
    assert annual["2022"]["n_eligible"] == 2
    assert pooled["pooled"]["n_eligible"] == 8
    assert pooled["pooled"]["defined_months"] == 3
    assert pooled["pooled"]["equal_month_loss_resolved"] is not None


def test_auc_brier_oe_reliability_and_stub_calibration() -> None:
    margins_f = [-1.0, -1.0, 0.5, 1.0]
    margins_c = list(margins_f)
    labels = [0, 1, 1, 0]
    auc_f = within_month_margin_auc(margins_f, labels)
    auc_c = within_month_margin_auc(margins_c, labels)
    assert auc_f["auc"] == auc_c["auc"]
    assert auc_f["status"] == "ok"
    single = within_month_margin_auc([-0.2, 0.1], [1, 1])
    assert single["auc"] is None
    assert single["status"] == "single_class_or_empty"
    probabilities = [0.2, 0.8, 0.8, 0.1]
    brier = brier_score(probabilities, labels)
    expected_brier = ((0.2 - 0) ** 2 + (0.8 - 1) ** 2 + (0.8 - 1) ** 2 + (0.1 - 0) ** 2) / 4
    assert close(brier["brier"], expected_brier)
    oe = observed_expected(probabilities, labels)
    assert close(oe["oe"], 2 / (0.2 + 0.8 + 0.8 + 0.1))
    reliability = reliability_table(probabilities, labels, n_bins=4)
    assert reliability["status"] == "ok"
    empty = reliability_table([0.2], [None], n_bins=4)
    assert empty["status"] == "undefined_support"
    failed = stub_calibration_diagnostic(status="failure", intercept=0.1, slope=1.2, reason="stub_failure")
    assert failed["fitted"] is False
    assert failed["intercept"] is None
    assert failed["slope"] is None
    ok = stub_calibration_diagnostic(status="ok", intercept=0.1, slope=1.2)
    assert ok["fitted"] is False
    assert ok["intercept"] == 0.1


def test_path_aggregates_feed_independent_reconstructor(tmp_path: Path) -> None:
    result = run_synthetic_path(
        tables=build_tables(),
        root=tmp_path,
        reporting_evidence=REPORTING_EVIDENCE,
    )
    cells = [cell for cell in result["monthly_aggregates"] if cell["recipe"] == "RCS-01"]
    predictive = independent_predictive([_independent_predictive_cell(cell["metrics"]) for cell in cells])
    assert predictive["n_eligible"] == 36 * 2
    h6_cells = [_independent_h6_cell(cell) for cell in cells]
    reconstructed = independent_h6(h6_cells)
    assert reconstructed["both_weights"]["count"] == 36 * 2
    assert "u_on_both_sides" in reconstructed
    assert reconstructed["absolute_movement"]["sum_w_abs_p_diff"] >= 0
    missing = deepcopy(h6_cells[0])
    del missing["bands"]["far_below"]["both"]["by_outcome"]["U"]
    with pytest.raises(ReconstructionError):
        independent_h6([missing])
    altered = deepcopy(h6_cells[0])
    altered["bands"]["far_below"]["both"]["w_count"] = altered["bands"]["far_below"]["both"]["w_count"] + 1
    with pytest.raises(ReconstructionError):
        independent_h6([altered])
    diagnostics = cells[0]["diagnostics"]
    assert diagnostics["fc_margins_identical"] is True
    assert diagnostics["fc_margin_auc_equal"] is True
    assert diagnostics["F"]["calibration"]["fitted"] is False


def test_h6_cutoff_equality_and_local_incidence() -> None:
    assert h6_band(0.00744) == "near_below"
    assert h6_band(0.0093) == "near_at_or_above"
    assert h6_band(0.01116) == "near_at_or_above"
    rows = [
        tiny_metric_row("SYN-EQ", p_a=0.0093, p_b=0.0093, a_a=False, a_b=False, state="E"),
        tiny_metric_row("SYN-U1", p_a=0.0093, p_b=0.0100, a_a=False, a_b=True, state="U"),
        tiny_metric_row("SYN-N", p_a=0.0080, p_b=0.0080, a_a=True, a_b=True, state="N"),
        tiny_metric_row("SYN-U2", p_a=0.0200, p_b=0.0200, a_a=True, a_b=False, state="U"),
    ]
    result = evaluate_pool(rows)
    cell = result["h6"]["near_at_or_above|added"]
    assert cell["n"] == 1
    assert cell["by_outcome"]["U"]["n"] == 1
    e = result["h6"]["near_at_or_above|neither"]["by_outcome"]["E"]["n"]
    n = result["h6"]["near_below|both"]["by_outcome"]["N"]["n"]
    u = cell["by_outcome"]["U"]["n"]
    assert e == 1 and n == 1 and u == 1
    resolved_den = e + n
    full_den = e + n + u
    assert resolved_den == 2
    assert full_den == 3
    assert e / resolved_den == 0.5
    assert e / full_den <= (e + u) / full_den


def test_usd_width_worked_example_and_linear_scaling() -> None:
    added = evaluate_pool(
        [tiny_metric_row("SYN-U", p_a=0.02, p_b=0.01, a_a=False, a_b=True, state="U", upb="100000.00")]
    )
    assert close(added["value_lower"], -9907.0)
    assert close(added["value_upper"], 93.0)
    assert close(added["value_width"], 10000.0)
    dropped = evaluate_pool(
        [tiny_metric_row("SYN-U", p_a=0.02, p_b=0.01, a_a=True, a_b=False, state="U", upb="100000.00")]
    )
    assert close(dropped["value_lower"], -93.0)
    assert close(dropped["value_upper"], 9907.0)
    assert close(dropped["value_width"], 10000.0)
    half = evaluate_pool(
        [tiny_metric_row("SYN-U", p_a=0.02, p_b=0.01, a_a=False, a_b=True, state="U", upb="50000.00")]
    )
    assert close(half["value_upper"], 46.5)
    assert close(half["value_lower"], -4953.5)
    assert close(half["value_width"], 5000.0)
    assert Decimal("100000") * (Decimal("0.00093") + Decimal("0.09907")) == Decimal("10000")


def test_independent_hashes_match_after_comparison() -> None:
    for name, expected in HASHES["files"].items():
        assert _digest(INDEPENDENT / name) == expected
    extra = {
        "test_oracle.py": _digest(INDEPENDENT / "test_oracle.py"),
        "HASHES.json": _digest(INDEPENDENT / "HASHES.json"),
    }
    assert extra["HASHES.json"]
    _ = replace
    _ = evaluate_verified_request
    _ = SealStore
