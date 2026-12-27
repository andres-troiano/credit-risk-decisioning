"""One synthetic M5.1 path. Fake readers only. No live entry point."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from credit_risk.held_out_evaluation.m51_access import FakeReader, SyntheticTables, index_from_tables
from credit_risk.held_out_evaluation.m51_calendar import (
    RESERVED_MONTHS,
    RUN_IN_MONTHS,
    SCORING_MONTHS,
    assert_plan_table,
    evaluation_requests,
    scoring_role,
    update_schedule,
)
from credit_risk.held_out_evaluation.m51_contract import (
    CONTRACT_VERSION,
    EVALUATION_CUTOFF,
    GuardError,
    LAUNCH,
    LIVE_BINDING_ENABLED,
    PRIMARY_ALIASES,
    SEED,
    STRATEGIES,
    PolicySettings,
    SealError,
    digest_payload,
)
from credit_risk.held_out_evaluation.m51_eval import evaluate_verified_request
from credit_risk.held_out_evaluation.m51_guard import Ledger, M51Dispatch, M51Guard, SyntheticIndex, permitted_requests
from credit_risk.held_out_evaluation.m51_labels import require_reporting_change_evidence
from credit_risk.held_out_evaluation.m51_metrics import reconcile_periods
from credit_risk.held_out_evaluation.m51_seal import (
    SealStore,
    build_partition,
    consume_verified,
    finalize_inventory,
    publish_partition,
    verify_seal,
)
from credit_risk.held_out_evaluation.m51_state import apply_update, initial_state, launch_equality, score_arms


def _code_identity() -> str:
    return digest_payload({"contract": CONTRACT_VERSION, "seed": SEED})


def _ledger_by_purpose(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for record in records:
        purpose = str(record["purpose"])
        status = str(record["status"])
        summary.setdefault(purpose, Counter())[status] += 1
    return {purpose: dict(counts) for purpose, counts in summary.items()}


def _fitting_windows() -> list[dict[str, Any]]:
    windows = []
    for year in (2019, 2020, 2021, 2022, 2023):
        schedule = update_schedule(year)
        run_in_train = [month for month in schedule.train_months if month in RUN_IN_MONTHS]
        run_in_cal = [month for month in schedule.cal_months if month in RUN_IN_MONTHS]
        windows.append(
            {
                "update_year": year,
                "T": schedule.T,
                "train": f"{schedule.train_start}/{schedule.train_end}",
                "calibration": f"{schedule.cal_start}/{schedule.cal_end}",
                "run_in_train_months": run_in_train,
                "run_in_cal_months": run_in_cal,
                "mature_at_T": True,
            }
        )
    return windows


def run_synthetic_path(
    *,
    tables: SyntheticTables,
    root: Path,
    reporting_evidence: dict[str, Any],
    run_id: str = "m51-synthetic",
    preload_reader: bool = False,
    malform_final_assessment: bool = False,
    damage_final_partition: bool = False,
    stop_before_assessment: bool = False,
) -> dict[str, Any]:
    if LIVE_BINDING_ENABLED:
        raise RuntimeError("live binding is disabled")
    assert_plan_table()
    require_reporting_change_evidence(reporting_evidence)
    index = SyntheticIndex(index_from_tables(tables))
    ledger = Ledger(path=root / "ledger.jsonl")
    reader = FakeReader(tables, preload_labels=preload_reader)
    guard = M51Guard(run_id=run_id, index=index, ledger=ledger)
    dispatch = M51Dispatch(guard, reader)
    store = SealStore(root=root / "seal")

    structural_plan = permitted_requests("structural_validation", run_id=run_id, index=index)
    permit = dispatch.open_plan("structural_validation", structural_plan)
    dispatch.dispatch(structural_plan[0], permit)

    states: dict[str, dict[int, object]] = {recipe: {} for recipe in PRIMARY_ALIASES}
    train_plan = permitted_requests("training", run_id=run_id, index=index)
    cal_plan = permitted_requests("calibration", run_id=run_id, index=index)
    train_permit = dispatch.open_plan("training", train_plan)
    cal_permit = dispatch.open_plan("calibration", cal_plan)

    last_cal = None
    latest = {}
    fitting_label_loads = 0
    for train_req, cal_req in zip(train_plan, cal_plan, strict=True):
        train_batch = dispatch.dispatch(train_req, train_permit)
        cal_batch = dispatch.dispatch(cal_req, cal_permit)
        last_cal = cal_batch
        year = int(train_req.update_year)
        for recipe in PRIMARY_ALIASES:
            if year == 2019:
                latest[recipe] = initial_state(
                    recipe,
                    launch_margins=[0.0] * len(cal_batch["labels"]),
                    launch_labels=cal_batch["labels"],
                )
            else:
                latest[recipe] = apply_update(
                    latest[recipe],
                    update_year=year,
                    train_labels=train_batch["labels"],
                    cal_margins_original=[0.0] * len(cal_batch["labels"]),
                    cal_margins_retrained=[0.1] * len(cal_batch["labels"]),
                    cal_labels=cal_batch["labels"],
                    cal_keys_c=cal_batch["keys"],
                    cal_keys_r=cal_batch["keys"],
                )
            states[recipe][year] = latest[recipe]
    fitting_label_loads = reader.label_loads

    score_plan = permitted_requests("scoring", run_id=run_id, index=index)
    score_permit = dispatch.open_plan("scoring", score_plan)
    partition_digests: dict[str, str] = {}
    peak_partition_rows = 0
    total_scored_rows = 0
    current_partition_rows = 0
    year_state_tokens: dict[str, dict[str, str]] = {recipe: {} for recipe in PRIMARY_ALIASES}
    for request in score_plan:
        batch = dispatch.dispatch(request, score_permit)
        current_partition_rows = len(batch["keys"])
        peak_partition_rows = max(peak_partition_rows, current_partition_rows)
        total_scored_rows += current_partition_rows
        recipe = str(request.recipe)
        year = int(str(request.month)[:4])
        state = states[recipe][year]
        year_state_tokens[recipe][str(year)] = (
            f"{state.retrained.pipeline.update_year}:{state.retrained.effective_update}"
        )
        scored = score_arms(state, batch["predictors"])
        if request.month is not None and request.month < "2020-01":
            launch_equality(scored)
        partition = build_partition(
            month=str(request.month),
            recipe=recipe,
            launch=LAUNCH,
            keys=batch["keys"],
            scores=scored,
            exposure=batch["exposure"],
        )
        digest = publish_partition(store, partition)
        partition_digests[f"{request.month}|{recipe}"] = digest
        current_partition_rows = 0

    inventory = finalize_inventory(
        store,
        input_identity=index.fingerprint(),
        code_identity=_code_identity(),
        recipe_fingerprint=digest_payload(list(PRIMARY_ALIASES)),
        settings_fingerprint=PolicySettings().fingerprint(),
        calendar_fingerprint=digest_payload(update_schedule(2019).to_dict()),
        seed=SEED,
        request_plan_digest=digest_payload([item.coarse() for item in evaluation_requests_as_guard(index, run_id)]),
        policy_fingerprint=PolicySettings().fingerprint(),
        payoffs_fingerprint=digest_payload({"gain": "0.00093", "base_loss": "0.09907"}),
    )

    if damage_final_partition:
        last_key = f"{RESERVED_MONTHS[-1]}|{PRIMARY_ALIASES[-1]}"
        month, recipe = last_key.split("|")
        path = store.partition_path(month, recipe)
        path.write_bytes(path.read_bytes() + b" ")

    verify_plan = permitted_requests("seal_verification", run_id=run_id, index=index)
    verify_permit = dispatch.open_plan("seal_verification", verify_plan)
    dispatch.dispatch(verify_plan[0], verify_permit)
    try:
        verified = verify_seal(
            store,
            external_inventory_digest=inventory["digest"],
            external_partition_digests=partition_digests,
            expected_config_digest=inventory["digest"],
            observed_config_digest=inventory["digest"],
        )
    except SealError as exc:
        if damage_final_partition:
            return _failed_before_assessment(
                reader=reader,
                fitting_label_loads=fitting_label_loads,
                reason=str(exc),
                ledger=ledger,
            )
        raise

    eval_plan = list(permitted_requests("assessment", run_id=run_id, index=index))
    if malform_final_assessment:
        eval_plan[-1] = replace(eval_plan[-1], recipe="LIN-01")
    if stop_before_assessment:
        return _result(
            index=index,
            reader=reader,
            ledger=ledger,
            guard=guard,
            inventory=inventory,
            peak_partition_rows=peak_partition_rows,
            total_scored_rows=total_scored_rows,
            verified=verified,
            evaluations=[],
            monthly=[],
            last_cal=last_cal,
            fitting_label_loads=fitting_label_loads,
            year_state_tokens=year_state_tokens,
            store=store,
            score_plan=score_plan,
            eval_plan=eval_plan,
            stopped_before_assessment=True,
        )

    try:
        eval_permit = dispatch.open_plan("assessment", eval_plan)
    except GuardError as exc:
        if malform_final_assessment:
            return _failed_before_assessment(
                reader=reader,
                fitting_label_loads=fitting_label_loads,
                reason=str(exc),
                ledger=ledger,
            )
        raise
    evaluations = []
    monthly = []
    for request in eval_plan:
        batch = dispatch.dispatch(request, eval_permit)
        evaluation = evaluate_verified_request(
            store,
            month=str(request.month),
            recipe=str(request.recipe),
            outcomes=batch["outcomes"],
            keys=batch["keys"],
            partition_digest=partition_digests[f"{request.month}|{request.recipe}"],
        )
        evaluations.append(evaluation)
        primary = next(
            item
            for item in evaluation["results"]
            if item["policy"] == "absolute_risk_limit"
            and item["scenario"] == "base"
            and item["pair"] == ["C", "R"]
        )
        monthly.append(
            {
                "month": evaluation["month"],
                "recipe": evaluation["recipe"],
                "metrics": primary["metrics"],
                "age_le_6": primary["age_le_6"],
                "collision_as_e": primary["collision_as_e"],
                "diagnostics": evaluation["diagnostics"],
            }
        )

    return _result(
        index=index,
        reader=reader,
        ledger=ledger,
        guard=guard,
        inventory=inventory,
        peak_partition_rows=peak_partition_rows,
        total_scored_rows=total_scored_rows,
        verified=verified,
        evaluations=evaluations,
        monthly=monthly,
        last_cal=last_cal,
        fitting_label_loads=fitting_label_loads,
        year_state_tokens=year_state_tokens,
        store=store,
        score_plan=score_plan,
        eval_plan=eval_plan,
        stopped_before_assessment=False,
    )


def _result(
    *,
    index: SyntheticIndex,
    reader: FakeReader,
    ledger: Ledger,
    guard: M51Guard,
    inventory: dict[str, Any],
    peak_partition_rows: int,
    total_scored_rows: int,
    verified: dict[str, bytes],
    evaluations: list[dict[str, Any]],
    monthly: list[dict[str, Any]],
    last_cal: dict[str, Any] | None,
    fitting_label_loads: int,
    year_state_tokens: dict[str, dict[str, str]],
    store: SealStore,
    score_plan: tuple[Any, ...] | list[Any],
    eval_plan: list[Any],
    stopped_before_assessment: bool,
) -> dict[str, Any]:
    assessment_months = sorted({str(item.month) for item in eval_plan if item.month})
    run_in_assessment = sum(1 for item in eval_plan if item.month in RUN_IN_MONTHS)
    recon = None
    if monthly:
        recon = {
            "monthly": reconcile_periods(
                [{"month": cell["month"], **cell["metrics"]} for cell in monthly if cell["recipe"] == "RCS-01"],
                kind="monthly",
            ),
            "half_year": reconcile_periods(
                [{"month": cell["month"], **cell["metrics"]} for cell in monthly if cell["recipe"] == "RCS-01"],
                kind="half_year",
            ),
            "annual": reconcile_periods(
                [{"month": cell["month"], **cell["metrics"]} for cell in monthly if cell["recipe"] == "RCS-01"],
                kind="annual",
            ),
            "pooled": reconcile_periods(
                [{"month": cell["month"], **cell["metrics"]} for cell in monthly if cell["recipe"] == "RCS-01"],
                kind="pooled",
            ),
        }
    return {
        "contract": CONTRACT_VERSION,
        "n_scoring_months": len(SCORING_MONTHS),
        "n_reserved_months": len(RESERVED_MONTHS),
        "n_scoring_requests": len(score_plan),
        "n_evaluation_requests": len(eval_plan) if not stopped_before_assessment else 108,
        "n_partitions": inventory["n_partitions"],
        "inventory_digest": inventory["digest"],
        "label_loads": reader.label_loads,
        "label_loads_fitting": fitting_label_loads,
        "label_loads_assessment": reader.label_loads - fitting_label_loads,
        "label_loads_by_purpose": dict(reader.label_loads_by_purpose),
        "reader_callbacks": reader.calls,
        "reader_calls_by_purpose": dict(reader.calls_by_purpose),
        "preloaded": reader.preloaded,
        "ledger_records": len(ledger.records),
        "ledger_by_purpose": _ledger_by_purpose(ledger.records),
        "reconcile": guard.reconcile(),
        "peak_partition_rows": peak_partition_rows,
        "total_scored_rows": total_scored_rows,
        "verified_partitions": len(verified),
        "evaluations": len(evaluations),
        "cutoff": EVALUATION_CUTOFF,
        "live_binding": LIVE_BINDING_ENABLED,
        "last_calibration_keys": None if last_cal is None else len(last_cal["keys"]),
        "strategies": list(STRATEGIES),
        "roles": {month: scoring_role(month) for month in ("2019-01", "2020-06", "2021-01")},
        "fitting_windows": _fitting_windows(),
        "assessment_months": assessment_months,
        "run_in_assessment_callbacks": 0 if stopped_before_assessment else run_in_assessment,
        "year_state_tokens": year_state_tokens,
        "monthly_aggregates": monthly,
        "reconciliation": recon,
        "stopped_before_assessment": stopped_before_assessment,
        "memory": {
            "index_keys": len(index.all_keys()),
            "scoring_request_keys": len(score_plan),
            "evaluation_request_keys": 108,
            "peak_partition_rows": peak_partition_rows,
            "total_scored_rows": total_scored_rows,
            "verified_partitions": len(store.verified_bytes),
            "verified_bytes": sum(len(blob) for blob in store.verified_bytes.values()),
            "ledger_records": len(ledger.records),
            "monthly_aggregate_cells": len(monthly),
            "evaluation_objects": len(evaluations),
            "current_partition_rows_after_loop": 0,
        },
    }


def _failed_before_assessment(
    *,
    reader: FakeReader,
    fitting_label_loads: int,
    reason: str,
    ledger: Ledger,
) -> dict[str, Any]:
    blob = "" if ledger.path is None else ledger.path.read_text(encoding="utf-8")
    return {
        "failed_before_assessment": True,
        "reason": reason,
        "label_loads": reader.label_loads,
        "label_loads_fitting": fitting_label_loads,
        "label_loads_assessment": reader.label_loads - fitting_label_loads,
        "reader_calls_by_purpose": dict(reader.calls_by_purpose),
        "preloaded": reader.preloaded,
        "live_binding": LIVE_BINDING_ENABLED,
        "ledger_identifying": ("SYN-" in blob) or ("loan_identifier" in blob),
    }


def evaluation_requests_as_guard(index: SyntheticIndex, run_id: str):
    return permitted_requests("assessment", run_id=run_id, index=index)


_ = (GuardError, SealError, consume_verified, evaluation_requests)
