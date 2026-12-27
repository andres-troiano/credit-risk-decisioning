"""Inert M5 request plans. M5.2 derives them and never invokes fitting or scoring."""

from __future__ import annotations

from typing import Any

from credit_risk.held_out_evaluation.m51_calendar import (
    evaluation_requests,
    scoring_requests,
    update_schedule,
)
from credit_risk.held_out_evaluation.m51_contract import PRIMARY_ALIASES, UPDATE_YEARS
from credit_risk.held_out_evaluation.m52_contract import FORBIDDEN_CAPABILITIES


def derive_inert_plans() -> dict[str, Any]:
    training = []
    calibration = []
    for year in UPDATE_YEARS:
        schedule = update_schedule(year)
        training.append(
            {
                "purpose": "training",
                "launch": 2019,
                "update_year": year,
                "window": f"{schedule.train_start}/{schedule.train_end}",
                "n_months": len(schedule.train_months),
                "reader_granularity": "one_callback_per_update_year",
                "invoked": False,
            }
        )
        calibration.append(
            {
                "purpose": "calibration",
                "launch": 2019,
                "update_year": year,
                "window": f"{schedule.cal_start}/{schedule.cal_end}",
                "n_months": len(schedule.cal_months),
                "reader_granularity": "one_callback_per_update_year",
                "shared_keys_with_training": False,
                "invoked": False,
            }
        )
    scoring = scoring_requests()
    evaluation = evaluation_requests()
    return {
        "training_windows": training,
        "calibration_windows": calibration,
        "n_training_callbacks": 5,
        "n_calibration_callbacks": 5,
        "n_monthly_pools": 60,
        "n_month_recipe_partitions": 180,
        "n_evaluation_requests": 108,
        "evaluation_arms_together": ["F", "C", "R"],
        "scoring_requests": len(scoring),
        "evaluation_request_keys": len(evaluation),
        "recipes": list(PRIMARY_ALIASES),
        "shared_reads": {
            "training_and_calibration": "separate windows; no shared fitting callback",
            "scoring": "month-recipe partitions; no labels",
            "evaluation": "one request per reserved month and recipe with all three arms",
        },
        "m51_fitting_callback_reconciliation": {
            "training_callbacks": 5,
            "calibration_callbacks": 5,
            "note": "M5.1 reported fitting labels without listing these callback counts",
        },
        "invoked": {
            "training": 0,
            "calibration": 0,
            "scoring": 0,
            "assessment": 0,
        },
        "absent_capabilities": list(FORBIDDEN_CAPABILITIES),
    }
