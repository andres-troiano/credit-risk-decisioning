"""Map M0.2 follow-up evidence onto eligible loans. Provisional states stay intact."""

from __future__ import annotations

from typing import Any

from credit_risk.feasibility.m03_metrics import truthy


def unresolved_reason(followup: dict[str, Any]) -> str:
    if followup.get("provisional_state") != "unresolved":
        return ""
    if truthy(followup.get("flag_zero_history")):
        return "zero_history"
    if truthy(followup.get("flag_same_month_event_and_exit")):
        return "same_month_event_exit"
    if truthy(followup.get("flag_exit_code_01_unverified")):
        return "exit_01_unverified"
    if truthy(followup.get("flag_other_exit")):
        return "other_exit"
    if truthy(followup.get("flag_missing_months")):
        return "missing_months"
    if truthy(followup.get("flag_conflicting_duplicates")):
        return "conflicting_duplicates"
    return "other"


def primary_label(followup: dict[str, Any]) -> str:
    """Keep M0.2 provisional states. Collisions without an earlier positive stay unresolved."""
    state = followup.get("provisional_state")
    if state not in {"positive", "negative", "unresolved"}:
        return "unresolved"
    return str(state)


def collision_without_earlier_positive(followup: dict[str, Any]) -> bool:
    return truthy(followup.get("flag_same_month_event_and_exit")) and primary_label(followup) != "positive"


def sensitivity_label(followup: dict[str, Any], *, eligible: bool) -> str:
    """Sensitivity only: eligible collisions count as positive. Other unresolved stay unresolved."""
    if eligible and collision_without_earlier_positive(followup):
        return "positive"
    return primary_label(followup)


def early_payoff_negative(followup: dict[str, Any]) -> bool:
    return primary_label(followup) == "negative" and truthy(followup.get("exit_verified_voluntary"))
