"""M4.1 portfolio metrics and direct unresolved-label bounds.

Membership is frozen before outcomes. Positive contrasts favor B.
Value is B minus A. Selected rates are A minus B.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from credit_risk.portfolio_decisioning.m41_contract import (
    COMPARE_ATOL,
    ENDPOINT_ZERO_ATOL,
    MEMBERSHIP_GROUPS,
    ORDERED_PAIRS,
    OUTCOME_STATES,
    PAIR_LABELS,
    ContractError,
    DecisionRecord,
    IntegrityError,
    OutcomeRecord,
    format_decimal,
    membership_group,
    parse_upb,
)


class EvaluationError(ContractError):
    """Safe evaluation failure. Messages never include row contents."""


def classify_interval(lower: float | None, upper: float | None, *, atol: float = ENDPOINT_ZERO_ATOL) -> str:
    if lower is None or upper is None:
        return "undefined"
    if abs(lower) <= atol and abs(upper) <= atol:
        return "collapsed_zero"
    if lower > atol:
        return "strictly_positive"
    if upper < -atol:
        return "strictly_negative"
    if abs(lower) <= atol or abs(upper) <= atol:
        return "touching_zero"
    if lower < -atol and upper > atol:
        return "straddling_zero"
    raise EvaluationError("interval endpoints could not be classified")


def _float(value: Decimal | float | int) -> float:
    return float(value)


def parse_outcome(row: Mapping[str, Any] | OutcomeRecord) -> OutcomeRecord:
    if isinstance(row, OutcomeRecord):
        record = row
    else:
        record = OutcomeRecord(
            loan_identifier=str(row["loan_identifier"]),
            decision_month=str(row["decision_month"]),
            outcome_state=str(row["outcome_state"]),
            binary_label=None if row.get("binary_label") in {None, "", "null"} else int(row["binary_label"]),
            mature=bool(row.get("mature", True)),
        )
    if not record.mature:
        raise EvaluationError("immature outcome cannot enter evaluation")
    if record.outcome_state not in OUTCOME_STATES:
        raise EvaluationError("outcome state is not declared")
    if record.outcome_state == "U":
        if record.binary_label is not None:
            raise EvaluationError("unresolved outcome must keep a null label")
    else:
        expected = 1 if record.outcome_state == "E" else 0
        if record.binary_label != expected:
            raise EvaluationError("resolved label does not match the outcome state")
    return record


@dataclass
class GroupStats:
    n_e: int = 0
    n_n: int = 0
    n_u: int = 0
    upb_e: Decimal = Decimal("0")
    upb_n: Decimal = Decimal("0")
    upb_u: Decimal = Decimal("0")

    def add(self, state: str, upb: Decimal) -> None:
        if state == "E":
            self.n_e += 1
            self.upb_e += upb
        elif state == "N":
            self.n_n += 1
            self.upb_n += upb
        elif state == "U":
            self.n_u += 1
            self.upb_u += upb
        else:
            raise EvaluationError("outcome state is not declared")

    def merge(self, other: GroupStats) -> None:
        self.n_e += other.n_e
        self.n_n += other.n_n
        self.n_u += other.n_u
        self.upb_e += other.upb_e
        self.upb_n += other.upb_n
        self.upb_u += other.upb_u

    @property
    def n_resolved(self) -> int:
        return self.n_e + self.n_n

    @property
    def n_eligible(self) -> int:
        return self.n_resolved + self.n_u

    @property
    def upb_resolved(self) -> Decimal:
        return self.upb_e + self.upb_n

    @property
    def upb_eligible(self) -> Decimal:
        return self.upb_resolved + self.upb_u

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_events": self.n_e,
            "n_negatives": self.n_n,
            "n_unresolved": self.n_u,
            "n_resolved": self.n_resolved,
            "n_eligible": self.n_eligible,
            "upb_events": format_decimal(self.upb_e),
            "upb_negatives": format_decimal(self.upb_n),
            "upb_unresolved": format_decimal(self.upb_u),
            "upb_resolved": format_decimal(self.upb_resolved),
            "upb_eligible": format_decimal(self.upb_eligible),
        }


@dataclass
class ArmStats:
    selected: GroupStats = field(default_factory=GroupStats)
    skipped: GroupStats = field(default_factory=GroupStats)
    value_resolved: Decimal = Decimal("0")
    selected_resolved_p_sum: float = 0.0
    selected_resolved_p_upb: Decimal = Decimal("0")
    selected_resolved_event_upb: Decimal = Decimal("0")
    eligible_resolved_p_sum: float = 0.0
    eligible_resolved_p_upb: Decimal = Decimal("0")

    def merge(self, other: ArmStats) -> None:
        self.selected.merge(other.selected)
        self.skipped.merge(other.skipped)
        self.value_resolved += other.value_resolved
        self.selected_resolved_p_sum += other.selected_resolved_p_sum
        self.selected_resolved_p_upb += other.selected_resolved_p_upb
        self.selected_resolved_event_upb += other.selected_resolved_event_upb
        self.eligible_resolved_p_sum += other.eligible_resolved_p_sum
        self.eligible_resolved_p_upb += other.eligible_resolved_p_upb


@dataclass
class PairMonthStats:
    groups: dict[str, GroupStats] = field(
        default_factory=lambda: {name: GroupStats() for name in MEMBERSHIP_GROUPS}
    )
    value_a: Decimal = Decimal("0")
    value_b: Decimal = Decimal("0")
    value_added: Decimal = Decimal("0")
    value_foregone: Decimal = Decimal("0")
    value_resolved_contrast: Decimal = Decimal("0")
    u_added_gain: Decimal = Decimal("0")
    u_added_loss: Decimal = Decimal("0")
    u_dropped_gain: Decimal = Decimal("0")
    u_dropped_loss: Decimal = Decimal("0")
    u_added_n: int = 0
    u_dropped_n: int = 0
    u_added_upb: Decimal = Decimal("0")
    u_dropped_upb: Decimal = Decimal("0")
    eligible: GroupStats = field(default_factory=GroupStats)
    rate_count_resolved_contrast: float = 0.0
    rate_upb_resolved_contrast: Decimal = Decimal("0")
    near_switch_n: int = 0
    far_switch_n: int = 0
    near_switch_upb: Decimal = Decimal("0")
    far_switch_upb: Decimal = Decimal("0")
    abs_p_move_sum: float = 0.0
    n_compared: int = 0
    near_resolved: GroupStats = field(default_factory=GroupStats)
    near_below_tau: GroupStats = field(default_factory=GroupStats)
    near_at_or_above_tau: GroupStats = field(default_factory=GroupStats)
    near_p_sum_a: float = 0.0
    near_p_sum_b: float = 0.0
    near_p_upb_a: Decimal = Decimal("0")
    near_p_upb_b: Decimal = Decimal("0")

    def merge(self, other: PairMonthStats) -> None:
        for name in MEMBERSHIP_GROUPS:
            self.groups[name].merge(other.groups[name])
        self.value_a += other.value_a
        self.value_b += other.value_b
        self.value_added += other.value_added
        self.value_foregone += other.value_foregone
        self.value_resolved_contrast += other.value_resolved_contrast
        self.u_added_gain += other.u_added_gain
        self.u_added_loss += other.u_added_loss
        self.u_dropped_gain += other.u_dropped_gain
        self.u_dropped_loss += other.u_dropped_loss
        self.u_added_n += other.u_added_n
        self.u_dropped_n += other.u_dropped_n
        self.u_added_upb += other.u_added_upb
        self.u_dropped_upb += other.u_dropped_upb
        self.eligible.merge(other.eligible)
        self.rate_count_resolved_contrast += other.rate_count_resolved_contrast
        self.rate_upb_resolved_contrast += other.rate_upb_resolved_contrast
        self.near_switch_n += other.near_switch_n
        self.far_switch_n += other.far_switch_n
        self.near_switch_upb += other.near_switch_upb
        self.far_switch_upb += other.far_switch_upb
        self.abs_p_move_sum += other.abs_p_move_sum
        self.n_compared += other.n_compared
        self.near_resolved.merge(other.near_resolved)
        self.near_below_tau.merge(other.near_below_tau)
        self.near_at_or_above_tau.merge(other.near_at_or_above_tau)
        self.near_p_sum_a += other.near_p_sum_a
        self.near_p_sum_b += other.near_p_sum_b
        self.near_p_upb_a += other.near_p_upb_a
        self.near_p_upb_b += other.near_p_upb_b


def _rate(numerator: Decimal | int | float, denominator: Decimal | int | float, empty_reason: str) -> dict[str, Any]:
    den = Decimal(str(denominator)) if not isinstance(denominator, Decimal) else denominator
    num = Decimal(str(numerator)) if not isinstance(numerator, Decimal) else numerator
    if den == 0:
        return {"value": None, "available": False, "reason": empty_reason, "numerator": _float(num), "denominator": 0.0}
    if num == 0 and den > 0:
        return {
            "value": 0.0,
            "available": True,
            "reason": None,
            "numerator": 0.0,
            "denominator": _float(den),
            "observed_zero": True,
        }
    return {
        "value": _float(num / den),
        "available": True,
        "reason": None,
        "numerator": _float(num),
        "denominator": _float(den),
        "observed_zero": False,
    }


def _incidence(stats: GroupStats, weighting: str) -> dict[str, Any]:
    if weighting == "count":
        resolved_den = stats.n_resolved
        full_den = stats.n_eligible
        events = stats.n_e
        unresolved = stats.n_u
        no_support = "no_resolved_support" if stats.n_eligible > 0 else "empty_pool"
    else:
        resolved_den = stats.upb_resolved
        full_den = stats.upb_eligible
        events = stats.upb_e
        unresolved = stats.upb_u
        no_support = "no_resolved_support" if stats.upb_eligible > 0 else "empty_pool"
    resolved = _rate(events, resolved_den, no_support if resolved_den == 0 else "zero_denominator")
    if full_den == 0:
        bounds = {"lower": None, "upper": None, "available": False, "reason": "empty_pool"}
    else:
        bounds = {
            "lower": _float(Decimal(str(events)) / Decimal(str(full_den))),
            "upper": _float((Decimal(str(events)) + Decimal(str(unresolved))) / Decimal(str(full_den))),
            "available": True,
            "reason": None,
        }
    return {"resolved": resolved, "full_bounds": bounds, "support": stats.to_dict()}


def _selected_rate(arm: ArmStats, weighting: str, *, resolved: bool) -> dict[str, Any]:
    stats = arm.selected
    if weighting == "count":
        if resolved:
            den = stats.n_resolved
            num = stats.n_e
            reason = "empty_portfolio" if (stats.n_eligible == 0) else "no_resolved_support"
        else:
            den = stats.n_eligible
            num = stats.n_e
            reason = "empty_portfolio"
    else:
        if resolved:
            den = stats.upb_resolved
            num = stats.upb_e
            reason = "empty_portfolio" if stats.upb_eligible == 0 else "no_resolved_support"
        else:
            den = stats.upb_eligible
            num = stats.upb_e
            reason = "empty_portfolio"
    return _rate(num, den, reason)


def value_contribution(selected_a: bool, selected_b: bool, gain: Decimal, loss: Decimal, y: int) -> Decimal:
    payoff = (gain if y == 0 else -loss)
    return (int(selected_b) - int(selected_a)) * payoff


def _u_value_extrema(stats: PairMonthStats) -> tuple[Decimal, Decimal, Decimal]:
    # added: y=0 -> +G, y=1 -> -L; dropped: y=0 -> -G, y=1 -> +L
    min_sum = (-stats.u_added_loss) + (-stats.u_dropped_gain)
    max_sum = (stats.u_added_gain) + (stats.u_dropped_loss)
    width = (stats.u_added_gain + stats.u_added_loss) + (stats.u_dropped_gain + stats.u_dropped_loss)
    return min_sum, max_sum, width


def _rate_u_extrema(
    stats: PairMonthStats,
    arm_a: ArmStats,
    arm_b: ArmStats,
    weighting: str,
) -> tuple[float | None, float | None, str | None]:
    if weighting == "count":
        w_a = Decimal(arm_a.selected.n_eligible)
        w_b = Decimal(arm_b.selected.n_eligible)
    else:
        w_a = arm_a.selected.upb_eligible
        w_b = arm_b.selected.upb_eligible
    if w_a == 0 or w_b == 0:
        reason = "empty_portfolio" if (w_a == 0 or w_b == 0) else "zero_denominator"
        return None, None, reason
    # y=0 contributes 0. y=1 contribution depends on membership and weights.
    min_extra = Decimal("0")
    max_extra = Decimal("0")
    unresolved_groups = {
        "both": stats.groups["both"],
        "added": stats.groups["added"],
        "dropped": stats.groups["dropped"],
        "neither": stats.groups["neither"],
    }
    membership = {
        "both": (1, 1),
        "added": (0, 1),
        "dropped": (1, 0),
        "neither": (0, 0),
    }
    for name, group in unresolved_groups.items():
        a_j, b_j = membership[name]
        unit = Decimal(a_j) / w_a - Decimal(b_j) / w_b
        if weighting == "count":
            total_one = unit * Decimal(group.n_u)
        else:
            total_one = unit * group.upb_u
        lo = min(Decimal("0"), total_one)
        hi = max(Decimal("0"), total_one)
        min_extra += lo
        max_extra += hi
    resolved = (
        Decimal(str(stats.rate_count_resolved_contrast))
        if weighting == "count"
        else stats.rate_upb_resolved_contrast
    )
    return _float(resolved + min_extra), _float(resolved + max_extra), None


def finalize_arm(arm: ArmStats, eligible: GroupStats) -> dict[str, Any]:
    selected_n = arm.selected.n_eligible
    skipped_n = arm.skipped.n_eligible
    if selected_n + skipped_n != eligible.n_eligible:
        raise EvaluationError("selected and skipped counts do not reconcile to the eligible pool")
    if arm.selected.upb_eligible + arm.skipped.upb_eligible != eligible.upb_eligible:
        raise EvaluationError("selected and skipped UPB do not reconcile to the eligible pool")
    coverage_count = _rate(selected_n, eligible.n_eligible, "empty_pool")
    coverage_upb = _rate(arm.selected.upb_eligible, eligible.upb_eligible, "empty_pool")
    local_count = None
    local_upb = None
    if arm.selected.n_resolved > 0:
        local_count = arm.selected_resolved_p_sum / arm.selected.n_resolved
    if arm.selected.upb_resolved > 0:
        local_upb = _float(arm.selected_resolved_p_upb / arm.selected.upb_resolved)
    return {
        "selected": arm.selected.to_dict(),
        "skipped": arm.skipped.to_dict(),
        "selection_share_count": coverage_count,
        "selection_share_upb": coverage_upb,
        "resolved_rate_count": _selected_rate(arm, "count", resolved=True),
        "resolved_rate_upb": _selected_rate(arm, "upb", resolved=True),
        "incidence_count": _incidence(arm.selected, "count"),
        "incidence_upb": _incidence(arm.selected, "upb"),
        "scenario_value_resolved": format_decimal(arm.value_resolved),
        "local_mean_p_count": local_count,
        "local_mean_p_upb": local_upb,
        "local_observed_count": _selected_rate(arm, "count", resolved=True),
        "local_observed_upb": _selected_rate(arm, "upb", resolved=True),
        "empty_selection": selected_n == 0,
        "total_value_if_empty": "0" if selected_n == 0 else None,
    }


def finalize_pair(stats: PairMonthStats, arm_a: ArmStats, arm_b: ArmStats) -> dict[str, Any]:
    recon_n = sum(stats.groups[name].n_eligible for name in MEMBERSHIP_GROUPS)
    recon_upb = sum((stats.groups[name].upb_eligible for name in MEMBERSHIP_GROUPS), Decimal("0"))
    if recon_n != stats.eligible.n_eligible or recon_upb != stats.eligible.upb_eligible:
        raise EvaluationError("membership groups do not reconcile to the eligible pool")
    selected_a = stats.groups["both"].n_eligible + stats.groups["dropped"].n_eligible
    selected_b = stats.groups["both"].n_eligible + stats.groups["added"].n_eligible
    if selected_a != arm_a.selected.n_eligible or selected_b != arm_b.selected.n_eligible:
        raise EvaluationError("membership groups do not reconcile to both portfolios")
    added = stats.groups["added"].n_eligible
    dropped = stats.groups["dropped"].n_eligible
    net = added - dropped
    min_u, max_u, width = _u_value_extrema(stats)
    resolved = stats.value_resolved_contrast
    lower = resolved + min_u
    upper = resolved + max_u
    if abs((upper - lower) - width) > Decimal("0"):
        # Decimal identity should be exact.
        if upper - lower != width:
            raise EvaluationError("scenario-value width identity failed")
    o_upb = stats.eligible.upb_resolved
    d_upb = stats.eligible.upb_eligible
    value = {
        "arm_a_resolved": format_decimal(stats.value_a),
        "arm_b_resolved": format_decimal(stats.value_b),
        "added_resolved": format_decimal(stats.value_added),
        "foregone_resolved": format_decimal(stats.value_foregone),
        "contrast_resolved": format_decimal(resolved),
        "contrast_lower": format_decimal(lower),
        "contrast_upper": format_decimal(upper),
        "width": format_decimal(width),
        "normalized_resolved": None if o_upb == 0 else _float(resolved / o_upb),
        "normalized_lower": None if d_upb == 0 else _float(lower / d_upb),
        "normalized_upper": None if d_upb == 0 else _float(upper / d_upb),
        "normalized_reason": None if d_upb > 0 else "empty_pool",
        "u_switches": {
            "added_n": stats.u_added_n,
            "dropped_n": stats.u_dropped_n,
            "added_upb": format_decimal(stats.u_added_upb),
            "dropped_upb": format_decimal(stats.u_dropped_upb),
        },
        "interval_class": classify_interval(_float(lower), _float(upper)),
        "sign_before_rounding": 0 if resolved == 0 else (1 if resolved > 0 else -1),
    }
    rate_count = _finalize_rate_contrast(stats, arm_a, arm_b, "count")
    rate_upb = _finalize_rate_contrast(stats, arm_a, arm_b, "upb")
    switched_upb = stats.near_switch_upb + stats.far_switch_upb
    return {
        "groups": {name: stats.groups[name].to_dict() for name in MEMBERSHIP_GROUPS},
        "gross_switches": added + dropped,
        "net_count_change": net,
        "added_upb": format_decimal(stats.groups["added"].upb_eligible),
        "dropped_upb": format_decimal(stats.groups["dropped"].upb_eligible),
        "net_upb_change": format_decimal(stats.groups["added"].upb_eligible - stats.groups["dropped"].upb_eligible),
        "value_b_minus_a": value,
        "rate_count_a_minus_b": rate_count,
        "rate_upb_a_minus_b": rate_upb,
        "near_far": {
            "near_switch_n": stats.near_switch_n,
            "far_switch_n": stats.far_switch_n,
            "near_switch_upb": format_decimal(stats.near_switch_upb),
            "far_switch_upb": format_decimal(stats.far_switch_upb),
            "near_share_of_switched_upb": None
            if switched_upb == 0
            else _float(stats.near_switch_upb / switched_upb),
            "abs_probability_movement_mean": None
            if stats.n_compared == 0
            else stats.abs_p_move_sum / stats.n_compared,
            "near_resolved": stats.near_resolved.to_dict(),
            "near_below_tau": stats.near_below_tau.to_dict(),
            "near_at_or_above_tau": stats.near_at_or_above_tau.to_dict(),
            "near_mean_p_a": None
            if stats.near_resolved.n_resolved == 0
            else stats.near_p_sum_a / stats.near_resolved.n_resolved,
            "near_mean_p_b": None
            if stats.near_resolved.n_resolved == 0
            else stats.near_p_sum_b / stats.near_resolved.n_resolved,
        },
        "eligible": stats.eligible.to_dict(),
        "eligible_incidence_count": _incidence(stats.eligible, "count"),
        "eligible_incidence_upb": _incidence(stats.eligible, "upb"),
    }


def _finalize_rate_contrast(
    stats: PairMonthStats,
    arm_a: ArmStats,
    arm_b: ArmStats,
    weighting: str,
) -> dict[str, Any]:
    resolved_a = _selected_rate(arm_a, weighting, resolved=True)
    resolved_b = _selected_rate(arm_b, weighting, resolved=True)
    if not resolved_a["available"] or not resolved_b["available"]:
        resolved_contrast = {
            "value": None,
            "available": False,
            "reason": resolved_a["reason"] or resolved_b["reason"],
        }
    else:
        resolved_contrast = {
            "value": resolved_a["value"] - resolved_b["value"],
            "available": True,
            "reason": None,
        }
    lower, upper, reason = _rate_u_extrema(stats, arm_a, arm_b, weighting)
    if weighting == "count":
        w_a = arm_a.selected.n_eligible
        w_b = arm_b.selected.n_eligible
        resolved_num = stats.rate_count_resolved_contrast
    else:
        w_a = arm_a.selected.upb_eligible
        w_b = arm_b.selected.upb_eligible
        resolved_num = _float(stats.rate_upb_resolved_contrast)
    return {
        "resolved_rate_a": resolved_a,
        "resolved_rate_b": resolved_b,
        "resolved_contrast_own_denominators": resolved_contrast,
        "full_W_a": w_a if weighting == "count" else format_decimal(w_a),
        "full_W_b": w_b if weighting == "count" else format_decimal(w_b),
        "resolved_contribution_full_denominators": resolved_num,
        "lower": lower,
        "upper": upper,
        "available": reason is None,
        "reason": reason,
        "interval_class": classify_interval(lower, upper) if reason is None else "undefined",
        "endpoint_tie": lower is not None and upper is not None and abs(lower - upper) <= COMPARE_ATOL,
    }


def _outcome_y(record: OutcomeRecord) -> int | None:
    if record.outcome_state == "U":
        return None
    return int(record.binary_label or 0)


def accumulate_month(
    *,
    decisions_a: Sequence[DecisionRecord],
    decisions_b: Sequence[DecisionRecord],
    outcomes: Mapping[tuple[str, str], OutcomeRecord],
) -> tuple[ArmStats, ArmStats, PairMonthStats, GroupStats]:
    if len(decisions_a) != len(decisions_b):
        raise EvaluationError("paired decision pools have different sizes")
    by_a = {item.candidate.loan_identifier: item for item in decisions_a}
    by_b = {item.candidate.loan_identifier: item for item in decisions_b}
    if set(by_a) != set(by_b):
        raise EvaluationError("paired decision keys do not match")
    arm_a = ArmStats()
    arm_b = ArmStats()
    pair = PairMonthStats()
    eligible = GroupStats()
    for key in sorted(by_a):
        left = by_a[key]
        right = by_b[key]
        if left.candidate.entry_upb != right.candidate.entry_upb:
            raise EvaluationError("paired exposure does not match")
        if left.gain != right.gain or left.loss != right.loss:
            raise EvaluationError("paired payoff terms do not match")
        outcome_key = left.candidate.key()
        if outcome_key not in outcomes:
            raise EvaluationError("outcome coverage is incomplete")
        outcome = outcomes[outcome_key]
        upb = left.candidate.entry_upb
        eligible.add(outcome.outcome_state, upb)
        pair.eligible.add(outcome.outcome_state, upb)
        group = membership_group(left.selected, right.selected)
        pair.groups[group].add(outcome.outcome_state, upb)
        y = _outcome_y(outcome)
        p_a = left.candidate.predicted_probability
        p_b = right.candidate.predicted_probability
        pair.abs_p_move_sum += abs(p_b - p_a)
        pair.n_compared += 1
        switched = left.selected != right.selected
        near = left.near_band  # A-based band
        if switched:
            if near:
                pair.near_switch_n += 1
                pair.near_switch_upb += upb
            else:
                pair.far_switch_n += 1
                pair.far_switch_upb += upb
        if near and y is not None:
            pair.near_resolved.add(outcome.outcome_state, upb)
            pair.near_p_sum_a += p_a
            pair.near_p_sum_b += p_b
            pair.near_p_upb_a += Decimal.from_float(p_a) * upb
            pair.near_p_upb_b += Decimal.from_float(p_b) * upb
            if left.below_tau:
                pair.near_below_tau.add(outcome.outcome_state, upb)
            else:
                pair.near_at_or_above_tau.add(outcome.outcome_state, upb)
        _accumulate_arm(arm_a, left, outcome, y)
        _accumulate_arm(arm_b, right, outcome, y)
        if y is None:
            if group == "added":
                pair.u_added_n += 1
                pair.u_added_upb += upb
                pair.u_added_gain += left.gain
                pair.u_added_loss += left.loss
            elif group == "dropped":
                pair.u_dropped_n += 1
                pair.u_dropped_upb += upb
                pair.u_dropped_gain += left.gain
                pair.u_dropped_loss += left.loss
        else:
            payoff = left.gain if y == 0 else -left.loss
            contrib_a = payoff if left.selected else Decimal("0")
            contrib_b = payoff if right.selected else Decimal("0")
            pair.value_a += contrib_a
            pair.value_b += contrib_b
            contrast = contrib_b - contrib_a
            pair.value_resolved_contrast += contrast
            if group == "added":
                pair.value_added += contrast
            elif group == "dropped":
                pair.value_foregone += -contrast
            # Rate contrast uses full selected denominators later; store numerator pieces
            # after the month W is known. Accumulate y * a and y * w * a instead.
    # Second pass for rate resolved contribution with this month's full W.
    _fill_month_rate_contribution(pair, arm_a, arm_b, by_a, by_b, outcomes)
    return arm_a, arm_b, pair, eligible


def _accumulate_arm(arm: ArmStats, decision: DecisionRecord, outcome: OutcomeRecord, y: int | None) -> None:
    upb = decision.candidate.entry_upb
    target = arm.selected if decision.selected else arm.skipped
    target.add(outcome.outcome_state, upb)
    p = decision.candidate.predicted_probability
    if y is not None:
        arm.eligible_resolved_p_sum += p
        arm.eligible_resolved_p_upb += Decimal.from_float(p) * upb
        if decision.selected:
            arm.selected_resolved_p_sum += p
            arm.selected_resolved_p_upb += Decimal.from_float(p) * upb
            payoff = decision.gain if y == 0 else -decision.loss
            arm.value_resolved += payoff
            if y == 1:
                arm.selected_resolved_event_upb += upb


def _fill_month_rate_contribution(
    pair: PairMonthStats,
    arm_a: ArmStats,
    arm_b: ArmStats,
    by_a: Mapping[str, DecisionRecord],
    by_b: Mapping[str, DecisionRecord],
    outcomes: Mapping[tuple[str, str], OutcomeRecord],
) -> None:
    w_a_count = arm_a.selected.n_eligible
    w_b_count = arm_b.selected.n_eligible
    w_a_upb = arm_a.selected.upb_eligible
    w_b_upb = arm_b.selected.upb_eligible
    count_sum = 0.0
    upb_sum = Decimal("0")
    for key, left in by_a.items():
        right = by_b[key]
        outcome = outcomes[left.candidate.key()]
        y = _outcome_y(outcome)
        if y is None or y == 0:
            continue
        upb = left.candidate.entry_upb
        a_j = 1 if left.selected else 0
        b_j = 1 if right.selected else 0
        if w_a_count > 0 and w_b_count > 0:
            count_sum += (a_j / w_a_count - b_j / w_b_count) * y
        if w_a_upb > 0 and w_b_upb > 0:
            upb_sum += upb * (Decimal(a_j) / w_a_upb - Decimal(b_j) / w_b_upb) * Decimal(y)
    pair.rate_count_resolved_contrast = count_sum
    pair.rate_upb_resolved_contrast = upb_sum


def pool_pair_months(months: Sequence[tuple[ArmStats, ArmStats, PairMonthStats, GroupStats]]) -> tuple[ArmStats, ArmStats, PairMonthStats, GroupStats]:
    """Pool sufficient statistics. Rate W is recomputed from pooled totals, not monthly endpoints."""
    arm_a = ArmStats()
    arm_b = ArmStats()
    pair = PairMonthStats()
    eligible = GroupStats()
    for left, right, month_pair, month_eligible in months:
        arm_a.merge(left)
        arm_b.merge(right)
        pair.merge(month_pair)
        eligible.merge(month_eligible)
    # Recompute pooled resolved rate contribution from pooled W and group event stats.
    _recompute_pooled_rate_contribution(pair, arm_a, arm_b)
    return arm_a, arm_b, pair, eligible


def _recompute_pooled_rate_contribution(pair: PairMonthStats, arm_a: ArmStats, arm_b: ArmStats) -> None:
    w_a_count = arm_a.selected.n_eligible
    w_b_count = arm_b.selected.n_eligible
    w_a_upb = arm_a.selected.upb_eligible
    w_b_upb = arm_b.selected.upb_eligible
    membership = {"both": (1, 1), "added": (0, 1), "dropped": (1, 0), "neither": (0, 0)}
    count_sum = 0.0
    upb_sum = Decimal("0")
    if w_a_count == 0 or w_b_count == 0:
        pair.rate_count_resolved_contrast = 0.0
    else:
        for name, (a_j, b_j) in membership.items():
            events = pair.groups[name].n_e
            count_sum += events * (a_j / w_a_count - b_j / w_b_count)
        pair.rate_count_resolved_contrast = count_sum
    if w_a_upb == 0 or w_b_upb == 0:
        pair.rate_upb_resolved_contrast = Decimal("0")
    else:
        for name, (a_j, b_j) in membership.items():
            events = pair.groups[name].upb_e
            upb_sum += events * (Decimal(a_j) / w_a_upb - Decimal(b_j) / w_b_upb)
        pair.rate_upb_resolved_contrast = upb_sum


def bind_outcomes(
    expected_keys: Sequence[tuple[str, str]],
    records: Sequence[Mapping[str, Any] | OutcomeRecord],
) -> dict[tuple[str, str], OutcomeRecord]:
    expected = list(expected_keys)
    if len(expected) != len(set(expected)):
        raise EvaluationError("expected outcome keys are duplicated")
    observed: dict[tuple[str, str], OutcomeRecord] = {}
    loan_month: dict[str, str] = {}
    for raw in records:
        record = parse_outcome(raw)
        key = record.key()
        if key in observed:
            raise EvaluationError("outcome key is duplicated")
        previous = loan_month.get(record.loan_identifier)
        if previous is not None and previous != record.decision_month:
            raise EvaluationError("loan appears at more than one decision month")
        loan_month[record.loan_identifier] = record.decision_month
        observed[key] = record
    if set(observed) != set(expected):
        raise EvaluationError("outcome coverage does not match the sealed key set")
    return observed


def revalue_selection(
    decisions: Sequence[DecisionRecord],
    outcomes: Mapping[tuple[str, str], OutcomeRecord],
    gain_per_upb: Decimal,
    loss_per_upb: Decimal,
) -> Decimal:
    total = Decimal("0")
    for item in decisions:
        if not item.selected:
            continue
        outcome = outcomes[item.candidate.key()]
        y = _outcome_y(outcome)
        if y is None:
            continue
        gain = gain_per_upb * item.candidate.entry_upb
        loss = loss_per_upb * item.candidate.entry_upb
        total += gain if y == 0 else -loss
    return total


# Keep parse_upb available for callers that import metrics as the evaluation surface.
_ = (ORDERED_PAIRS, PAIR_LABELS, parse_upb)
