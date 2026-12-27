"""M4.1 outcome-free selection on a complete monthly eligible pool."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from typing import Any

from credit_risk.portfolio_decisioning.m41_calendar import reject_launch_month_before_read
from credit_risk.portfolio_decisioning.m41_contract import (
    ALIAS_FAMILY,
    ALIAS_SPECIFICATION,
    CANDIDATE_FIELDS,
    CONTRACT_VERSION,
    POLICIES,
    PRIMARY_ALIASES,
    SAFEGUARD_VERSION,
    STRATEGIES,
    CandidateRecord,
    ContractError,
    DecisionRecord,
    IntegrityError,
    PayoffSchedule,
    PolicyConfig,
    canonical_loan_key,
    declared_decimal,
    declared_proportion,
    parse_upb,
    reject_future_fields,
    require_alias_identity,
    require_finite_margin,
    require_saved_probability,
    shortest_roundtrip_decimal,
)
from credit_risk.temporal_robustness.m31_access import is_control_month


def quota_size(q: Any, n_eligible: int) -> int:
    if n_eligible < 0:
        raise ContractError("eligible count cannot be negative")
    declared = declared_proportion(q, "q")
    numerator, denominator = declared.as_integer_ratio()
    return (numerator * n_eligible) // denominator


def probability_decimal(probability: float) -> Decimal:
    return shortest_roundtrip_decimal(probability)


def modeled_value(probability: float, gain: Decimal, loss: Decimal) -> Decimal:
    p = probability_decimal(probability)
    return (Decimal("1") - p) * gain - p * loss


def break_even_probability(gain: Decimal, loss: Decimal) -> Decimal | None:
    total = gain + loss
    if total == 0:
        return None
    return gain / total


def absolute_selects(probability: float, tau: Any) -> bool:
    return probability_decimal(probability) < declared_proportion(tau, "tau")


def scenario_selects(probability: float, gain: Decimal, loss: Decimal) -> bool:
    if gain == 0 and loss == 0:
        return False
    p = probability_decimal(probability)
    selected = p * (gain + loss) < gain
    value_positive = modeled_value(probability, gain, loss) > 0
    if selected != value_positive:
        raise ContractError("scenario value and exact payoff comparison disagree")
    return selected


def near_band_flag(probability: float, tau: Any, low: Any, high: Any) -> bool:
    tau_declared = declared_proportion(tau, "tau")
    lower = declared_decimal(low, "near-band low") * tau_declared
    upper = declared_decimal(high, "near-band high") * tau_declared
    p = probability_decimal(probability)
    return lower <= p <= upper


def parse_candidate(row: Mapping[str, Any]) -> CandidateRecord:
    reject_future_fields(row)
    missing = [name for name in CANDIDATE_FIELDS if name not in row]
    if missing:
        raise IntegrityError("candidate row is missing required fields")
    strategy = str(row["strategy"])
    if strategy not in STRATEGIES:
        raise IntegrityError("candidate strategy is not declared")
    recipe = str(row["recipe"])
    family = str(row["family"])
    specification = str(row["specification"])
    require_alias_identity(recipe=recipe, family=family, specification=specification)
    launch = int(row["launch"])
    month = reject_launch_month_before_read(launch, str(row["decision_month"]))
    if str(row.get("safeguard_version") or "") != SAFEGUARD_VERSION:
        raise IntegrityError("candidate safeguard version mismatch")
    return CandidateRecord(
        loan_identifier=canonical_loan_key(row["loan_identifier"]),
        decision_month=month,
        launch=launch,
        family=family,
        specification=specification,
        recipe=recipe,
        strategy=strategy,
        scheduled_update=int(row["scheduled_update"]),
        effective_base_update=int(row["effective_base_update"]),
        effective_mapping_update=int(row["effective_mapping_update"]),
        oriented_margin=require_finite_margin(row["oriented_margin"]),
        predicted_probability=require_saved_probability(row["predicted_probability"]),
        entry_upb=parse_upb(row["entry_upb"]),
        safeguard_version=SAFEGUARD_VERSION,
    )


def _eligible_keys(keys: Iterable[tuple[str, str]], month: str) -> tuple[tuple[str, str], ...]:
    ordered: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    loan_months: dict[str, str] = {}
    for loan_identifier, decision_month in keys:
        key = (canonical_loan_key(loan_identifier), str(decision_month))
        if key[1] != month:
            raise IntegrityError("eligible key month does not match the partition")
        if key in seen:
            raise IntegrityError("eligible key is duplicated")
        seen.add(key)
        previous = loan_months.get(key[0])
        if previous is not None and previous != key[1]:
            raise IntegrityError("loan appears at more than one decision month")
        loan_months[key[0]] = key[1]
        ordered.append(key)
    if not ordered:
        raise IntegrityError("eligible key set is empty")
    return tuple(ordered)


def validate_candidate_coverage(
    rows: Sequence[CandidateRecord],
    *,
    eligible_keys: Sequence[tuple[str, str]],
    month: str,
    launch: int,
    recipe: str,
    strategy: str,
) -> tuple[CandidateRecord, ...]:
    expected = set(_eligible_keys(eligible_keys, month))
    observed: dict[tuple[str, str], CandidateRecord] = {}
    upb_by_key: dict[tuple[str, str], Any] = {}
    for row in rows:
        if row.decision_month != month or row.launch != launch:
            raise IntegrityError("candidate scope does not match the requested partition")
        if row.recipe != recipe or row.strategy != strategy:
            raise IntegrityError("candidate recipe or strategy does not match the requested unit")
        key = row.key()
        if key in observed:
            raise IntegrityError("candidate key is duplicated")
        observed[key] = row
        upb_by_key[key] = row.entry_upb
    if set(observed) != expected:
        raise IntegrityError("candidate coverage does not match the independent eligible key set")
    return tuple(observed[key] for key in sorted(expected, key=lambda item: item[0]))


def _safeguard_ties(rows: Sequence[CandidateRecord]) -> set[str]:
    by_probability: dict[float, list[str]] = defaultdict(list)
    for row in rows:
        by_probability[row.predicted_probability].append(row.loan_identifier)
    tied: set[str] = set()
    for keys in by_probability.values():
        if len(keys) > 1:
            tied.update(keys)
    return tied


def _quota_selection(
    rows: Sequence[CandidateRecord],
    q: Any,
) -> tuple[set[str], int, set[str]]:
    n_eligible = len(rows)
    k = quota_size(q, n_eligible)
    ordered = sorted(rows, key=lambda row: (row.oriented_margin, row.loan_identifier))
    selected = {row.loan_identifier for row in ordered[:k]}
    boundary: set[str] = set()
    if 0 < k < n_eligible:
        left = ordered[k - 1]
        right = ordered[k]
        if left.oriented_margin == right.oriented_margin:
            boundary.add(left.loan_identifier)
            boundary.add(right.loan_identifier)
            for row in ordered:
                if row.oriented_margin == left.oriented_margin:
                    boundary.add(row.loan_identifier)
    return selected, k, boundary


def select_pool(
    rows: Sequence[CandidateRecord],
    *,
    policy: PolicyConfig,
    policy_id: str,
    schedule: PayoffSchedule | None = None,
    explicit_payoffs: Mapping[str, tuple[Decimal, Decimal]] | None = None,
) -> tuple[DecisionRecord, ...]:
    if policy_id not in POLICIES:
        raise ContractError("policy is not declared")
    if not rows:
        raise IntegrityError("cannot select from an empty pool")
    month = rows[0].decision_month
    launch = rows[0].launch
    payoff = policy.schedule() if schedule is None else schedule
    safeguard_tied = _safeguard_ties(rows)
    quota_selected: set[str] = set()
    quota_k: int | None = None
    boundary: set[str] = set()
    if policy_id == "fixed_share":
        quota_selected, quota_k, boundary = _quota_selection(rows, policy.q_declared)
    decisions: list[DecisionRecord] = []
    for row in rows:
        if explicit_payoffs is not None and row.loan_identifier in explicit_payoffs:
            gain, loss = explicit_payoffs[row.loan_identifier]
        else:
            gain, loss = payoff.terms(row.entry_upb)
        if policy_id == "absolute_risk_limit":
            selected = absolute_selects(row.predicted_probability, policy.tau_declared)
        elif policy_id == "fixed_share":
            selected = row.loan_identifier in quota_selected
        else:
            selected = scenario_selects(row.predicted_probability, gain, loss)
        carry = (
            row.effective_base_update != row.scheduled_update
            or row.effective_mapping_update != row.scheduled_update
        )
        decisions.append(
            DecisionRecord(
                candidate=row,
                policy_id=policy_id,
                selected=selected,
                quota_k=quota_k,
                boundary_tie=row.loan_identifier in boundary,
                safeguard_probability_tie=row.loan_identifier in safeguard_tied,
                scenario_id=payoff.scenario_id,
                gain=gain,
                loss=loss,
                near_band=near_band_flag(
                    row.predicted_probability,
                    policy.tau_declared,
                    policy.near_band_low,
                    policy.near_band_high,
                ),
                below_tau=absolute_selects(row.predicted_probability, policy.tau_declared),
                control_month=is_control_month(launch, month),
                carry_forward=carry,
                contract_version=CONTRACT_VERSION,
                policy_tau=policy.tau,
                policy_q=policy.q,
            )
        )
    if policy_id == "fixed_share":
        n_selected = sum(1 for item in decisions if item.selected)
        if n_selected != quota_k:
            raise IntegrityError("fixed-share quota was not filled exactly")
    decisions.sort(key=lambda item: item.candidate.loan_identifier)
    return tuple(decisions)


def assert_strategy_invariants(
    by_strategy: Mapping[str, Sequence[CandidateRecord]],
    *,
    launch_year: bool,
) -> None:
    if set(by_strategy) != set(STRATEGIES):
        raise IntegrityError("strategy coverage is incomplete")
    keys = None
    frozen = {row.loan_identifier: row for row in by_strategy["F"]}
    recal = {row.loan_identifier: row for row in by_strategy["C"]}
    retrained = {row.loan_identifier: row for row in by_strategy["R"]}
    if set(frozen) != set(recal) or set(frozen) != set(retrained):
        raise IntegrityError("F/C/R keys do not match")
    keys = set(frozen)
    for loan_identifier in keys:
        f_row = frozen[loan_identifier]
        c_row = recal[loan_identifier]
        r_row = retrained[loan_identifier]
        if f_row.oriented_margin != c_row.oriented_margin:
            raise IntegrityError("F and C oriented margins must remain equal")
        if f_row.entry_upb != c_row.entry_upb or f_row.entry_upb != r_row.entry_upb:
            raise IntegrityError("strategy exposure does not match")
        if launch_year:
            if not (
                f_row.oriented_margin == r_row.oriented_margin
                and f_row.predicted_probability == c_row.predicted_probability
                and f_row.predicted_probability == r_row.predicted_probability
            ):
                raise IntegrityError("launch-year F/C/R predictions must be identical")


def assert_fc_quota_identity(
    decisions_f: Sequence[DecisionRecord],
    decisions_c: Sequence[DecisionRecord],
) -> None:
    selected_f = tuple(item.candidate.loan_identifier for item in decisions_f if item.selected)
    selected_c = tuple(item.candidate.loan_identifier for item in decisions_c if item.selected)
    if selected_f != selected_c:
        raise IntegrityError("F and C fixed-share membership must match exactly")


def ranking_margin(row: CandidateRecord) -> float:
    """F and C rank on the original margin; R ranks on its own fitted margin."""
    if row.strategy in {"F", "C", "R"}:
        return row.oriented_margin
    raise ContractError("unknown strategy")


PRIMARY_RECIPE_SET = frozenset(PRIMARY_ALIASES)
_ = (ALIAS_FAMILY, ALIAS_SPECIFICATION)
