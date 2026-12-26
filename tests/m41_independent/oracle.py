"""Independent M4.1 oracle.

Expectations come from SPEC.md by exhaustive shared-label enumeration and
direct sums. This module must not import production selectors or metrics.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from decimal import Decimal
from typing import Any, Iterable, Mapping, Sequence

ZERO = Decimal("0")
ONE = Decimal("1")
ILLUSTRATIVE_SCALE = Decimal("0.10")

ENTRY_MONTH_MIN = "2008-01"
ENTRY_MONTH_MAX = "2018-09"
FOLLOWUP_LIMIT = "2020-09"
EVAL_CUTOFF = "2020-12"

LAUNCHES = (2008, 2010, 2013, 2016)
ALL_RECIPES = ("RCS-01", "WOE-01", "LGB-04", "LIN-01")
PRIMARY_RECIPES = ("RCS-01", "WOE-01", "LGB-04")
PIN_NAMES = (
    "prepared_configuration",
    "seal_configuration",
    "prediction_seal",
    "stage_bind",
)

FORBIDDEN_CANDIDATE_FIELDS = (
    "outcome_state",
    "binary_label",
    "resolution",
    "y",
    "future",
)


def D(value: Any) -> Decimal:
    """Parse exact decimal text, ints, or stored floats."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("boolean is not a decimal quantity")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal.from_float(value)
    if value is None:
        raise TypeError("cannot parse None as Decimal")
    return Decimal(str(value))


def json_number(value: Decimal | None) -> float | None:
    if value is None:
        return None
    return float(value)


def canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def sha256_hex(payload: Any) -> str:
    if isinstance(payload, bytes):
        data = payload
    else:
        data = canonical_json(payload)
    return hashlib.sha256(data).hexdigest()


def month_ok(month: str) -> bool:
    if not isinstance(month, str) or len(month) != 7 or month[4] != "-":
        return False
    year = month[:4]
    mon = month[5:]
    if not (year.isdigit() and mon.isdigit()):
        return False
    m = int(mon)
    return 1 <= m <= 12


def chronology_reject_reason(decision_month: str) -> str | None:
    if not month_ok(decision_month):
        return "malformed_decision_month"
    if decision_month < ENTRY_MONTH_MIN or decision_month > ENTRY_MONTH_MAX:
        return "out_of_range_entry_month"
    return None


def outcome_key(record: Mapping[str, Any]) -> tuple[str, str]:
    return (str(record["loan_identifier"]), str(record["decision_month"]))


def loan_unit(loan: Mapping[str, Any]) -> tuple[str, str]:
    month = str(loan.get("decision_month") or loan.get("month") or "2009-01")
    return (str(loan["key"]), month)


def modeled_payoff(y: int, gain: Decimal, loss: Decimal) -> Decimal:
    if y == 0:
        return gain
    if y == 1:
        return -loss
    raise ValueError("completed labels must be 0 or 1")


def illustrative_payoffs(tau: float, upb: Decimal, scale: Decimal = ILLUSTRATIVE_SCALE) -> tuple[Decimal, Decimal]:
    tau_d = D(tau)
    gain = scale * tau_d * upb
    loss = scale * (ONE - tau_d) * upb
    return gain, loss


def scenario_modeled_value(probability: float, gain: Decimal, loss: Decimal) -> Decimal:
    p = D(probability)
    return (ONE - p) * gain - p * loss


def select_absolute_risk_limit(candidates: Sequence[Mapping[str, Any]], tau: float) -> dict[str, int]:
    membership: dict[str, int] = {}
    for row in candidates:
        key = str(row["loan_identifier"])
        probability = float(row["predicted_probability"])
        membership[key] = 1 if probability < tau else 0
    return membership


def _candidate_sort_key(row: Mapping[str, Any]) -> tuple[float, str]:
    return (float(row["oriented_margin"]), str(row["loan_identifier"]))


def select_fixed_share(
    candidates: Sequence[Mapping[str, Any]], q: float
) -> dict[str, Any]:
    n = len(candidates)
    quota = math.floor(q * n)
    ordered = sorted(candidates, key=_candidate_sort_key)
    selected_rows = ordered[:quota]
    selected = {str(row["loan_identifier"]): 0 for row in candidates}
    for row in selected_rows:
        selected[str(row["loan_identifier"])] = 1

    boundary_tie_keys: list[str] = []
    if 0 < quota < n:
        last_selected = ordered[quota - 1]
        first_skipped = ordered[quota]
        if float(last_selected["oriented_margin"]) == float(first_skipped["oriented_margin"]):
            tied_margin = float(last_selected["oriented_margin"])
            boundary_tie_keys = [
                str(row["loan_identifier"])
                for row in ordered
                if float(row["oriented_margin"]) == tied_margin
            ]

    safeguarded_equal_probability_groups: list[list[str]] = []
    by_p: dict[float, list[str]] = {}
    for row in candidates:
        by_p.setdefault(float(row["predicted_probability"]), []).append(str(row["loan_identifier"]))
    for keys in by_p.values():
        if len(keys) > 1:
            safeguarded_equal_probability_groups.append(sorted(keys))

    return {
        "membership": selected,
        "n_eligible": n,
        "quota": quota,
        "q_times_n": q * n,
        "boundary_tie_keys": boundary_tie_keys,
        "safeguarded_equal_probability_groups": safeguarded_equal_probability_groups,
        "ordered_keys": [str(row["loan_identifier"]) for row in ordered],
    }


def select_scenario_value(
    candidates: Sequence[Mapping[str, Any]],
    payoffs: Mapping[str, Mapping[str, Any]] | None,
    tau: float | None,
    scale: Decimal = ILLUSTRATIVE_SCALE,
) -> dict[str, int]:
    membership: dict[str, int] = {}
    for row in candidates:
        key = str(row["loan_identifier"])
        upb = D(row["entry_upb"])
        if payoffs is not None and key in payoffs:
            gain = D(payoffs[key]["G"])
            loss = D(payoffs[key]["L"])
        else:
            if tau is None:
                raise ValueError("scenario_value requires tau or explicit payoffs")
            gain, loss = illustrative_payoffs(tau, upb, scale)
        if gain == ZERO and loss == ZERO:
            membership[key] = 0
            continue
        value = scenario_modeled_value(float(row["predicted_probability"]), gain, loss)
        membership[key] = 1 if value > ZERO else 0
    return membership


def selected_keys(membership: Mapping[str, int]) -> list[str]:
    return sorted(key for key, flag in membership.items() if flag == 1)


def validate_candidate(row: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    for field in FORBIDDEN_CANDIDATE_FIELDS:
        if field in row:
            reasons.append(f"forbidden_field:{field}")
    required = (
        "loan_identifier",
        "decision_month",
        "launch",
        "recipe",
        "strategy",
        "oriented_margin",
        "predicted_probability",
        "entry_upb",
    )
    for field in required:
        if field not in row:
            reasons.append(f"missing_field:{field}")
    if reasons:
        return reasons
    month_reason = chronology_reject_reason(str(row["decision_month"]))
    if month_reason:
        reasons.append(month_reason)
    p = float(row["predicted_probability"])
    if not (0.0 < p < 1.0):
        reasons.append("probability_out_of_open_unit_interval")
    try:
        upb = D(row["entry_upb"])
    except Exception:
        reasons.append("unparseable_upb")
        return reasons
    if upb <= ZERO:
        reasons.append("nonpositive_upb")
    if row["strategy"] not in ("F", "C", "R"):
        reasons.append("unknown_strategy")
    return reasons


def validate_outcome(row: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    for field in ("loan_identifier", "decision_month", "outcome_state", "binary_label", "mature"):
        if field not in row:
            reasons.append(f"missing_field:{field}")
    if reasons:
        return reasons
    month_reason = chronology_reject_reason(str(row["decision_month"]))
    if month_reason:
        reasons.append(month_reason)
    if row["mature"] is not True:
        reasons.append("outcome_not_mature")
    state = row["outcome_state"]
    label = row["binary_label"]
    if state == "E":
        if label != 1:
            reasons.append("event_requires_label_1")
    elif state == "N":
        if label != 0:
            reasons.append("nonevent_requires_label_0")
    elif state == "U":
        if label is not None:
            reasons.append("unresolved_requires_null_label")
    else:
        reasons.append("unknown_outcome_state")
    return reasons


def validate_candidate_outcome_alignment(
    candidates: Sequence[Mapping[str, Any]],
    outcomes: Sequence[Mapping[str, Any]],
) -> list[str]:
    reasons: list[str] = []
    cand_keys: list[tuple[str, str]] = []
    for row in candidates:
        reasons.extend(validate_candidate(row))
        cand_keys.append(outcome_key(row))
    out_keys: list[tuple[str, str]] = []
    for row in outcomes:
        reasons.extend(validate_outcome(row))
        out_keys.append((str(row["loan_identifier"]), str(row["decision_month"])))

    if len(cand_keys) != len(set(cand_keys)):
        reasons.append("duplicate_candidate_key")
    if len(out_keys) != len(set(out_keys)):
        reasons.append("duplicate_outcome_key")

    cand_set = set(cand_keys)
    out_set = set(out_keys)
    if cand_set - out_set:
        reasons.append("incomplete_keys_missing_outcome")
    if out_set - cand_set:
        reasons.append("incomplete_keys_missing_candidate")
    return reasons


def expected_upstream_units() -> list[tuple[int, str]]:
    return [(launch, recipe) for launch in LAUNCHES for recipe in ALL_RECIPES]


def compute_pins_from_stage(stage: Mapping[str, Any]) -> dict[str, str]:
    prepared = stage["prepared_configuration"]
    seal = stage["seal_configuration"]
    predictions = stage["predictions"]
    bind_material = {
        "upstream_identity": stage["upstream_identity"],
        "code_schema_versions": stage["code_schema_versions"],
        "calendar": stage["calendar"],
        "exposure": stage["exposure"],
        "policies": stage["policies"],
        "tie_rules": stage["tie_rules"],
        "scenarios": stage["scenarios"],
        "partition_inventory": stage["partition_inventory"],
        "canonical_decision_bytes": stage["canonical_decision_bytes"],
        "prepared_configuration": prepared,
        "seal_configuration": seal,
        "predictions": predictions,
    }
    return {
        "prepared_configuration": sha256_hex(prepared),
        "seal_configuration": sha256_hex(seal),
        "prediction_seal": sha256_hex(predictions),
        "stage_bind": sha256_hex(bind_material),
    }


def verify_upstream_stage(
    stage: Mapping[str, Any],
    expected_pins: Mapping[str, str],
) -> dict[str, Any]:
    reasons: list[str] = []
    if stage.get("outcome_handle") not in (None, False):
        reasons.append("stage_must_not_carry_outcome_handle")
    units = [(int(row["launch"]), str(row["recipe"])) for row in stage.get("predictions", [])]
    expected_units = expected_upstream_units()
    if sorted(units) != sorted(expected_units) or len(units) != 16:
        reasons.append("incomplete_upstream_unit_inventory")
    computed = compute_pins_from_stage(stage)
    pin_failures = []
    for name in PIN_NAMES:
        if name not in expected_pins:
            pin_failures.append(name)
            reasons.append(f"missing_external_pin:{name}")
            continue
        if expected_pins[name] != computed[name]:
            pin_failures.append(name)
            reasons.append(f"pin_mismatch:{name}")
    discarded_present = any(recipe == "LIN-01" for _, recipe in units)
    if not discarded_present:
        reasons.append("discarded_LIN-01_missing_before_filter")
    ok = not reasons
    return {
        "ok": ok,
        "reasons": reasons,
        "pin_failures": pin_failures,
        "computed_pins": computed,
        "outcome_calls_authorized": False if not ok else True,
        "primary_units_after_filter": [
            {"launch": launch, "recipe": recipe}
            for launch, recipe in expected_units
            if recipe in PRIMARY_RECIPES
        ]
        if ok
        else [],
    }


def _validate_metric_loans(loans: Sequence[Mapping[str, Any]]) -> None:
    seen_rows: set[tuple[str, str, Any]] = set()
    unit_labels: dict[tuple[str, str], tuple[Any, Any, str]] = {}
    for loan in loans:
        unit = loan_unit(loan)
        launch = loan.get("launch")
        row_id = (unit[0], unit[1], launch)
        if row_id in seen_rows:
            raise ValueError(f"duplicate metric row {row_id}")
        seen_rows.add(row_id)
        state = loan["state"]
        y = loan["y"]
        upb = D(loan["upb"])
        if upb <= ZERO:
            raise ValueError("UPB must be strictly positive")
        if D(loan["G"]) < ZERO or D(loan["L"]) < ZERO:
            raise ValueError("G and L must be nonnegative")
        if state == "E":
            if y != 1:
                raise ValueError("E requires y=1")
        elif state == "N":
            if y != 0:
                raise ValueError("N requires y=0")
        elif state == "U":
            if y is not None:
                raise ValueError("U requires y=null")
        else:
            raise ValueError("unknown state")
        if loan["a_A"] not in (0, 1) or loan["a_B"] not in (0, 1):
            raise ValueError("membership must be 0 or 1")
        prior = unit_labels.get(unit)
        fingerprint = (state, y, str(loan["upb"]))
        if prior is None:
            unit_labels[unit] = fingerprint
        elif prior != fingerprint:
            raise ValueError(f"shared key {unit} has inconsistent label or UPB")


def unresolved_units(loans: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    units: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for loan in loans:
        if loan["state"] != "U":
            continue
        unit = loan_unit(loan)
        if unit not in seen:
            seen.add(unit)
            units.append(unit)
    return units


def n_completions_for(loans: Sequence[Mapping[str, Any]]) -> int:
    return 1 << len(unresolved_units(loans))


def iter_shared_completions(loans: Sequence[Mapping[str, Any]]) -> Iterable[dict[tuple[str, str], int]]:
    units = unresolved_units(loans)
    if not units:
        yield {}
        return
    for bits in itertools.product((0, 1), repeat=len(units)):
        yield {unit: bit for unit, bit in zip(units, bits)}


def completed_label(loan: Mapping[str, Any], assignment: Mapping[tuple[str, str], int]) -> int:
    if loan["state"] == "U":
        return int(assignment[loan_unit(loan)])
    return int(loan["y"])


def _weight(loan: Mapping[str, Any], weighting: str) -> Decimal:
    if weighting == "count":
        return ONE
    if weighting == "upb":
        return D(loan["upb"])
    raise ValueError("weighting must be count or upb")


def eligible_upb(loans: Sequence[Mapping[str, Any]], resolved_only: bool) -> Decimal:
    total = ZERO
    for loan in loans:
        if resolved_only and loan["state"] == "U":
            continue
        total += D(loan["upb"])
    return total


def scenario_totals_from_scratch(
    loans: Sequence[Mapping[str, Any]],
    assignment: Mapping[tuple[str, str], int],
    resolved_only: bool,
) -> dict[str, Decimal]:
    arm_a = ZERO
    arm_b = ZERO
    added = ZERO
    foregone = ZERO
    contrast = ZERO
    for loan in loans:
        if resolved_only and loan["state"] == "U":
            continue
        y = completed_label(loan, assignment) if not resolved_only or loan["state"] != "U" else None
        if resolved_only:
            y = int(loan["y"])
        payoff = modeled_payoff(int(y), D(loan["G"]), D(loan["L"]))
        a_a = int(loan["a_A"])
        a_b = int(loan["a_B"])
        if a_a:
            arm_a += payoff
        if a_b:
            arm_b += payoff
        delta = a_b - a_a
        if delta == 1:
            added += payoff
        elif delta == -1:
            foregone += payoff
        contrast += Decimal(delta) * payoff
    return {
        "arm_A": arm_a,
        "arm_B": arm_b,
        "added": added,
        "foregone": foregone,
        "contrast_B_minus_A": contrast,
    }


def selected_rate_from_scratch(
    loans: Sequence[Mapping[str, Any]],
    assignment: Mapping[tuple[str, str], int],
    arm: str,
    weighting: str,
    resolved_only: bool,
) -> dict[str, Any]:
    numerator = ZERO
    denominator = ZERO
    flag = "a_A" if arm == "A" else "a_B"
    for loan in loans:
        if resolved_only and loan["state"] == "U":
            continue
        if int(loan[flag]) != 1:
            continue
        w = _weight(loan, weighting)
        denominator += w
        if resolved_only:
            y = int(loan["y"])
        else:
            y = completed_label(loan, assignment)
        numerator += w * Decimal(y)
    if denominator == ZERO:
        selected_any = any(int(loan[flag]) == 1 for loan in loans)
        if not selected_any:
            reason = f"empty_portfolio_{arm}"
        elif resolved_only:
            reason = f"no_resolved_support_{arm}"
        else:
            reason = f"zero_selected_denominator_{arm}"
        return {
            "defined": False,
            "reason": reason,
            "rate": None,
            "W": denominator,
            "numerator": numerator,
        }
    return {
        "defined": True,
        "reason": None,
        "rate": numerator / denominator,
        "W": denominator,
        "numerator": numerator,
    }


def contrast_from_rates(rate_a: Mapping[str, Any], rate_b: Mapping[str, Any]) -> dict[str, Any]:
    if not rate_a["defined"] or not rate_b["defined"]:
        reasons = [r for r in (rate_a["reason"], rate_b["reason"]) if r]
        return {
            "defined": False,
            "reason": "+".join(reasons) if reasons else "undefined_rate_contrast",
            "value": None,
        }
    return {
        "defined": True,
        "reason": None,
        "value": rate_a["rate"] - rate_b["rate"],
    }


def evaluate_pool_on_assignment(
    loans: Sequence[Mapping[str, Any]],
    assignment: Mapping[tuple[str, str], int],
) -> dict[str, Any]:
    """Recalculate both portfolios from scratch for one shared completion."""
    value_full = scenario_totals_from_scratch(loans, assignment, resolved_only=False)
    rates: dict[str, Any] = {}
    for weighting in ("count", "upb"):
        rate_a = selected_rate_from_scratch(loans, assignment, "A", weighting, resolved_only=False)
        rate_b = selected_rate_from_scratch(loans, assignment, "B", weighting, resolved_only=False)
        rates[weighting] = {
            "A": rate_a,
            "B": rate_b,
            "A_minus_B": contrast_from_rates(rate_a, rate_b),
        }
    return {"value": value_full, "rates": rates}


def _endpoint_template() -> dict[str, Any]:
    return {
        "resolved": None,
        "lower": None,
        "upper": None,
        "width": None,
        "normalized_resolved": None,
        "normalized_lower": None,
        "normalized_upper": None,
    }


def enumerate_metric_extrema(loans: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Enumerate all 2^u shared completions and take observed extrema."""
    _validate_metric_loans(loans)
    units = unresolved_units(loans)
    n_comp = 1 << len(units)
    upb_d = eligible_upb(loans, resolved_only=False)
    upb_o = eligible_upb(loans, resolved_only=True)
    resolved_assignment: dict[tuple[str, str], int] = {}
    has_resolved = any(loan["state"] != "U" for loan in loans)

    resolved_value = scenario_totals_from_scratch(loans, resolved_assignment, resolved_only=True)
    value_resolved = resolved_value["contrast_B_minus_A"] if has_resolved else None
    if has_resolved and upb_o > ZERO:
        normalized_resolved = value_resolved / upb_o
    else:
        normalized_resolved = None

    completion_values: list[Decimal] = []
    completion_norm: list[Decimal] = []
    rate_series: dict[str, dict[str, list[Decimal]]] = {
        "count": {"A": [], "B": [], "A_minus_B": []},
        "upb": {"A": [], "B": [], "A_minus_B": []},
    }
    completion_records: list[dict[str, Any]] = []

    for assignment in iter_shared_completions(loans):
        evaluated = evaluate_pool_on_assignment(loans, assignment)
        contrast = evaluated["value"]["contrast_B_minus_A"]
        completion_values.append(contrast)
        if upb_d > ZERO:
            completion_norm.append(contrast / upb_d)
        rec = {
            "assignment": {f"{k[0]}|{k[1]}": v for k, v in assignment.items()},
            "value_B_minus_A": contrast,
        }
        for weighting in ("count", "upb"):
            block = evaluated["rates"][weighting]
            rec[f"rate_{weighting}_A"] = block["A"]["rate"]
            rec[f"rate_{weighting}_B"] = block["B"]["rate"]
            rec[f"rate_{weighting}_A_minus_B"] = block["A_minus_B"]["value"]
            if block["A"]["defined"]:
                rate_series[weighting]["A"].append(block["A"]["rate"])
            if block["B"]["defined"]:
                rate_series[weighting]["B"].append(block["B"]["rate"])
            if block["A_minus_B"]["defined"]:
                rate_series[weighting]["A_minus_B"].append(block["A_minus_B"]["value"])
        completion_records.append(rec)

    if len(completion_values) != n_comp:
        raise RuntimeError("enumeration did not visit every shared completion")

    value_lower = min(completion_values)
    value_upper = max(completion_values)
    value_width = value_upper - value_lower
    if upb_d > ZERO:
        norm_lower = min(completion_norm)
        norm_upper = max(completion_norm)
    else:
        norm_lower = None
        norm_upper = None

    empty_assignment = {unit: 0 for unit in units}
    ones_assignment = {unit: 1 for unit in units}
    uniform_zero = evaluate_pool_on_assignment(loans, empty_assignment)
    uniform_one = evaluate_pool_on_assignment(loans, ones_assignment)

    def pack_rate_contrast(weighting: str) -> dict[str, Any]:
        resolved_a = selected_rate_from_scratch(loans, {}, "A", weighting, resolved_only=True)
        resolved_b = selected_rate_from_scratch(loans, {}, "B", weighting, resolved_only=True)
        resolved_c = contrast_from_rates(resolved_a, resolved_b)
        full_a = selected_rate_from_scratch(loans, empty_assignment, "A", weighting, resolved_only=False)
        full_b = selected_rate_from_scratch(loans, empty_assignment, "B", weighting, resolved_only=False)
        series = rate_series[weighting]["A_minus_B"]
        defined = bool(series) and full_a["W"] > ZERO and full_b["W"] > ZERO
        reason = None
        if not defined:
            reasons = []
            if full_a["W"] == ZERO:
                reasons.append(full_a["reason"] or "undefined_A")
            if full_b["W"] == ZERO:
                reasons.append(full_b["reason"] or "undefined_B")
            reason = "+".join(reasons) if reasons else "undefined_rate_contrast"
        packed = _endpoint_template()
        packed["resolved"] = json_number(resolved_c["value"]) if resolved_c["defined"] else None
        packed["resolved_defined"] = resolved_c["defined"]
        packed["resolved_reason"] = resolved_c["reason"]
        packed["lower"] = json_number(min(series)) if defined else None
        packed["upper"] = json_number(max(series)) if defined else None
        packed["width"] = json_number(max(series) - min(series)) if defined else None
        packed["defined"] = defined
        packed["undefined_reason"] = reason
        packed["normalized_resolved"] = None
        packed["normalized_lower"] = None
        packed["normalized_upper"] = None
        return packed

    def pack_rate_arm(weighting: str, arm: str) -> dict[str, Any]:
        resolved = selected_rate_from_scratch(loans, {}, arm, weighting, resolved_only=True)
        full = selected_rate_from_scratch(loans, empty_assignment, arm, weighting, resolved_only=False)
        series = rate_series[weighting][arm]
        defined = bool(series) and full["W"] > ZERO
        return {
            "resolved": json_number(resolved["rate"]) if resolved["defined"] else None,
            "resolved_defined": resolved["defined"],
            "resolved_reason": resolved["reason"],
            "lower": json_number(min(series)) if defined else None,
            "upper": json_number(max(series)) if defined else None,
            "W_full": json_number(full["W"]),
            "defined": defined,
            "reason": None if defined else (full["reason"] or "undefined_rate"),
        }

    value_block = {
        "resolved": json_number(value_resolved),
        "lower": json_number(value_lower),
        "upper": json_number(value_upper),
        "width": json_number(value_width),
        "normalized_resolved": json_number(normalized_resolved),
        "normalized_lower": json_number(norm_lower),
        "normalized_upper": json_number(norm_upper),
        "resolved_arm_A": json_number(resolved_value["arm_A"]) if has_resolved else None,
        "resolved_arm_B": json_number(resolved_value["arm_B"]) if has_resolved else None,
        "resolved_added": json_number(resolved_value["added"]) if has_resolved else None,
        "resolved_foregone": json_number(resolved_value["foregone"]) if has_resolved else None,
        "eligible_upb_O": json_number(upb_o),
        "eligible_upb_D": json_number(upb_d),
        "no_resolved_support": not has_resolved,
    }

    notes: list[str] = []
    if not has_resolved:
        notes.append("no resolved support; resolved value is null rather than an observed zero")
    if upb_o == ZERO:
        notes.append("normalized resolved value undefined because eligible UPB in O is zero")
    if any(loan["a_A"] == 0 for loan in loans) and all(loan["a_A"] == 0 for loan in loans):
        notes.append("empty portfolio A; total value contribution of A is zero")
    if all(loan["a_B"] == 0 for loan in loans):
        notes.append("empty portfolio B; total value contribution of B is zero")

    u_switches = []
    for loan in loans:
        if loan["state"] == "U" and int(loan["a_A"]) != int(loan["a_B"]):
            direction = "added" if int(loan["a_B"]) > int(loan["a_A"]) else "dropped"
            u_switches.append(
                {
                    "key": loan["key"],
                    "decision_month": loan_unit(loan)[1],
                    "direction": direction,
                    "upb": str(loan["upb"]),
                }
            )

    return {
        "n_completions": n_comp,
        "n_unresolved_units": len(units),
        "defined": True,
        "undefined_reason": None,
        "value_B_minus_A": value_block,
        "rate_count_A_minus_B": pack_rate_contrast("count"),
        "rate_upb_A_minus_B": pack_rate_contrast("upb"),
        "rate_count_A": pack_rate_arm("count", "A"),
        "rate_count_B": pack_rate_arm("count", "B"),
        "rate_upb_A": pack_rate_arm("upb", "A"),
        "rate_upb_B": pack_rate_arm("upb", "B"),
        "u_switches": u_switches,
        "uniform_all_zero": {
            "value_B_minus_A": json_number(uniform_zero["value"]["contrast_B_minus_A"]),
            "rate_count_A_minus_B": json_number(uniform_zero["rates"]["count"]["A_minus_B"]["value"]),
            "rate_upb_A_minus_B": json_number(uniform_zero["rates"]["upb"]["A_minus_B"]["value"]),
        },
        "uniform_all_one": {
            "value_B_minus_A": json_number(uniform_one["value"]["contrast_B_minus_A"]),
            "rate_count_A_minus_B": json_number(uniform_one["rates"]["count"]["A_minus_B"]["value"]),
            "rate_upb_A_minus_B": json_number(uniform_one["rates"]["upb"]["A_minus_B"]["value"]),
        },
        "notes": notes,
        "completion_records": completion_records,
    }


def flatten_metric_case_loans(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    if "loans" in case:
        return [dict(loan) for loan in case["loans"]]
    if "months" in case:
        loans: list[dict[str, Any]] = []
        for month_block in case["months"]:
            month = month_block["decision_month"]
            for loan in month_block["loans"]:
                row = dict(loan)
                row["decision_month"] = month
                loans.append(row)
        return loans
    raise ValueError(f"metric case {case.get('case_id')} has no loans")


def evaluate_metric_case(case: Mapping[str, Any]) -> dict[str, Any]:
    if case.get("overlapping_launches"):
        by_launch: dict[str, Any] = {}
        shared_units = None
        n_comp = None
        for launch, pool in case["pools_by_launch"].items():
            loans = [dict(loan) for loan in pool]
            extrema = enumerate_metric_extrema(loans)
            by_launch[str(launch)] = extrema
            units = unresolved_units(loans)
            if shared_units is None:
                shared_units = units
                n_comp = extrema["n_completions"]
            elif extrema["n_completions"] != n_comp:
                # Shared enumeration size is the union of unresolved outcome keys.
                pass
        union_loans = []
        for pool in case["pools_by_launch"].values():
            union_loans.extend(dict(loan) for loan in pool)
        # Completions are counted on unique unresolved outcome keys, not launch rows.
        union_units = unresolved_units(union_loans)
        n_shared = 1 << len(union_units)
        primary = by_launch[str(case["primary_launch"])]
        result = dict(primary)
        result["n_completions"] = n_shared
        result["by_launch"] = {
            launch: {
                "n_completions": n_shared,
                "value_B_minus_A": block["value_B_minus_A"],
                "rate_count_A_minus_B": block["rate_count_A_minus_B"],
                "rate_upb_A_minus_B": block["rate_upb_A_minus_B"],
                "rate_count_A": block["rate_count_A"],
                "rate_count_B": block["rate_count_B"],
                "rate_upb_A": block["rate_upb_A"],
                "rate_upb_B": block["rate_upb_B"],
                "uniform_all_zero": block["uniform_all_zero"],
                "uniform_all_one": block["uniform_all_one"],
            }
            for launch, block in by_launch.items()
        }
        result["notes"] = list(primary.get("notes") or []) + [
            "overlapping launches share one outcome key; completions are joint",
            "metrics remain per launch and are not pooled across launches",
        ]
        return result

    loans = flatten_metric_case_loans(case)
    result = enumerate_metric_extrema(loans)
    if case.get("pool_from_totals"):
        result["notes"] = list(result.get("notes") or []) + [
            "two months pooled from totals; rates recomputed from pooled W, not from monthly endpoints"
        ]
        monthly = {}
        for month_block in case["months"]:
            month_loans = []
            for loan in month_block["loans"]:
                row = dict(loan)
                row["decision_month"] = month_block["decision_month"]
                month_loans.append(row)
            monthly[month_block["decision_month"]] = enumerate_metric_extrema(month_loans)
        result["monthly_for_non_pooling_check"] = {
            month: {
                "rate_count_A_minus_B": block["rate_count_A_minus_B"],
                "rate_upb_A_minus_B": block["rate_upb_A_minus_B"],
                "n_completions": block["n_completions"],
            }
            for month, block in monthly.items()
        }
    return result


def evaluate_selection_case(case: Mapping[str, Any]) -> dict[str, Any]:
    policy = case["policy"]
    notes: list[str] = []
    if case.get("candidate_orders"):
        memberships = []
        details = []
        for order_name, candidates in case["candidate_orders"].items():
            sub = dict(case)
            sub["candidates"] = candidates
            sub.pop("candidate_orders", None)
            evaluated = evaluate_selection_case(sub)
            memberships.append(evaluated["selected"])
            details.append((order_name, evaluated))
        if len(set(tuple(m) for m in memberships)) != 1:
            raise AssertionError("reordered input changed selection membership")
        primary = details[0][1]
        primary["notes"] = list(primary.get("notes") or []) + [
            "reordered input produced identical membership"
        ]
        primary["orders_checked"] = [name for name, _ in details]
        return primary

    if case.get("strategies"):
        by_strategy = {}
        for strategy, candidates in case["strategies"].items():
            sub = dict(case)
            sub["candidates"] = candidates
            sub.pop("strategies", None)
            by_strategy[strategy] = evaluate_selection_case(sub)
        keys = {strategy: tuple(block["selected"]) for strategy, block in by_strategy.items()}
        notes.append("F and C quota membership compared on original oriented margins")
        result = dict(by_strategy[case.get("primary_strategy", "F")])
        result["by_strategy"] = {
            strategy: {
                "selected": block["selected"],
                "membership": block["membership"],
                "quota": block.get("quota"),
                "boundary_tie_keys": block.get("boundary_tie_keys"),
            }
            for strategy, block in by_strategy.items()
        }
        result["fc_quota_identity"] = keys.get("F") == keys.get("C")
        result["notes"] = notes
        return result

    candidates = case["candidates"]
    for row in candidates:
        reasons = validate_candidate(row)
        if reasons:
            raise ValueError(f"invalid candidate in {case['case_id']}: {reasons}")

    extra: dict[str, Any] = {}
    if policy == "absolute_risk_limit":
        membership = select_absolute_risk_limit(candidates, float(case["tau"]))
        extra["tau"] = float(case["tau"])
    elif policy == "fixed_share":
        share = select_fixed_share(candidates, float(case["q"]))
        membership = share["membership"]
        extra.update(
            {
                "q": float(case["q"]),
                "n_eligible": share["n_eligible"],
                "quota": share["quota"],
                "q_times_n": share["q_times_n"],
                "boundary_tie_keys": share["boundary_tie_keys"],
                "safeguarded_equal_probability_groups": share["safeguarded_equal_probability_groups"],
                "ordered_keys": share["ordered_keys"],
            }
        )
        if share["boundary_tie_keys"]:
            notes.append("boundary ties broken by canonical stable loan key")
        if share["safeguarded_equal_probability_groups"]:
            notes.append("equal safeguarded probabilities recorded separately from quota ties")
    elif policy == "scenario_value":
        membership = select_scenario_value(
            candidates,
            case.get("payoffs"),
            None if case.get("tau") is None else float(case["tau"]),
        )
        extra["tau"] = case.get("tau")
    else:
        raise ValueError(f"unknown policy {policy}")

    return {
        "policy": policy,
        "membership": membership,
        "selected": selected_keys(membership),
        "n_selected": sum(membership.values()),
        "notes": notes,
        **extra,
    }


def evaluate_invalid_case(case: Mapping[str, Any]) -> dict[str, Any]:
    kind = case["invalid_kind"]
    reasons: list[str] = []
    if kind == "malformed_outcomes":
        for row in case["outcomes"]:
            reasons.extend(validate_outcome(row))
    elif kind == "chronology":
        for month in case["decision_months"]:
            reason = chronology_reject_reason(month)
            if reason:
                reasons.append(f"{month}:{reason}")
        if case.get("followup_month") and case["followup_month"] > FOLLOWUP_LIMIT:
            reasons.append("followup_beyond_limit")
        if case.get("cutoff_confusion") == EVAL_CUTOFF:
            reasons.append("december_2020_is_outer_cutoff_only")
    elif kind == "duplicate_keys":
        reasons.extend(
            validate_candidate_outcome_alignment(case["candidates"], case["outcomes"])
        )
    elif kind == "incomplete_keys":
        reasons.extend(
            validate_candidate_outcome_alignment(case["candidates"], case["outcomes"])
        )
    else:
        reasons.append(f"unknown_invalid_kind:{kind}")
    rejected = bool(reasons)
    return {
        "rejected": rejected,
        "defined": False,
        "numeric_freeze": False,
        "undefined_reason": "invalid_input",
        "reasons": reasons,
        "n_completions": 0,
        "notes": ["invalid case; no numeric freeze"],
    }


def evaluate_integrity_case(case: Mapping[str, Any]) -> dict[str, Any]:
    verdict = verify_upstream_stage(case["stage"], case["expected_pins"])
    return {
        "rejected": not verdict["ok"],
        "defined": False,
        "numeric_freeze": False,
        "undefined_reason": "integrity_failure",
        "reasons": verdict["reasons"],
        "pin_failures": verdict["pin_failures"],
        "outcome_calls_authorized": verdict["outcome_calls_authorized"],
        "n_completions": 0,
        "notes": [
            "integrity case; no numeric freeze",
            "pins are independently supplied and not taken from the payload",
        ],
    }


def strip_runtime_fields(block: Mapping[str, Any]) -> dict[str, Any]:
    skip = {"completion_records"}
    out = {}
    for key, value in block.items():
        if key in skip:
            continue
        out[key] = value
    return out
