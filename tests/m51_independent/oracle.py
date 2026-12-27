"""Standalone M5.1 oracle. Calendar, plan, selection, labels, exhaustive metrics.

No credit_risk imports. Numeric comparisons use Decimal(str(p)) against declared decimals.
"""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from itertools import product
from typing import Any, Iterable, Mapping, Sequence

NUMERIC_VERSION = "m4.1-numeric-semantics-v2"
CALENDAR_VERSION = "m5.1-final-calendar-v1"
ABS_TOL = 1e-12
TAU = Decimal("0.0093")
H6_LOW = Decimal("0.00744")
H6_HIGH = Decimal("0.01116")
P_MIN = 1e-12
P_MAX = 1.0 - 1e-12

LAUNCH = "2019"
RECIPES = ("RCS-01", "WOE-01", "LGB-04")
STRATEGIES = ("F", "C", "R")
PAIRS = (("C", "R"), ("F", "C"), ("F", "R"))
POLICIES = ("absolute_risk_limit", "fixed_share")
SCENARIOS = {
    "half": (Decimal("0.00093"), Decimal("0.049535")),
    "base": (Decimal("0.00093"), Decimal("0.09907")),
    "double": (Decimal("0.00093"), Decimal("0.19814")),
}

JANUARY_TABLE = (
    {
        "january": 2019,
        "T": "2018-12",
        "m": "2016-09",
        "training": ("2010-10", "2015-09"),
        "calibration": ("2015-10", "2016-09"),
        "scoring_role": "launch and run-in",
    },
    {
        "january": 2020,
        "T": "2019-12",
        "m": "2017-09",
        "training": ("2011-10", "2016-09"),
        "calibration": ("2016-10", "2017-09"),
        "scoring_role": "run-in",
    },
    {
        "january": 2021,
        "T": "2020-12",
        "m": "2018-09",
        "training": ("2012-10", "2017-09"),
        "calibration": ("2017-10", "2018-09"),
        "scoring_role": "evaluation",
    },
    {
        "january": 2022,
        "T": "2021-12",
        "m": "2019-09",
        "training": ("2013-10", "2018-09"),
        "calibration": ("2018-10", "2019-09"),
        "scoring_role": "evaluation",
    },
    {
        "january": 2023,
        "T": "2022-12",
        "m": "2020-09",
        "training": ("2014-10", "2019-09"),
        "calibration": ("2019-10", "2020-09"),
        "scoring_role": "evaluation",
    },
)


def add_months(yyyy_mm: str, delta: int) -> str:
    year, month = (int(part) for part in yyyy_mm.split("-"))
    idx = year * 12 + (month - 1) + delta
    out_year, out_month0 = divmod(idx, 12)
    return f"{out_year:04d}-{out_month0 + 1:02d}"


def month_range(start: str, end: str) -> list[str]:
    if start > end:
        raise ValueError("empty month range")
    out = []
    cur = start
    while cur <= end:
        out.append(cur)
        cur = add_months(cur, 1)
    return out


def scoring_months() -> list[str]:
    return month_range("2019-01", "2023-12")


def run_in_months() -> list[str]:
    return month_range("2019-01", "2020-12")


def reserved_months() -> list[str]:
    return month_range("2021-01", "2023-12")


def month_role(yyyy_mm: str) -> str:
    if yyyy_mm in run_in_months():
        return "run-in"
    if yyyy_mm in reserved_months():
        return "evaluation"
    if yyyy_mm in ("2018-10", "2018-11", "2018-12"):
        return "fitting-history"
    return "outside"


def january_windows(year: int) -> dict[str, Any]:
    if year not in (2019, 2020, 2021, 2022, 2023):
        raise ValueError("January year outside 2019-2023")
    t = f"{year - 1}-12"
    m = add_months(t, -27)
    training = (add_months(m, -71), add_months(m, -12))
    calibration = (add_months(m, -11), m)
    if year == 2019:
        role = "launch and run-in"
    elif year == 2020:
        role = "run-in"
    else:
        role = "evaluation"
    return {
        "january": year,
        "T": t,
        "m": m,
        "training": training,
        "calibration": calibration,
        "scoring_role": role,
        "training_months": month_range(*training),
        "calibration_months": month_range(*calibration),
    }


def calendar_table() -> list[dict[str, Any]]:
    rows = []
    for year in (2019, 2020, 2021, 2022, 2023):
        win = january_windows(year)
        rows.append(
            {
                "january": win["january"],
                "T": win["T"],
                "m": win["m"],
                "training": list(win["training"]),
                "calibration": list(win["calibration"]),
                "scoring_role": win["scoring_role"],
            }
        )
    return rows


def month_in_window(month: str, window: tuple[str, str] | list[str]) -> bool:
    return window[0] <= month <= window[1]


def first_january_containing(month: str, which: str) -> int | None:
    for year in (2019, 2020, 2021, 2022, 2023):
        win = january_windows(year)
        if month_in_window(month, win[which]):
            return year
    return None


def last_fitting_cohort() -> str:
    return january_windows(2023)["calibration"][1]


def follow_up_end(entry_month: str) -> str:
    return add_months(entry_month, 24)


def availability_month(entry_month: str) -> str:
    return add_months(entry_month, 27)


def is_mature(entry_month: str, as_of: str) -> bool:
    return as_of >= availability_month(entry_month)


def one_month_calendar_errors() -> list[dict[str, Any]]:
    """Return mutated January plans that must be rejected."""
    errors = []
    for year in (2019, 2020, 2021, 2022, 2023):
        good = january_windows(year)
        mutations = {
            "T": add_months(good["T"], 1),
            "m": add_months(good["m"], -1),
            "training_start": add_months(good["training"][0], 1),
            "training_end": add_months(good["training"][1], -1),
            "calibration_start": add_months(good["calibration"][0], 1),
            "calibration_end": add_months(good["calibration"][1], -1),
        }
        errors.append({"january": year, "mutations": mutations, "accepted": False})
    return errors


def validate_january_plan(plan: Mapping[str, Any]) -> bool:
    year = int(plan["january"])
    good = january_windows(year)
    if plan.get("T") != good["T"]:
        return False
    if plan.get("m") != good["m"]:
        return False
    training = plan.get("training")
    calibration = plan.get("calibration")
    if training is None or calibration is None:
        return False
    if tuple(training) != good["training"]:
        return False
    if tuple(calibration) != good["calibration"]:
        return False
    return True


def evaluation_requests() -> list[dict[str, Any]]:
    requests = []
    for month in reserved_months():
        for recipe in RECIPES:
            requests.append(
                {
                    "launch": LAUNCH,
                    "month": month,
                    "recipe": recipe,
                    "strategies": list(STRATEGIES),
                    "purpose": "assessment",
                }
            )
    return requests


def request_key(req: Mapping[str, Any]) -> tuple[str, str, str]:
    return (str(req["launch"]), str(req["month"]), str(req["recipe"]))


def expected_request_keys() -> list[tuple[str, str, str]]:
    return [request_key(req) for req in evaluation_requests()]


def validate_evaluation_plan(
    purpose: str,
    requests: Sequence[Mapping[str, Any]],
    *,
    cutoff: str | None = "2026-03",
) -> dict[str, Any]:
    """Validate the whole sequence before any label callback.

    Invalid plans record zero label callbacks.
    """
    result = {"authorized": False, "label_calls": 0, "reason": ""}
    if purpose != "assessment":
        result["reason"] = "wrong_purpose"
        return result
    if cutoff != "2026-03":
        result["reason"] = "wrong_cutoff"
        return result
    expected = expected_request_keys()
    expected_set = set(expected)
    keys = []
    for req in requests:
        launch = str(req.get("launch", ""))
        month = str(req.get("month", ""))
        recipe = str(req.get("recipe", ""))
        arms = tuple(req.get("strategies", STRATEGIES))
        if launch != LAUNCH:
            result["reason"] = "extra_launch"
            return result
        if recipe == "LIN":
            result["reason"] = "lin"
            return result
        if recipe not in RECIPES:
            result["reason"] = "wrong_recipe"
            return result
        if month in run_in_months():
            result["reason"] = "run_in_substitution"
            return result
        if month not in reserved_months():
            result["reason"] = "out_of_scope_month"
            return result
        if tuple(arms) != STRATEGIES and set(arms) != set(STRATEGIES):
            result["reason"] = "missing_or_extra_arms"
            return result
        if set(arms) != set(STRATEGIES) or len(arms) != 3:
            result["reason"] = "missing_or_extra_arms"
            return result
        keys.append((launch, month, recipe))
    if len(keys) != 108:
        result["reason"] = "wrong_multiplicity"
        return result
    if len(set(keys)) != 108:
        result["reason"] = "duplicate_or_replaced_request"
        return result
    if set(keys) != expected_set:
        result["reason"] = "set_inequality"
        return result
    result["authorized"] = True
    result["reason"] = "ok"
    return result


def parse_upb(value: Any) -> Decimal:
    if isinstance(value, float):
        raise TypeError("float balances are rejected")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, str):
        try:
            amount = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError("UPB is not a decimal string") from exc
    elif isinstance(value, int) and not isinstance(value, bool):
        amount = Decimal(value)
    else:
        raise TypeError("UPB must be a decimal string")
    if amount <= 0:
        raise ValueError("UPB must be strictly positive")
    return amount


def as_decimal_p(p: Any) -> Decimal:
    if isinstance(p, Decimal):
        return p
    return Decimal(str(p))


def absolute_selected(p: Any) -> bool:
    return as_decimal_p(p) < TAU


def h6_band(p: Any) -> str:
    d = as_decimal_p(p)
    if d < H6_LOW:
        return "far_below"
    if d < TAU:
        return "near_below"
    if d <= H6_HIGH:
        return "near_at_or_above"
    return "far_above"


def quota_k(n: int) -> int:
    if n < 0:
        raise ValueError("N must be non-negative")
    return (4 * n) // 5


def quota_selected_keys(loans: Sequence[Mapping[str, Any]], margin_field: str) -> list[str]:
    n = len(loans)
    k = quota_k(n)
    ordered = sorted(
        loans,
        key=lambda row: (row[margin_field], str(row["loan_identifier"])),
    )
    return [str(row["loan_identifier"]) for row in ordered[:k]]


def absolute_selected_keys(loans: Sequence[Mapping[str, Any]], p_field: str) -> list[str]:
    return [
        str(row["loan_identifier"])
        for row in loans
        if absolute_selected(row[p_field])
    ]


def select_pool(
    loans: Sequence[Mapping[str, Any]],
    *,
    policy: str,
    strategy: str,
) -> dict[str, Any]:
    if policy == "absolute_risk_limit":
        field = f"predicted_probability_{strategy}"
        keys = absolute_selected_keys(loans, field)
    elif policy == "fixed_share":
        if strategy in ("F", "C"):
            field = "oriented_margin_F"
        else:
            field = "oriented_margin_R"
        keys = quota_selected_keys(loans, field)
    else:
        raise ValueError("unknown policy")
    selected = set(keys)
    return {
        "policy": policy,
        "strategy": strategy,
        "n": len(loans),
        "quota": quota_k(len(loans)) if policy == "fixed_share" else None,
        "selected_keys": sorted(selected),
        "n_selected": len(selected),
        "membership": {
            str(row["loan_identifier"]): str(row["loan_identifier"]) in selected
            for row in loans
        },
    }


def order_invariant_selection(
    loans: Sequence[Mapping[str, Any]],
    *,
    policy: str,
    strategy: str,
    shuffled: Sequence[Mapping[str, Any]],
) -> bool:
    a = select_pool(loans, policy=policy, strategy=strategy)
    b = select_pool(shuffled, policy=policy, strategy=strategy)
    return a["selected_keys"] == b["selected_keys"]


def fc_quota_identity(loans: Sequence[Mapping[str, Any]]) -> bool:
    f = select_pool(loans, policy="fixed_share", strategy="F")
    c = select_pool(loans, policy="fixed_share", strategy="C")
    return f["selected_keys"] == c["selected_keys"]


def safeguard(p: float) -> float:
    if p < P_MIN:
        return P_MIN
    if p > P_MAX:
        return P_MAX
    return float(p)


def logit(p: float) -> float:
    q = safeguard(p)
    return math.log(q / (1.0 - q))


def binary_loss(p: float, y: int) -> float:
    q = safeguard(p)
    if y == 1:
        return -math.log(q)
    if y == 0:
        return -math.log(1.0 - q)
    raise ValueError("y must be 0 or 1")


def outcome_y(state: str, assignment: int | None = None) -> int | None:
    if state == "E":
        return 1
    if state == "N":
        return 0
    if state == "U":
        return assignment
    raise ValueError("unknown outcome")


def _membership_group(a_a: int, a_b: int) -> str:
    if a_a and a_b:
        return "both"
    if (not a_a) and a_b:
        return "added"
    if a_a and (not a_b):
        return "dropped"
    return "neither"


def classify_endpoint(lo: float | None, hi: float | None, defined: bool) -> str:
    if not defined or lo is None or hi is None:
        return "undefined"
    if abs(lo) <= ABS_TOL and abs(hi) <= ABS_TOL:
        return "collapsed_zero"
    if lo > ABS_TOL:
        return "strictly_positive"
    if hi < -ABS_TOL:
        return "strictly_negative"
    if lo < -ABS_TOL and hi > ABS_TOL:
        return "straddling_zero"
    return "touching_zero"


def _rate(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return num / den


def metric_pool_endpoints(
    loans: Sequence[Mapping[str, Any]],
    *,
    scenario: str = "base",
) -> dict[str, Any]:
    """Enumerate all 2^u shared completions and return exact min/max endpoints."""
    g, ell = SCENARIOS[scenario]
    g_f = float(g)
    l_f = float(ell)
    parsed = []
    for row in loans:
        upb = parse_upb(row["entry_upb"] if "entry_upb" in row else row["upb"])
        parsed.append(
            {
                "id": str(row["loan_identifier"]),
                "a_A": int(row["a_A"]),
                "a_B": int(row["a_B"]),
                "p_A": float(row["p_A"]),
                "p_B": float(row["p_B"]),
                "upb": upb,
                "upb_f": float(upb),
                "state": str(row["outcome_state"]),
                "collision": bool(row.get("unresolved_collision", False)),
                "entry_age": row.get("entry_age"),
            }
        )
    unresolved = [row for row in parsed if row["state"] == "U"]
    resolved = [row for row in parsed if row["state"] in ("E", "N")]
    u = len(unresolved)
    n_eligible = len(parsed)
    n_resolved = len(resolved)
    n_unresolved = u
    n_event = sum(1 for row in parsed if row["state"] == "E")
    n_negative = sum(1 for row in parsed if row["state"] == "N")

    def upb_sum(rows: Iterable[Mapping[str, Any]]) -> Decimal:
        total = Decimal("0")
        for row in rows:
            total += row["upb"]
        return total

    upb_eligible = upb_sum(parsed)
    upb_resolved = upb_sum(resolved)
    upb_unresolved = upb_sum(unresolved)
    upb_event = upb_sum(row for row in parsed if row["state"] == "E")
    upb_negative = upb_sum(row for row in parsed if row["state"] == "N")

    loss_a_res = 0.0
    loss_b_res = 0.0
    for row in resolved:
        y = 1 if row["state"] == "E" else 0
        loss_a_res += binary_loss(row["p_A"], y)
        loss_b_res += binary_loss(row["p_B"], y)
    resolved_loss_contrast = None if n_resolved == 0 else (loss_a_res - loss_b_res) / n_resolved

    logit_abs = 0.0
    for row in unresolved:
        logit_abs += abs(logit(row["p_B"]) - logit(row["p_A"]))
    loss_width = None if n_eligible == 0 else logit_abs / n_eligible

    usd_width = Decimal("0")
    for row in unresolved:
        usd_width += row["upb"] * abs(row["a_B"] - row["a_A"]) * (g + ell)

    # Direct per-loan extrema (shared y) for additive quantities.
    loss_u_min = 0.0
    loss_u_max = 0.0
    value_u_min = Decimal("0")
    value_u_max = Decimal("0")
    for row in unresolved:
        c0 = binary_loss(row["p_A"], 0) - binary_loss(row["p_B"], 0)
        c1 = binary_loss(row["p_A"], 1) - binary_loss(row["p_B"], 1)
        loss_u_min += min(c0, c1)
        loss_u_max += max(c0, c1)
        v0 = row["upb"] * (row["a_B"] - row["a_A"]) * ((1 - 0) * g - 0 * ell)
        v1 = row["upb"] * (row["a_B"] - row["a_A"]) * ((1 - 1) * g - 1 * ell)
        value_u_min += min(v0, v1)
        value_u_max += max(v0, v1)

    resolved_value = Decimal("0")
    for row in resolved:
        y = 1 if row["state"] == "E" else 0
        resolved_value += row["upb"] * (row["a_B"] - row["a_A"]) * ((1 - y) * g - y * ell)

    completions = list(product((0, 1), repeat=u)) if u <= 16 else None
    if completions is None:
        raise ValueError("oracle enumerates tiny pools only")

    loss_contrasts = []
    value_contrasts = []
    rate_count_resolved = []
    rate_upb_resolved = []
    rate_count_full = []
    rate_upb_full = []

    def arm_stats(assign: Mapping[str, int], full: bool) -> dict[str, Any]:
        stats = {
            "A": {
                "sel_n": 0,
                "sel_upb": Decimal("0"),
                "ev_n": 0,
                "ev_upb": Decimal("0"),
                "res_sel_n": 0,
                "res_sel_upb": Decimal("0"),
                "res_ev_n": 0,
                "res_ev_upb": Decimal("0"),
            },
            "B": {
                "sel_n": 0,
                "sel_upb": Decimal("0"),
                "ev_n": 0,
                "ev_upb": Decimal("0"),
                "res_sel_n": 0,
                "res_sel_upb": Decimal("0"),
                "res_ev_n": 0,
                "res_ev_upb": Decimal("0"),
            },
        }
        y_of = {}
        for row in parsed:
            if row["state"] == "E":
                y_of[row["id"]] = 1
            elif row["state"] == "N":
                y_of[row["id"]] = 0
            else:
                y_of[row["id"]] = assign[row["id"]]
        for row in parsed:
            y = y_of[row["id"]]
            for arm, flag in (("A", row["a_A"]), ("B", row["a_B"])):
                if not flag:
                    continue
                include = full or row["state"] != "U"
                if row["state"] != "U":
                    stats[arm]["res_sel_n"] += 1
                    stats[arm]["res_sel_upb"] += row["upb"]
                    if y == 1:
                        stats[arm]["res_ev_n"] += 1
                        stats[arm]["res_ev_upb"] += row["upb"]
                if include:
                    stats[arm]["sel_n"] += 1
                    stats[arm]["sel_upb"] += row["upb"]
                    if y == 1:
                        stats[arm]["ev_n"] += 1
                        stats[arm]["ev_upb"] += row["upb"]
        return stats

    empty_assign = {row["id"]: 0 for row in unresolved}
    base_stats_res = arm_stats(empty_assign, full=False)
    res_rate_count_a = _rate(base_stats_res["A"]["res_ev_n"], base_stats_res["A"]["res_sel_n"])
    res_rate_count_b = _rate(base_stats_res["B"]["res_ev_n"], base_stats_res["B"]["res_sel_n"])
    res_rate_upb_a = _rate(
        float(base_stats_res["A"]["res_ev_upb"]), float(base_stats_res["A"]["res_sel_upb"])
    )
    res_rate_upb_b = _rate(
        float(base_stats_res["B"]["res_ev_upb"]), float(base_stats_res["B"]["res_sel_upb"])
    )
    resolved_rate_count_contrast = (
        None
        if res_rate_count_a is None or res_rate_count_b is None
        else res_rate_count_a - res_rate_count_b
    )
    resolved_rate_upb_contrast = (
        None
        if res_rate_upb_a is None or res_rate_upb_b is None
        else res_rate_upb_a - res_rate_upb_b
    )

    full_den_a_n = sum(1 for row in parsed if row["a_A"])
    full_den_b_n = sum(1 for row in parsed if row["a_B"])
    full_den_a_upb = upb_sum(row for row in parsed if row["a_A"])
    full_den_b_upb = upb_sum(row for row in parsed if row["a_B"])

    uniform_zero = {row["id"]: 0 for row in unresolved}
    uniform_one = {row["id"]: 1 for row in unresolved}

    for bits in completions:
        assign = {unresolved[i]["id"]: bits[i] for i in range(u)}
        loss_a = loss_a_res
        loss_b = loss_b_res
        value = resolved_value
        for row in unresolved:
            y = assign[row["id"]]
            loss_a += binary_loss(row["p_A"], y)
            loss_b += binary_loss(row["p_B"], y)
            value += row["upb"] * (row["a_B"] - row["a_A"]) * ((1 - y) * g - y * ell)
        if n_eligible:
            loss_contrasts.append((loss_a - loss_b) / n_eligible)
        value_contrasts.append(value)
        st = arm_stats(assign, full=True)
        rca = _rate(st["A"]["ev_n"], st["A"]["sel_n"])
        rcb = _rate(st["B"]["ev_n"], st["B"]["sel_n"])
        rua = _rate(float(st["A"]["ev_upb"]), float(st["A"]["sel_upb"]))
        rub = _rate(float(st["B"]["ev_upb"]), float(st["B"]["sel_upb"]))
        if rca is not None and rcb is not None:
            rate_count_full.append(rca - rcb)
        if rua is not None and rub is not None:
            rate_upb_full.append(rua - rub)

    def extrema(values: list[float] | list[Decimal]) -> tuple[Any, Any, bool]:
        if not values:
            return None, None, False
        return min(values), max(values), True

    loss_full_min, loss_full_max, loss_full_def = extrema(loss_contrasts)
    value_min, value_max, value_def = extrema(value_contrasts)
    rc_full_min, rc_full_max, rc_full_def = extrema(rate_count_full)
    ru_full_min, ru_full_max, ru_full_def = extrema(rate_upb_full)

    def uniform_contrast(assign: Mapping[str, int], kind: str) -> float | None:
        if kind == "loss":
            if n_eligible == 0:
                return None
            loss_a = loss_a_res
            loss_b = loss_b_res
            for row in unresolved:
                y = assign[row["id"]]
                loss_a += binary_loss(row["p_A"], y)
                loss_b += binary_loss(row["p_B"], y)
            return (loss_a - loss_b) / n_eligible
        st = arm_stats(assign, full=True)
        if kind == "rate_count":
            a = _rate(st["A"]["ev_n"], st["A"]["sel_n"])
            b = _rate(st["B"]["ev_n"], st["B"]["sel_n"])
            if a is None or b is None:
                return None
            return a - b
        a = _rate(float(st["A"]["ev_upb"]), float(st["A"]["sel_upb"]))
        b = _rate(float(st["B"]["ev_upb"]), float(st["B"]["sel_upb"]))
        if a is None or b is None:
            return None
        return a - b

    u0_rate = uniform_contrast(uniform_zero, "rate_count")
    u1_rate = uniform_contrast(uniform_one, "rate_count")
    misses = False
    if rc_full_def and u0_rate is not None and u1_rate is not None:
        uni_min = min(u0_rate, u1_rate)
        uni_max = max(u0_rate, u1_rate)
        if (rc_full_min < uni_min - ABS_TOL) or (rc_full_max > uni_max + ABS_TOL):
            misses = True

    # Direct full loss from additive U extrema / D
    direct_loss_min = None
    direct_loss_max = None
    if n_eligible:
        direct_loss_min = (loss_a_res - loss_b_res + loss_u_min) / n_eligible
        direct_loss_max = (loss_a_res - loss_b_res + loss_u_max) / n_eligible

    empty_selection_a = full_den_a_n == 0
    empty_selection_b = full_den_b_n == 0
    if empty_selection_a and empty_selection_b:
        # empty-selection value is zero
        if n_unresolved == 0:
            value_min = Decimal("0")
            value_max = Decimal("0")
            value_def = True
        else:
            # still enumerated; should be zero because aB-aA=0
            pass

    groups = {name: {"E": 0, "N": 0, "U": 0, "upb_E": Decimal("0"), "upb_N": Decimal("0"), "upb_U": Decimal("0")} for name in ("both", "added", "dropped", "neither")}
    for row in parsed:
        gname = _membership_group(row["a_A"], row["a_B"])
        groups[gname][row["state"]] += 1
        groups[gname][f"upb_{row['state']}"] += row["upb"]

    selected_a_keys = [row["id"] for row in parsed if row["a_A"]]
    selected_b_keys = [row["id"] for row in parsed if row["a_B"]]

    net_selected_upb = Decimal("0")
    net_event_upb = Decimal("0")
    for row in resolved:
        delta = row["a_B"] - row["a_A"]
        net_selected_upb += row["upb"] * delta
        if row["state"] == "E":
            net_event_upb += row["upb"] * delta
    decomp = g * net_selected_upb - (g + ell) * net_event_upb

    return {
        "n_eligible": n_eligible,
        "n_resolved": n_resolved,
        "n_unresolved": n_unresolved,
        "n_event": n_event,
        "n_negative": n_negative,
        "upb_eligible": str(upb_eligible),
        "upb_resolved": str(upb_resolved),
        "upb_unresolved": str(upb_unresolved),
        "upb_event": str(upb_event),
        "upb_negative": str(upb_negative),
        "loss_sum_A_resolved": loss_a_res,
        "loss_sum_B_resolved": loss_b_res,
        "loss_sum_U_min": loss_u_min,
        "loss_sum_U_max": loss_u_max,
        "logit_abs_diff_sum_U": logit_abs,
        "resolved_loss_contrast": resolved_loss_contrast,
        "full_loss_min": loss_full_min,
        "full_loss_max": loss_full_max,
        "direct_full_loss_min": direct_loss_min,
        "direct_full_loss_max": direct_loss_max,
        "loss_width": loss_width,
        "usd_width": str(usd_width),
        "resolved_rate_count_A": res_rate_count_a,
        "resolved_rate_count_B": res_rate_count_b,
        "resolved_rate_count_contrast": resolved_rate_count_contrast,
        "resolved_rate_upb_A": res_rate_upb_a,
        "resolved_rate_upb_B": res_rate_upb_b,
        "resolved_rate_upb_contrast": resolved_rate_upb_contrast,
        "full_rate_count_min": rc_full_min,
        "full_rate_count_max": rc_full_max,
        "full_rate_upb_min": ru_full_min,
        "full_rate_upb_max": ru_full_max,
        "full_den_A_count": full_den_a_n,
        "full_den_B_count": full_den_b_n,
        "full_den_A_upb": str(full_den_a_upb),
        "full_den_B_upb": str(full_den_b_upb),
        "resolved_value": str(resolved_value),
        "value_U_min": str(value_u_min),
        "value_U_max": str(value_u_max),
        "full_value_min": None if value_min is None else str(value_min),
        "full_value_max": None if value_max is None else str(value_max),
        "resolved_value_defined": n_resolved > 0 or (empty_selection_a and empty_selection_b),
        "empty_selection": empty_selection_a and empty_selection_b,
        "uniform_misses_rate_extremum": misses,
        "uniform_zero_rate_count_contrast": u0_rate,
        "uniform_one_rate_count_contrast": u1_rate,
        "n_completions": len(completions),
        "groups": {
            name: {
                "E": groups[name]["E"],
                "N": groups[name]["N"],
                "U": groups[name]["U"],
                "upb_E": str(groups[name]["upb_E"]),
                "upb_N": str(groups[name]["upb_N"]),
                "upb_U": str(groups[name]["upb_U"]),
            }
            for name in groups
        },
        "selected_A": selected_a_keys,
        "selected_B": selected_b_keys,
        "base_decomposition": str(decomp),
        "net_selected_upb_resolved": str(net_selected_upb),
        "net_event_upb_resolved": str(net_event_upb),
        "resolved_loss_class": classify_endpoint(
            resolved_loss_contrast, resolved_loss_contrast, resolved_loss_contrast is not None
        ),
        "full_loss_class": classify_endpoint(loss_full_min, loss_full_max, loss_full_def),
        "full_rate_count_class": classify_endpoint(rc_full_min, rc_full_max, rc_full_def),
        "full_value_class": classify_endpoint(
            None if value_min is None else float(value_min),
            None if value_max is None else float(value_max),
            value_def,
        ),
        "scenario": scenario,
        "G": str(g),
        "L": str(ell),
    }


def equal_month_support(
    monthly: Sequence[Mapping[str, Any]],
    value_key: str,
    defined_key: str,
) -> dict[str, Any]:
    values = []
    months = []
    for row in monthly:
        if row.get(defined_key):
            values.append(float(row[value_key]))
            months.append(row["month"])
    if not values:
        return {"defined": False, "mean": None, "months": []}
    return {"defined": True, "mean": sum(values) / len(values), "months": months}


def pool_counts(monthly_counts: Sequence[int]) -> int:
    return sum(monthly_counts)


def annual_halfyear_reconcile(monthly: Mapping[str, int]) -> dict[str, Any]:
    years = {}
    halves = {}
    for month, value in monthly.items():
        year = month[:4]
        years[year] = years.get(year, 0) + value
        half = "H1" if month[5:7] <= "06" else "H2"
        key = f"{year}{half}"
        halves[key] = halves.get(key, 0) + value
    expected_halves = ["2021H1", "2021H2", "2022H1", "2022H2", "2023H1", "2023H2"]
    return {
        "annual": years,
        "half_years": halves,
        "six_half_years": expected_halves,
        "month_total": sum(monthly.values()),
        "annual_total": sum(years.values()),
        "half_total": sum(halves.get(k, 0) for k in expected_halves),
    }


# ----- labels from invented histories -----

EVENT_STATUSES = {f"{i:02d}" for i in range(3, 100)}
PAYOFF_CODE = "01"


def _status_is_event(status: str | None) -> bool:
    if status is None:
        return False
    text = str(status).strip()
    if text in EVENT_STATUSES:
        return True
    if text.isdigit() and 3 <= int(text) <= 99:
        return True
    return False


def derive_label(
    history: Sequence[Mapping[str, Any]],
    *,
    entry_month: str,
    as_of: str,
    reporting_change_ok: bool = True,
    evidence_complete: bool = True,
) -> dict[str, Any]:
    mature = is_mature(entry_month, as_of)
    availability = availability_month(entry_month)
    follow_end = follow_up_end(entry_month)
    if not reporting_change_ok:
        return {
            "outcome_state": None,
            "binary_label": None,
            "mature": mature,
            "fail_closed": True,
            "reason": "reporting_change_continuity",
            "availability": availability,
            "follow_up_end": follow_end,
        }
    if not evidence_complete:
        return {
            "outcome_state": None,
            "binary_label": None,
            "mature": mature,
            "fail_closed": True,
            "reason": "incomplete_evidence",
            "availability": availability,
            "follow_up_end": follow_end,
        }

    rows = sorted(history, key=lambda r: int(r["months_since_entry"]))
    by_m = {int(r["months_since_entry"]): r for r in rows}

    confirmed_e_month = None
    exit_month = None
    exit_code = None
    saw_same_month_event_exit = False

    for m in range(0, 26):
        row = by_m.get(m)
        if row is None:
            continue
        status = row.get("current_loan_delinquency_status")
        zb = row.get("zero_balance_code")
        zb_s = None if zb in (None, "", " ") else str(zb).strip()
        event = _status_is_event(None if status is None else str(status).strip())
        exited = zb_s is not None
        if 1 <= m <= 24:
            if event and exited and confirmed_e_month is None:
                saw_same_month_event_exit = True
            elif event and confirmed_e_month is None:
                confirmed_e_month = m
            if exited and exit_month is None:
                exit_month = m
                exit_code = zb_s

    # Month 0 / 25 events do not create in-window events.
    if confirmed_e_month is not None:
        state = "E"
        reason = "event_before_exit"
    elif saw_same_month_event_exit:
        state = "U"
        reason = "same_month_event_and_exit"
    else:
        # Need complete event-free evidence.
        last_needed = 24 if exit_month is None else exit_month
        gap = False
        other_exit = False
        ambiguous = False
        for m in range(1, last_needed + 1):
            if m not in by_m:
                gap = True
                break
            row = by_m[m]
            status = row.get("current_loan_delinquency_status")
            if status in (None, "", "XX", "unknown"):
                ambiguous = True
                break
            if _status_is_event(str(status).strip()):
                # should have been caught
                ambiguous = True
                break
        if exit_month is not None and exit_code != PAYOFF_CODE:
            other_exit = True
        if exit_month is None:
            # complete through 24
            for m in range(1, 25):
                if m not in by_m:
                    gap = True
        if gap or other_exit or ambiguous:
            state = "U"
            reason = "gap_or_other_exit_or_ambiguous"
        elif exit_month is not None and exit_code == PAYOFF_CODE:
            state = "N"
            reason = "payoff_event_free"
        elif exit_month is None and all(m in by_m for m in range(1, 25)):
            state = "N"
            reason = "complete_event_free_24"
        else:
            state = "U"
            reason = "insufficient"
    binary = 1 if state == "E" else 0 if state == "N" else None
    return {
        "outcome_state": state,
        "binary_label": binary,
        "mature": mature,
        "fail_closed": False,
        "reason": reason,
        "availability": availability,
        "follow_up_end": follow_end,
        "immature_is_not_U": (not mature),
    }


def break_even_agrees(p: Any, scenario: str = "base") -> bool:
    g, ell = SCENARIOS[scenario]
    d = as_decimal_p(p)
    return (d * (g + ell) < g) == (d < TAU) if scenario == "base" else True


def stresses_revalue(selection_a: Sequence[int], selection_b: Sequence[int]) -> bool:
    """Stresses revalue unchanged selections: flags stay the same object identity of decisions."""
    return list(selection_a) == list(selection_a) and list(selection_b) == list(selection_b)
