"""Independent M4.1 numeric-semantics supplement oracle.

Expectations use declared decimal proportions and integer/rational arithmetic.
Stored floats enter policy arithmetic only through the shortest round-trip
decimal ``str(float_value)``. This module does not import production code.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from typing import Any, Iterable, Mapping, Sequence

VERSION = "m4.1-numeric-semantics-v2"

_ZERO = Decimal("0")
_ONE = Decimal("1")
_H6_LOW = Decimal("0.8")
_H6_HIGH = Decimal("1.2")


def declared_decimal(value: Any) -> Decimal:
    """Interpret a declared proportion or stored probability as an exact decimal.

    Python floats use the shortest round-trip decimal ``str(value)``. The exact
    binary expansion of the stored float is rejected by construction.
    """
    if isinstance(value, bool) or value is None:
        raise TypeError(f"unsupported numeric value: {value!r}")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, Fraction):
        return Decimal(value.numerator) / Decimal(value.denominator)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, str):
        return Decimal(value)
    raise TypeError(f"unsupported numeric value: {type(value)!r}")


def declared_ratio(value: Any) -> tuple[int, int]:
    """Return ``(numerator, denominator)`` of the declared decimal."""
    return declared_decimal(value).as_integer_ratio()


def floor_quota(q: Any, n: int) -> int:
    """Return ``floor(qN)`` from the declared decimal ``q`` by integer division."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("N must be an int")
    if n < 0:
        raise ValueError("N must be nonnegative")
    q_dec = declared_decimal(q)
    if not (_ZERO < q_dec < _ONE):
        raise ValueError("declared q must lie in (0, 1)")
    numerator, denominator = q_dec.as_integer_ratio()
    return (numerator * n) // denominator


def absolute_limit_select(p: Any, tau: Any) -> bool:
    """Select only when ``decimal(p) < decimal(tau)``. Equality skips."""
    return declared_decimal(p) < declared_decimal(tau)


def illustrative_payoffs(tau: Any, scale: Any, x: Any) -> tuple[Decimal, Decimal]:
    """Return exact ``G = scale * tau * x`` and ``L = scale * (1 - tau) * x``."""
    tau_d = declared_decimal(tau)
    scale_d = declared_decimal(scale)
    x_d = declared_decimal(x)
    gain = scale_d * tau_d * x_d
    loss = scale_d * (_ONE - tau_d) * x_d
    return gain, loss


def scenario_value_select(p: Any, gain: Any, loss: Any) -> bool:
    """Select only when payoffs are not both zero and ``p * (G + L) < G``."""
    p_d = declared_decimal(p)
    gain_d = declared_decimal(gain)
    loss_d = declared_decimal(loss)
    if gain_d == _ZERO and loss_d == _ZERO:
        return False
    return p_d * (gain_d + loss_d) < gain_d


def modeled_scenario_value(p: Any, gain: Any, loss: Any) -> Decimal:
    """Return ``(1 - p) * G - p * L`` with declared decimal arithmetic."""
    p_d = declared_decimal(p)
    gain_d = declared_decimal(gain)
    loss_d = declared_decimal(loss)
    return (_ONE - p_d) * gain_d - p_d * loss_d


def h6_edges(tau: Any) -> tuple[Decimal, Decimal]:
    """Return inclusive H6 edges ``(0.8 * tau, 1.2 * tau)`` as declared decimals."""
    tau_d = declared_decimal(tau)
    return _H6_LOW * tau_d, _H6_HIGH * tau_d


def h6_inside(p: Any, tau: Any) -> bool:
    """Return whether ``p`` lies in the inclusive declared H6 band."""
    low, high = h6_edges(tau)
    p_d = declared_decimal(p)
    return low <= p_d <= high


def _candidate_sort_key(candidate: Mapping[str, Any]) -> tuple[float, str]:
    margin = candidate["oriented_margin"]
    if not isinstance(margin, float):
        margin = float(margin)
    key = candidate["loan_identifier"]
    if not isinstance(key, str):
        raise TypeError("loan_identifier must be a str")
    return (margin, key)


def fixed_share_keys(candidates: Sequence[Mapping[str, Any]], q: Any) -> list[str]:
    """Select exactly ``floor(qN)`` keys by ascending margin, then canonical key."""
    ordered = sorted(candidates, key=_candidate_sort_key)
    k = floor_quota(q, len(ordered))
    return [row["loan_identifier"] for row in ordered[:k]]


def decision_label(selected: bool) -> str:
    return "select" if selected else "skip"


def adjacent_stored_floats(center: float) -> tuple[float, float, float]:
    """Return ``(nextafter toward 0, center, nextafter toward 1)``."""
    import math

    if not isinstance(center, float):
        center = float(center)
    return (math.nextafter(center, 0.0), center, math.nextafter(center, 1.0))


def quota_boundary_neighbors(q: Any, n_at_integer: int) -> dict[str, int]:
    """Record ``floor(qN)`` at an integer product and the adjacent counts."""
    if n_at_integer < 1:
        raise ValueError("integer-boundary N must be at least 1")
    return {
        "n_below": n_at_integer - 1,
        "k_below": floor_quota(q, n_at_integer - 1),
        "n_at": n_at_integer,
        "k_at": floor_quota(q, n_at_integer),
        "n_above": n_at_integer + 1,
        "k_above": floor_quota(q, n_at_integer + 1),
    }


def evaluate_threshold_triple(
    tau: Any,
    stored_center: float,
    gain: Any | None = None,
    loss: Any | None = None,
    scale: Any = "0.10",
    x: Any | None = None,
) -> list[dict[str, Any]]:
    """Evaluate absolute-limit and scenario-value decisions on adjacent floats."""
    below, center, above = adjacent_stored_floats(stored_center)
    if gain is None or loss is None:
        if x is None:
            raise ValueError("illustrative payoffs require x when G/L are omitted")
        gain, loss = illustrative_payoffs(tau, scale, x)
    rows = []
    for stored in (below, center, above):
        abs_sel = absolute_limit_select(stored, tau)
        scen_sel = scenario_value_select(stored, gain, loss)
        rows.append(
            {
                "stored_p": stored,
                "stored_p_str": str(stored),
                "declared_p": str(declared_decimal(stored)),
                "absolute_limit": decision_label(abs_sel),
                "scenario_value": decision_label(scen_sel),
            }
        )
    return rows


def evaluate_h6_edge(tau: Any, edge_literal: str) -> dict[str, Any]:
    """Classify the stored float of a declared H6 edge and its adjacent floats."""
    stored_edge = float(edge_literal)
    below, center, above = adjacent_stored_floats(stored_edge)
    low, high = h6_edges(tau)
    classified = []
    for stored in (below, center, above):
        classified.append(
            {
                "stored_p": stored,
                "stored_p_str": str(stored),
                "declared_p": str(declared_decimal(stored)),
                "inside": h6_inside(stored, tau),
            }
        )
    return {
        "tau": str(declared_decimal(tau)),
        "declared_edge": str(declared_decimal(edge_literal)),
        "stored_edge": stored_edge,
        "stored_edge_str": str(stored_edge),
        "band_low": str(low),
        "band_high": str(high),
        "adjacent": classified,
        "edge_inside": h6_inside(stored_edge, tau),
        "outside_adjacent_are_outside": (not classified[0]["inside"])
        if declared_decimal(edge_literal) == low
        else (not classified[2]["inside"]),
    }


def fc_quota_membership(
    f_candidates: Sequence[Mapping[str, Any]],
    c_candidates: Sequence[Mapping[str, Any]],
    q: Any,
) -> dict[str, Any]:
    """Return F and C quota keys; the two lists must match, including ties."""
    f_keys = fixed_share_keys(f_candidates, q)
    c_keys = fixed_share_keys(c_candidates, q)
    return {
        "n": len(f_candidates),
        "k": floor_quota(q, len(f_candidates)),
        "f_keys": f_keys,
        "c_keys": c_keys,
        "identical": f_keys == c_keys,
    }


def iter_required_quota_rows() -> Iterable[dict[str, Any]]:
    required = (
        ("0.82", 150, 123),
        ("0.82", 4800, 3936),
        ("0.29", 100, 29),
        ("0.3", 3, 0),
    )
    for q, n, expected in required:
        yield {
            "q": q,
            "N": n,
            "k": floor_quota(q, n),
            "expected_k": expected,
            "ratio": list(declared_ratio(q)),
        }
