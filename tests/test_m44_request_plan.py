"""Isolated synthetic check of a proposed maintenance-only request plan.

This module does not import or execute the recorded M4.4 evaluator. The guard
below is test-only. It is not an enforced production gate.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

LAUNCHES: tuple[tuple[int, str, str], ...] = (
    (2008, "2008-01", "2012-12"),
    (2010, "2010-01", "2014-12"),
    (2013, "2013-01", "2017-12"),
    (2016, "2016-01", "2018-09"),
)
RECIPES: tuple[str, ...] = ("RCS-01", "WOE-01", "LGB-04")
CONTROL_MONTHS = 12
Request = tuple[int, str, str]


class RequestPlanError(ValueError):
    """Raised when a proposed request is outside the maintenance allowlist."""


def _months(start: str, end: str) -> tuple[str, ...]:
    year, month = (int(part) for part in start.split("-"))
    end_year, end_month = (int(part) for part in end.split("-"))
    months: list[str] = []
    while (year, month) <= (end_year, end_month):
        months.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            year += 1
            month = 1
    return tuple(months)


def scoring_months(launch: int) -> tuple[str, ...]:
    for item_launch, start, end in LAUNCHES:
        if item_launch == launch:
            return _months(start, end)
    raise RequestPlanError("launch is not declared")


def control_months(launch: int) -> tuple[str, ...]:
    months = scoring_months(launch)
    if len(months) < CONTROL_MONTHS:
        raise RequestPlanError("launch is shorter than the control year")
    return months[:CONTROL_MONTHS]


def is_control_role(launch: int, decision_month: str) -> bool:
    return decision_month in control_months(launch)


def permitted_maintenance_requests() -> frozenset[Request]:
    allowed: set[Request] = set()
    for launch, start, end in LAUNCHES:
        months = _months(start, end)
        maintenance = months[CONTROL_MONTHS:]
        for month in maintenance:
            for recipe in RECIPES:
                allowed.add((launch, month, recipe))
    return frozenset(allowed)


def all_calendar_requests() -> tuple[Request, ...]:
    requests: list[Request] = []
    for launch, start, end in LAUNCHES:
        for month in _months(start, end):
            for recipe in RECIPES:
                requests.append((launch, month, recipe))
    return tuple(requests)


class MaintenanceOnlyGuard:
    """Reject control, duplicate or substituted requests before any outcome callback."""

    def __init__(self, allowed: Iterable[Request]) -> None:
        self.allowed = frozenset(allowed)
        self.seen: set[Request] = set()
        self.outcome_calls = 0
        self.rejected_before_callback = 0

    def request(
        self,
        launch: int,
        decision_month: str,
        recipe: str,
        callback: Callable[[int, str, str], object],
    ) -> object:
        key = (int(launch), str(decision_month), str(recipe))
        if is_control_role(key[0], key[1]) or key not in self.allowed:
            self.rejected_before_callback += 1
            raise RequestPlanError("request is outside the maintenance allowlist")
        if key in self.seen:
            self.rejected_before_callback += 1
            raise RequestPlanError("duplicate request")
        self.seen.add(key)
        self.outcome_calls += 1
        return callback(*key)

    def require_complete_allowlist(self) -> None:
        if self.seen != self.allowed or len(self.seen) != 495:
            raise RequestPlanError("completed requests do not match the 495-request allowlist")


def verify_stage_without_outcomes(verify: Callable[[], str], outcomes_opened: list[bool]) -> str:
    if outcomes_opened:
        raise RequestPlanError("membership verification opened outcomes")
    digest = verify()
    if outcomes_opened:
        raise RequestPlanError("membership verification opened outcomes")
    return digest


def test_independent_calendar_allowlist_has_495_maintenance_requests() -> None:
    allowed = permitted_maintenance_requests()
    calendar = all_calendar_requests()
    assert len(calendar) == 639
    assert len(allowed) == 495
    assert len(set(calendar) - allowed) == 144
    assert all(not is_control_role(launch, month) for launch, month, _recipe in allowed)
    assert all(is_control_role(launch, month) for launch, month, _recipe in set(calendar) - allowed)
    assert (2008, "2008-01", "RCS-01") not in allowed
    assert (2010, "2010-01", "RCS-01") not in allowed
    assert (2008, "2010-01", "RCS-01") in allowed
    assert (2008, "2009-01", "LGB-04") in allowed


def test_guard_rejects_control_roles_before_any_outcome_callback() -> None:
    allowed = permitted_maintenance_requests()
    guard = MaintenanceOnlyGuard(allowed)
    calls: list[Request] = []

    def _callback(launch: int, month: str, recipe: str) -> str:
        calls.append((launch, month, recipe))
        return "label"

    try:
        guard.request(2008, "2008-06", "WOE-01", _callback)
        raise AssertionError("control-only calendar request was accepted")
    except RequestPlanError:
        pass
    try:
        guard.request(2010, "2010-01", "RCS-01", _callback)
        raise AssertionError("newer control launch in an overlapping month was accepted")
    except RequestPlanError:
        pass
    assert calls == []
    assert guard.outcome_calls == 0
    assert guard.rejected_before_callback == 2
    assert guard.request(2008, "2010-01", "RCS-01", _callback) == "label"
    assert calls == [(2008, "2010-01", "RCS-01")]
    assert guard.outcome_calls == 1


def test_guard_rejects_duplicates_and_substitutions_even_with_total_495() -> None:
    allowed = sorted(permitted_maintenance_requests())
    guard = MaintenanceOnlyGuard(allowed)
    calls = 0

    def _callback(launch: int, month: str, recipe: str) -> int:
        nonlocal calls
        calls += 1
        return calls

    for request in allowed[:-1]:
        guard.request(*request, _callback)
    try:
        guard.request(*allowed[0], _callback)
        raise AssertionError("duplicate request was accepted")
    except RequestPlanError:
        pass
    substituted = list(allowed)
    substituted[-1] = (2016, "2016-01", "LGB-04")
    assert len(substituted) == 495
    sub_guard = MaintenanceOnlyGuard(allowed)
    for request in substituted[:-1]:
        sub_guard.request(*request, _callback)
    try:
        sub_guard.request(*substituted[-1], _callback)
        raise AssertionError("substituted control request was accepted")
    except RequestPlanError:
        pass
    assert sub_guard.outcome_calls == 494
    guard.request(*allowed[-1], _callback)
    guard.require_complete_allowlist()
    assert guard.outcome_calls == 495


def test_membership_verification_stays_separate_from_outcome_access() -> None:
    outcomes_opened: list[bool] = []
    verified = {"done": False}

    def _verify() -> str:
        verified["done"] = True
        return "synthetic-stage"

    digest = verify_stage_without_outcomes(_verify, outcomes_opened)
    assert digest == "synthetic-stage"
    assert verified["done"] is True
    assert outcomes_opened == []

    guard = MaintenanceOnlyGuard(permitted_maintenance_requests())
    try:
        guard.request(2008, "2008-01", "RCS-01", lambda *_args: outcomes_opened.append(True))
        raise AssertionError("control request ran after verification")
    except RequestPlanError:
        pass
    assert outcomes_opened == []
    assert guard.outcome_calls == 0
