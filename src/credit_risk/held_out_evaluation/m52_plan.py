"""Separately defined M5.2 structural plan. Permits are checked against this plan."""

from __future__ import annotations

from typing import Any

from credit_risk.held_out_evaluation.m52_contract import (
    AUTHORIZED_DESTINATION,
    AUTHORIZED_REPORT,
    AUTHORIZED_RUN_ID,
    DOCUMENTED_GUIDE,
    DOCUMENTED_HEADERS,
    DOCUMENTED_LAYOUT,
    DOCUMENTED_MANIFEST,
    DOCUMENTED_NOTES,
    DOCUMENTED_SAMPLE_LOCATOR,
    OPERATIONS,
    PROTOCOL_SHA256,
    PURPOSE,
    PermissionDenied,
    locked_dates,
    required_members,
    required_sources,
)


def structural_plan(*, destination: str, live: bool) -> dict[str, Any]:
    return {
        "purpose": PURPOSE,
        "protocol_sha256": PROTOCOL_SHA256,
        "authorization_identity": AUTHORIZED_RUN_ID if live else None,
        "sources": list(required_sources()),
        "members": list(required_members()),
        "operations": list(OPERATIONS),
        "dates": locked_dates(),
        "sample_locator": DOCUMENTED_SAMPLE_LOCATOR,
        "manifest": DOCUMENTED_MANIFEST,
        "references": [
            DOCUMENTED_GUIDE,
            DOCUMENTED_NOTES,
            DOCUMENTED_LAYOUT,
            DOCUMENTED_HEADERS,
        ],
        "destination": AUTHORIZED_DESTINATION if live else destination,
        "report": AUTHORIZED_REPORT if live else None,
        "live": live,
        "output_scope": "restricted_structural",
        "sample_years": [1999, 2023],
        "excluded_sample_years": [2024, 2025, 2026],
    }


def verify_permit_against_plan(permit: Any, plan: dict[str, Any], *, destination: str) -> None:
    if permit is None:
        raise PermissionDenied("missing permit")
    if permit.purpose != plan["purpose"]:
        raise PermissionDenied("purpose is not structural_validation")
    if permit.protocol_sha256 != plan["protocol_sha256"]:
        raise PermissionDenied("protocol identity does not match the accepted digest")
    if tuple(permit.sources) != tuple(plan["sources"]):
        raise PermissionDenied("source list does not match the authorized set")
    if tuple(permit.members) != tuple(plan["members"]):
        raise PermissionDenied("member list does not match the authorized set")
    if tuple(permit.operations) != tuple(plan["operations"]):
        raise PermissionDenied("operation list does not match the authorized set")
    if dict(permit.dates) != dict(plan["dates"]):
        raise PermissionDenied("dates do not match the locked calendar")
    if permit.output_scope != plan["output_scope"]:
        raise PermissionDenied("output scope is not approved")
    if bool(permit.live) != bool(plan["live"]):
        raise PermissionDenied("live binding does not match the structural plan")
    if plan["live"]:
        if permit.authorization_identity != AUTHORIZED_RUN_ID:
            raise PermissionDenied("authorization identity mismatch")
        if plan["destination"] != AUTHORIZED_DESTINATION:
            raise PermissionDenied("output path is not approved")
        if not str(destination).endswith(AUTHORIZED_DESTINATION):
            raise PermissionDenied("output path is not approved")
        if permit.destination != str(destination):
            raise PermissionDenied("output path is not approved")
    else:
        if permit.destination != destination or permit.destination != plan["destination"]:
            raise PermissionDenied("output path is not approved")
