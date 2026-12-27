"""Synthetic M3.4 fixtures. Pins and loan counts are invented."""

from __future__ import annotations

import json
from pathlib import Path

from credit_risk.analytical_dataset.m13_access import TemporalTables
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_identity import handoff_digest
from credit_risk.temporal_robustness.m32_recipes import source_recipe, synthetic_handoff_payload
from credit_risk.temporal_robustness.m34_access import write_synthetic_fixture
from m32_fixtures import (
    INDEX,
    _append_month,
    add_months,
    candidate,
    feature,
    month_span,
    outcome,
)

RUN = "synthetic-m34"
FIT_LOANS_PER_MONTH = 40
SCORE_LOANS_PER_MONTH = 8
GAP_MONTH = "2011-06"


def _state_for(index: int, fico: int) -> str:
    event = (index % 11 == 0) if fico >= 720 else (index % 3 != 0)
    return "E" if event else "N"


def full_calendar_tables() -> TemporalTables:
    tables: dict[str, list] = {"candidates": [], "features": [], "outcomes": []}
    index = 0
    for month in month_span("1999-10", "2018-09"):
        n_loans = FIT_LOANS_PER_MONTH if month <= "2015-09" else SCORE_LOANS_PER_MONTH
        if month >= "2008-01" and month > "2015-09":
            n_loans = SCORE_LOANS_PER_MONTH
        elif month >= "2008-01":
            n_loans = FIT_LOANS_PER_MONTH
        if month == GAP_MONTH:
            for item in range(n_loans):
                loan_id = f"GAP-{month}-{item:02d}"
                row = feature(loan_id, month, index)
                row["run_id"] = RUN
                cand = candidate(loan_id, month, f"{100000 + index}.00")
                cand["run_id"] = RUN
                cand["age_at_most_six"] = "true" if int(row["entry_age"]) <= 6 else "false"
                tables["candidates"].append(cand)
                tables["features"].append(row)
                tables["outcomes"].append(outcome(loan_id, month, state="U"))
                tables["outcomes"][-1]["run_id"] = RUN
                index += 1
            continue
        start = index
        index = _append_month(
            tables,
            month,
            n_loans=n_loans,
            start_index=index,
            prefix="M34",
            unresolved_last=(month in {"2008-01", "2009-01", "2016-01"}),
        )
        for offset, row in enumerate(tables["candidates"][-(index - start) :]):
            row["run_id"] = RUN
            feat = tables["features"][-(index - start) + offset]
            feat["run_id"] = RUN
            row["age_at_most_six"] = "true" if int(feat["entry_age"]) <= 6 else "false"
            tables["outcomes"][-(index - start) + offset]["run_id"] = RUN
    return TemporalTables(
        candidates=tables["candidates"],
        features=tables["features"],
        outcomes=tables["outcomes"],
        run_id=RUN,
        index_version=INDEX,
    )


def invented_digest(label: str) -> str:
    return digest_payload({"synthetic_m34": label})


def recipe_pins() -> dict[str, dict[str, str]]:
    pins = {}
    for alias in ("RCS-01", "WOE-01", "LGB-04", "LIN-01"):
        recipe = source_recipe(alias)
        pins[alias] = {
            "candidate_id": recipe["candidate_id"],
            "settings_digest": recipe["settings_digest"],
        }
    return pins


def write_synthetic_root(root: Path) -> dict[str, str]:
    tables = full_calendar_tables()
    identity = write_synthetic_fixture(root / "synthetic_m1", tables)
    manifest = invented_digest("manifest")
    ranking = invented_digest("ranking")
    seal = invented_digest("m2-seal")
    handoff = synthetic_handoff_payload(run_id=RUN, manifest_digest=manifest, ranking_digest=ranking)
    handoff["provenance"]["corrected_seal_digest"] = seal
    handoff["content_digest"] = handoff_digest(handoff)
    handoff_dir = root / "handoff"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    (handoff_dir / "handoff.json").write_text(json.dumps(handoff, indent=2, sort_keys=True) + "\n")
    (handoff_dir / "digest.sha256").write_text(handoff["content_digest"] + "\n")
    pins = recipe_pins()
    (root / "recipe_pins.json").write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    return {
        "run_id": RUN,
        "handoff_digest": handoff["content_digest"],
        "manifest_digest": manifest,
        "ranking_digest": ranking,
        "m2_seal_digest": seal,
        "identity_digest": identity["identity_digest"],
        "handoff_path": str(handoff_dir / "handoff.json"),
        "recipe_pins_path": str(root / "recipe_pins.json"),
    }
