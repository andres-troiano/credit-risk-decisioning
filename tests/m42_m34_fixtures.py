"""Invented M3.4b-equivalent fixtures. Schema-faithful, no live artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.analytical_dataset.m13_access import TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_replay import launch_declared_units, stage_synthetic_replay
from credit_risk.temporal_robustness.m31_state import ReplayBook
from credit_risk.temporal_robustness.m34_access import write_synthetic_fixture
from m31_fixtures import INDEX, candidate, feature, outcome, scoring_months

RUN = "synthetic-m42"
N_LOANS = 3


def scoring_tables(*, missing_month: str | None = None, n_loans: int = N_LOANS) -> TemporalTables:
    candidates = []
    features = []
    outcomes = []
    for month in scoring_months():
        if month == missing_month:
            continue
        for index in range(n_loans):
            loan_id = f"M42-{month}-{index:02d}"
            cand = candidate(loan_id, month, f"{100 + index}.00")
            feat = feature(loan_id, month, fico=str(700 + index))
            out = outcome(loan_id, month, state="N")
            cand["run_id"] = RUN
            feat["run_id"] = RUN
            out["run_id"] = RUN
            candidates.append(cand)
            features.append(feat)
            outcomes.append(out)
    return TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=RUN,
        index_version=INDEX,
    )


def write_prepared_config(path: Path, *, run_id: str = RUN) -> str:
    payload = {
        "run_id": run_id,
        "source_kind": "synthetic",
        "purpose": "m4.2-synthetic-prepared",
    }
    digest = digest_payload(payload)
    payload["content_digest"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return digest


def write_stage_bind(
    stage_dir: Path,
    *,
    prepared_digest: str,
    config_digest: str,
    seal_digest: str,
) -> str:
    fit_index = {"units": [], "traces": [], "n_base_fits_attempted": 0, "reuse_historical_fits": False}
    fit_path = stage_dir / "fits" / "index.json"
    fit_path.parent.mkdir(parents=True, exist_ok=True)
    fit_path.write_text(json.dumps(fit_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bind = {
        "stage_version": "m3.4-stage-v1",
        "prepared_config_digest": prepared_digest,
        "config_digest": config_digest,
        "seal_digest": seal_digest,
        "fit_index_sha256": sha256_file(fit_path),
        "decision_time_inventory": [],
        "assessment_authorized": False,
        "assessment_called": False,
        "later_assessment_called": False,
    }
    bind["digest"] = digest_payload({key: value for key, value in bind.items() if key != "digest"})
    (stage_dir / "stage_bind.json").write_text(json.dumps(bind, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return bind["digest"]


def write_m34b_fixture(root: Path, *, missing_month: str | None = None, n_loans: int = N_LOANS) -> dict[str, Any]:
    tables = scoring_tables(missing_month=missing_month, n_loans=n_loans)
    write_synthetic_fixture(root / "synthetic_m1", tables)
    reader = TemporalReader(tables)
    book = launch_declared_units(ReplayBook())
    stage_dir = root / "stage"
    config = {
        "run_id": RUN,
        "purpose": "m4.2-synthetic-m34b",
        "launches": [2008, 2010, 2013, 2016],
        "recipes": ["RCS-01", "WOE-01", "LGB-04", "LIN-01"],
        "strategies": ["F", "C", "R"],
    }
    seal = stage_synthetic_replay(out_dir=stage_dir, reader=reader, book=book, config=config)
    prepared_digest = write_prepared_config(root / "retained" / "prepared_config.json")
    bind_digest = write_stage_bind(
        stage_dir,
        prepared_digest=prepared_digest,
        config_digest=seal["config_digest"],
        seal_digest=seal["digest"],
    )
    months = []
    seen: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    unique_loans = {row["loan_identifier"] for row in tables.candidates}
    return {
        "root": root,
        "run_id": RUN,
        "stage_dir": stage_dir,
        "pins": {
            "prepared_config": prepared_digest,
            "seal_config": seal["config_digest"],
            "prediction_seal": seal["digest"],
            "stage_bind": bind_digest,
        },
        "n_months": len(months),
        "n_unique_scoring_loans": len(unique_loans),
        "outcome_path": root / "synthetic_m1" / "outcomes.csv.gz",
        "prepared_config_path": root / "retained" / "prepared_config.json",
        "n_loans_per_month": n_loans,
    }
