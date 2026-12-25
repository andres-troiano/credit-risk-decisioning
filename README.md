# Credit risk decisioning

Local tooling for a retrospective mortgage-selection study. Raw loan records stay on disk and outside version control.

## Setup

```bash
uv sync --group dev
```

## Tests

Public tests use synthetic archives only:

```bash
uv run pytest
```

## M0.1 access commands

Place authorized Freddie Mac sample archives in `data/raw/freddie_mac/sample`. These commands read those local files when present. They print structural summaries only. They need no private reports.

```bash
uv run credit-risk m01 inventory --root .
uv run credit-risk m01 schema-check --root .
uv run credit-risk m01 coverage-scan --root .
uv run credit-risk m01 freeze-config --root . --coverage-end 2026-06 --coverage-basis development_archive_period_scan_lower_bound_reserved_archives_not_opened
uv run credit-risk m01 boundary-checks --root .
uv run credit-risk m01 build --root . --label full
```

`coverage-scan` writes `artifacts/m0_1/development_coverage_scan.json`. The historical freeze used `max_period` `202606`, written as `--coverage-end 2026-06`. If a later scan reports a different development coverage end, freeze that scanned month instead. `build` refuses to process real records until synthetic boundary checks pass and the frozen access configuration contains coverage and the latest allowed decision. A successful full build writes a new timestamped run identifier to `data/interim/m0/CURRENT.json` and replaces the accepted views under `data/interim/m0/accepted`.

## Accepted run identifier

M0.2 and M0.3 resolve `data/interim/m0/CURRENT.json` once per command. The default expected identifier is the historical run `20261224T165250Z_full` with index `m0.1-entry-v2`. Read the accepted identifier from the pointer:

```bash
uv run python -c "import json; print(json.load(open('data/interim/m0/CURRENT.json'))['run_id'])"
```

Pass that independently expected identifier with `--expected-run-id`. The value must match `CURRENT.json`. Each command reads the accepted pointer and the fixed path `data/interim/m0/accepted`. A path supplied as the run identifier is rejected.

## M0.2 audit commands

These commands use the accepted development views. They print aggregates only and need no private reports. Preflight and audit outputs are written under `artifacts/m0_2/<run_id>/`.

Historical accepted run, using the default pin:

```bash
uv run credit-risk m02 preflight --root .
uv run credit-risk m02 population --root .
uv run credit-risk m02 follow-up --root .
uv run credit-risk m02 integrate --root .
```

A later accepted full run that still meets the same development contract:

```bash
uv run credit-risk m02 preflight --root . --expected-run-id <accepted-run-id>
uv run credit-risk m02 population --root . --expected-run-id <accepted-run-id>
uv run credit-risk m02 follow-up --root . --expected-run-id <accepted-run-id>
uv run credit-risk m02 integrate --root . --expected-run-id <accepted-run-id>
```

## M0.3 feasibility commands

These commands use the accepted development views and the M0.2 evidence for the same pinned run. They print aggregates only and need no private reports. Outputs are written under `artifacts/m0_3/<run_id>/`. M0.3 reads M0.2 evidence only from `artifacts/m0_2/<run_id>/` for the pinned identifier.

Historical accepted run:

```bash
uv run credit-risk m03 preflight --root .
uv run credit-risk m03 audit --root .
```

A later accepted full run:

```bash
uv run credit-risk m03 preflight --root . --expected-run-id <accepted-run-id>
uv run credit-risk m03 audit --root . --expected-run-id <accepted-run-id>
```

## M1.1 entry commands

These commands pin the accepted development run, read only the entry index and population view for construction, and print aggregates. Row-level outputs stay under ignored `data/interim/m1/<run_id>/` and `artifacts/m1_1/<run_id>/`.

Historical accepted run:

```bash
uv run credit-risk m11 preflight --root .
uv run credit-risk m11 build --root .
```

A later accepted full run:

```bash
uv run credit-risk m11 preflight --root . --expected-run-id <accepted-run-id>
uv run credit-risk m11 build --root . --expected-run-id <accepted-run-id>
```

## M1.2 outcome commands

These commands pin the accepted development run and the current M1.1 candidate table, read permitted follow-up offsets 1–24, and print aggregates. Outcome rows stay under ignored `data/interim/m1/<run_id>/` and `artifacts/m1_2/<run_id>/`. Classification uses follow-up histories only. Entry balances are joined after classification for reconciliation. Public tests use synthetic records only.

M1.2 `early_payoff` is true only for a verified code `01` exit at offsets 1–23 among negatives. The M0.3 inclusive total 249,844 also includes verified code `01` exits at month 24 after a complete event-free horizon. A month-24 exit alone does not establish a negative.

Historical accepted run:

```bash
uv run credit-risk m12 preflight --root . --expected-run-id 20261224T165250Z_full
uv run credit-risk m12 build --root . --expected-run-id 20261224T165250Z_full
```

A later accepted full run still requires the matching M1.1 dataset `m1.1-entries-v1.1` for that identifier:

```bash
uv run credit-risk m12 preflight --root . --expected-run-id <accepted-run-id>
uv run credit-risk m12 build --root . --expected-run-id <accepted-run-id>
```

## M1.3 temporal access

These commands pin the accepted development run and the current M1.1 and M1.2 datasets. They print aggregates only. Public tests use synthetic tables. Scoring reads candidates and features. Fitting and later assessment also read outcomes. The interface never rebuilds M1.1 or M1.2 and never opens sample archives.

Historical accepted run:

```bash
uv run credit-risk m13 preflight --root . --expected-run-id 20261224T165250Z_full
uv run credit-risk m13 smoke --root . --expected-run-id 20261224T165250Z_full
```

A later accepted full run still requires matching `m1.1-entries-v1.1` and `m1.2-outcomes-v1` for that identifier:

```bash
uv run credit-risk m13 preflight --root . --expected-run-id <accepted-run-id>
uv run credit-risk m13 smoke --root . --expected-run-id <accepted-run-id>
```

Python callers use typed requests. The reader recomputes the canonical window and rejects a widened schedule or a later cutoff.

```python
from credit_risk.m13_access import (
    MonthlyScoringRequest,
    PrimaryCalibrationRequest,
    TemporalAccess,
    TrainingRequest,
)

access = TemporalAccess(root, expected_run_id="20261224T165250Z_full")
train = access.training(TrainingRequest(update_year=2015))
cal = access.primary_calibration(PrimaryCalibrationRequest(update_year=2015))
score = access.monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2015-01"))
# January 2015: train 2006-10..2011-09, calibrate 2011-10..2012-09.
# Estimator inputs are train.predictors / cal.predictors / score.predictors.
# Keys and entry balances stay in .keys and .exposure.
```

## M1.4 reconciliation

These commands pin the accepted development run and the current M1.1–M1.3 contracts. They print aggregates only. Public tests use synthetic tables. The reconciliation reuses accepted M1 row-level outputs and matching M0 aggregates as read-only reference evidence. It does not rebuild earlier milestones or open sample archives.

Historical accepted run:

```bash
uv run credit-risk m14 preflight --root . --expected-run-id 20261224T165250Z_full
uv run credit-risk m14 reconcile --root . --expected-run-id 20261224T165250Z_full
```

A later accepted full run still requires the matching M1 dataset versions for that identifier:

```bash
uv run credit-risk m14 preflight --root . --expected-run-id <accepted-run-id>
uv run credit-risk m14 reconcile --root . --expected-run-id <accepted-run-id>
```

## Reproduction

The historical M0 audit used run `20261224T165250Z_full` and index `m0.1-entry-v2`. Those identifiers remain the provenance of the accepted feasibility result. A rebuilt extract receives a new timestamp. Reproduction of that later accepted full run requires `--expected-run-id` on every M0.2 and M0.3 command, matching `CURRENT.json`.

## M2.5 development preflight

This command pins the accepted development run, checks calendar membership, feature domains and training-only term support, and stops before fitting. It prints aggregates only. Detailed outputs stay under ignored `artifacts/m2_5/<run_id>/`. Public tests use synthetic tables.

```bash
uv run credit-risk m25 preflight --root . --expected-run-id 20261224T165250Z_full
```

The same schema, field restrictions, index version, full-run status, file hashes, development boundaries, monthly offsets and published reference totals still apply. The December 2020 information cutoff, September 2018 decision cutoff, September 2020 follow-up limit, 24-month horizon and three-month allowance remain required. A different release or changed totals fail preflight. Input identity is established from the accepted pointer hashes and the corresponding accepted files.

This patch did not rebuild the historical extract and did not rerun M0.2 or M0.3 on real views.
