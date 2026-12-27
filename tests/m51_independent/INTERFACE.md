# M5.1 synthetic interface

Frozen before implementation. This is the only public synthetic surface. There is no live entry point and no authorization switch.

## Versions

- Contract: `m5.1-synthetic-preparation-v1`
- Calendar: `m5.1-final-calendar-v1`
- Numeric: `m4.1-numeric-semantics-v2`
- Reporting settings: `m5.1-reporting-settings-v1`
- Guard: `m5.1-dispatch-guard-v1`
- Seal: `m5.1-synthetic-seal-v1`
- Evaluation: `m5.1-synthetic-evaluation-v1`
- Safeguard: `m2.4-probability-safeguard-v1`, closed `[1e-12, 1-1e-12]`
- Mapping: `m2.6-calibration-mapping-v1`, solver `profiled_scalar_root`, positive slope

## Calendar constants

- Launch: `2019`
- Scoring: `2019-01` through `2023-12` (60 months)
- Run-in: `2019-01` through `2020-12` (24 months)
- Reserved evaluation: `2021-01` through `2023-12` (36 months)
- Fitting-history only: `2018-10`, `2018-11`, `2018-12`
- Horizon: 24 months. Reporting lag: 3 months. Maturity offset: 27 months.
- Evaluation cutoff: `2026-03`
- Follow-up required through: `2025-12`
- January updates: 2019, 2020, 2021, 2022, 2023
- Last fitting cohort: `2020-09`

Month roles are independent of label maturity. Immature is not `U`.

## Request purposes

`structural_validation`, `training`, `calibration`, `scoring`, `seal_verification`, `assessment`.

Evaluation requests are exactly the 108 triples `(2019, month, recipe)` for reserved months and primary recipes. Each request carries F, C and R together. Policies, scenarios and diagnostics are derived from that same response.

## Dispatch

`M51Dispatch(guard, reader, ledger)` is the only path that may invoke a reader callback.

- `validate_plan(purpose, requests)` checks the whole sequence before any label callback.
- `dispatch(request)` rechecks, consumes once, and fails closed.
- Live binding is disabled. `bind_live_reader` raises.

A fake reader is injected. The guard derives permitted requests from the locked calendar, not from caller lists.

## Reader callbacks

- Structural validation: eligible keys and structural fields only. No labels.
- Training / calibration: resolved keys, ten predictors, exact UPB, labels. Mature windows only.
- Scoring: eligible keys, ten predictors, exact UPB. No outcome, resolution or future fields.
- Seal verification: sealed bytes and inventory. No labels.
- Assessment: outcomes for a verified sealed request only.

## Numeric and policy

- `tau = 0.0093`. Absolute selection is `Decimal(str(p)) < Decimal("0.0093")`. Equality skips.
- Fixed share selects the lowest `(4 * N) // 5` oriented margins. Exact margin ties break by canonical loan key in string order.
- F and C share original margins and fixed-share membership.
- UPB is exact Decimal parsed from source text and must be strictly positive. Float balances are rejected.
- Payoffs: gain `0.00093x`; loss `0.049535x` / `0.09907x` / `0.19814x` for half / base / double.

## Seal

Monthly streams. Seal candidate coverage, predictions, raw margins, exact UPB, both policy flags including skips, and every A-based H6 assignment, without outcomes. Verify inventory and canonical bytes against separately supplied digests before the first evaluation callback. Consume those same verified bytes.

## Metrics

Positive loss and rate contrasts are A minus B. Positive value is B minus A. Tolerance `1e-12` before display rounding. Counts, keys, membership, definedness, UPB and decimal accounting are exact. Zero denominators are undefined.

H6 bands on A's `p`: far below; `[0.00744, 0.0093)`; `[0.0093, 0.01116]`; far above.

## Ledger

Durable non-identifying records: sequence, purpose, coarse request coordinates, authorization reference, status, reason. No loan identifiers, per-loan hashes, labels or payloads. Logging failure fails closed.

## Forbidden

No live reader, production command, network, real path default, or caller-defined authorization.
