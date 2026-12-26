# M4.1 written specification for independent verification

Synthetic portfolio decisions and delayed evaluation. This text is the verifier's only scientific input besides `FIXTURE_SCHEMA.md` and `OWNERSHIP.md`. Do not read M4.1 implementation, production tests or outputs.

## Scope

Implement a test-only oracle. Do not implement production code. Do not open real data, artifacts, manifests or prediction files. Do not use Git writes.

## Contracts

- One loan has one decision month. Overlapping launches may share that loan and month. Labels are shared.
- Entry UPB is exact, strictly positive, and excluded from predictors, ranking and tie-breaking.
- Exposure and payoff arithmetic uses exact decimal or scaled integers. No per-loan payoff rounding.
- Saved probability is the only threshold input. Strict `p < tau` selects. Equality skips.
- `tau` and `q` lie in `(0, 1)` and are supplied explicitly. No search and no numeric lock.
- Comparisons use the stored float representation. Adjacent values around `tau` must be distinguishable: `nextafter(tau, 0)` selects under the absolute limit; `tau` and `nextafter(tau, 1)` skip.
- Fixed share: sort ascending by unrounded oriented risk margin, then by canonical stable loan key for exact ties only. Take exactly `floor(qN)` loans from the entire monthly eligible pool. `N` is the eligible count. Record boundary ties separately from equal probabilities caused by safeguarding.
- F and C use the original oriented margin. R uses its own fitted oriented margin. F and C quota keys must match exactly, including ties.
- Launch-year F/C/R probabilities and margins are equal. After launch, F/C margins remain equal. C remaps the original margin. R has its own fitted margin and map. No new mapping, clipping, rounding or inferred coefficients.
- First-year control months stay separate. Later carry-forwards remain in maintenance.
- Scenario value of selecting a loan is `(1 - p) * G - p * L`. Select only when this modeled value is strictly positive. Both `G = 0` and `L = 0` means skip. For `G + L > 0`, positive modeled value is equivalent to `p < G / (G + L)`, including exact break-even and varying UPB. Use consistent numeric semantics at the boundary: equality skips.
- Illustrative schedule, parameterized: `G = s * tau * x`, `L = s * (1 - tau) * x` with nonnegative scale `s` and exact UPB `x`. Default illustration `s = 0.10` is not a lock. Stresses may halve or double `L` while holding `G` and membership fixed.
- Near band is A-based: starting arm `p` in `[0.8 * tau, 1.2 * tau]` with inclusive outer edges, split at `tau`. No extra clipping beyond `[0, 1]` if that is required to keep a probability domain; the unclipped inclusive edges are `[0.8 tau, 1.2 tau]`. Measure both arms on the same keys. Track absolute probability movement and near/far switch counts and UPB.

## Calendar

January launches 2008, 2010, 2013, 2016. Scoring durations 60, 60, 60, 33 months. January 60-month training and 12-month calibration windows. Maturity is 24 months of follow-up plus 3 months of reporting lag.

Expect 213 launch-months in 129 calendar months, then 165 launch-months in 117 calendar months after dropping each launch's first 12 control months. September 2018 is the last allowed entry month. September 2020 is the follow-up limit. December 2020 is the outer evaluation cutoff only. Reject out-of-range requests before any reader runs. Never read later decisions, even for counts.

Control months:

- 2008: 2008-01 through 2008-12
- 2010: 2010-01 through 2010-12
- 2013: 2013-01 through 2013-12
- 2016: 2016-01 through 2016-12

Maintenance:

- 2008: 2009-01 through 2012-12 (48)
- 2010: 2011-01 through 2014-12 (48)
- 2013: 2014-01 through 2017-12 (48)
- 2016: 2017-01 through 2018-09 (21)

## Integrity

Future real provenance is out of scope. Use synthetic pins only.

Before filtering 16 launch/recipe units to RCS-01, WOE-01 and LGB-04, verify a complete synthetic upstream stage against four independently supplied pins: prepared configuration, seal configuration, prediction seal and stage bind. Corruption in discarded LIN-01 must fail. No self-supplied trust from the payload.

Stage without an outcome handle. Bind upstream identity, code/schema versions, calendar, exposure, policies, tie rules, scenarios, complete partition inventory and canonical decision bytes to an immutable M4 seal. Emit external digests separately. Incomplete or failed stages cannot authorize evaluation.

A distinct evaluator verifies all sealed content and coverage against external expectations before the first outcome callback. Consume verified bytes. Guard against changes between checks and use. Recheck identity at completion. Withhold results on failure. Require one mature E/N/U record per key with U label null. No outcome-driven reselection. Changing outcomes must leave staged bytes unchanged. Tampering, configuration swaps, a damaged last partition and missing skips must produce zero outcome calls before verification.

Stream by month with bounded partition buffers and aggregate state. No full-history arrays, key sets or outcome joins in memory. Persist no individual records outside temporary fixtures.

## Metrics

For each launch, recipe and policy compute monthly and pooled maintenance results for pairs `(C, R)`, `(F, C)`, `(F, R)`. Keep controls separate. Partition into both, added (B only), dropped (A only), neither. Reconcile counts and UPB to both portfolios and the eligible pool, including gross and net changes.

Report E/N/U count and balance, selection and coverage shares, resolved incidence and full incidence bounds `[E/D, (E+U)/D]` with `D = E+N+U` in each weighting. Include local mean `p` versus observed incidence on the same resolved keys by count and UPB, plus support and full bounds. No diagnostic refitting.

Write `a_j` for membership, `x` for UPB and `y` for the shared event. Positive contrasts favor B.

### Scenario value B minus A

Use observed outcomes. Sum `(a_B - a_A) * [(1 - y) * G - y * L]`. Give each arm's totals, added and foregone components and contrast. Normalize resolved sums by common eligible UPB in `O` and full bounds by common eligible UPB in `D`. Report U switches by direction. Width equals `sum_U |a_B - a_A| * (G + L)`. Common selections cancel. Empty selection has zero total value.

Direct endpoints: add each U contribution's minimum or maximum over `y = 0, 1` to the resolved contribution, with full denominators for normalized bounds.

### Selected rate A minus B

For `w = 1` and `w = x`, `W_j = sum_D w * a_j` and contribution `w * (a_A / W_A - a_B / W_B) * y`. Resolved rates use their own `O` denominators. Common selections can matter. Recompute pooled `W` from totals before bounding. Never sum monthly rate endpoints for a pooled rate. Never subtract marginal intervals. Flag undefined zero denominators with reasons, including empty portfolios.

Use the four membership groups' E/N/U sufficient statistics so loans need not be retained.

Report sign, endpoint ties and ambiguity before display rounding. Absolute tolerance for independent comparison: `1e-12`.

## Oracle method

Enumerate all `2^u` shared completions of tiny pools. Recalculate both portfolios from scratch for each completion using direct sums and ratios. Do not use production selectors, metric helpers or analytic bound formulas. Compare extrema and definedness for absolute and normalized value, both rates and their contrasts. Include an explicit case where uniform all-zero and all-one assignments miss extrema.

Also independently compute selection membership from the written rules for the required selection cases.

## Freeze

Write `oracle.py`, fixtures, `FREEZE.json` and `FREEZE.md`. Record that expectations were computed from this specification by enumeration, not from production code. Self-check the oracle without importing `credit_risk.m41_*`.
