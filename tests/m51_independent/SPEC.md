# M5.1 written specification for independent verification

Frozen synthetic engineering rules. This text is the verifier's only scientific input besides `AGGREGATE_SCHEMA.md`, `FIXTURE_SCHEMA.md`, `INTERFACE.md` and `OWNERSHIP.md`. Do not read M5.1 implementation, integrator tests, real records or production outputs. Do not import `credit_risk`.

## Scope

Derive expected calendars, request plans, decisions, exhaustive extrema and aggregate reconstruction from these rules and invented inputs. Do not open real data. Do not use Git writes.

M5.1 is synthetic preparation only. Real phases remain closed.

## Calendar

Launch 2019. Score January 2019 through December 2023: 60 monthly pools. Run-in is the first 24 months. Reserved evaluation is the remaining 36 months.

Each January uses the preceding December as `T` and `m = T - 27 months`. Training is `[m-71, m-12]`. Calibration is `[m-11, m]`. Inclusive.

| January | T | m | Training | Calibration | Scoring role |
|---|---|---|---|---|---|
| 2019 | 2018-12 | 2016-09 | 2010-10–2015-09 | 2015-10–2016-09 | launch and run-in |
| 2020 | 2019-12 | 2017-09 | 2011-10–2016-09 | 2016-10–2017-09 | run-in |
| 2021 | 2020-12 | 2018-09 | 2012-10–2017-09 | 2017-10–2018-09 | evaluation |
| 2022 | 2021-12 | 2019-09 | 2013-10–2018-09 | 2018-10–2019-09 | evaluation |
| 2023 | 2022-12 | 2020-09 | 2014-10–2019-09 | 2019-10–2020-09 | evaluation |

Independent checks:

- October–December 2018 first enter calibration in January 2022 and training in January 2023.
- September 2020 is the last possible fitting cohort.
- December 2023 follow-up ends December 2025 and becomes available in March 2026.
- October 2020 onward supplies no fitting labels through January 2023.
- A one-month error in `T`, `m` or either window is a failed plan.
- Month role is not label maturity. A run-in label may later enter a specified fit. A reserved month is not assessed before March 2026.
- Structural truncation of follow-up is immaturity, not `U`.

## Labels from invented histories

Entry month is excluded. Follow-up is calendar months 1 through 24.

- Valid status `03`–`99` in months 1–24 before exit is `E`. A later cure leaves `E`.
- `N` requires complete event-free evidence through month 24, or verified payoff/maturity `01` through exit, with complete event-free history through exit.
- Same-month event and exit without an earlier confirmed `E` is `U`.
- A gap, other exit or ambiguous history without a confirmed event is `U`.
- Month 0 and month 25 do not create an in-window event.
- Early event or payoff does not accelerate maturity. Availability is entry plus 27 months.
- Insufficient evidence of the October 2025 reporting-change continuity fails closed.

## Requests and permissions

Separate M1.3-like purposes: structural validation, training, calibration, scoring, seal verification and assessment.

Keep eligibility, ten features, exact positive source-text UPB and outcomes separate. Ten features: Classic FICO, original LTV, DTI, principal, rate, term, purpose, occupancy, harmonized borrower count, entry age.

Training and calibration windows are disjoint, fully mature and resolved. C and R share identical calibration keys and labels. Scoring returns every eligible key without future fields.

Evaluation is exactly launch 2019 × January 2021–December 2023 × `RCS-01`/`WOE-01`/`LGB-04`: 108 distinct requests, F/C/R together. No run-in assessment, extra launch, LIN, extra control join, or extra join per policy.

Before assessment, only training and calibration may see labels, each inside its own mature window. Verification never receives labels.

Validate the entire submitted sequence for set equality, multiplicity, scope, permitted keys and complete coverage before the first label callback. A bad last request, wrong purpose, run-in substitution, extra launch, LIN, wrong cutoff, duplicate replacing a valid request at unchanged total, or missing/repeated/swapped/extra keys or arms must make zero label calls.

## State

One initial pipeline per recipe. F freezes it. C remaps the original margin. R refits and maps its own margin. Launch-year F/C/R predictions are identical. F remains immutable. C stays on the original margin. R stays on its matching refitted state.

Accept C and R jointly. Recognized post-launch calibration failure on either side, or proven single-class R training on complete valid inputs, carries both last valid systems forward intact and retries next January. A stale mapping on a new score is rejected. An unsupported launch leaves a declared gap. Incomplete evidence, other base failures, chronology, resource, integrity and unknown errors fail closed. Diagnostic unavailability cannot alter a prediction.

## Decisions

Numeric version `m4.1-numeric-semantics-v2`.

- Compare `Decimal(str(p))` with exact declared decimals.
- Absolute limit selects `p < 0.0093`. Equality skips. Adjacent floats on either side of the limit are decided by that decimal comparison.
- Inclusive H6 edges: `0.00744` and `0.01116`. The near band is closed at both declared edges. Split at `0.0093`: below is selected by the absolute limit; at or above is not.
- Fixed share uses exact integer quota `(4 * N) // 5` and lowest unrounded margins, ties by canonical string key.
- Differentiate margin ties from probability ties.
- Order invariance is required.
- F and C share ranks on the original margin, valid-margin AUC and identical quota membership.
- Reject float balances.
- Base break-even: `p(G+L) < G` agrees with the limit.
- Stresses revalue unchanged selections.
- Base decomposition: `B − A = 0.00093 × net selected UPB − 0.10 × net event UPB` on matched resolved support.

## Metrics

`O = E + N`. `D = O + U`. Positive loss and rate contrasts favor the first-named comparison only as A minus B. Positive value is B minus A.

Loss of one resolved loan is `-log(p)` if `y=1` else `-log(1-p)`, natural log, safeguarded `p`. Full loss bounds divide by `D`. Width is `Σ_U |logit(pB) − logit(pA)| / D`.

Selected rates use each arm's own denominator. Full selected weights include unresolved selections. A shared unresolved selection can still affect the rate when denominators differ. Recompute pooled ratios from totals.

Value contribution is `(aB − aA)[(1−y)G − yL]`. USD width is `Σ_U |aB − aA|(G+L)`. Basis points multiply by 10,000 and divide by common eligible UPB.

Direct endpoints add, for each unresolved loan, the smaller or larger contribution under shared `y ∈ {0,1}`. Never combine marginal endpoints. Uniform all-zero or all-one assignments can miss extrema.

Quota F/C differences vanish where defined even when arm rates are positive. Quota F/R and C/R agree.

Classify endpoints at absolute `1e-12` about zero: `undefined`, `collapsed_zero`, `strictly_positive`, `strictly_negative`, `touching_zero`, `straddling_zero`. A robust policy reversal requires opposite strict full signs.

Monthly versus pooled: pool primitive sums first. Do not add monthly rate endpoints. Equal-month support averages months with the required positive denominator and lists contributing months. Annual and half-year totals must reconcile to months. Six half-years are 2021H1 through 2023H2.

Age sensitivity restricts assessment to entry age ≤ 6 and keeps decisions fixed. Collision sensitivity assigns unresolved collisions to `E`, leaves other `U` unknown and keeps decisions fixed.

## Independent method

For tiny invented pools, enumerate all `2^u` shared binary completions of unresolved loans. Compute endpoints as the min and max over completions. Do not import production metric helpers.

Derive selection from the written rules before seeing implementation results.

Freeze `FREEZE.json` with `production_code_consulted: false`, case identifiers, invented inputs and expected endpoints. Write standalone `oracle.py`, `reconstruct.py`, `test_oracle.py` and `FREEZE.md`. Record SHA-256 of frozen expected files.

## Required freeze cases

1. Calendar table and 108-request evaluation plan.
2. One-month calendar error rejected.
3. Selection: equality skip, adjacent floats, quota flooring, string ties, F/C quota identity, order invariance.
4. No unresolved loans.
5. All unresolved; resolved undefined; full bounds defined.
6. No selection: rates undefined; empty-selection value zero.
7. Only common selections.
8. Opposite switches.
9. Unequal denominators.
10. Shared unresolved selections with unequal weights.
11. Sparse months and equal-month support.
12. Ties.
13. Zero denominators.
14. Uniform assignment that misses at least one true extremum.
15. Loss and USD width identities.
16. Quota F/C zero contrast and F/R = C/R quota identity.
17. Base decomposition.
18. H6 reconstruction from aggregates alone, including both weights, both probability sums, absolute movement, exposure and switches by A-side and outcome, including `U` on both sides.
19. Detection of a missing U side or altered sum. A missing group is not inferred to be zero.
