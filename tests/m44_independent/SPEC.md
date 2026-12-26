# M4.4 written specification for independent verification

Frozen development-portfolio assessment. This text is the verifier's only scientific input besides `AGGREGATE_SCHEMA.md` and `OWNERSHIP.md`. Do not read M4.4 implementation, production tests, production metrics, real records or production outputs.

## Scope

Implement a standalone aggregate reconstructor. Do not implement production code. Do not open real data, artifacts, manifests, seals, membership partitions or prediction files. Do not use Git writes.

The reconstructor consumes only additive aggregate cells. It must reconstruct pooled endpoints without rereading outcomes.

## Frozen comparison

Keep January launches 2008, 2010, 2013 and 2016 separate. Use RCS-01, WOE-01 and LGB-04. Compare `(C, R)` first, then `(F, C)` and `(F, R)`, under `absolute_risk_limit` and `fixed_share`.

Membership is already sealed. Do not recompute policy, reselect, refit, rescore or change a threshold.

- Absolute limit: stored flag that safeguarded `p < 0.0093`. Equality skips.
- Fixed share: stored flag for the lowest `(4 × N) // 5` original oriented margins, ties by canonical loan key.
- F and C fixed-share membership is identical. Controls never contribute to maintenance effects.
- First-year control months stay separate. Later carry-forwards remain in maintenance.
- No pooled effect across launches.
- Separate monthly trajectories, calendar-year contributions and pooled within-launch maintenance results.

Entry UPB `x` is exact and strictly positive. Skipping pays zero.

Payoffs on a selected loan, with no per-loan rounding:

| Scenario | G | L |
|---|---|---|
| `half_loss` | `0.00093x` | `0.049535x` |
| `base` | `0.00093x` | `0.09907x` |
| `double_loss` | `0.00093x` | `0.19814x` |

Stresses revalue the same selections.

## Sufficient statistics

For each of the four membership groups `both`, `added`, `dropped` and `neither`, retain exact E/N/U counts and UPB. `added` means skipped by A and selected by B. `dropped` means selected by A and skipped by B.

From those cells derive eligible, selected, skipped, gross and net totals. Preserve actual denominators. Distinguish undefined from observed zero.

Let `a_A` and `a_B` be the frozen membership indicators. Positive rate contrasts are A minus B. Positive value contrasts are B minus A.

## Selected rate A minus B

For weight `w = 1` or `w = x`:

- Resolved selected rate of an arm uses that arm's resolved selected denominator.
- For full bounds let `W_j` be the arm's full selected weight, including unresolved selections.
- Each event contributes `w (a_A / W_A − a_B / W_B)`. Shared selections can matter when denominators differ.
- Unresolved loans contribute 0 when `y = 0` and `w (a_A / W_A − a_B / W_B)` when `y = 1`.
- Bound each contrast directly with one shared binary `y` per unresolved loan. Add the smaller or larger possible contribution to the known resolved sum. Use full denominators.
- Recompute pooled denominators from pooled totals before bounding. Do not add monthly rate endpoints. Do not combine marginal intervals.
- Return undefined if either required selected denominator is zero.

## Scenario value B minus A

On common resolved keys, value uses observed events. For a loan, contribution of membership is `(a_B − a_A) [G − y (G + L)]`.

Report arm totals, additions, foregone value and net difference in USD and in basis points of common eligible UPB. Use resolved eligible UPB for resolved results and full eligible UPB for full bounds.

At base, verify

```
B − A = 0.10 × (0.0093 × net resolved UPB − net event UPB)
```

on matched support, where net resolved UPB is added resolved UPB minus dropped resolved UPB and net event UPB is added event UPB minus dropped event UPB.

Direct endpoints: add the smaller or larger of `v(0)` and `v(1)` for each unresolved loan to the known resolved sum. Value contributions of an unresolved loan are `(a_B − a_A) [G − y (G + L)]`. Width equals `Σ_U |a_B − a_A| (G + L)`. Common selections cancel. F/C quota value differences are zero. F/R and C/R quota effects are identical because F and C quota membership match.

Classify endpoints before presentation rounding using absolute tolerance `1e-12` about zero:

- `undefined` if either endpoint is missing
- `collapsed_zero` if both endpoints are within tolerance of zero
- `strictly_positive` if lower > tolerance
- `strictly_negative` if upper < −tolerance
- `touching_zero` if exactly one endpoint is within tolerance of zero
- `straddling_zero` if lower < −tolerance and upper > tolerance

## H6 diagnostics

Near uses the starting arm A's `p` in `[0.00744, 0.01116]`, split below versus at/above `0.0093`. Report near/far exposure, switch rates within each, share of switched UPB from near, and probability movement. Compare both arms' mean `p` and observed incidence on common resolved keys, with unresolved support, by count and by balance. Emphasize F → C versus the zero-switch quota control.

H6 reconstruction from aggregates uses stored near/far switch counts and UPB plus resolved near-band E/N/U. Do not recompute the band from production policy code.

## Independent method

For small synthetic cells, the verifier may enumerate all `2^u` shared completions of unresolved loans to confirm extrema. For reconstruction of pooled endpoints, use the analytic sufficient-statistic formulas above. Do not import production metric helpers.

Absolute tolerance for continuous comparison: `1e-12`. Counts, keys, definedness and membership identities are exact.

## Required synthetic freeze

Freeze at least these invented cases, with expected reconstructed endpoints:

1. No unresolved loans.
2. All unresolved, resolved result undefined, full bounds defined.
3. Opposite switches with unequal selected denominators.
4. Common unresolved selections that still affect rates because `W_A ≠ W_B`.
5. F/C quota identity: value contrast zero and rate contrast zero.
6. Empty selected portfolio: rates undefined, empty-selection value zero.
7. All-U selected portfolio: resolved rates undefined, full incidence bounds defined.
8. Base decomposition identity.
9. Pooled months whose rate `W` must be recomputed from totals, not from monthly endpoints.
10. Uniform all-zero or all-one unresolved assignment that misses at least one true extremum.

Write `FREEZE.json` recording `production_code_consulted: false`, case identifiers, input cells and expected reconstructed endpoints. Write `reconstruct.py` that reads cells and returns the reconstructed metrics. Write `test_reconstruct.py` self-checks. Write `FREEZE.md` describing method and cases.

The reconstructor must be able to take a list of monthly or yearly cells for one launch, recipe, policy, pair and scenario, pool the additive statistics, recompute `W`, and emit pooled endpoints.
