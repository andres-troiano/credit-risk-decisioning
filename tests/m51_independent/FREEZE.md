# M5.1 independent freeze

Independent verifier freeze for synthetic M5.1 engineering. Scientific input was limited to `SPEC.md`, `AGGREGATE_SCHEMA.md`, `FIXTURE_SCHEMA.md`, `INTERFACE.md` and `OWNERSHIP.md`. Production code, integrator tests, real records and production outputs were not consulted. `production_code_consulted` is `false`.

## Method

1. Derive January 2019–2023 calendars from `T = preceding December`, `m = T - 27 months`, training `[m-71, m-12]`, calibration `[m-11, m]`.
2. Build the 108 evaluation requests as launch `2019` × reserved months `2021-01`–`2023-12` × `RCS-01`/`WOE-01`/`LGB-04`.
3. Derive absolute selection from `Decimal(str(p)) < Decimal("0.0093")`. Equality skips. H6 bands use inclusive edges `0.00744` and `0.01116`.
4. Derive fixed-share membership from quota `(4 * N) // 5`, lowest unrounded margins, and canonical string-key ties. F and C share original-margin quota membership.
5. For each tiny invented metric pool, enumerate all `2^u` shared binary completions of unresolved loans. Endpoints are the min and max of the contrast over those completions. Direct additive U contributions are used only as a cross-check for separable loss and value.
6. Reconstruct pooled predictive, decision and H6 quantities from aggregate cells alone. A missing required group or U side fails. A missing group is not treated as zero. Pooled rate endpoints are recomputed from pooled primitive groups; monthly rate endpoints are not added.
7. Absolute tolerance for continuous values is `1e-12`. Counts, keys, membership and definedness are exact.

Invented identifiers use the `SYN-` prefix. Margins, probabilities, UPB strings and labels are invented.

## Cases

| Id | Coverage |
|---|---|
| C01 | Calendar table for January 2019–2023, independent month arithmetic, 108-request evaluation plan |
| C02 | One-month errors in `T`, `m` or either window rejected |
| C03 | Selection: `p == 0.0093` skips; adjacent floats; inclusive band edges `0.00744` and `0.01116`; quota `(4*N)//5`; string ties; F/C quota identity; order invariance |
| C04 | Tiny pool with no unresolved loans |
| C05 | All unresolved; resolved rates undefined; full bounds defined |
| C06 | No selection: rates undefined; empty-selection value zero |
| C07 | Only common selections |
| C08 | Opposite switches |
| C09 | Unequal denominators |
| C10 | Shared unresolved selection with unequal weights |
| C11 | Sparse months and equal-month support |
| C12 | Margin ties versus probability ties |
| C13 | Zero denominators |
| C14 | Uniform all-zero / all-one assignment misses a true rate extremum |
| C15 | Loss width and USD width identities |
| C16 | Quota F/C zero contrast where defined; quota F/R and C/R agree |
| C17 | Base decomposition `B − A = 0.00093 × net selected UPB − 0.10 × net event UPB` |
| C18 | H6 reconstruction from aggregates alone: both weights, both probability sums, absolute movement, exposure, switches by A-side and outcome, including U on both sides |
| C19 | Missing U side or altered sum is detected; a missing group is not inferred to be zero |

Supporting invented label histories exercise event-with-cure, complete `N`, payoff `N`, same-month event/exit `U`, gaps, other exits, month 0/25 exclusion, and immature early events. Invalid evaluation plans record zero label callbacks.

## Independence statement

This freeze was written from the five shared freeze documents and invented fixtures only. The oracle does not import `credit_risk` or any production metric helper. Implementation modules, `tests/test_m51_*.py`, `/data`, `/artifacts`, manifests, pointers and production outputs were not opened.

## Calendar anchors frozen from the written rules

- October–December 2018 first enter calibration in January 2022 and training in January 2023.
- September 2020 is the last fitting cohort.
- December 2023 follow-up ends December 2025 and becomes available in March 2026.
- October 2020 onward supplies no fitting labels through January 2023.
- December 2023 is a reserved evaluation month, not assessed before March 2026.

## Numeric anchors

- Absolute limit equality `0.0093` skips.
- Adjacent floats `0.009299999999999998` and `0.009300000000000001` follow decimal comparison.
- Base break-even `p(G+L) < G` agrees with the `0.0093` limit because `G+L = 0.10`.
- Safeguard interval is closed `[1e-12, 1-1e-12]`.
