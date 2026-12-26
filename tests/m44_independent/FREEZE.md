# M4.4 independent reconstruction freeze

`production_code_consulted: false`

This freeze was written only from `SPEC.md`, `AGGREGATE_SCHEMA.md` and `OWNERSHIP.md`. The reconstructor never opens production modules, production tests, real records, seals, membership partitions or prediction files.

## Method

1. Parse additive pair cells. Group E/N/U counts and UPB are the sufficient statistics. Extra keys are ignored. Missing required keys fail.
2. Pool monthly or yearly cells that share launch, recipe, policy, pair and scenario by summing those additive statistics. Control cells are rejected from maintenance pools. `W` is recomputed from the pooled selected totals. Monthly rate endpoints are never added or averaged. Marginal monthly intervals are never combined.
3. Derive eligible, selected, skipped, gross and net totals from the four membership groups. `added` is skipped by A and selected by B. `dropped` is selected by A and skipped by B.
4. Reconstruct resolved selected rates with each arm's resolved selected denominator. Positive rate contrasts are A minus B. If either required resolved denominator is zero, the resolved rate is undefined (`null`), distinct from an observed zero.
5. Reconstruct full rate bounds with full selected weights `W_A` and `W_B`, including unresolved selections. The known resolved sum uses those full denominators. Each unresolved loan contributes 0 when `y = 0` and `w (a_A / W_A − a_B / W_B)` when `y = 1`. One shared binary `y` is used per unresolved loan. The lower and upper endpoints add the smaller or larger possible unresolved contribution to the known resolved sum. Shared selections still move the contrast when `W_A ≠ W_B`.
6. Reconstruct scenario value B minus A from membership payoffs `(a_B − a_A) [G − y (G + L)]`. Resolved value uses observed events. Direct bounds add the smaller or larger of `v(0)` and `v(1)` for each unresolved added or dropped loan. Width equals `Σ_U |a_B − a_A| (G + L)`. Common selections cancel.
7. At `scenario_id = base`, check `B − A = 0.10 × (0.0093 × net resolved UPB − net event UPB)` on resolved matched support.
8. Classify interval endpoints before presentation rounding with absolute tolerance `1e-12` about zero.

Internal arithmetic uses exact rationals. Continuous freeze values are decimal strings. Counts, definedness and membership identities are exact.

## Enumeration notes

For small unresolved cases the verifier expands aggregate cells into loans and enumerates all `2^u` shared completions. Count expansion uses one unit loan per unresolved count. UPB expansion keeps group totals; unresolved UPB is split equally across the group's unresolved count only for enumeration. Reconstruction itself uses the analytic sufficient-statistic formulas and never needs the split.

Because the unresolved rate coefficient is constant in sign and linear in weight inside a membership group, group-level min/max equals loan-level enumeration. Value extrema likewise depend only on unresolved added and dropped UPB.

Uniform all-zero or all-one completions are recorded separately. They are not used as bounds. Case 10 shows that both uniform assignments can miss the true extrema when unresolved added and dropped loans pull the contrast in opposite directions.

Pooled case 09 is enumerated after pooling (`u = 16`, 65,536 completions) to confirm that pooled bounds match the analytic formulas applied to pooled totals.

## Ambiguities resolved

- `foregone_resolved` is arm A's resolved payoff on dropped loans. The value contrast is `added_resolved − foregone_resolved`.
- `net_count_change` and `net_upb_change` are B minus A, equal to added minus dropped.
- Resolved value fields are `null` when the eligible portfolio has no resolved loans. If resolved skipped loans exist but selected loans are all unresolved, resolved value is the observed switch total, which may be zero, while resolved rates remain undefined.
- Full rate `available` is true when both full selected denominators are positive, even if the resolved rate is undefined. Reasons used: `empty_portfolio`, `zero_selected_denominator`, `zero_resolved_denominator`.
- `bps_*` uses resolved eligible UPB for the resolved result and full eligible UPB for bounds.
- Base decomposition is omitted (`null`) when resolved support is absent.
- H6 reconstruction reports only schema-available switch UPB share and mean absolute probability movement. Near/far exposure denominators are not in the aggregate schema, so they are not invented.
- F/C quota identity is frozen as a `fixed_share` / `F_C` cell with empty added and dropped groups.

## Case list

1. `01_no_unresolved` — every loan resolved; rate and value bounds collapse to the resolved contrast.
2. `02_all_unresolved` — every loan unresolved; resolved rates and resolved value undefined; full bounds defined. `u = 8`.
3. `03_opposite_switches_unequal_denominators` — added and dropped both present, `W_A ≠ W_B`. `u = 6`.
4. `04_common_unresolved_unequal_W` — unresolved loans selected by both arms; resolved count contrast is zero, full bounds are not, because `W_A ≠ W_B`. Value width remains zero. `u = 10`.
5. `05_fc_quota_identity` — identical F/C quota membership; value contrast zero and rate contrast zero.
6. `06_empty_selected_portfolio` — neither arm selects; rates undefined; empty-selection value zero.
7. `07_all_u_selected_portfolio` — selected loans all unresolved; resolved rates undefined; full incidence bounds defined. `u = 12`.
8. `08_base_decomposition_identity` — nonzero net resolved UPB and net event UPB; base identity equals the resolved value contrast.
9. `09_pooled_months_recompute_W` — two maintenance months. Pooled `W` and pooled endpoints come from summed totals. The unweighted average of monthly resolved count contrasts is not the pooled contrast.
10. `10_uniform_assignment_misses_extremum` — `u = 6`. Uniform all-zero and all-one assignments miss both the true lower and true upper rate and value extrema.

## Files

- `reconstruct.py` — standalone aggregate reconstructor
- `fixtures.py` — invented cells
- `FREEZE.json` — inputs and expected reconstructed endpoints
- `test_reconstruct.py` — self-checks with production imports banned
