# M5.1 aggregate schema

Sufficient monthly primitive sums. Reconstruction must not reread labels.

## Predictive monthly cell

Coordinates: launch, recipe, pair `(A,B)`, decision month.

Retain:

- `n_eligible`, `n_resolved`, `n_unresolved`, `n_event`, `n_negative`
- `upb_eligible`, `upb_resolved`, `upb_unresolved`, `upb_event`, `upb_negative`
- `loss_sum_A_resolved`, `loss_sum_B_resolved`
- `loss_sum_U_min`, `loss_sum_U_max`
- `logit_abs_diff_sum_U`

Resolved loss contrast is `(loss_sum_A_resolved - loss_sum_B_resolved) / n_resolved` when `n_resolved > 0`. Full endpoints add the unresolved extrema and divide by `n_eligible`. Width equals `logit_abs_diff_sum_U / n_eligible`.

## Decision monthly cell

Coordinates: launch, recipe, pair, policy, scenario, decision month.

For each membership group `both`, `added`, `dropped`, `neither` retain exact E/N/U counts and UPB, plus unresolved collision counts and collision UPB. `added` means skipped by A and selected by B. `dropped` means selected by A and skipped by B.

Also retain:

- selected and skipped counts and UPB for A and B
- resolved and full selected denominators by count and UPB
- resolved event counts and event UPB for A and B
- resolved value sums for A and B
- `value_U_min`, `value_U_max`
- `rate_count_U_min`, `rate_count_U_max`
- `rate_upb_U_min`, `rate_upb_U_max`
- joint selection × E/N/U groups for A and B
- eligible UPB resolved and full

A missing group is absent, not zero. Reconstruction must fail if a required group is missing.

## H6 monthly cell

Coordinates: launch, recipe, pair, policy, decision month, A-side band, joint decision.

Bands: `far_below`, `near_below`, `near_at_or_above`, `far_above`.

Joint decisions: `both`, `added`, `dropped`, `neither`.

Retain both weights: count `w=1` and exact UPB. Also retain `sum_w_pA`, `sum_w_pB`, `sum_w_abs_p_diff`, and the same quantities split by E/N/U, including U on both sides.

Do not infer a missing U side as zero.

Near exposure is `near_below + near_at_or_above`. Far exposure is the complement. Quota F/C switches are zero.

## Pooling

Add counts, UPB and primitive sums. Recompute ratios from pooled totals. Equal-month summaries average defined monthly endpoints. Annual and half-year cells are sums of their months.

Pre-join totals are stored separately: eligible keys, selected counts, UPB sums, and H6 exposure, without outcomes. After evaluation, reconstructed eligible counts and UPB must match those pre-join totals.
