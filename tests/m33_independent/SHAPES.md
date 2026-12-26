# Independent M3.3 shapes

This note freezes the input and output shapes used by the test-only enumerator
in `reference.py`. It is not a production contract import.

## Paired loan record (enumerator input)

Each already-paired loan is one dict. Keys must be exactly this set:

```
{
  "loan_identifier": str,
  "decision_month": "YYYY-MM",
  "launch": int,
  "specification": str,
  "recipe": str,
  "strategy_probs": {"F": float, "C": float, "R": float},
  "strategy_margins": {"F": float, "C": float, "R": float},
  "outcome_state": "E" | "N" | "U",
  "binary_label": 1 | 0 | None,
  "entry_upb": str,
  "age_at_most_six": bool,
  "dti_missing": bool,
  "mature": True
}
```

Rules frozen here:

- `strategy_probs` are stored safeguarded values in `(0, 1)`. The enumerator
  does not re-clip.
- `strategy_margins` must use the same keys as `strategy_probs`. Margins are
  not used in the log-loss enumerator.
- `binary_label` is `1` iff `E`, `0` iff `N`, and `None` iff `U`.
- `mature` must be `True`. Immature records raise `ValueError`.
- Extra or missing record keys raise `ValueError`.
- Extra strategy names raise `ValueError`. Missing required strategies raise
  `ValueError`.
- Duplicate strategy keys cannot appear in a dict; they are detected when
  joining one-row-per-strategy records (`STRATEGY_ROW_FIELDS` below).
- `entry_upb` stays exact decimal text. Weighting is equal-loan, not dollar.

A pool passed to `evaluate_pair` / `evaluate_pool` must be a single
`(launch, specification)`. Recipe may vary, so a carry-forward month stays in
the same pool. Mixed launches raise `ValueError`. Use `evaluate_grouped` to
keep launches separate.

## Strategy-row join input (invalid-coverage fixtures)

Production-like rows, one strategy per row, are joined by
`(loan_identifier, decision_month, launch, specification, recipe)`:

```
loan_identifier, decision_month, launch, specification, recipe,
strategy, predicted_probability, raw_margin,
outcome_state, binary_label, entry_upb,
age_at_most_six, dti_missing, mature
```

Join failures: missing required strategy, extra strategy name, duplicate
strategy for the same loan key, inconsistent outcomes across strategies.

## Ordered pair output

`evaluate_pair(records, (A, B))` returns one dict. Positive `d` favors `B`.

```
{
  "pair": (A, B),
  "pair_label": "C_minus_R" | "F_minus_C" | "F_minus_R",
  "n_events", "n_negatives", "n_unresolved", "n_resolved", "n_eligible",
  "resolved_sum": S,
  "resolved_mean": S/O or None if O == 0,
  "lower", "upper", "width",          # None if D == 0
  "width_from_logits",               # None if D == 0
  "interval_class": strictly_positive | strictly_negative | touching_zero
                    | straddling_zero | collapsed_zero | undefined,
  "undefined_reason": "no_eligible_loans" | None,
  "equal_month_resolved_mean",       # None if no month has O > 0
  "equal_month_lower", "equal_month_upper",  # None if no month has D > 0
  "resolved_months", "endpoint_months",
  "n_resolved_months", "n_endpoint_months",
  "completions": optional list of per-completion means for tiny pools,
  "closed_form": diagnostic closed-form bounds (not a second official interval),
  "age_groups": {"age_le_6": contribution, "age_gt_6": contribution},
  "dti_groups": {"dti_observed": contribution, "dti_missing": contribution}
}
```

Counts: `O = n_resolved = E+N`, `D = n_eligible = O+U`. Empty denominators
stay `None`; the enumerator does not invent values.

`completions` is present when `0 < D` and `U <= 12`. Each item is
`{"bits", "labels", "mean", "equal_month_mean"}`.
`mean` is the full-pool mean difference after assigning the completion bits
to unresolved loans and keeping resolved labels. Reported `lower`/`upper`
are min/max of those full-pool means.

## Frozen scientific identities

- `loss(p,1) = -ln(p)`, `loss(p,0) = -ln(1-p)` via `-log1p(-p)`.
- `d(y) = loss(A,y)-loss(B,y)`, equivalently `d(0)=ln((1-p_B)/(1-p_A))`,
  `d(1)=ln(p_B/p_A)`.
- One shared binary outcome per loan. Pair endpoints are never summed from
  other pairs.
- `width == (sum_U |logit(p_B)-logit(p_A)|) / D` with
  `logit(p)=ln(p)-ln(1-p)`.
- Equal-month resolved mean: average of monthly `S_m/O_m` over months with
  `O_m>0`.
- Equal-month endpoints: enumerate completions **inside each month**, take
  that month's min/max mean, then average months with `D_m>0`. For tiny
  pools this equals min/max of the equal-month mean computed inside each
  global completion.
- Group resolved sums are divided by overall `O`. Group endpoint numerators
  are divided by overall `D`. Age and DTI shares reconcile to the whole.
- Interval class uses `atol = 1e-12` as specified in the design.
- Ordered pairs: `(C,R)`, `(F,C)`, `(F,R)`.

## Production fields not computed here

The frozen production contrast record also has UPB sums
(`upb_events`, `upb_negatives`, `upb_unresolved`, `upb_resolved`,
`upb_eligible`). This independent enumerator does not emit them. Dollar
totals are reporting metadata; they are not the mean-loss weights.

## Ambiguities frozen for this reference

1. Grouping key is `(launch, specification)`. Recipe is metadata, so a
   skipped update (`recipe="carry_forward"`) remains in the pool.
2. Enumeration is the reported bound. Closed form is a check and the source
   of the logit-width identity.
3. Valid paired records used for full-pool evaluation require exactly
   `{F,C,R}`. Pair-wise evaluation requires the two named strategies and
   still rejects extra strategy names.
4. Control versus maintenance is not a filter. January 2010 may be control
   for launch 2010 and maintenance for launch 2008; launches stay separate.
5. Partition contributions use overall denominators, not within-group
   `O_g` or `D_g`.
6. `undefined_reason` is `"no_eligible_loans"` when `D==0`.
