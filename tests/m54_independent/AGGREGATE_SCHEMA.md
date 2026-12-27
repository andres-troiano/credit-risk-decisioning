# M5.4 aggregate schema

Sufficient monthly primitive sums. Reconstruction must not reread labels.

Coordinates include launch 2019, recipe, pair `(A,B)`, policy, scenario and decision month as applicable.

Predictive monthly cells retain eligible/resolved/unresolved/event/negative counts and UPB, resolved loss sums for A and B, unresolved loss extrema, and the unresolved absolute logit difference sum.

Decision monthly cells retain membership groups `both`, `added`, `dropped`, `neither` with E/N/U counts and UPB plus collision counts and UPB. They also retain selected/skipped counts and UPB, resolved and full selected denominators, resolved events, resolved value, unresolved value extrema, and joint selection × outcome cells.

H6 monthly cells retain band, joint decision, both weights, probability sums, absolute movement, and E/N/U splits including U on both sides. A missing U side fails. A missing group is not inferred to be zero.

A1 reconstruction filters the same monthly stream to the primary 36 months, the first 33 months and the final quarter.

Pooled ratios are recomputed from pooled totals. Monthly rate endpoints are not added. Absolute numerical tolerance is `1e-12`.
