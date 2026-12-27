# M5.4 independent reconstruction specification

Read only sealed aggregate files. Do not import `credit_risk`. Do not open outcome archives, follow-up rows or loan-level evaluation stores.

Reconstruct, for each A1 period:

- 9 pooled predictive comparisons
- 18 policy comparisons
- 54 value comparisons

Check resolved loss additivity, full loss width, USD width from unresolved switch payoffs, base decomposition, 33+3 coverage, quota F/C identities, sign classifications and undefined denominators.

Positive predictive and rate contrasts are A minus B. Positive value is B minus A. Full bounds use one shared binary label per unresolved loan and sum paired minima or maxima directly.
