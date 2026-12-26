# M4.1 independent freeze

Expectations in `FREEZE.json` were derived from `SPEC.md` by exhaustive enumeration of shared unresolved completions, not from production code, production tests, artifacts, manifests, prediction files, or real inputs.

The independent oracle recalculates both portfolios from scratch for every completion using direct Decimal sums and ratios. Analytic bound identities were not used as a substitute for enumeration. Selection membership was computed from the written rules for `absolute_risk_limit`, `fixed_share`, and `scenario_value`.

Invalid and integrity cases have no numeric freeze. They record rejection only.

## Case ids and completion counts

| case_id | kind | n_completions |
|---|---|---|
| MET_NO_UNRESOLVED | metric | 1 |
| MET_ALL_UNRESOLVED | metric | 8 |
| MET_COMMON_U_UNEQUAL_DENOM | metric | 2 |
| MET_OPPOSITE_SWITCHES | metric | 4 |
| MET_UNEQUAL_UPB_EQUAL_COUNTS | metric | 2 |
| MET_EMPTY_A | metric | 2 |
| MET_BOTH_EMPTY | metric | 2 |
| MET_FRACTIONAL_CENTS | metric | 4 |
| MET_TWO_MONTH_POOLED | metric | 4 |
| MET_OVERLAPPING_LAUNCHES | metric | 2 |
| MET_UNIFORM_MISS_EXTREMA | metric | 4 |
| SEL_MARGIN_TIES | selection | 0 |
| SEL_PROB_TIES | selection | 0 |
| SEL_REORDERED_INPUT | selection | 0 |
| SEL_CUTOFF_EQUALITY | selection | 0 |
| SEL_QN_NEAR_INTEGER | selection | 0 |
| SEL_QN_NEAR_INTEGER_ABOVE | selection | 0 |
| SEL_FC_QUOTA_IDENTITY | selection | 0 |
| SEL_SCENARIO_VALUE_BOUNDARY | selection | 0 |
| SEL_FIXED_SHARE_BASIC | selection | 0 |
| INV_MALFORMED_OUTCOME_EVENT_LABEL | invalid | 0 |
| INV_MALFORMED_OUTCOME_U_LABEL | invalid | 0 |
| INV_CHRONOLOGY_AFTER_ENTRY_MAX | invalid | 0 |
| INV_DUPLICATE_KEYS | invalid | 0 |
| INV_INCOMPLETE_KEYS | invalid | 0 |
| INT_PIN_PREPARED_CONFIGURATION | integrity | 0 |
| INT_PIN_SEAL_CONFIGURATION | integrity | 0 |
| INT_PIN_PREDICTION_SEAL | integrity | 0 |
| INT_PIN_STAGE_BIND | integrity | 0 |
| INT_LIN01_CORRUPTION | integrity | 0 |

`MET_UNIFORM_MISS_EXTREMA` is the required case where uniform all-zero and all-one assignments miss at least one extremum: absolute scenario-value lower `-18.7` and upper `28.3` are attained only by mixed completions, while the uniform assignments give `6.3` and `3.3`. Count-rate contrast extrema `0.0` and `2/3` are likewise missed by both uniform assignments, which each give `1/3`.

`MET_ALL_UNRESOLVED` also has mixed completions outside the uniform assignments; the dedicated miss case above is the freeze witness.

## Resolved ambiguities

- Case-level `defined` is true when scenario-value bounds can be enumerated. Empty portfolios still have total value 0. Rate definedness is recorded on each rate block.
- Resolved value is `null` when the resolved set `O` is empty, which is distinct from an observed zero on resolved support.
- Normalized resolved value uses common eligible UPB in `O`. Full normalized bounds use common eligible UPB in `D`.
- Shared completions are keyed by `(loan_identifier, decision_month)`. Overlapping launches share one outcome bit. Metrics stay per launch.
- Two-month pooling concatenates loans and recomputes `W` from pooled totals. Monthly rate endpoints are not summed.
- `floor(qN)` uses the IEEE product of the supplied float `q` and eligible count `N`.
- Scenario modeled value uses exact Decimal payoffs and the stored float probability converted with `Decimal.from_float`. Equality skips.
- F and C fixed-share quotas use the original oriented margin and canonical key. Remapped C probabilities do not enter the quota sort.
- Integrity pins are independently supplied SHA-256 digests. Payload content is not trusted as its own pin.

## Authorship

This freeze was written by the independent verifier before consulting M4.1 implementation or production outputs.
