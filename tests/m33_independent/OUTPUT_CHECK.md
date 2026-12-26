# Independent vs production M3.3 check

Compared every valid fixture in `fixtures.py` by expanding compact records with
`rows_from_paired_fixture`, pairing with `pair_strategy_rows`, and evaluating
with `evaluate_contrast`. Overlapping-launch records were split by
`(launch, specification)` before pairing. Tolerance `1e-12`.

The enumerator was not changed.

## Numeric comparison

No numeric disagreements on resolved mean, lower, upper, width, counts, or
interval class.

All valid fixtures matched, including both launch splits of
`overlapping_control_maintenance_month`.

`evaluate_pairs` on the hand-check pool also matched `(C,R)`, `(F,C)`, and
`(F,R)` at `1e-12`.

## Hand-check interval

Confirmed.

| | exact | production | independent |
|---|---|---|---|
| lower | `-2 ln(4) / 3` | `-0.9241962407465939` | `-0.9241962407465939` |
| upper | `+2 ln(4) / 3` | `+0.9241962407465939` | `+0.9241962407465939` |
| class | straddling_zero | straddling_zero | straddling_zero |

Formula value `±0.9241962407465937`. Both implementations sit `2e-16` off the
decimal expansion of the formula and agree with each other inside `1e-12`.
Uniform completions remain zero on the enumerator.

## Invalid coverage

Rejected by production pairing or expansion:

| fixture | production path | error |
|---|---|---|
| `missing_R` | compact expander | `KeyError: 'R'` |
| `immature_month` | `pair_strategy_rows` | `EvaluationError: immature record cannot enter evaluation` |
| `inconsistent_outcome` | `pair_strategy_rows` | `EvaluationError: unresolved evaluation row must keep a null label` |
| `rows:duplicate_key` | `pair_strategy_rows` | `EvaluationError: duplicate paired evaluation key` |
| `rows:missing_R_rows` | `pair_strategy_rows` | `EvaluationError: paired evaluation is missing a required strategy` |
| `rows:extra_strategy_rows` | `pair_strategy_rows` | `EvaluationError: paired evaluation strategy is not declared` |
| extra strategy `X` injected as a row | `pair_strategy_rows` | `EvaluationError: paired evaluation strategy is not declared` |

Not visible through the compact expander (`rows_from_paired_fixture` only
copies `F`, `C`, `R` and ignores extra record keys):

| fixture | what happens |
|---|---|
| `extra_strategy_key` | compact `X` probability is dropped; pairing and evaluation accept the `{F,C,R}` rows |
| `extra_record_key` | extra field `unexpected` is ignored; pairing and evaluation accept the record |

The independent enumerator still rejects both of those compact records.

## Non-numeric labeling (not a bound disagreement)

Empty pool `undefined_reason`:

- independent: `"no_eligible_loans"`
- production: `"no_eligible_rows"`

Production wraps some scalars as `{value, available, reason}` (`resolved_mean`,
equal-month summaries). Compared values match; the wrapper is a shape
difference only.

Production bounds are the closed form. The enumerator reports extrema over
binary completions of `U`. They agreed at `1e-12` on every tiny fixture here.

## `evaluate_verified_replay`

Not driven by these compact fixtures. That entry point needs a verified replay
seal and temporal access, which this independent pool does not provide.

## Command

```
uv run --frozen pytest tests/m33_independent/test_reference.py tests/test_m33_compare.py tests/test_m33_metrics.py -q
```

68 passed.
