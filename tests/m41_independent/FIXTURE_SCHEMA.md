# M4.1 independent fixture schema

Synthetic only. Invented keys, months, balances and payoffs. No real identifiers.

## Outcome-free candidate

```text
loan_identifier: str          # canonical stable key; exact string equality
decision_month: str           # ISO YYYY-MM
launch: int
recipe: str
strategy: str                 # F, C or R
oriented_margin: float        # unrounded; F and C share the original margin
predicted_probability: float  # stored safeguarded probability in (0, 1)
entry_upb: str                # exact decimal text, strictly positive
```

Forbidden on this record: outcome_state, binary_label, resolution, future fields.

## Mature outcome

```text
loan_identifier: str
decision_month: str
outcome_state: E | N | U
binary_label: 1 if E, 0 if N, null if U
mature: true
```

One record per `(loan_identifier, decision_month)`. Labels are shared across strategies, recipes and launches.

## Tiny metric pool

Used by the exhaustive oracle. Membership is already frozen.

```text
case_id: str
weighting: count | upb     # optional; oracle always computes both
loans: list of
  key: str
  upb: str                 # exact decimal
  a_A: 0 | 1
  a_B: 0 | 1
  G: str                   # nonnegative decimal; used when selected; 0 contribution if skipped
  L: str
  state: E | N | U
  y: 0 | 1 | null          # null iff U
```

Payoffs apply to the loan, not per arm. Skipped loans contribute zero value. `G` and `L` may differ by loan, including varying UPB and fractional cents.

## Selection fixture

```text
case_id: str
policy: absolute_risk_limit | fixed_share | scenario_value
tau: float | null
q: float | null
candidates: list of outcome-free candidates for one month, one launch, one recipe, one strategy
payoffs: optional per-key G and L for scenario_value
```

## Expected freeze record

```text
case_id: str
n_completions: int
defined: bool
undefined_reason: str | null
value_B_minus_A:
  resolved: number | null
  lower: number | null
  upper: number | null
  width: number | null
  normalized_resolved: number | null
  normalized_lower: number | null
  normalized_upper: number | null
rate_count_A_minus_B: same endpoint shape
rate_upb_A_minus_B: same endpoint shape
rate_count_A: {resolved, W_full, defined, reason}
rate_count_B: ...
notes: list of str
uniform_all_zero: optional contrast values
uniform_all_one: optional contrast values
```

Normalized value uses common eligible UPB in the resolved set `O` for the resolved ratio and common eligible UPB in `D` for full bounds. Rate denominators `W_j` for bounds are full selected totals over `D`. Resolved rates use their own resolved selected denominators.

Undefined if a required denominator is zero. Empty selection has total value 0. Distinguish no resolved support from an observed zero.

## Required tiny cases

The freeze must include at least:

- no unresolved loans
- all unresolved
- common unresolved selection with unequal selected denominators
- opposite switches
- unequal UPB at equal counts
- one empty portfolio and both empty
- exact score ties and exact probability ties
- reordered input
- cutoff equality (`p == tau` skips)
- fractional cents in payoffs
- `qN` near integers
- two months with different mix, pooled from totals
- overlapping launches sharing one outcome key
- F/C quota identity, including ties
- a completion where uniform all-zero and all-one miss at least one extremum
- malformed outcomes, chronology, duplicate and incomplete keys (invalid; no numeric freeze)
- each external pin failing separately (integrity; no numeric freeze)
