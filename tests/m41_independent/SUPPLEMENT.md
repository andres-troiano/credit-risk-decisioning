# M4.1 numeric-semantics supplement

Version: `m4.1-numeric-semantics-v2`

This supplement records independently derived numeric-boundary expectations. It does not replace `SPEC.md`, `FREEZE.json` or `FREEZE.md`. Original case IDs stay untouched.

**Original `FREEZE.json` was not modified.** The same is true of `FREEZE.md`, `oracle.py`, `fixtures.py`, `test_oracle.py`, `SPEC.md`, `FIXTURE_SCHEMA.md`, `OWNERSHIP.md` and `SUPPLEMENT_SPEC.md`.

Expectations were derived by integer or rational arithmetic from `SUPPLEMENT_SPEC.md`, not from production code. Production modules, production tests, artifacts and real inputs were not read. Self-checks do not import `credit_risk` or `credit_risk.m41_*`.

## Declared decimals

Declared `τ` and `q` are exact decimal proportions in `(0, 1)`. A stored Python float enters policy arithmetic through its shortest round-trip decimal, `str(float_value)` in this environment. `Decimal.from_float` is not used. Saved probabilities stay stored floats; only the comparison uses that decimal.

## Exact quota

```text
numerator, denominator = Decimal(declared_q).as_integer_ratio()
k = (numerator * N) // denominator
```

No binary product, epsilon, tolerance or nearest-loan rounding. Ranking stays ascending unrounded oriented margin, then canonical stable loan key.

Required counts:

| q | N | k | decimal ratio | binary `floor(q*N)` |
|---|---:|---:|---|---:|
| 0.82 | 150 | 123 | 41/50 | 122 |
| 0.82 | 4800 | 3936 | 41/50 | 3935 |
| 0.29 | 100 | 29 | 29/100 | 28 |
| 0.3 | 3 | 0 | 3/10 | 0 |

`q = 0.3`, `N = 3` does not discriminate binary and decimal implementations. The `0.82` and `0.29` rows do: binary `floor(q*N)` under-counts those exact integer products.

`floor(qN)` immediately below and above integer boundaries:

| q | N below | k below | N at integer | k at | N above | k above |
|---|---:|---:|---:|---:|---:|---:|
| 0.82 | 149 | 122 | 150 | 123 | 151 | 123 |
| 0.82 | 49 | 40 | 50 | 41 | 51 | 41 |
| 0.82 | 4799 | 3935 | 4800 | 3936 | 4801 | 3936 |
| 0.29 | 99 | 28 | 100 | 29 | 101 | 29 |
| 0.3 | 9 | 2 | 10 | 3 | 11 | 3 |

## F and C quota identity, tie at the boundary

Invented fixture `supplement-fc-quota-tie-boundary`: `q = 0.5`, `N = 4`, so `k = 2`. F and C share the original oriented margin. Input order differs.

Sorted keys: `SYN-A` (margin 0.1), then `SYN-B` and `SYN-C` tied at margin 0.2, then `SYN-D`. The quota cut falls inside that tie. Canonical key order selects `SYN-B` and skips `SYN-C`. Both strategies select `["SYN-A", "SYN-B"]`.

## Threshold and modeled value

Absolute limit: select only when `decimal(p) < decimal(τ)`. Equality skips.

Illustrative payoffs use exact declared decimals: `G = scale * τ * x`, `L = scale * (1 − τ) * x`. Scenario value skips when `G = 0` and `L = 0`. Otherwise select only when `p * (G + L) < G`. Equality skips.

Worked equality case: `τ = 0.015`, `scale = 0.10`, `x = 100000.00`, saved `p = 0.015`. Then `G = 150` and `L = 9850`. Both rules skip. Adjacent stored floats of `0.015`, in ascending order:

| stored p | absolute limit | scenario value |
|---|---|---|
| 0.014999999999999998 | select | select |
| 0.015 | skip | skip |
| 0.015000000000000001 | skip | skip |

The same adjacent pattern `select, skip, skip` holds for `τ = 0.009` on `x = 12345.67` (`G = 11.1111030`, `L = 1223.4558970`) and for `τ = 0.01` on `x = 80000.50` (`G = 80.000500`, `L = 7920.049500`).

Using `Decimal.from_float` on stored `0.015` or `0.009` yields a value strictly below the declared decimal, which would incorrectly select at equality. Stored `0.01` has the opposite binary residue; mixed `from_float` versus declared-decimal comparisons are therefore not a stable policy.

Arbitrary shared payoffs `G = 40`, `L = 60` break even at `p = 0.4` and skip at equality. Adjacent stored floats again decide select, skip, skip. The same holds for `G = 1`, `L = 3` at `p = 0.25`. Both-zero payoffs skip.

## H6 band

Inclusive edges use declared decimal arithmetic: `0.8 * τ <= p <= 1.2 * τ`.

- `τ = 0.009`, band `[0.0072, 0.0108]`. Required `p = 0.0108` is inside. Adjacent stored float `0.010800000000000002` is outside. Adjacent stored float `0.007199999999999999` is outside the lower edge.
- `τ = 0.025`, band `[0.0200, 0.0300]`. Required `p = 0.0200` is inside (`str(0.02) = "0.02"`). Adjacent stored float `0.019999999999999997` is outside. Adjacent stored float `0.030000000000000002` is outside.

Binary products are not the H6 edges: `1.2 * 0.009` as a float is `0.010799999999999999`, and `0.8 * 0.025` as a float is `0.020000000000000004`. `Decimal.from_float(0.0108)` lies strictly above declared `0.0108` and would fall outside the inclusive upper edge.

## Freeze files

- `supplement_oracle.py` — quota, threshold, scenario-value and H6 helpers
- `SUPPLEMENT.json` — versioned expected records
- `test_supplement.py` — self-checks that ban production imports

SHA-256 of the original freeze and specification files is recorded in `SUPPLEMENT.json`.
