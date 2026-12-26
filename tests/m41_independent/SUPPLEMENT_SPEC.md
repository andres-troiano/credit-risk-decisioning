# M4.1 numeric-boundary supplement specification

This supplement clarifies policy arithmetic. It does not replace `SPEC.md`, `FREEZE.json` or `FREEZE.md`. The original freeze remains historical evidence. Derive a new versioned supplement from these rules only. Do not read production code, production tests or production outputs. Do not edit the original freeze, case IDs or history.

Version: `m4.1-numeric-semantics-v2`

## Declared parameters

Interpret declared `τ` and `q` as exact decimal proportions in `(0, 1)`. If a stored Python float is supplied, use its shortest round-trip decimal representation, which is `str(float_value)` in this environment. Do not use the exact binary value `Decimal.from_float`.

Saved M3 probabilities and margins stay unchanged as stored floats. Policy arithmetic uses the shortest round-trip decimal of the stored probability.

## Exact quota

Compute `floor(qN)` from the declared decimal `q` by integer ratio and integer division:

```text
numerator, denominator = Decimal(declared_q).as_integer_ratio()
k = (numerator * N) // denominator
```

Do not use a binary product, epsilon, tolerance or rounding to the nearest loan. Keep ascending unrounded oriented margin, then canonical stable loan key.

Required counts:

| q | N | k |
|---|---:|---:|
| 0.82 | 150 | 123 |
| 0.82 | 4800 | 3936 |
| 0.29 | 100 | 29 |
| 0.3 | 3 | 0 |

Also record `floor(qN)` immediately below and above an integer boundary. The pair `q = 0.3`, `N = 3` does not discriminate binary and decimal implementations.

F and C must select the same keys at fixed share, including a margin tie at the quota boundary.

## Threshold and modeled value

Absolute limit: select only when `decimal(p) < decimal(τ)`. Equality skips.

Base illustrative payoffs: `G = scale * τ * x`, `L = scale * (1 − τ) * x` with exact declared decimals.

Scenario value: if `G = 0` and `L = 0`, skip. Otherwise select only when `p * (G + L) < G`. Equality skips. Do not use context rounding, epsilon or clipping at the boundary.

Worked equality case: `τ = 0.015`, `scale = 0.10`, `x = 100000.00`, saved `p = 0.015`. Then `G = 150` and `L = 9850`. Both rules skip. Adjacent stored floats of `0.015`, in ascending order, must decide select, skip, skip.

Repeat equality and adjacent checks for `τ = 0.009` and `τ = 0.01` on differing positive balances.

Arbitrary shared nonnegative payoffs use the same `p * (G + L) < G` rule.

## H6 band

Inclusive edges use declared decimal arithmetic: `0.8 * τ <= p <= 1.2 * τ`. Required inclusive examples: `τ = 0.009`, `p = 0.0108` is inside; `τ = 0.025`, `p = 0.0200` is inside. Adjacent stored floats outside those edges are outside.

## Freeze

Write `SUPPLEMENT.json` and `SUPPLEMENT.md`. Keep original case IDs untouched. State that expectations were derived by integer or rational arithmetic from this supplement, not from production code. Self-check without importing `credit_risk.m41_*`.
