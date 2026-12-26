# M4.4 names and ownership

Agreed before implementation and independent freeze.

## Names

| Item | Frozen name |
|---|---|
| Package | `credit_risk` |
| Modules | `m44_contract`, `m44_verify`, `m44_membership`, `m44_eval`, `m44_adapter`, `m44_entry` |
| Contract version | `m4.4-portfolio-assessment-v1` |
| Evaluation version | `m4.4-delayed-portfolio-evaluation-v1` |
| Policies | `absolute_risk_limit`, `fixed_share` |
| Strategies | `F`, `C`, `R` |
| Primary recipes | `RCS-01`, `WOE-01`, `LGB-04` |
| Ordered pairs | `(C, R)`, `(F, C)`, `(F, R)` |
| Outcome states | `E`, `N`, `U` |
| Independent directory | `tests/m44_independent/` |
| Production tests | `tests/test_m44_*.py` |

## Ownership

| Workstream | Owner | Writable paths | May read |
|---|---|---|---|
| Implementation, gated evaluator, tests, handoff | Main agent | `src/credit_risk/m44_*.py`, `tests/test_m44_*.py`, `internal/reports/m4_4_portfolio_assessment_internal_report.md` | Repository instructions, design, plans, prior reports, existing source/tests/config, later the frozen independent directory |
| Standalone aggregate reconstruction and synthetic freeze | Verifier | `tests/m44_independent/` except it must not edit `SPEC.md`, `AGGREGATE_SCHEMA.md` or `OWNERSHIP.md` | Only `SPEC.md`, `AGGREGATE_SCHEMA.md`, `OWNERSHIP.md`, and its own files |

The verifier must freeze reconstruction code and synthetic expected results before seeing M4.4 implementation, production metrics, real records or production outputs. The verifier must not import `credit_risk.m41_*`, `credit_risk.m43_*` or `credit_risk.m44_*`.

## Sequence

1. Main agent writes the shared specification, aggregate schema and ownership.
2. Verifier writes the standalone reconstructor and freezes synthetic expected endpoints.
3. Main agent implements production code and comparison tests against the freeze.
4. Main agent integrates one English handoff.

If the two workstreams overlap in wall-clock time, disclose that overlap. Sequential self-review is not independent authorship.
