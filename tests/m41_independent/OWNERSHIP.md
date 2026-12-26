# M4.1 names and ownership

Agreed before implementation and independent freeze.

## Names

| Item | Frozen name |
|---|---|
| Package | `credit_risk` |
| Modules | `m41_contract`, `m41_calendar`, `m41_select`, `m41_metrics`, `m41_seal`, `m41_eval`, `m41_engine` |
| Contract version | `m4.1-portfolio-decisioning-v1` |
| Seal version | `m4.1-decision-seal-v1` |
| Evaluation version | `m4.1-delayed-evaluation-v1` |
| Policies | `absolute_risk_limit`, `fixed_share`, `scenario_value` |
| Strategies | `F`, `C`, `R` |
| Primary recipes | `RCS-01`, `WOE-01`, `LGB-04` |
| Discarded after full upstream check | `LIN-01` |
| Ordered pairs | `(C, R)`, `(F, C)`, `(F, R)` |
| Outcome states | `E`, `N`, `U` |
| Independent directory | `tests/m41_independent/` |
| Production tests | `tests/test_m41_*.py`, `tests/m41_fixtures.py` |

## Ownership

| Workstream | Owner | Writable paths | May read |
|---|---|---|---|
| Implementation, shared interfaces, comparison tests, integration | Main agent | `src/credit_risk/m41_*.py`, `tests/test_m41_*.py`, `tests/m41_fixtures.py`, `internal/reports/m4_1_portfolio_decisioning_internal_report.md` | Repository instructions, design, plans, prior reports, existing source/tests/config, later the frozen independent directory |
| Independent oracle and freeze | Verifier | `tests/m41_independent/` except it must not edit `SPEC.md`, `FIXTURE_SCHEMA.md` or `OWNERSHIP.md` | Only `SPEC.md`, `FIXTURE_SCHEMA.md`, `OWNERSHIP.md`, and its own files |

The verifier must freeze expected results before seeing M4.1 implementation or production outputs. The verifier must not import `credit_risk.m41_*` or any production selector or metric helper.

## Sequence

1. Main agent writes the shared specification, fixture schema and ownership.
2. Verifier writes the standalone oracle and freezes expected extrema from enumeration.
3. Main agent implements production code and comparison tests against the freeze.
4. Main agent integrates one English handoff.

If the two workstreams overlap in wall-clock time, disclose that overlap. Sequential self-review is not independent authorship.
