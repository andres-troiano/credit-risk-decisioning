# M5.1 names and ownership

Agreed before implementation and independent freeze.

## Names

| Item | Frozen name |
|---|---|
| Package | `credit_risk` |
| Modules | `m51_contract`, `m51_calendar`, `m51_labels`, `m51_guard`, `m51_access`, `m51_state`, `m51_select`, `m51_metrics`, `m51_seal`, `m51_eval`, `m51_engine` |
| Contract version | `m5.1-synthetic-preparation-v1` |
| Calendar version | `m5.1-final-calendar-v1` |
| Numeric version | `m4.1-numeric-semantics-v2` |
| Reporting settings | `m5.1-reporting-settings-v1` |
| Guard version | `m5.1-dispatch-guard-v1` |
| Seal version | `m5.1-synthetic-seal-v1` |
| Evaluation version | `m5.1-synthetic-evaluation-v1` |
| Policies | `absolute_risk_limit`, `fixed_share` |
| Strategies | `F`, `C`, `R` |
| Primary recipes | `RCS-01`, `WOE-01`, `LGB-04` |
| Ordered pairs | `(C, R)`, `(F, C)`, `(F, R)` |
| Outcome states | `E`, `N`, `U` |
| Independent directory | `tests/m51_independent/` |
| Integrator tests | `tests/test_m51_*.py` |

## Ownership

| Workstream | Owner | Writable paths | May read |
|---|---|---|---|
| Interface, implementation, integrator tests, comparison, handoff | Integrator | `src/credit_risk/m51_*.py`, `tests/test_m51_*.py`, and the shared freeze documents in `tests/m51_independent/` listed below | Plan, named scientific docs, existing source/tests, later the frozen independent directory |
| Independent oracle and expected freeze | Verifier | `tests/m51_independent/` except `SPEC.md`, `AGGREGATE_SCHEMA.md`, `FIXTURE_SCHEMA.md`, `INTERFACE.md` and `OWNERSHIP.md` | Only those five freeze documents and its own files |

The verifier must freeze expected plans, decisions, extrema and reconstruction results before seeing M5.1 implementation, integrator tests, production metrics, real records or production outputs. The verifier must not import `credit_risk`.

Shared freeze documents written by the integrator before either workstream implements:

- `SPEC.md`
- `AGGREGATE_SCHEMA.md`
- `FIXTURE_SCHEMA.md`
- `INTERFACE.md`
- `OWNERSHIP.md`

## Sequence

1. Integrator writes the shared specification, aggregate schema, fixture schema, interface and ownership.
2. Verifier writes a standalone oracle and freezes synthetic expected results.
3. Integrator implements production code and comparison tests against the freeze.
4. Integrator reruns the combined named synthetic checks and returns one handoff.

If the two workstreams overlap in wall-clock time, disclose that overlap. Sequential self-review is not independent authorship.
