# Credit risk decisioning

Local tooling for a retrospective mortgage-selection study. Raw loan records stay on disk and outside version control.

## Setup

```bash
uv sync --group dev
```

## Tests

Public tests use synthetic archives only:

```bash
uv run pytest
```

## M0.1 access commands

These commands read local Freddie Mac sample archives when present. They do not print loan records. They need no private reports.

```bash
uv run credit-risk m01 inventory --root .
uv run credit-risk m01 freeze-config --root .
uv run credit-risk m01 schema-check --root .
uv run credit-risk m01 coverage-scan --root .
uv run credit-risk m01 boundary-checks --root .
uv run credit-risk m01 build --root .
```

`build` refuses to process real records until synthetic boundary checks pass and the frozen access configuration is present. A successful full build writes a new timestamped run identifier to `data/interim/m0/CURRENT.json`.

## M0.2 audit commands

These commands use the accepted development views. They print aggregates only and need no private reports.

```bash
uv run credit-risk m02 preflight --root .
uv run credit-risk m02 population --root .
uv run credit-risk m02 follow-up --root .
uv run credit-risk m02 integrate --root .
```

## M0.3 feasibility commands

These commands use the accepted development views and M0.2 evidence. They print aggregates only and need no private reports.

```bash
uv run credit-risk m03 preflight --root .
uv run credit-risk m03 audit --root .
```

## Reproduction limits

M0.1 can be regenerated from authorized local archives. M0.2 and M0.3 currently pin the historical run `20261224T165250Z_full` and index `m0.1-entry-v2`, together with the recorded development totals. A newly rebuilt extract will not match that identifier, so later preflight checks will fail. The pinned checks were left unchanged. Historical run identifiers are not portable prerequisites for a new authorized extract.
