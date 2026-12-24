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

These commands read local Freddie Mac sample archives when present. They do not print loan records.

```bash
uv run credit-risk m01 inventory --root .
uv run credit-risk m01 freeze-config --root .
uv run credit-risk m01 boundary-checks --root .
uv run credit-risk m01 build --root .
```

`build` refuses to process real records until synthetic boundary checks pass and the frozen access configuration is present.
