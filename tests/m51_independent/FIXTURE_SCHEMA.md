# M5.1 invented fixture schema

All fixtures are invented. Identifiers use the prefix `SYN-`. Months are ISO `YYYY-MM`. UPB is a decimal string.

## Loan row

```
loan_identifier, decision_month, entry_upb, entry_age,
classic_fico, original_ltv, original_dti, original_principal,
contractual_rate, original_term, loan_purpose, occupancy_status,
borrower_count, predicted_probability_F, predicted_probability_C,
predicted_probability_R, oriented_margin_F, oriented_margin_C,
oriented_margin_R, outcome_state, binary_label, mature,
unresolved_collision
```

Scoring views omit outcome fields. Training and calibration views include resolved labels only after a permitted fitting request.

## Follow-up row

```
loan_identifier, entry_month, period, months_since_entry,
current_loan_delinquency_status, zero_balance_code,
zero_balance_effective_date
```

## Selection pool

A list of eligible loans for one month, recipe and strategy, with margins, probabilities and exact UPB. Expected selected keys are derived from the written policy rules.

## Metric pool

A list of loans with frozen membership flags `a_A` and `a_B`, safeguarded probabilities, exact UPB, outcome state and optional collision flag. Expected extrema come from exhaustive shared completions.

## Aggregate reconstruction case

A list of monthly cells following `AGGREGATE_SCHEMA.md`, plus separate pre-join totals. Expected reconstructed endpoints follow `SPEC.md`.

## Plan case

A submitted request sequence and the expected authorization result. Invalid plans must record zero label callbacks.
