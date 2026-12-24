# M1.2 independent-fixture review

`cases.json` remains the frozen verifier handoff. Expectations were not rewritten.

## First pass, before review

The classifier was run on the frozen fixture after both handoffs.

- Cases: 40
- Undecided: 8
- Decided: 32
- Strict equality pass: 0
- Strict equality fail: 32

Almost every decided failure was a representation mismatch: the fixture used JSON `null` and integer offsets, while the frozen interface stores missing evidence as `""` and offsets as strings.

After ignoring those representation differences, three decided disagreements remained.

| Case | Kind | First-pass disagreement | Review |
|---|---|---|---|
| SYN-IND-0017 | Test defect / underdetermined evidence | Expected `conflicting_duplicates` and empty exit evidence; observed `other_exit` and exit code `09` from one duplicate | State is `U` and the label is null. Frozen precedence puts `other_exit` first. |
| SYN-IND-0024 | Code defect | Expected full-horizon `N`, observed early-payoff reason | Complete event-free history through month 24 is a full-horizon negative even with a verified code `01` at offset 24. |
| SYN-IND-0029 | Code defect | Expected `U`, observed `N` | Empty delinquency status is unknown and cannot complete a negative. |

## Duplicate-exit order fix · 24 December 2026

The original synthetic pair with conflicting exit codes `09` and `02` in the same loan-month, delinquency status `00` on both copies, changed stored `exit_code` from `09` to `02` when the rows were reversed. Month, offset and date were already the same. State stayed `U`.

`SYN-IND-0017` is a different pair: offset 4 has status `00` on both copies, and only one copy has exit code `09`. Before this fix it stored that `09` exit. After the storage rule, the disputed exit tuple is empty.

Justified adjudication change: the four `SYN-IND-0017` exit-field discrepancies are no longer present and are no longer recorded. The remaining `primary_reason` disagreement stays recorded by case and field. The reason was not changed to match the frozen expectation.

Normalized comparison against the original 32 decided cases after this fix:

- `outcome_state` 32/32
- `binary_label` 32/32
- `primary_reason` 31/32
- event evidence fields 32/32 each
- exit evidence fields 32/32 each
- `early_payoff`, `onset_uncertain`, `unresolved_collision`, horizon and availability 32/32 each

The frozen fixture still asserts no overlapping flags. Flag agreement on those 32 cases remains unknown from the fixture. Synthetic permutation tests compare the whole classified result, including flags.

## Undecided cases retained

The eight undecided cases stay undecided in the frozen fixture. Numeric status `01` or `02` is below the 90-day threshold. One such observation cannot establish a complete negative history. Whether a complete `01` or `02` path is valid event-free evidence remains unspecified.

## After review

Code defects were fixed and kept as regression cases. Representation is normalized only in the comparison runner. The frozen fixture was not edited. Known disagreements are adjudicated by case and field rather than skipped.
