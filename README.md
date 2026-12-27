# Credit Risk & Financial Decisioning

**When does retraining a mortgage risk model improve portfolio selection?**

A portfolio manager sees a new pool of mortgages every month. The target is serious delinquency over the next two years. With another quarter allowed for reporting, even the January 2023 update could learn only from loans that entered by September 2020.

The study replayed that constraint on Freddie Mac annual samples. Three systems started from the same January 2019 model in each family. One stayed **frozen (F)**, one **recalibrated (C)** the original score each year, and one **retrained (R)** the model and recalibrated it on the same loans as C. After a two-year run-in, the **held-out temporal evaluation** covered **150,354 mortgages** entering from January 2021 through December 2023.

[Read the evaluation report](docs/reports/m5_final_evaluation_report.md) · [Study design](docs/project_design.md) · [Portfolio tables](docs/reports/m5_portfolio_tables.md)

## Retraining raised hypothetical portfolio value at a fixed quota despite higher log loss

**Prediction.** Retraining had the lowest log loss in 2021 across all three families. From May 2022 through December 2023, the retrained models had higher log loss than their recalibrated counterparts every month. Over the full period the frozen system had the lowest loss, followed by recalibration, then retraining. Every assignment of the 469 unresolved labels preserved that order.

**Calibration.** In 2023, the retrained spline model predicted 28.63% average risk on resolved loans. Observed incidence was 1.81%. Its mean monthly AUC was still 0.776, close to the frozen model’s 0.782. Monitoring AUC alone would have missed the scale of the error.

![In 2023 the retrained spline model predicted 28.63% average risk against 1.81% observed. Its log loss rose to 0.369.](docs/reports/figures/m5_rcs_annual.png)

**Selection.** A fixed monthly quota selects the lowest-risk 80% of loans by rank, rounding down. Recalibration preserved the ranking exactly, so F and C selected identical portfolios. Retraining changed membership and increased hypothetical portfolio value over both alternatives in all three families at all three assumed loss levels over the full period. At a fixed 0.93% risk limit, R improved on C at the base cost. Unresolved outcomes left the R versus F comparison open.

**Why exposure matters.** At the quota, retrained LightGBM selected 56 more known event loans than the recalibrated model, yet carried USD 30.96 million less principal on event loans. After accounting for lower total principal, that translated to a USD 1.98 million increase in the base scenario, or 0.44 basis points of resolved eligible principal. This calculation holds loan performance fixed and excludes operating costs. It cannot establish realized profit.

## How the study works

- **Data and timing.** Each already-originated mortgage enters once, in its first reported month. Ten predictors feed the models. Exact entry unpaid principal balance measures exposure separately. The event is recorded delinquency of 90 days or more in months 1–24 under the [outcome rules](docs/reports/m1_analytical_dataset_report.md).
- **Models.** Spline logistic regression, a weight-of-evidence scorecard and LightGBM use fixed development recipes. Each January uses 60 mature months for training followed by 12 for calibration. No evaluation cohort supplied fitting labels.
- **Checks.** Predictions and decisions, including skips, were sealed before assessment. Each unresolved loan takes the same possible outcome in both systems of a comparison. The resulting bounds measure label ambiguity.

## What the evidence can support

The study covers one launch and three years of decisions. The ranking changed over time, and adjacent cohorts share economic conditions. The results leave open how well each strategy would perform in a different economic cycle.

The last three entry cohorts overlap an October 2025 reporting change during follow-up. Excluding those cohorts preserved the predictive ranking. The [evaluation report](docs/reports/m5_final_evaluation_report.md) explains the timing uncertainty, an invalid sensitivity analysis for ambiguous outcomes and the limits of the available diagnostics.

## Research trail

| Question | Evidence |
|---|---|
| What can the annual samples support? | [Feasibility](docs/reports/m0_feasibility_report.md) · [Analytical dataset](docs/reports/m1_analytical_dataset_report.md) |
| How were the model recipes chosen? | [Predictive benchmark](docs/reports/m2_predictive_benchmark_report.md) |
| Did the result vary by launch and policy in development? | [Temporal robustness](docs/reports/m3_temporal_robustness_report.md) · [Portfolio decisioning](docs/reports/m4_portfolio_decisioning_report.md) |
| What held up on later cohorts? | [Held-out temporal evaluation](docs/reports/m5_final_evaluation_report.md) · [Portfolio tables](docs/reports/m5_portfolio_tables.md) |

The implementation uses Python, NumPy, SciPy and LightGBM. The [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) is obtained separately. Loan records, individual predictions and private run artifacts stay local.

## Reproduce the public synthetic checks

The public tree supports isolated checks of the documented transformations, mappings, calendars and guards. It does not ship a public end-to-end replay of the historical evaluation.

Prerequisites: Python 3.11 or later. Dependencies are declared in `pyproject.toml` and locked in `uv.lock`. The checked environment was the existing local `.venv` with Python 3.12.12, pytest 9.2.0 and NumPy 2.5.5. Use that environment offline. This review did not refresh packages or change the lockfile.

Checked synthetic command:

```bash
.venv/bin/python -m pytest \
  tests/test_m5_rcs_scoring.py \
  tests/test_m1_flag_decode.py \
  tests/test_m22_logistic.py \
  tests/test_m26_calibration_fit.py \
  tests/test_m51_labels.py \
  tests/test_m54_labels.py \
  tests/test_m51_calendar.py \
  tests/test_m53_isolation.py::test_shared_reference_negative_control_fails_after_later_update \
  tests/test_m53_isolation.py::test_mutable_nested_carry_forward_does_not_rewrite_prior_snapshot \
  tests/test_m53_isolation.py::test_wrong_year_assignment_is_rejected_after_launch \
  tests/test_m53_guard.py \
  tests/test_m54_guard.py \
  tests/test_m54_metrics.py
```

Those tests use invented rows and temporary directories. Replay helpers that load the historical recipe handoff are outside this public check. Historical M2–M5 numbers in the reports require the separately obtained annual samples and the historical recorded code. They cannot be regenerated from this public tree alone.

## Code organization

`src/credit_risk/` keeps the public CLI at the package root. The remaining modules sit one directory deeper, with the original milestone prefixes unchanged.

| Directory | Role | Examples |
|---|---|---|
| `core/` | Shared access, parsing, isolation and synthetic fixtures | `credit_risk.core.months`, `credit_risk.core.synthetic` |
| `feasibility/` | M0 inventory, extracts and eligibility audits | `credit_risk.feasibility.m02_preflight` |
| `analytical_dataset/` | M1 features, outcomes, calendars and reconciliation | `credit_risk.analytical_dataset.m1_flag_decode`, `credit_risk.analytical_dataset.m14_dates` |
| `predictive_benchmark/` | M2 recipes, calibration and corrected benchmark | `credit_risk.predictive_benchmark.m26` |
| `temporal_robustness/` | M3 development replay and delayed assessment | `credit_risk.temporal_robustness.m34` |
| `portfolio_decisioning/` | M4 selection, membership and portfolio assessment | `credit_risk.portfolio_decisioning.m41_select` |
| `held_out_evaluation/` | M5 held-out replay, sealing and reserved evaluation | `credit_risk.held_out_evaluation.m53_run`, `credit_risk.held_out_evaluation.m54_run` |

Prefixes such as `m1_`, `m26` and `m54_` still mark the study stage. `credit-risk` and `python -m credit_risk` remain the public commands. Historical reports record the earlier flat layout and the code identity of those runs. This checkout uses the grouped source tree.

## Workflow

Eligibility and the 24-month event are fixed first. Each January, mature resolved loans supply 60 training months and 12 calibration months. Three systems start from one launch model: freeze, recalibrate the original margin, or retrain and recalibrate on the same calibration loans. Predictions and selections are sealed before reserved outcomes are assessed. Reporting uses common resolved support, paired bounds for unresolved labels, and hypothetical portfolio value under declared payoffs.
