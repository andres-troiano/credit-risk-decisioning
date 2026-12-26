# When does retraining beat recalibration?

*Credit Risk & Financial Decisioning · M3 temporal robustness · Development results v0.2 · 26 December 2026*

Retraining reduced log loss relative to recalibration for all three models launched in 2008 and 2010. For the 2016 launch, recalibration won all three comparisons. Under the primary reporting schedule, those conclusions survive every assignment of the unknown evaluation outcomes to the loans in this sample.

**The frozen model changes the interpretation.** Recalibration made predictions worse than leaving the launch system unchanged in 10 of 12 comparisons on resolved loans. Eight of those disadvantages persist under every admissible completion. A large advantage over recalibration can therefore coexist with little or no gain over doing nothing.

## The primary comparison

Each mortgage enters once. The target is at least one occurrence of 90 or more days past due in the next 24 months under the [M1 outcome rules](m1_analytical_dataset_report.md). We kept the [corrected M2 recipes](m2_predictive_benchmark_report.md) for spline logistic regression (RCS-01), the WoE scorecard (WOE-01) and LightGBM (LGB-04).

All strategies start with one shared fitted pipeline per model and launch. Every January, only cohorts whose 24-month horizon and three-month reporting allowance have elapsed by the previous December can supply labels. The base model uses 60 months of resolved decisions. Calibration uses the next 12 mature months.

- **F** keeps the original model and probability mapping.
- **C** recalibrates the original score with a new intercept and positive slope.
- **R** refits preprocessing and the model, then calibrates on exactly the same loans as C.

The first year of each launch checked equality and contributed no maintenance evidence. All updates succeeded. The 129 scoring months contain 537,925 distinct eligible loans, including 820 with unresolved outcomes. The table counts a loan once within each applicable launch. Shared loans and overlapping outcome windows make the comparisons dependent.

| Launch | Maintenance period | Eligible | Resolved | Events | Unresolved |
|---|---|---:|---:|---:|---:|
| 2008 | Jan 2009–Dec 2012 | 199,676 | 199,327 | 1,340 | 349 |
| 2010 | Jan 2011–Dec 2014 | 196,582 | 196,249 | 1,058 | 333 |
| 2013 | Jan 2014–Dec 2017 | 200,912 | 200,645 | 1,206 | 267 |
| 2016 | Jan 2017–Sep 2018 | 87,812 | 87,665 | 1,055 | 147 |

## How much did each update help?

A positive C − R means that R had lower mean natural-log loss. Each resolved loan has equal weight. To bound the contrast on the entire eligible pool, we hold predictions fixed, evaluate each unresolved loan under both possible labels shared by the two strategies, and sum the smaller or larger contribution with the observed contributions. Each pair has its own endpoints. The [research design](../project_design.md) gives the derivation.

![Loan-weighted C minus R and full-cohort identification bounds by launch, with pairwise winners against the frozen model](figures/m3_maintenance_contrasts.png)

All numbers below are **loss differences multiplied by 1,000**. The interval applies to the entire mature pool. The two columns on the right use resolved loans. Positive values favor the updated procedure.

| Launch | Model | C − R | Full-pool bounds for C − R | F − C | F − R |
|---|---|---:|---:|---:|---:|
| 2008 | RCS-01 | +3.276 | [+1.899, +3.313] | -2.689 | +0.587 |
| 2008 | WOE-01 | +3.144 | [+2.171, +3.289] | -2.429 | +0.715 |
| 2008 | LGB-04 | +3.995 | [+3.095, +4.082] | -4.083 | -0.089 |
| 2010 | RCS-01 | +1.158 | [+0.035, +1.233] | -0.501 | +0.657 |
| 2010 | WOE-01 | +1.389 | [+0.524, +1.532] | -0.334 | +1.055 |
| 2010 | LGB-04 | +2.621 | [+1.805, +2.754] | +0.137 | +2.758 |
| 2013 | RCS-01 | +0.047 | [-0.113, +0.124] | -0.032 | +0.016 |
| 2013 | WOE-01 | +0.112 | [-0.308, +0.278] | -0.228 | -0.115 |
| 2013 | LGB-04 | -0.204 | [-0.598, -0.107] | -0.351 | -0.556 |
| 2016 | RCS-01 | -1.366 | [-1.745, -1.272] | -0.322 | -1.688 |
| 2016 | WOE-01 | -1.005 | [-1.468, -0.825] | -1.492 | -2.497 |
| 2016 | LGB-04 | -0.865 | [-1.299, -0.729] | +1.105 | +0.240 |

R beat C in six comparisons under every completion. C beat R in four. For RCS-01 and WOE-01 launched in 2013, either could win. Against F, R won four comparisons, lost four and left four unresolved. For this primary schedule, weighting months equally preserved all three pairs’ interval classifications. The linear logistic control also favored R in 2008 and C in 2016, with ambiguous comparisons in 2010 and 2013.

Two examples show why both the baseline and the magnitude matter.

- **2008 LightGBM.** Retraining reduced resolved loss by 10.3% relative to C, yet R had slightly higher loss than F. The full-pool ordering of R and F is uncertain.
- **2010 spline logistic.** Even the lower endpoint favors R over C. The interval width of 0.001198 nevertheless exceeds the resolved mean difference of 0.001158. A stable direction can leave the size of the benefit poorly determined.

## Same loans, different launch models

We compared the 2008 and 2010 launches on the same 2011–2012 decisions after observing the main results. Both launches had passed their control year. Their retrained probabilities were identical. The entire difference in the advantage of R over C therefore came from C.

| Model | C − R, 2008 launch | C − R, 2010 launch | Extra loss of C with the older score |
|---|---:|---:|---:|
| RCS-01 | 0.006191 | 0.002258 | 0.003933 |
| WOE-01 | 0.005771 | 0.002503 | 0.003268 |
| LGB-04 | 0.007221 | 0.004128 | 0.003094 |

These are unscaled mean losses on resolved loans. For the 2008 spline model in 2011, the mean of monthly observed-to-expected event ratios went from **1.607 under F to 0.289 under C**. Recalibration moved the model from underprediction to overprediction while keeping its within-month ranking intact. R averaged 0.796. The 2010 launch had a different original score and C averaged 0.398 on those same months. The comparison holds the scoring period fixed. Launch age and training vintage still vary together.

## Timing and uncertainty

For the 2008 launch, 2011 supplied 59–64% of the net resolved C − R loss sum across the three primary models, calculated separately. For the 2016 launch, January–September 2018 supplied 76–91% of the net disadvantage of R. These nine months account for nine of 21 maintenance months. LGB-04 launched in 2010 favored R in all 48 resolved monthly comparisons. That monthly pattern alone says nothing about robustness to unknown labels.

F and C had identical within-month AUC. The contributions by entry age and DTI availability reconciled to each overall contrast. Restricting evaluation to entry ages up to six months retained the early advantage of R. All primary contrasts were defined. The diagnostic solver returned 87 unavailable monthly estimates, comprising 75 joint intercept/slope fits and 12 calibration-in-the-large fits.

An independent audit reproduced all 48 contrasts, including the linear control, at an absolute tolerance of 10⁻¹². Its overall verdict remains **qualified**. The recipes were chosen retrospectively on development data. The identification bounds address unknown evaluation labels with predictions fixed. They exclude sampling variability and changes in fitted models under other historical labels. No practical equivalence margin was set.

## What changes when labels arrive a year later?

**On resolved loans, the same strategy won under both reporting schedules in all 12 launch–model comparisons.** The size of the advantage changed. The three models launched in 2008 all showed a smaller advantage for R. Those launched in 2010 all showed a larger one. For the 2016 launch, R narrowed the gap but C still had lower loss for all three models.

We kept the same launch models, loans, target and evaluation cutoff. For subsequent January updates, we increased the reporting allowance from three to 15 months. With the 24-month outcome horizon, that raised the total wait from 27 to 39 months. The design anticipated this sensitivity. We chose to run it and specified the detailed contrasts after seeing the primary development results.

Let **G** be the mean loss of C minus that of R at a given reporting lag. **H = G₁₅ − G₃** measures how much the extra delay shifts the comparison toward R. We bounded H directly, using the same hypothetical outcome for all four predictions on each unresolved loan. Subtracting two sets of endpoints could assign conflicting outcomes to the same loan.

![Within each launch and recipe, the sign of the resolved retraining advantage stays the same under both reporting lags. Seven of the twelve loan-weighted bounds for the change lie above zero and five span zero.](figures/m3_reporting_delay.png)

Seven full-maintenance H intervals were strictly positive and five spanned zero. These are dependent comparisons. Equal weighting by month preserved all 12 resolved signs of H. For the 2016 scorecard, the loan-weighted lower bound was just above zero and the equal-month bounds crossed zero.

**A relative gain can accompany worse predictions.** For 2010 LightGBM, the additional delay increased resolved log loss by 1.551 for C and 0.833 for R, in units of 0.001. R therefore gained 0.718 relative to C even though both losses rose. For the 2016 scorecard, both losses fell. R improved more, yet C retained the lower loss.

**The first update matters.** In months 13–24, the delayed procedures saw the original launch windows and both reproduced F on current loans. That makes G₁₅ zero and H equal to −G₃. For 2010 LightGBM, H was −4.800 in those months and +2.557 from month 25 onward, on the same scale. The full-period average combines those opposing movements. For 2016, only nine months remain after month 24.

The bounds address missing outcomes for fixed predictions. This development comparison cannot establish the effect of faster feedback than the primary schedule or the economic value of an update. M4 will examine portfolio membership and exposure under the original schedule. The reserved evaluation remains unopened.
