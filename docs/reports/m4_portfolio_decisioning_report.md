# When do better predictions improve a mortgage portfolio?

*Credit Risk & Financial Decisioning · M4 portfolio decisions · Development results v0.1 · 26 December 2026*

For the 2008 LightGBM launch, retraining reduced log loss by 10.3% relative to recalibration. With a fixed risk limit, that update added **USD 3.74 million** in hypothetical portfolio value. With a fixed monthly quota, it cost **USD 0.74 million**. The same mortgage pool, predictions and payoffs produced both results.

**Changing the selection rule reversed the preferred update in 5 of 12 launch–model comparisons**, even under every possible assignment of unresolved outcomes. On resolved loans alone, the update with lower log loss had higher scenario value in 11 of 12 comparisons under the risk limit and 4 of 12 under the quota. All 24 base value differences between these updates were smaller than one basis point of resolved eligible balance in absolute terms. One basis point equals USD 100 per USD 1 million of eligible balance.

## Two choices for a monthly mortgage buyer

We replayed selection from already originated mortgages in the Freddie Mac annual samples. We assumed that buying or skipping a loan left its subsequent performance unchanged. The [M1 event](m1_analytical_dataset_report.md) is reaching 90 or more days past due in months 1–24 after entry, before a qualifying exit. Exposure is reported unpaid principal balance (UPB) at entry.

We reused [M3 predictions](m3_temporal_robustness_report.md) for spline logistic regression (RCS-01), the weight-of-evidence scorecard (WOE-01) and LightGBM (LGB-04). **F** freezes the launch system. **C** recalibrates its original score each January. **R** refits the model and preprocessing, then recalibrates on the same loans as C. Updates use 60 training months and 12 subsequent calibration months, with a 27-month wait for labels.

| Policy | Monthly decision | What can change? |
|---|---|---|
| Risk limit | Buy when predicted risk is strictly below 0.93%. | Both volume and capital can change. |
| Count quota | Rank each system’s unrounded risk margins from low to high. Take the first 80%, rounding the count down. Use the same stable key for exact ties. | Ranking changes can move capital even at equal counts. F and C always select identical loans. |

Our hypothetical buyer aimed to take roughly four in five loans at launch. During each first year, F, C and R agreed. We averaged selection fractions equally across 144 launch–month–model cells, using one prediction per loan and model. We chose the threshold with mean participation closest to 80% on a one-basis-point grid. At 0.93%, the average was 79.960%. No other grid point came as close. Rounding that share to the nearest percentage point gave the 80% quota. After monthly rounding, the quota selected 79.990% on average. The risk limit selected 72.76% for the 2010 launch and 89.94% for 2016.

We sealed both rules, every selection and skip, and the payoff assumptions before joining outcomes for M4. The first year of each launch contributes no maintenance effects.

## What changed hands?

For each USD 100,000 of entry UPB, the base scenario assigns **+USD 93** without the event and **−USD 9,907** with it. Skipping pays zero. These illustrative payoffs put break-even risk at 0.93%. We valued selections using observed events and tested alternative costs on the same portfolios.

For 2008 LightGBM, the table shows loans added by R relative to C and loans R dropped. Counts include all eligible switches. Balances and event shares use resolved loans within each direction.

| Policy | Change | Loans | Resolved UPB, USD M | Event UPB, USD M | Event share of UPB |
|---|---|---:|---:|---:|---:|
| Risk limit | Added | 39,066 | 6,764.36 | 22.49 | 0.332% |
| Risk limit | Dropped | 2,043 | 650.22 | 3.03 | 0.466% |
| Count quota | Added | 7,043 | 1,028.05 | 10.73 | 1.044% |
| Count quota | Dropped | 7,043 | 2,020.77 | 12.60 | 0.623% |

The risk limit let R expand the portfolio by USD 6.11 billion on resolved loans. The quota forced a swap. R gave up about USD 993 million in net resolved balance while reducing event-associated balance by only USD 1.87 million. The smaller event exposure added about USD 187,000 in scenario value, while the lower total exposure cost about USD 923,000.

For either rule, the base value difference in dollars is **0.00093 × change in selected UPB − 0.10 × change in event UPB**, using R minus C for the same pool of resolved loans. Including unresolved loans, the 2008 LightGBM difference ranges from **+USD 2.74 million to +USD 3.77 million** under the limit and from **−USD 0.88 million to −USD 0.27 million** under the quota.

## Where the winner changes

![Resolved value of retraining minus recalibration and full-pool bounds for each model and launch. Every 2008 model favors retraining under the limit and recalibration under the quota. The 2016 scorecard reverses in the other direction.](figures/m4_portfolio_value_bounds.png)

In the base scenario, all three 2008 models and the 2010 spline model favored R under the limit and C under the quota for every completion of the unknown labels. The 2016 scorecard went the other way. Four more comparisons reversed on resolved loans but lost a definite sign under at least one policy.

**The frozen model matters.** Under the risk limit, F beat both updates in four comparisons, R beat both alternatives in three, and C beat both in one. Four had no single winner across all completions. R beat both alternatives for the 2008 spline and scorecard models and 2010 LightGBM. For 2008 LightGBM, R beat C, yet its difference against F ranged from −USD 0.59 million to +USD 0.84 million. Under the quota, R beat the identical F and C portfolios only for the 2016 scorecard. The common F/C portfolio won seven comparisons and four remained unsettled.

<details>
<summary>Base value differences by launch and model, with the frozen benchmark</summary>

Amounts are USD millions. Each entry gives the resolved total followed by the full-pool lower and upper bounds. Positive favors the first strategy named in each subtraction. Under the quota, R − F equals R − C and C − F is zero.

| Launch | Model | Limit · R − C | Quota · R − C | Limit · R − F | Limit · C − F |
|---|---|---:|---:|---:|---:|
| 2008 | RCS-01 | +1.798 [+0.798, +1.807] | −0.590 [−0.798, −0.229] | +1.051 [+0.992, +2.066] | −0.747 [−0.765, +1.219] |
| 2008 | WOE-01 | +2.472 [+1.183, +2.687] | −0.656 [−0.835, −0.148] | +2.191 [+2.129, +3.554] | −0.281 [−0.304, +2.116] |
| 2008 | LGB-04 | +3.740 [+2.743, +3.775] | −0.737 [−0.876, −0.268] | −0.576 [−0.589, +0.836] | −4.316 [−4.338, −1.932] |
| 2010 | RCS-01 | +0.896 [+0.160, +0.954] | −0.633 [−0.894, −0.282] | +0.381 [−0.285, +0.510] | −0.515 [−0.870, −0.019] |
| 2010 | WOE-01 | +0.406 [−0.435, +0.707] | −1.283 [−1.550, −0.688] | +0.087 [−0.402, +0.332] | −0.320 [−0.659, +0.317] |
| 2010 | LGB-04 | +1.465 [+0.657, +1.615] | −0.276 [−0.526, +0.137] | +2.467 [+1.592, +2.731] | +1.002 [+0.484, +1.567] |
| 2013 | RCS-01 | −0.197 [−0.482, −0.073] | +0.509 [−0.042, +0.602] | −0.433 [−0.741, −0.309] | −0.235 [−0.311, −0.185] |
| 2013 | WOE-01 | +0.221 [−0.690, +0.382] | +0.486 [−0.043, +0.697] | +0.180 [−0.946, +0.270] | −0.041 [−0.439, +0.071] |
| 2013 | LGB-04 | −0.899 [−1.599, −0.784] | +0.320 [−0.010, +0.519] | −1.596 [−2.320, −1.535] | −0.697 [−0.797, −0.674] |
| 2016 | RCS-01 | −1.856 [−2.157, −1.823] | −0.483 [−0.742, −0.391] | −1.948 [−2.248, −1.945] | −0.092 [−0.122, −0.091] |
| 2016 | WOE-01 | −1.215 [−1.658, −1.176] | +0.254 [+0.042, +0.361] | −2.541 [−3.301, −2.534] | −1.326 [−1.679, −1.323] |
| 2016 | LGB-04 | −0.824 [−1.090, −0.726] | −0.441 [−0.667, −0.362] | −0.044 [−0.279, +0.076] | +0.780 [+0.779, +0.834] |

</details>

**The risk metric matters too.** For the 2016 spline model under the quota, R lowered the event rate by 2.138 basis points when each loan counted equally but raised it by 3.835 basis points when weighted by balance. Both directions held under every completion. The 2,380 loans R added averaged USD 373,593 in entry balance, against USD 130,477 for the 2,380 it dropped.

## How much depends on the assumed cost?

Each row counts 12 comparisons of R with C under each policy. A win requires the entire paired value interval to favor that update. “Open” means either update can win. The last column counts opposite, strictly signed winners across the two rules.

| Net cost per USD 100,000 with event | Limit · R / C / open | Quota · R / C / open | Reversals |
|---|---:|---:|---:|
| USD 4,953.50 | 9 / 2 / 1 | 4 / 7 / 1 | 6 |
| USD 9,907 | 5 / 5 / 2 | 1 / 7 / 4 | 5 |
| USD 19,814 | 0 / 9 / 3 | 0 / 2 / 10 | 0 |

R increased selected UPB in all 12 risk-limit comparisons. In each, the selected event rate on resolved loans also rose by both count and balance. Doubling the cost left no robust R win under either rule. Model operating costs are outside these scenarios. The results cannot establish realized profit, the optimal cutoff or a causal effect of buying a mortgage.

## How much does exposure near the cutoff explain?

Recalibrating F preserves its ranking. Under the quota, F and C never disagreed. Under the limit, we defined “near” by F's predicted risk from 0.744% to 1.116%, inclusive. In all 12 comparisons a larger fraction of near-band UPB switched than of UPB outside the band.

The share of switched UPB that started near the cutoff varied sharply. For 2008 LightGBM, 58.8% of near UPB switched versus 29.9% of far UPB. Yet only 4.8% of eligible UPB started near the cutoff, so that band accounted for just 9.0% of switched UPB. For 2016 LightGBM, all switched UPB came from the band.

**H6 remains unresolved.** Exposure near the cutoff alone cannot tell us how far recalibration moves probabilities. The retained aggregates lack mean predictions on each side of the cutoff within the band. They also leave unresolved loans unallocated between the two sides, which prevents complete local incidence bounds. The independent reconstruction did not cover these diagnostics.

## Evidence and limitations

Development decisions ended in September 2018 and follow-up ended in September 2020. The 2008, 2010, 2013 and 2016 launches contributed 48, 48, 48 and 21 maintenance months respectively. The 684,982 loan–launch pairs cover 486,012 distinct mortgages in 117 calendar months, with 3,429 events, 481,846 negatives and 737 unresolved outcomes. Launches overlap. These comparisons are dependent, and annual results can differ from the launch total. For example, under the risk limit, retraining the 2008 LightGBM model trailed recalibration by USD 0.21 million in 2009 on resolved loans.

The [paired bounds](../project_design.md) assign one common binary outcome to each unresolved loan. Common selections cancel in value. They can affect rate differences because each portfolio has its own denominator. The intervals describe label uncertainty with fixed decisions. They exclude sampling variation and changes to the fitted models. An independent calculation from aggregate groups reproduced the pooled value and rate contrasts across 216 scenario cells. These represent 72 distinct membership comparisons. Event rates repeat across the three cost assumptions.

**Protocol deviation.** The assessment joined outcomes for 495 maintenance groups and 144 additional first-year control groups. Each group was one launch, month and model. Of the extra groups, 36 covered 51,913 mortgages from 2008 that never entered maintenance. Control labels reached the evaluator and produced separate aggregates outside the authorized maintenance scope. The maintenance totals exclude those controls and reconcile with M3. A request-by-request log was unavailable. The proposed preventive check has only been tested synthetically.

**The development assessment remains qualified.** We selected the model recipes and the operating point using development data. The reserved evaluation remains unopened.
