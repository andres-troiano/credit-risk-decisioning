# Does retraining improve mortgage selection under delayed feedback?

*Credit Risk & Financial Decisioning · M5 held-out temporal evaluation · 27 December 2026*

**Retraining beat recalibration on probability accuracy in 2021. It lost in 2022 and 2023.** Over the three years, the frozen launch system had the lowest log loss in each model family. Yet at a fixed monthly quota, retraining increased scenario value over both alternatives in every family, even under the least favorable assignment of unknown outcomes.

At an absolute risk limit, retraining also improved on recalibration at the base cost. The comparison with freezing remained unresolved. That distinction matters when deciding whether an update justifies its cost.

## What the manager knew

We replayed selection from monthly pools of already-originated mortgages in Freddie Mac annual samples. Each eligible loan entered once, at its first observed performance month. The target was a recorded episode of at least 90 days past due in months 1–24 under the [M1 event and exit rules](m1_analytical_dataset_report.md). Loan performance was held fixed under selection. Exact entry unpaid principal balance (UPB) measured exposure separately from the ten predictors.

The [development benchmark](m2_predictive_benchmark_report.md) fixed three recipes. For each, a common January 2019 launch initialized three systems.

| System | What changed each January |
|---|---|
| Frozen (F) | Nothing. Preprocessing, model and probability mapping stayed fixed. |
| Recalibrated (C) | A new intercept and positive slope mapped the original model margin to risk. |
| Retrained (R) | Preprocessing and model were refitted. A new mapping used the same calibration loans as C. |

Each January, only resolved loans from cohorts that had completed the 24-month horizon and three-month reporting allowance by the preceding December could supply labels. Training used 60 consecutive months followed by 12 months for calibration. All scheduled updates succeeded in the completed replay. The 2019–2020 run-in supplied mature history when eligible and contributed no assessment months. The last fitting cohort was September 2020.

**Common population.** Of 150,354 eligible loans entering January 2021 through December 2023, 2,213 had a recorded event, 147,672 resolved without one and 469 remained unresolved. Eligible UPB was USD 44.891 billion, including USD 147.85 million unresolved. Incidence was 1.476% among resolved loans and between 1.472% and 1.784% over all loans.

## When the predictive ranking changed

Each resolved loan receives equal weight. Lower natural-log loss is better. The primary contrast subtracts R's loss from C's, so a positive difference favors retraining. For each unknown outcome, we evaluate both labels using the **same label for both systems**, then add the smaller or larger paired contribution to the observed sum. The full-cohort bounds divide by all 150,354 loans. These bounds describe uncertainty about missing labels only.

| Model | Frozen | Recalibrated | Retrained | C − R | Full bounds for C − R |
|---|---:|---:|---:|---:|---:|
| Spline logistic (RCS-01) | 0.07247 | 0.11025 | 0.17481 | −0.06455 | [−0.06479, −0.06309] |
| WoE scorecard (WOE-01) | 0.07156 | 0.08731 | 0.09370 | −0.00639 | [−0.00657, −0.00575] |
| LightGBM (LGB-04) | 0.07148 | 0.08038 | 0.11411 | −0.03374 | [−0.03403, −0.03200] |

F also beat both updates under every assignment of unresolved outcomes. In table order, F − C was −0.03778, −0.01575 and −0.00889 on resolved loans. The respective F − R bounds were [−0.10264, −0.09681], [−0.02228, −0.01730] and [−0.04284, −0.03634]. Giving each month equal weight produced C − R differences of −0.06408, −0.00640 and −0.03363. Restricting assessment to entry age at most six months removed three loans and preserved the signs.

### The annual results explain the pooled comparison

Entries show **F / C / R** mean loss per resolved loan. The annual figures use the resolved counts shown, with no averaging of monthly means.

| Entry year | Resolved | RCS-01 | WOE-01 | LGB-04 |
|---|---:|---:|---:|---:|
| 2021 | 50,277 | 0.05063 / 0.04838 / 0.04749 | 0.05042 / 0.04831 / 0.04699 | 0.05005 / 0.04751 / 0.04713 |
| 2022 | 49,557 | 0.08225 / 0.09805 / 0.10758 | 0.08247 / 0.09196 / 0.09241 | 0.08203 / 0.09020 / 0.10143 |
| 2023 | 50,051 | 0.08471 / 0.18449 / 0.36926 | 0.08198 / 0.12187 / 0.14189 | 0.08257 / 0.10366 / 0.19395 |

From May 2022 through December 2023, R had higher loss than C in every month and family. These 20 months overlap in follow-up and economic conditions. For RCS-01, 2023 alone contributed **95.6%** of the three-year excess loss of R over C, calculated from annual loss sums (9,248.27 of 9,675.56 nats). This is a descriptive breakdown of the observed gap.

![RCS-01 annual mean risk and loss. By 2023 F predicted 3.07%, C 14.44% and R 28.63%, against 1.81% observed.](figures/m5_rcs_annual.png)

### A ranking metric missed the size of the error

In 2023 the retrained spline model assigned an average risk of 28.63% to 50,051 resolved loans. Summing those probabilities implies about 14,332 events. There were 904. Its mean within-month AUC was 0.776, close to 0.782 for F and C. The large error in the probability level matters even when the ordering of loans remains informative.

| RCS-01 entry year | Observed | Mean F | Mean C | Mean R | Event rate in the January calibration sample for C and R |
|---|---:|---:|---:|---:|---:|
| 2021 | 0.90% | 0.31% | 0.47% | 0.53% | 1.47% |
| 2022 | 1.73% | 1.39% | 5.20% | 6.23% | 4.22% |
| 2023 | 1.81% | 3.07% | 14.44% | 28.63% | 2.95% |

The last column uses earlier resolved loans. The 2022 update calibrated on October 2018–September 2019 and the 2023 update on October 2019–September 2020. The calibration sample's event rate **fell** while C and R mean forecasts climbed. Even F assigned higher average risk to the later pool with its mapping unchanged. The aggregates cannot isolate the effects of changing loan mix, score distributions, fitted mappings or feedback delay.

Pooled observed-to-expected (O/E) divides total events by the sum of predicted probabilities. Averaging monthly ratios gives each month equal weight. RCS-01 F illustrates how the two can disagree. Its pooled O/E was **0.931** and its mean monthly O/E was **1.774**. Pooled Brier scores favored F in all three families. Eleven retrospective calibration fits were undefined. Monthly AUC and O/E remained available throughout.

## How the portfolios changed

The **limit** admitted only probabilities strictly below 0.93%. The **quota** took the lowest unrounded risk margins up to 80% of each monthly pool, rounded down to whole loans, with a common stable tie break. At the quota, recalibration could never change the order. F and C chose the exact same 120,274 loans in each family. Their value difference was zero.

The base scenario credits 0.093% of entry UPB for a selected non-event and charges 9.907% for a selected event. A skipped loan contributes zero. Observed outcomes determine resolved value. Only switches can affect the paired value difference. Unresolved switches take both possible outcomes to form full bounds.

| Policy | Model | Selected C → R | Added / dropped | Resolved value R − C, USD | Full bounds, USD | Full bounds, bp |
|---|---|---:|---:|---:|---:|---:|
| Limit | RCS-01 | 46,555 → 43,724 | 694 / 3,525 | +168,332 | [133,810, 469,010] | [0.030, 0.104] |
| Limit | WOE-01 | 46,716 → 40,676 | 484 / 6,524 | +1,137,835 | [1,104,605, 1,480,205] | [0.246, 0.330] |
| Limit | LGB-04 | 42,648 → 41,836 | 2,018 / 2,830 | +253,121 | [114,909, 392,609] | [0.026, 0.087] |
| Quota | RCS-01 | 120,274 → 120,274 | 5,484 / 5,484 | +1,569,847 | [1,202,842, 3,098,142] | [0.268, 0.690] |
| Quota | WOE-01 | 120,274 → 120,274 | 6,199 / 6,199 | +2,833,362 | [1,887,494, 3,712,494] | [0.420, 0.827] |
| Quota | LGB-04 | 120,274 → 120,274 | 7,844 / 7,844 | +1,975,470 | [1,257,818, 3,468,918] | [0.280, 0.773] |

Full bounds use all eligible UPB. The [portfolio tables](m5_portfolio_tables.md) give resolved basis points, balances, event rates and the frozen comparisons. At the limit, R trailed F on resolved value, but each full interval crossed zero. **The evidence cannot order R and F at the base cost under that rule.**

### How more event loans produced higher value

At the quota, LightGBM R selected 983 event loans out of 119,956 resolved selections. C selected 927 out of 119,948. The event rate rose from 0.773% to 0.819%. The 253 event loans added carried USD 53.683 million in UPB, while the 197 removed carried USD 84.643 million. Event exposure fell by USD 30.96 million.

The base payoff can be written as 0.00093 times selected UPB less 0.10 times event UPB. On resolved loans, losing USD 1.205 billion in total selected balance cost USD 1.121 million in scenario value. Reducing event balance added USD 3.096 million. The net increase was **USD 1.975 million**, or **0.442 bp** of resolved eligible UPB. WOE-01 at quota improved both the count and balance event rates. The same value direction can arise from different portfolios.

### Did recalibration matter most near the cutoff?

Using frozen risk to define the band from 0.744% to 1.116%, recalibration switched 54.9% of RCS-01 loans inside the band and 22.9% outside it. Yet only 20.5% of switches came from inside, where just 9.7% of loans lay. The same pattern held in the other families. A higher chance of switching near the threshold coexisted with most changes coming from farther away. At the quota, the F versus C switch count was zero. This is descriptive evidence for the local calibration question.

## What survived changes in assumptions?

We halved and doubled the event charge to 4.9535% and 19.814%, keeping every selection fixed. The following comparisons cover all possible assignments of the unknown labels.

- **Quota.** Across the full 36 months R beat both F and C on value in all three families at all three costs. The base gains were fractions of a basis point of eligible balance. Their practical importance depends on costs outside the scenario.
- **Limit.** At half loss, C beat R for RCS-01. WOE-01 and LGB-04 intervals crossed zero. At double loss, R beat both alternatives in every family.
- **Reporting overlap.** The final months of follow-up for October–December 2023 entrants overlapped a change in reporting dates in October 2025. Calendar coverage through December 2025 was verified, but consistent event timing across that change could not be established. A pre-assessment amendment (A1) retained all 36 months and the event as recorded. Both the first 33 months and the final quarter favored C over R on log loss. At base cost, the final quarter favored R at quota and C at the limit in every family. The resolved limit differences came entirely from dropping 13, 1 and 2 non-event loans respectively, worth just USD 2,610, 209 and 488 in foregone credits. The split also changes the cohorts compared. It cannot identify the effect of the reporting change.

## Evidence and limits

The [development replays](m3_temporal_robustness_report.md) favored R over C for the 2008 and 2010 launches and C for 2016. The [development portfolios](m4_portfolio_decisioning_report.md) also showed sensitivity to policy. Those overlapping histories and this single 2019 launch do not establish a universally best strategy. No equivalence margin was set. No comparison identifies a causal effect of changing feedback speed.

A planned sensitivity analysis would have counted an ambiguous same-month delinquency and exit as an event. A string conversion error flagged every unresolved loan as such a case, invalidating that analysis. Code review traced the primary outcomes to separate state and numeric label fields. Agreement on shared aggregates cannot verify the original flag parsing. Launch-bin population stability and separate event versus non-event loss contributions were unavailable. The exact sample release is unknown. Label bounds omit timing errors in resolved records.

These are hypothetical portfolio comparisons on annual samples of already-originated mortgages. The payoff excludes implementation, funding and servicing costs. This study cannot estimate realized returns or the effect of approving a new applicant.

### Methodological note on execution

An initial scoring run failed a consistency check. The corrected replay used immutable annual snapshots, and independent checks verified all 180 sealed partitions before assessment. The first evaluation attempt logged the opening and stopped before decoding any held-out outcome. Under the protocol, the separately authorized second attempt (M54-EVAL-02) retains the **exploratory** designation. It decoded outcomes once for all 150,354 loans using the prespecified analysis. Independent reconstruction used sealed aggregates only.

[Research design](../project_design.md) · [Portfolio tables](m5_portfolio_tables.md)
