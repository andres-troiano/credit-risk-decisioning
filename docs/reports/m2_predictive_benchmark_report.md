# M2 predictive benchmark

*Credit Risk & Financial Decisioning · Development results · v0.2*

**Ready for the maintenance comparison, with limitations**

Annual refitting and recalibration still left large errors in predicted mortgage delinquency risk. For the 2008 entry cohort, the observed event count was roughly **five times the count predicted by each selected model**. In 2010 and 2011, all four overpredicted risk. These reversals matter for a portfolio manager deciding which loans meet a risk limit.

Spline logistic regression had the lowest pooled log loss. LightGBM had the highest mean within-month AUC and the lowest Brier score among the four selected primary mappings. M2 retains one recipe per specification so that each maintenance strategy in M3 starts from the same initial model within a family and launch.

These are corrected retrospective development results. M3 will measure the incremental value of retraining over recalibration. M4 will examine portfolio decisions. The reserved replay in M5 remains unopened.

## Selected recipes

| Role | Recipe | Distinguishing setting |
|---|---|---|
| Primary spline logistic | RCS-01 | L2 $10^{-4}$ |
| Primary WoE scorecard | WOE-01 | Conservative profile, L2 $10^{-4}$ |
| Primary LightGBM | LGB-04 | 15 leaves, depth 4, minimum leaf count 500, L2 5, 150 rounds |
| Linear control, M3 sensitivity only | LIN-01 | L2 $10^{-4}$ |

Only the three primary recipes continue to M4 and M5. The linear control helps isolate the contribution of nonlinear terms at matched penalties in development.

## Target, calendar and support

We used the annual samples of the Freddie Mac Single-Family Loan-Level Dataset. Each eligible mortgage enters once, in its first observed monthly performance report. The target is at least one occurrence of 90 or more days past due in the next 24 calendar months before a qualifying exit. The [M1 report](m1_analytical_dataset_report.md) describes eligibility, exits and unresolved histories.

At each January update, fitting can use labels only from cohorts whose 24-month horizon and three-month reporting allowance have elapsed by the previous December. Early events and payoffs do not shorten that wait. Each candidate uses 60 months of mature cohorts for training and the next 12 for calibration. For example, the January 2018 update trained on October 2009–September 2014 and calibrated on October 2014–September 2015. The model scored January–September 2018 entrants at entry.

The 11 updates cover 129 unique decision months from January 2008 through September 2018. Eligibility and scoring use information available at entry. Outcome assessment waits for maturity.

| Support | Count |
|---|---:|
| Eligible | 537,925 |
| Events | 5,761 |
| Negatives | 531,344 |
| Unresolved | 820 |
| Resolved | 537,105 |

Every candidate covered all eligible loans. We calculated losses on the same resolved loans for each candidate and left all 820 unresolved evaluation labels missing.

The annual samples do not reproduce historical market volumes. A retrospective extract may include revisions that were unavailable at decision time. Adjacent windows share observations and economic conditions. Development excludes all decisions from October 2018 onward. Only permitted aggregates appear here.

## Specifications, mapping and selection

The four specifications used the same ten predictors from M1. We trained at the observed event prevalence with unweighted binary log loss.

| Specification | Candidates | Representation |
|---|---|---|
| Linear logistic | LIN-01 to LIN-03 | Linear continuous terms, full one-hot categoricals, age bands |
| Spline logistic | RCS-01 to RCS-03 | Restricted cubic splines on the continuous terms, otherwise aligned with the linear model |
| WoE scorecard | WOE-01 to WOE-04 | Conservative and moderate binning profiles, two L2 strengths |
| LightGBM | LGB-01 to LGB-08 | Joint capacity, leaf size, L2 and fixed boosting rounds |

Each candidate received 11 fresh January fits. Let $s$ denote the fitted model’s raw log-odds score and $\sigma$ the logistic function. We estimated two unpenalized mappings independently on the same resolved calibration loans.

| Variant | Event probability | Purpose |
|---|---|---|
| Raw | $\sigma(s)$ | Baseline |
| Offset | $\sigma(a+s)$ | Adjust the intercept only |
| Primary | $\sigma(a+bs)$ with $b>0$ | Adjust intercept and slope for selection |

We bounded probabilities once before assessment at $[10^{-12},1-10^{-12}]$ and retained the original margins for ranking diagnostics.

We fixed the candidate grid, tie rule and completeness requirement before the original comparison. The numerical correction below was specified and frozen after seeing the original results and before the corrected run. Within each specification, a candidate needs complete valid primary predictions on the identical eligible keys. The estimand is pooled resolved mean natural-log loss, equal loan weight. The tie rule is an absolute $10^{-12}$ band around the actual minimum, then frozen alias priority. Incomplete candidates cannot win by dropping months. Raw loss, equal-month summaries, AUC, Brier score, age sensitivity, calibration scenarios and maintenance effects were excluded from selection. If no candidate is complete, the specification reports a gap.

The corrected run wrote predictions and then sealed unit contents before later assessment. The seal binds the 198 candidate-update units, the listed fitted objects, mappings, diagnostics, calibration margins and monthly prediction files, and a separate digest of each unit record. Later assessment opened only after that seal was verified. Selected-recipe diagnostics ran only after the ranking lock. Scenario files generated after the lock sit outside the original prediction seal.

## Correction history

The original solver rejected eight primary fits and one offset fit after its stopping rule failed near finite optima. Eight candidates lost eligibility. The original seal recorded counts without committing to file contents and omitted successful diagnostic rows from units with a failed primary fit.

After viewing those results, we froze a correction for every candidate. The new solver finds the intercept by a bracketed root search. For the primary mapping it also solves for the slope while optimizing the intercept at each trial value. It checks normalized score residuals and an information-scaled correction. The unweighted, unpenalized likelihood and positive-slope requirement stayed fixed.

We reran all 198 candidate-update fits and sealed the prediction contents. Before this rerun, we committed to using the corrected selection for M3 subject to audit, regardless of which version achieved lower losses. WOE-01 replaced WOE-03 and LGB-04 replaced LGB-06. Both new winners had been excluded in the original run. The two logistic selections were unchanged.

An independent calculation using verified saved probabilities and mature labels reproduced the locked losses exactly for all 18 candidates. Synthetic tests cover temporal isolation, solver behavior, seal verification and delayed assessment. The correction cannot restore the original provenance or provide independent confirmation on unseen outcomes.

## Selected results

All 18 candidates completed and no tie required the priority rule. The gap is the runner-up’s pooled loss minus the winner’s. The last column averages monthly mean losses with equal weight per month.

| Specification | Winner | Pooled log loss | Runner-up | Gap | Equal-month loss of selected recipe |
|---|---|---:|---|---:|---:|
| Linear | LIN-01 | 0.052979 | LIN-02 | 0.000008 | 0.0523881 |
| Spline | RCS-01 | 0.052636 | RCS-02 | 0.000054 | 0.0520486 |
| Scorecard | WOE-01 | 0.053534 | WOE-03 | 0.000012 | 0.0529350 |
| LightGBM | LGB-04 | 0.052982 | LGB-02 | 0.000069 | 0.0523960 |

Giving every month equal weight changes only the top scorecard. WOE-03 averages 0.05293494 versus 0.05293504 for WOE-01. The prespecified loan-weighted rule selects WOE-01. We computed differences before rounding.

At every matched L2 penalty, the spline specification had lower pooled log loss than the linear control.

| L2 | Linear | Spline | Spline minus linear |
|---|---|---|---:|
| $10^{-4}$ | LIN-01 0.052979 | RCS-01 0.052636 | −0.000342 |
| $10^{-5}$ | LIN-02 0.052987 | RCS-02 0.052690 | −0.000296 |
| $10^{-6}$ | LIN-03 0.052992 | RCS-03 0.052732 | −0.000259 |

These gaps are descriptive. They do not establish practical equivalence, statistical significance or universal superiority.

### Comparing calibration methods

The full-pool metrics use 537,105 resolved loans. O/E divides observed events by the sum of predicted probabilities on the same loans. Values above one indicate underprediction. The last column restricts evaluation to the 529,587 resolved loans aged at most six months at entry, among 530,384 eligible loans in that age group. It uses the same saved predictions.

| Winner | Variant | Pooled log loss | Brier | Pooled O/E | Mean within-month AUC | Age ≤6 months, log loss |
|---|---|---:|---:|---:|---:|---:|
| LIN-01 | raw | 0.055686 | 0.010519 | 2.738 | 0.816 | 0.055063 |
| LIN-01 | offset | 0.053194 | 0.010443 | 2.060 | 0.816 | 0.052627 |
| LIN-01 | primary | 0.052979 | 0.010454 | 1.974 | 0.816 | 0.052429 |
| RCS-01 | raw | 0.055010 | 0.010498 | 2.583 | 0.820 | 0.054383 |
| RCS-01 | offset | 0.052857 | 0.010431 | 1.937 | 0.820 | 0.052279 |
| RCS-01 | primary | 0.052636 | 0.010433 | 1.821 | 0.820 | 0.052083 |
| WOE-01 | raw | 0.056085 | 0.010494 | 2.426 | 0.805 | 0.055456 |
| WOE-01 | offset | 0.053765 | 0.010428 | 1.704 | 0.805 | 0.053186 |
| WOE-01 | primary | 0.053534 | 0.010442 | 1.600 | 0.805 | 0.052989 |
| LGB-04 | raw | 0.054823 | 0.010461 | 2.229 | 0.825 | 0.054202 |
| LGB-04 | offset | 0.052984 | 0.010393 | 1.714 | 0.825 | 0.052425 |
| LGB-04 | primary | 0.052982 | 0.010411 | 1.619 | 0.825 | 0.052449 |

All 129 months contained both classes. We computed AUC from the same original margins for each variant. Both fitted mappings preserve score order before numerical safeguards.

The offset alone captured 92.0% of the pooled log-loss reduction from raw to primary for LIN-01, 90.7% for RCS-01, 91.0% for WOE-01 and 99.9% for LGB-04. For every recipe, estimating the slope lowered log loss further, while the offset achieved the lower Brier score. These comparisons hold each annual base fit fixed.

### Annual calibration

Resolved counts and events are common. 2018 covers January–September only.

| Year | Resolved | Events | LIN-01 O/E | RCS-01 O/E | WOE-01 O/E | LGB-04 O/E |
|---|---:|---:|---:|---:|---:|---:|
| 2008 | 51,830 | 2,332 | 5.204 | 5.211 | 5.315 | 5.068 |
| 2009 | 51,398 | 398 | 1.640 | 1.569 | 1.720 | 1.579 |
| 2010 | 50,024 | 362 | 0.952 | 0.775 | 0.785 | 0.638 |
| 2011 | 49,048 | 313 | 0.879 | 0.785 | 0.719 | 0.561 |
| 2012 | 48,857 | 267 | 1.604 | 1.172 | 0.934 | 0.776 |
| 2013 | 48,773 | 224 | 1.061 | 0.889 | 0.681 | 0.696 |
| 2014 | 49,571 | 254 | 0.768 | 0.789 | 0.698 | 0.756 |
| 2015 | 50,857 | 221 | 1.036 | 1.048 | 0.618 | 1.283 |
| 2016 | 49,082 | 335 | 1.841 | 1.820 | 1.351 | 2.323 |
| 2017 | 51,135 | 396 | 2.062 | 1.981 | 1.690 | 2.072 |
| 2018, January–September | 36,530 | 659 | 3.375 | 3.294 | 3.054 | 3.113 |

Together, 2008 and January–September 2018 account for **16.5% of resolved loans and 51.9% of events**. Over 2009–2017, WOE-01 and LGB-04 predicted more events in total than occurred. The shortfalls in the two outer periods were large enough to reverse that conclusion in the pooled results. These periods describe concentration in the sample and do not establish a cause.

## Mapping stability and label sensitivity

For the four locked recipes, all 528 leave-one-month-out primary refits succeeded. Leave-one-month-out slopes remained positive. The largest absolute slope shift from the corresponding primary mapping was 0.082 for LIN-01, 0.050 for RCS-01, 0.054 for WOE-01 and 0.038 for LGB-04. All 132 annual scenario mappings also succeeded, and all 1,548 monthly paired scenario losses were available.

We held the predictive model fixed and changed which labels entered the calibration fit. The collision scenario counts same-month event and exit collisions with no earlier confirmed event as positive and omits other unresolved cases. The other scenarios assign all unresolved calibration cases to one class. Each entry below is the scenario log loss minus the resolved-only primary log loss on the same 537,105 later resolved loans. Negative values favor the scenario.

| Winner | Collisions as positive | Unresolved as negative | Unresolved as positive |
|---|---:|---:|---:|
| LIN-01 | −0.000385 | 0.000012 | −0.000725 |
| RCS-01 | −0.000375 | 0.000011 | −0.000678 |
| WOE-01 | −0.000356 | 0.000009 | −0.000458 |
| LGB-04 | −0.000353 | 0.000012 | −0.000625 |

Counting every unresolved calibration case as positive lowered pooled log loss for all four models. For WOE-01 and LGB-04, however, that change **increased** loss across 2009–2017 taken together. Gains in 2008 and January–September 2018 outweighed those increases. A higher assigned event rate can offset underprediction in a later period. Predictive performance alone cannot tell us the missing labels. M3 will instead vary unresolved evaluation outcomes while holding both strategies’ predictions fixed.

Scenario assignment counts were reconstructed from approved calibration support and the production assignment rule after selection. The scenario files do not record those counts at fit time.

## Availability, limitations and resources

All 198 predictive offset fits and all 198 primary fits succeeded. For retrospective calibration diagnostics, 49 of 6,966 monthly candidate-variant records lacked a calibration-in-the-large estimate and 214 lacked a joint intercept/slope estimate. These counts may overlap. We left unavailable estimates undefined. Neither diagnostic enters recipe selection.

The corrected staging command used 3,702 seconds of wall time and a peak resident set of about 6.7 GB. The later assessment, ranking and diagnostic command used 3,794 seconds and a peak resident set of about 6.1 GB. Sequential command time, excluding the review pause, was 7,496 seconds. The larger comparable peak was the staging measurement. Final logical artifact size is about 4.58 GB. These figures describe this local run. They are not a claim about another machine or an isolated optimization.

## Open question for M3

When the same model ages, how much does updating its probability mapping recover? How much more does retraining recover on exactly the same loans? M3 will compare both strategies with a frozen launch model. The comparison will retain these recipes regardless of the maintenance results.

See the [research design](../project_design.md) for the comparison protocol.
