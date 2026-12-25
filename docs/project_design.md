# Credit Risk & Financial Decisioning

*Model Stability, Delayed Feedback and Adaptation under Distribution Shift*

**Research design v0.4 · 25 December 2026 · After M1, before predictive fitting**

> When the risk of serious mortgage delinquency changes, how much predictive accuracy can a portfolio manager recover by recalibrating an existing model? When does retraining improve the loans selected for a portfolio?

## 1. Research objective

A portfolio manager receives a new pool of mortgages each month. The manager can see the characteristics of today's loans immediately, but a complete assessment of their next 24 months of performance takes at least two years. By the time a model can learn from a change in risk, conditions may have changed again.

We will replay this decision month by month using Freddie Mac loan histories. Starting from the same fitted system, we will compare three ways of maintaining it over time. One team leaves the system unchanged, another updates its probability calibration, and a third refits the predictive model and calibrates it again. All three teams face the same loans and information cutoff.

**The central comparison is the incremental benefit of retraining over recalibration.** We will measure that benefit in probability accuracy and in the composition and performance of selected portfolios. A model can rank loans well while overstating their absolute risk. Whether that error matters depends on how the manager uses the predictions.

### Research questions

| Question | Experiment | Main evidence |
|---|---|---|
| RQ1. How do model families differ at launch and as they age? | Compare spline logistic regression, a WoE scorecard and LightGBM across historical launches. | Monthly discrimination, probability error and calibration over time. |
| RQ2. How much does each update recover under delayed feedback? | Compare frozen, recalibrated and retrained systems within each family and launch. | Paired changes in log loss and bounds under unresolved outcomes. |
| RQ3. When do better probabilities change decisions? | Apply a common risk limit and a fixed-share selection rule to every system. | Loans switched, exposure, delinquency and sensitivity of scenario value to unresolved outcomes. |

### Hypotheses to test

| ID | Hypothesis | What to examine |
|---|---|---|
| H1 | The strongest model at launch can lose its advantage as it ages. | Changes in family rankings at comparable model ages and calendar dates. |
| H2 | Large shifts in borrower characteristics can be weak warnings of subsequent deterioration. | Whether shifts measured at decision time anticipate later error. Exploratory. |
| H3 | Calibration can deteriorate while within-month discrimination remains stable. | Changes in predicted versus observed risk, calibration slope and AUC. |
| H4 | Recalibration can recover most of the improvement available from a full update. | The two paired contrasts in Section 6, including periods where either update hurts. |
| H5 | The value of updating depends on the freshness of mature labels. | If feasible, compare the primary lag with extra delays while holding the target fixed. |
| H6 | The decision impact of calibration depends on how much exposure lies near the policy cutoff. | Exposure and outcomes for loans whose selection changes, relative to the fixed-share control. |

H3, H4 and H6 drive the main analysis. H5 requires a separate lag comparison. The primary replay alone cannot establish the effect of changing feedback speed.

## 2. Decision and scope of inference

The hypothetical institution evaluates mortgages already originated on fixed contractual terms. Once per month it includes or skips each eligible loan. A skipped loan contributes zero to the simulated portfolio. The primary policy has no additional capital constraint, so acquisition volume can vary.

Freddie Mac provides histories for loans it purchased or guaranteed. We can observe subsequent performance even for loans our simulated policies would skip. The replay assumes that changing portfolio membership leaves each loan's terms, servicing and payment path unchanged. All maintenance strategies can learn from the same mature candidate pool, including skipped loans. An institution that observes performance only on its own purchases would face a different learning problem.

The conclusions apply to selection **within the observed pool**. They do not identify outcomes for rejected applicants, causal effects of changing an offer, actual Freddie Mac purchase decisions or realized investment returns. Sampled loans stand in for a monthly opportunity set. We cannot establish that each loan was individually offered for sale at a known price.

## 3. Data, decision time and outcome

### Source and unit of analysis

Use the annual Standard Dataset samples from the [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset). Each full origination year contributes a random sample of 50,000 loans before filtering. Link origination records to monthly performance records by loan identifier. Use the [General User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf) and [Release Notes](https://www.freddiemac.com/fmac-resources/research/pdf/release_notes.pdf) for the downloaded release.

The [M0 feasibility report](reports/m0_feasibility_report.md) supports continued development with the annual samples. The opened files match the July 2026 schema. Their exact release and the empirical coverage of reserved cohorts remain unverified. Keep raw data, keys, row-level derivatives and the input manifest local. Publish methods and permitted aggregates only. Annual samples of similar size do not reproduce historical market volumes.

**One row represents one loan at one decision.** The decision month, $t_i$, is the end of the earliest observed performance month. Monthly history starts around acquisition, which can follow origination. Group by decision month across origination years. Each loan has a single opportunity to enter. A later report cannot change eligibility.

Require a consistent key and month, active status, positive reported unpaid principal balance (UPB), delinquency status `00` and no current or prior modification evident at entry. Keep indeterminate cases separate for reconciliation. Include otherwise eligible loans before or during the first scheduled payment month. A pre-payment `00` supplies no evidence of successful repayment. Modifications already evident at entry may invalidate original terms. Later modifications never determine eligibility.

Keep all entry ages in the main population. Use reported loan age at entry as a predictor, checked against contractual dates. Preserve its distinction from the signed gap between entry and the first scheduled payment. For the predictive age sensitivity, restrict assessment to loans aged at most six months over the same months. Keep the original fits, calibration and saved predictions. Age counts scheduled installments. It does not certify payments made. Age zero precedes the first scheduled payment and age one is the first scheduled payment month.

### Information available at selection

Use Classic FICO, original loan-to-value ratio (LTV), original debt-to-income ratio (DTI), original principal, contractual rate, original term, purpose, occupancy, borrower count and entry age. Harmonize borrower count as one, multiple or missing across the 2018 Q2 change. Retain explicit DTI missingness. Missing DTI is concentrated in 2010–2013. The General User Guide describes suppression above 65%, and the [Freddie Mac FAQ](https://www.freddiemac.com/fmac-resources/research/pdf/faq.pdf) describes masking for Relief Refinance. These disclosure rules do not identify the mechanism for any individual missing value or explain the observed mix on their own. Document the 2018 Q2 change in disclosed LTV range. Exclude VantageScore 4.0, which is absent throughout development.

Use reported entry UPB for exposure accounting only. Preserve source precision and disclose rounding of early balances. Use entry status for eligibility. Exclude identifiers, future payments, later modifications, termination reasons and loss fields from predictors. For each input, record source, effective month, assumed availability, missing codes and historical definition changes. A modern extract may contain backfilled values.

### Target and follow-up

Estimate the probability that a loan reaches **90 or more days past due at least once in the 24 calendar months after entry**, before voluntary payoff or contractual maturity. The entry month establishes eligibility and is excluded from the outcome window.

$$
p_i = P(Y_i=1 \mid X_i,\ \text{eligible at }t_i), \qquad
Y_i = \mathbf{1}\{\text{qualifying delinquency in months }t_i+1,\ldots,t_i+24\}.
$$

For a January 2015 decision, follow-up covers February 2015 through January 2017 inclusive. A subsequent cure leaves an observed event positive. Serious delinquency is a credit-risk indicator. Default, foreclosure and monetary loss are distinct outcomes.

| Observed history | Treatment |
|---|---|
| Valid numeric delinquency status `03`–`99` before exit during follow-up | Positive from the first qualifying report. Preserve the event date. |
| Complete event-free follow-up through month 24 | Negative. |
| Verified voluntary payoff or maturity (exit code `01`) before month 24, with complete event-free history through exit | Negative for this loan-level endpoint. Retain the exit date and reason. |
| Unresolved sale, defect, foreclosure-related code, missing periods or ambiguous exit without a confirmed event | Keep unresolved. Exit codes alone do not establish delinquency or a verified payoff. |
| Cohort has yet to complete its 24-month horizon plus the reporting lag | Unavailable for supervised updating, even for known early events or payoffs. |

Use calendar months. Distinguish delinquency status from the zero-balance code. Reconcile duplicate months and special statuses such as `RA` and `XX`. A gap may obscure onset even if a later confirmed pre-exit event establishes a positive. Without an earlier confirmed event, an event and exit in the same month remain unresolved. Never infer their order or recover masked dates. As a sensitivity, treat only these unresolved collisions as positive.

All strategies score every eligible loan. Use resolved labels for supervised fitting. Apply a common resolution mask for strategies evaluated on the same loans. Resolution may be informative. Report counts and entry UPB for events $E$, negatives $N$ and unresolved cases $U$ by cohort and selection group. For $D=E+N+U$, report resolved incidence $E/(E+N)$ and bounds $[E/D,(E+U)/D]$ by count and by balance. Leave zero-denominator results undefined. These bounds describe ambiguity in incidence only. Assess sensitivity of model and portfolio comparisons separately.

### Who has a resolved outcome?

Among mature eligible loans, let $u(x)$ be the probability of an unresolved outcome given entry information $x$. Write $p_O(x)$ and $p_U(x)$ for event risk in the resolved and unresolved groups where both have support. The target risk satisfies

$$
p(x)-p_O(x)=u(x)\,[p_U(x)-p_O(x)].
$$

Resolved-only fitting targets $p_O(x)$ under ideal estimation. Even a small overall unresolved share can matter in a segment where ambiguity is concentrated. In M0, the January 2015 calibration window had 111 unresolved cases and 266 confirmed events. Its resolved incidence was 0.541%, with full-window bounds of 0.540% to 0.765%.

The [M1 analytical dataset report](reports/m1_analytical_dataset_report.md) shows that resolution varies by year and profile. For example, 0.659% of loans below FICO 620 were unresolved, compared with 0.088% at 780 or above. These associations cannot identify $p_U(x)$ or establish conditional independence of resolution and the event. A missing predictor can be known at entry. Outcome resolution is learned later and stays out of eligibility, prediction and policies. V1 uses neither an auxiliary resolution model nor inverse probability weighting.

## 4. Historical replay

### Three clocks

Keep calendar time, loan age and information availability separate. The model scores the current monthly pool. Its supervised updates can use only earlier decision cohorts whose entire horizon and reporting allowance have elapsed.

Let $T$ be the last closed month before the annual update, $H=24$ months and $\delta$ the additional information lag in whole months. A cohort can enter supervised fitting only if

$$
t_i + H + \delta \le T.
$$

Define $m=T-H-\delta$ as the latest mature decision month. Use inclusive month boundaries.

| Window | Decision months | Purpose |
|---|---|---|
| Training | $m-71$ through $m-12$ | Fit preprocessing and the base model on 60 months. |
| Calibration | $m-11$ through $m$ | Fit the probability mapping on 12 later months. |
| Maturation and reporting | $m+1$ through $T$ | Exclude outcomes from fitting and model selection. |
| Prediction | $T+1$ through $T+12$ | Score monthly pools under the annual update. |

Update in January and score each month once. The latest base-model training cohort is 12 months older than the latest calibration cohort. This is the cost of an independent calibration window. A 60-month rolling window keeps duration fixed while sample size and case mix may vary.

Use $\delta=3$ months for the primary replay. This allows one quarter for reporting and consolidation after follow-up. It is a scenario assumption about internal operations. The public release schedule does not establish historical availability. Entry information is assumed available at selection. The study is a retrospective replay on a potentially revised extract.

### Worked example

For January 2008, the last closed month is December 2007 and the latest mature cohort is September 2005. The first training window starts in October 1999. A January 2007 launch would require October 1998, before the sample begins.

| Scoring year | Frozen and recalibrated base fit | Retrained base fit | Frozen calibration | Updated calibration |
|---|---|---|---|---|
| 2008 | Oct 1999–Sep 2004 | Oct 1999–Sep 2004 | Oct 2004–Sep 2005 | Oct 2004–Sep 2005 |
| 2009 | Oct 1999–Sep 2004 | Oct 2000–Sep 2005 | Oct 2004–Sep 2005 | Oct 2005–Sep 2006 |
| 2010 | Oct 1999–Sep 2004 | Oct 2001–Sep 2006 | Oct 2004–Sep 2005 | Oct 2006–Sep 2007 |

### Historical launches and the final test

| Launch | Scoring period | Role |
|---|---|---|
| 2008 | Jan 2008–Dec 2012 | First supported development launch. |
| 2010 | Jan 2010–Dec 2014 | Development. |
| 2013 | Jan 2013–Dec 2017 | Development. |
| 2016 | Jan 2016–Sep 2018 | Development through the maturity cutoff. |
| 2019 | Jan 2019–Dec 2023 | Locked replay with 2019–2020 as run-in and 2021–2023 as reserved evaluation. |

The December 2020 pre-test information cutoff admits development decisions through September 2018 and their follow-up through September 2020. Each historical update also enforces its own earlier information cutoff. M1–M4 use development records only. Use synthetic examples and calendar arithmetic for later decisions. Protect decisions by entry month across all archives.

**October–December 2018** are outside development. They supply fitting history in the locked replay and have no scoring role in the final launch. Do not discard these cohorts or inspect their records during development.

| January update | Training | Calibration | Scoring role |
|---|---|---|---|
| 2019 | Oct 2010–Sep 2015 | Oct 2015–Sep 2016 | Run-in |
| 2020 | Oct 2011–Sep 2016 | Oct 2016–Sep 2017 | Run-in |
| 2021 | Oct 2012–Sep 2017 | Oct 2017–Sep 2018 | Reserved evaluation |
| 2022 | Oct 2013–Sep 2018 | Oct 2018–Sep 2019 | Reserved evaluation |
| 2023 | Oct 2014–Sep 2019 | Oct 2019–Sep 2020 | Reserved evaluation |

These are structural requirements. M0 did not verify reserved records. Reconstruct the 2019 launch and subsequent updates with the locked recipe. Run-in performance cannot inform design selection. Earlier run-in labels can enter the 2022 and 2023 updates as they mature. Decisions from October 2020 onward supply no fitting labels through the January 2023 update. December 2023 decisions require follow-up through December 2025 and mature in March 2026. Verify sufficient coverage and review the documented October 2025 reporting change under the locked protocol.

Overlapping development launches share loans and economic conditions. Report launches separately and avoid counting the same loan multiple times in a headline estimate. Score each reserved decision once per family and strategy under the 2019 launch.

### Optional M3 sensitivity to reporting delay

After the primary development replay works, consider delaying subsequent updates by one more annual cycle ($\delta=15$). Start both arms with the same fitted and calibrated launch pipeline under the primary lag. Apply the extra delay only after launch. The first delayed update then sees the same latest mature month as the primary launch. This isolates a change in feedback speed after deployment. It cannot establish the effect of a longer delay at initial deployment. Use the same scoring cohorts and target. Enforce the delayed cutoff in code and disclose prior analyst exposure to the primary development range. Keep this extension separate from final evaluation unless explicitly included before protocol lock.

## 5. Controlled comparison of maintenance strategies

### Model families and the linear control

Compare three complete predictive procedures on the same underlying information. Each gets the same resolved fitting loans, calibration keys, decision pools and cutoffs. A difference between families can reflect transformations, regularization, approximation error or interactions. It cannot identify the effect of one of those components in isolation.

| Procedure | Scientific role | Main restrictions |
|---|---|---|
| Regularized logistic regression with restricted cubic splines | Flexible additive reference | Smooth univariate contributions to log odds. No interactions. Learn knots from observed training values. |
| Weight of Evidence (WoE) scorecard | Traditional additive credit model | Constrained supervised binning, smoothed marginal log evidence and a regularized logistic fit. Estimate all supervised components on training labels only. |
| LightGBM | Flexible multivariate challenger | Regularized trees may learn interactions. Use a small set of fixed iteration counts without early stopping. |

A fourth specification, regularized linear logistic regression, replaces the five smooth terms with linear terms on the same input scales. Keep the other transformations and fitting conventions aligned. This is a control for functional form in M2 and a sensitivity in M3. Only the three primary procedures continue to M4 and M5. A difference between independently tuned logistic specifications includes the effect of regularization selection. Use matched penalties for a closer comparison.

**Inputs.** Use FICO, LTV, DTI, log original principal and contractual rate as continuous terms in both logistic specifications. The scorecard and trees may operate on original scales. Use fixed product groups for term and nominal levels for purpose, occupancy and harmonized borrower count. Represent entry age as 0, 1, 2–6, 7–12 and 13+ scheduled payments in both additive families. The trees receive exact age. Record support for each representation. Keep missingness separate from valid zero values. Define fallbacks for unsupported values before comparing candidates.

A frozen score depends only on the loan's ten permitted fields and the original fitted artifacts. Do not update centers, scales, bins or mappings from the scoring pool. V1 excludes contemporaneous ranks, external market adjustments and derived installment features. Track drift on the original fields even when the model limits extrapolation.

### M2 development benchmark and selection

Fit at natural prevalence with unweighted binary log loss and family-specific regularization. Keep class balancing, exposure weighting and policy thresholds out of fitting. For each candidate, fit one fresh base pipeline at each January update in 2008–2018. Fit the common logistic mapping on the next 12 mature months. Evaluate on the ensuing decision months, ending in September 2018. Across the 11 updates, each of the 129 scoring months enters once per candidate. The 213 launch-month pairs belong to the M3 replay.

Select one configuration per specification by calibrated log loss, with equal weight per resolved evaluation loan. Compare only complete, valid runs on identical support. Predeclare the grid, tie rule, safeguards and handling of failures before the comparison. Within each update the primary calibration labels fit only the mapping. Compare candidates on later decisions. Those same cohorts can legitimately enter later training windows as the calendar advances. Report raw and intercept-only diagnostics, monthly and annual results, calibration reliability and label sensitivity. Keep each viable family regardless of its rank. Never select on the size or sign of the maintenance benefit.

**Interpretation.** Every candidate follows its historical information cutoff. Researchers select a common recipe retrospectively across development years. Those choices would not all have been known at the first launch. M2 and M3 results are development evidence. Lock recipes before M3 and record any subsequent correction. The independent assessment is the locked M5 replay. In M3 the accepted retraining state can differ from the newly fitted M2 candidate after a failed update.

### Updating the score and the probabilities

Write a prediction as $g(f(x))$, where $f$ includes the fitted preprocessing and produces a risk score, and $g$ converts that score to a probability. Within each family and launch, all strategies share one fitted initial pipeline.

| Strategy | Prediction at update $u$ | What changes |
|---|---|---|
| F · Frozen | $g_0(f_0(x))$ | Nothing after launch. |
| C · Recalibrated | $g_u^C(f_0(x))$ | Fit a new mapping on the latest mature calibration window using the original scores. |
| R · Retrained | $g_u^R(f_u(x))$ | Refit preprocessing and the base model on the rolling training window. Fit a new mapping on the same calibration loans as C. |

For a probability-producing model, take the log odds of its raw probability, with a documented numerical safeguard at zero and one. Use an equivalent oriented raw margin when available. Fit logistic calibration on this score $s$.

$$
g_u(s)=\sigma(\alpha_u+\beta_u s), \qquad \beta_u>0.
$$

A positive slope preserves ordering within the update period. C always recalibrates the original score directly. R uses its own new scores. Both fit their mappings independently on identical observations. The optional intercept-only comparison fixes the slope at one on the original log-odds scale.

**Calibration support and failure handling.** All 11 development calibration windows have both classes. January 2016 and January 2018 each have 210 confirmed events, the lowest count. M2 will examine class support by month, score dispersion, convergence, separation, slope and intercept stability, and sensitivity to unresolved labels. Compare two-parameter calibration with an intercept-only mapping on later development decisions, keeping those outcomes out of the fit. Set numerical tolerances and any justified support rule before the full candidate comparison. Check the rule during M2 and document any revision before M3. Event counts alone cannot establish stability.

**M2 sensitivity to calibration labels.** Hold the base fit and its preprocessing fixed. Alongside the resolved-only mapping, refit the mapping on the same mature calibration dates under three scenarios. Assign unresolved collisions to positive and leave other unresolved labels out, assign all unresolved to negative, or assign all unresolved to positive. Compare parameter changes and log loss on the same later resolved development decisions. Record failed fits. These scenarios explore sensitivity of the fitted mapping. They do not bound the effect of refitting the entire pipeline. Keep the primary mapping unchanged.

The proposed common fallback for a post-launch update is to skip both adaptive updates within the affected family and launch if either calibration fails. C retains its launch score and last accepted calibration. R retains its last accepted preprocessing, base model and matching calibration together. Never apply an old mapping to a newly fitted score. Log the cause and affected periods. Retry at the next scheduled update with the prescribed windows. At launch there is no prior pipeline to carry forward. Mark that family and launch unsupported if its initial fit fails. Report the coverage gap and do not substitute an intercept-only mapping. Stop the affected procedure for an integrity or chronology failure. Freeze all failure rules before final evaluation.

**Interpretation.** C versus F isolates updating the probability mapping for a fixed score. R versus C measures the additional value of replacing the predictive pipeline and calibrating its output. This second contrast includes changes to rank, preprocessing and how readily the new scores calibrate. It cannot isolate ranking alone.

## 6. Predictive evaluation and monitoring

### Primary comparison

Use natural-log binary log loss on the same resolved loans for every strategy. Let $L_F$, $L_C$ and $L_R$ denote mean losses for a common group of decisions.

$$
\Delta_{\mathrm{cal}}=L_F-L_C, \qquad
\Delta_{\mathrm{refit}}=L_C-L_R, \qquad
\Delta_{\mathrm{total}}=L_F-L_R.
$$

Positive differences favor the update. Negative differences indicate that the update hurt probability accuracy. Report both components even when their signs differ. The primary contrast is $\Delta_{\mathrm{refit}}$ within each family over the reserved period, weighted equally per loan. Show monthly trajectories and an equal-month summary to reveal concentration by period. The launch year is an implementation control and contributes no evidence about the value of later updates.

Only summarize the fraction $\Delta_{\mathrm{cal}}/\Delta_{\mathrm{total}}$ when the denominator is meaningfully positive and stable. This is the share of the observed improvement over F that C captures. It does not measure recovery relative to a hypothetical perfect model.

### Paired bounds for unresolved evaluation outcomes

Can assigning the unknown outcomes differently reverse the sign of the observed comparison? Evaluate this question after freezing predictions. Keep the resolved-only comparison above as primary. Alongside it, bound the mean difference on **all mature eligible loans in the same scoring period**. Exclude immature cohorts from both calculations. Require a prediction from both strategies for every eligible key. A missing prediction is an implementation error.

For an ordered pair $(A,B)$ among $(C,R)$, $(F,C)$ and $(F,R)$, a positive difference favors $B$. Use natural logs and the same safeguarded probabilities $0<p_{Ai},p_{Bi}<1$ as the primary metric. For one loan, compute the loss of A minus the loss of B under each possible shared label.

$$
d_i(0)=\log\frac{1-p_{Bi}}{1-p_{Ai}},\qquad
d_i(1)=\log\frac{p_{Bi}}{p_{Ai}}.
$$

Let $\mathcal O$ and $\mathcal U$ denote resolved and unresolved loans. Let $D=|\mathcal O|+|\mathcal U|$ and $S=\sum_{i\in\mathcal O}d_i(y_i)$. Report the primary difference $S/|\mathcal O|$ when defined. For $D>0$, the full-cohort endpoints are

$$
\Delta^-_{AB}=\frac{S+\sum_{i\in\mathcal U}\min\{d_i(0),d_i(1)\}}{D},
\qquad
\Delta^+_{AB}=\frac{S+\sum_{i\in\mathcal U}\max\{d_i(0),d_i(1)\}}{D}.
$$

Each loan has one outcome shared by both strategies. The endpoints are attainable when each unresolved loan can take either binary value without further joint restrictions. The minimizing assignment can vary by loan. Setting every unknown to the same class can miss both extremes. Compute each contrast directly because different contrasts can attain their extremes under different assignments. For equal-month comparisons, average the endpoints computed separately for each nonempty month with fixed equal weights. Disclose the contributing months for both summaries.

**How to read the bounds.** A strictly positive lower endpoint favors B under every admissible completion. A strictly negative upper endpoint favors A. An interval touching zero permits a tie at an endpoint. If the endpoints have opposite signs, either strategy can win. Apply prespecified numerical tolerances. Record the magnitude as well as the sign. The width has a useful check.

$$
\Delta^+_{AB}-\Delta^-_{AB}
=\frac{1}{D}\sum_{i\in\mathcal U}
\left|\operatorname{logit}(p_{Bi})-\operatorname{logit}(p_{Ai})\right|.
$$

If the strategies agree on every unresolved loan, the interval collapses to $S/D$, which can differ from the resolved mean. These are identification bounds for fixed predictions on this sample. They exclude sampling variability and any changes to fitting, calibration or future updates that different historical labels might have caused.

### Diagnostics

| Dimension | Measures and interpretation |
|---|---|
| Discrimination | Within-month ROC AUC and its mean across valid months. Flag single-class months. Pooled AUC is supplementary because annual mappings can change cross-year ordering. |
| Probability quality | Log loss, Brier score and event prevalence. Compare strategies on identical cohorts before interpreting changes across years. |
| Calibration | Observed and predicted incidence, observed/expected event ratio, diagnostic calibration intercept and slope, and reliability plots around the policy cutoff. |
| Population change | Feature and score distributions relative to launch. Use fixed reference bins and record missingness. PSI is a descriptive signal. |
| Stability | Show performance by calendar period, months since launch and selected baseline risk segments. Aggregate sparse diagnostics quarterly or annually. |

Keep contemporaneous warnings separate from retrospective diagnoses. At decision time, the team can see shifts in features and frozen-model scores. Later it can compare those signals with mature errors. Changes in case mix, prevalence or AUC alone cannot establish a change in the conditional risk relationship. Treat associations between drift signals and future errors as exploratory.

### Uncertainty and practical significance

Pair every comparison by loan and month. Preserve the same sampled months for both strategies when resampling. Inspect contiguous time blocks and year-by-year differences because adjacent cohorts share economic conditions and overlapping outcome windows. Use development data to assess feasible block lengths and report sensitivity. Three held-out years provide limited evidence about independent economic regimes. Prefer descriptive ranges to precise confidence claims where time support is inadequate.

Define any acceptable log-loss disadvantage $\epsilon$ and portfolio tolerances before opening final outcomes. To claim recalibration is sufficient, require credible evidence that its disadvantage relative to retraining stays within the margin and that the portfolio consequences are acceptable. A statistically inconclusive contrast does not establish equivalence. If a defensible margin or uncertainty estimate is unavailable, report magnitudes and leave sufficiency unresolved.

## 7. Portfolio selection and scenario economics

Apply each policy to the entire eligible monthly pool before attaching outcomes. Use a stable identifier solely to break exact score ties. Save membership for every strategy, including skipped loans.

| Policy | Rule | Purpose |
|---|---|---|
| Primary · Absolute risk limit | Select loan $i$ if $\hat p_i < \tau$. | Measure how a common individual risk limit changes volume and exposure. |
| Control · Fixed share | Select the lowest-risk $\lfloor qN_t\rfloor$ of the $N_t$ candidates in month $t$. | Isolate ordering. F and C must select the same loans with consistent tie handling. |
| Extension · Scenario value | Select when modeled incremental value is positive under explicit payoff assumptions. | Translate prediction errors into consequences under stated assumptions. |

Choose one primary $\tau$ and one $q$ using the development distribution and a stated business rationale. Freeze them across families, strategies and final months. An individual cutoff does not guarantee a realized portfolio delinquency rate. A fixed count share does not fix capital deployed.

Report the following together for every comparison.

- **Reach and exposure.** Eligible and selected counts, share selected, sum and share of entry balances, and unresolved follow-up.
- **Observed risk.** Event rate by count and by entry balance among resolved selections. For the balance-weighted rate, divide entry balances of loans with events by entry balances of resolved selected loans. This measures exposure associated with future delinquency.
- **Changed decisions.** Loans added and dropped, their balances and subsequent outcomes, and exposure near the threshold. Show both directions even if net volume barely moves.
- **Edge cases.** Report zero selection explicitly. Leave rates undefined when their denominators are zero.

### Economic extension

Let $G_i$ be the assumed net gain for an event-free loan and $L_i$ the assumed net cost for a loan with the event, both nonnegative and measured against skipping the loan. Given an estimated probability, predicted value is

$$
\widehat V_i=(1-\hat p_i)G_i-\hat p_i L_i.
$$

For $G_i+L_i>0$, positive value implies $\hat p_i<G_i/(G_i+L_i)$. If the ratio is constant, this rule reproduces an absolute risk cutoff even when balances differ. Treat it as a sensitivity analysis unless heterogeneity has an independent justification.

Evaluate a policy with **observed events** and the prespecified payoff assumptions. For selection indicator $a_i$, compute

$$
V_{\mathrm{scenario}}=\sum_i a_i\left[(1-Y_i)G_i-Y_i L_i\right].
$$

Report the total and value per unit of eligible balance on a common resolved sample, with coverage and bounds for unresolved selections. Show selected exposure alongside value. Do not evaluate policies using their own predicted probabilities as ground truth. The payoff schedule simplifies prepayment, recovery and funding. Scenario results cannot establish realized profit, default loss or a causal effect of buying a loan.

### Paired bounds for portfolio decisions

Freeze membership and common loan-level payoff assumptions before joining outcomes. For the same ordered pair as in Section 6, compare total scenario value of B minus A so positive still favors B. Each loan contributes

$$
v_i(y)=(a_{Bi}-a_{Ai})\big[(1-y)G_i-yL_i\big].
$$

Sum observed contributions and add the smaller or larger of $v_i(0),v_i(1)$ for each unresolved loan. For total value use sums directly. For value per unit of eligible balance divide both endpoints by the same positive full-pool balance. The width for total value is $\sum_{i\in\mathcal U}|a_{Bi}-a_{Ai}|(G_i+L_i)$. Only unresolved loans selected by exactly one policy contribute uncertainty. Report their counts and balances in each direction.

For a difference in selected event rates, keep the policy-specific denominators. Let $w_i$ equal one or entry UPB and let $W_j=\sum_i w_i a_{ji}$ over all eligible decisions. For the rate of A minus B, use $w_i(a_{Ai}/W_A-a_{Bi}/W_B)y_i$ in the same paired sum. A loan selected by both policies can matter when denominators differ. Leave this comparison undefined if either selected denominator is zero. Keep resolved-only rates and their denominators visible separately.

## 8. Final evaluation and reproducibility

Before viewing final outcomes, record a dated protocol covering eligibility, labels, unresolved cases, paired bounds, feature availability, reporting lag, launch dates, fitting windows, fallback rules, model settings, numerical tolerances, policy parameters, payoff scenarios, aggregation and uncertainty. Record any changes since this design and why they were necessary.

Run the locked historical procedure once for the reserved period. Annual updates may use earlier cohorts only as they mature under the agreed rule. Code must enforce information cutoffs independently of analyst access. Save predictions and decisions before joining the corresponding future outcomes for reporting. Disclose any correction after unblinding and distinguish exploratory reruns from the original evaluation.

In M5, report each primary resolved contrast alongside full-cohort endpoints, unresolved support and whether the preferred strategy can change. Separate label ambiguity from time variation and practical tolerances. A robust sign alone does not establish a material advantage.

### Checks that must pass

1. One entry per loan. All follow-up months lie in the specified calendar window. Test month 24 versus month 25, early cures, payoffs, missing months and ambiguous exits.
2. Training and calibration are disjoint and fully mature. For a fixed recipe, changing future outcomes cannot change earlier predictions, transformations or decisions. Changing other scoring loans cannot change a given frozen loan score.
3. F, C and R give identical predictions at launch. Frozen artifacts remain unchanged across updates.
4. C and R share calibration IDs, candidate IDs and scoring cutoffs. Compare all strategies on the same resolved outcomes.
5. F and C preserve within-month ordering, valid AUC and fixed-share membership. Track numerical ties separately.
6. The two log-loss improvements sum to the total. Portfolio totals reconcile to loan-level selections. A constant payoff ratio reproduces the corresponding threshold decisions.
7. Enumerate all completions on small synthetic pools. Verify both endpoints for log loss, total value and selected rates. Test no unresolved cases, no resolved cases, exact prediction ties, opposite directions of disagreement, unequal selection sizes and zero denominators. Verify the width identities. A common fixed-share selection gives F and C identical scenario value under shared payoffs.

Keep a release manifest, configuration and seed records, per-update data cutoffs, fitted model references, calibration parameters and a replay prediction ledger keyed by loan, decision month, launch, family, specification and strategy. For M2, use update, candidate and mapping identifiers instead of maintenance strategies and overlapping launch assignments. Store outcomes separately with their availability dates. Keep portfolio membership independent of later outcome availability. Public documentation and code are in English.

## 9. Milestones and completion criteria

| Stage | Deliverable | Decision to advance |
|---|---|---|
| M0 · Feasibility | Development-only audit of access, schema, linkage, loan age, outcome coverage, exits, event counts and release timing. | Identify viable windows and population. Resolve or quantify ambiguities before modeling. |
| M1 · Analytical dataset | Reproducible entries, labels, availability dates, temporal splits and resolution profiles. | Reconcile counts and pass chronology and leakage checks. |
| M2 · Predictive benchmark | Three primary procedures and a linear control across 11 fresh fits per configuration. | Verify calibration, sensitivity and coverage. Freeze one recipe per viable specification for M3. |
| M3 · Temporal robustness | Historical launches, maintenance contrasts, drift diagnostics and paired log-loss bounds. | Explain performance changes and lock the update procedure. |
| M4 · Decision analysis | Monthly policy comparison, switched-loan analysis and paired rate and scenario-value bounds. | Fix the primary policy, metrics and scenario assumptions. Sign off on the final protocol. |
| M5 · Final evaluation | Reserved replay, robustness to unknown outcomes, limitations and a concise public README. | Answer each research question with supporting evidence or an explicit limit on inference. |

**Status at v0.4.** M0 supported development with the revised calendar. M1 reconciled 978,156 eligible loans, 11,874 confirmed events, 964,739 negatives and 1,543 unresolved outcomes, plus USD 180,177,977,716.96 of entry UPB. The 129 unique scoring months contain 537,925 eligible loans, including 5,761 events and 820 unresolved outcomes. M1 tested assessment with synthetic predictions only. No model performance, calibration stability or reserved support has been established.

**Changes since v0.3.** This revision sets the three primary specifications, adds a linear control, defines the retrospective development comparison and clarifies age sensitivity and launch failure. The endpoint, information lag, cohort boundaries, maintenance contrasts, paired identification bounds and portfolio rules are unchanged.

**V1 boundaries.** Defer separate PD/LGD/EAD models, survival and competing-risk models, reject inference, pricing, macroeconomic covariates, deep learning, production serving and adaptive update triggers. Use intercept-only calibration as a diagnostic and keep extra label delays optional.

**Definition of done.** The public report should show when a model's probabilities deteriorated, what each update changed, which loans crossed the decision boundary and how outcomes varied across periods. Include one time-series comparison, one calibration diagnostic and one portfolio table. A strong frozen baseline, a harmful update or an inconclusive economic advantage are valid findings. Close the study once the evidence supports those conclusions and the limitations are clear.
