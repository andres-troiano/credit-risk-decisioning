# Credit Risk & Financial Decisioning

*Model Stability, Delayed Feedback and Adaptation under Distribution Shift*

**Research design v0.1 · 24 December 2026 · Proposed V1, pending data feasibility**

> When the risk of serious mortgage delinquency changes, how much can a lender recover by recalibrating an existing model? When does retraining improve the loans selected for a portfolio?

## 1. Research objective

A portfolio manager receives a new pool of mortgages each month. The manager can see the characteristics of today's loans immediately, but a complete assessment of their next 24 months of performance takes at least two years. By the time a model can learn from a change in risk, conditions may have changed again.

We will replay this decision month by month using Freddie Mac loan histories. Starting from the same fitted system, we will compare three ways of maintaining it over time. One team leaves the system unchanged, another updates its probability calibration, and a third refits the predictive model and calibrates it again. All three teams face the same loans and information cutoff.

**The central comparison is the incremental benefit of retraining over recalibration.** We will measure that benefit in probability accuracy and in the composition and performance of selected portfolios. A model can rank loans well while overstating their absolute risk. Whether that error matters depends on how the manager uses the predictions.

### Research questions

| Question | Experiment | Main evidence |
|---|---|---|
| RQ1. How do model families differ at launch and as they age? | Compare logistic regression, a scorecard and gradient boosting across historical launches. | Monthly discrimination, probability error and calibration over time. |
| RQ2. How much does each update recover under delayed feedback? | Compare frozen, recalibrated and retrained systems within each family and launch. | Paired changes in log loss on the same loans. |
| RQ3. When do better probabilities change decisions? | Apply a common risk limit and a fixed-share selection rule to every system. | Loans switched, volume, exposure, observed delinquency and scenario value. |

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

Use the [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), initially the annual samples of the Standard Dataset. Each full origination year contributes a random sample of 50,000 loans before filtering. Link origination records to monthly performance records by loan identifier. Use the [General User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf) and [Release Notes](https://www.freddiemac.com/fmac-resources/research/pdf/release_notes.pdf) for the downloaded release.

M0 will record the release, cutoff dates, file inventory, schema, access conditions and permitted outputs. Keep raw loan records local. Publish reproducible methods and permitted aggregates. Report results for the study sample. Equal sample sizes per origination year do not reproduce historical market volumes.

**One row represents one loan at one decision.** The provisional decision month, $t_i$, is the end of the first observed performance month. Monthly history starts around acquisition, which can follow origination. Group loans by decision month, even when their files are organized by origination year. A loan never re-enters the candidate pool.

At entry, require a positive reported balance, an active loan and evidence of less than 30 days of delinquency. Check the first payment date alongside status codes. Some historical current-status codes also cover time before the first payment is due. M0 will measure loan age, pre-first-payment entries, prior modifications, delayed entry and status ambiguity before fixing eligibility.

### Information available at selection

Start with origination credit score, loan-to-value and debt-to-income ratios, original principal, contractual rate, term, purpose, occupancy and borrower count, subject to historical coverage. Contract terms are known in this selection setting. Use entry status for eligibility and entry unpaid principal balance for exposure accounting. Reserve further performance features for a documented design change.

For every input, record its source, effective month, assumed availability and missing-value conventions. Exclude identifiers from modeling, future payments, later modifications, termination reasons and loss fields. Check changes in definitions and disclosure coverage across releases and years. A field present in a modern extract may have been backfilled. Document any residual uncertainty about historical availability.

### Target and follow-up

Estimate the probability that a loan reaches **90 or more days past due at least once in the 24 calendar months after entry**, before voluntary payoff or contractual maturity. The entry month establishes eligibility and is excluded from the outcome window.

$$
p_i = P(Y_i=1 \mid X_i,\ \text{eligible at }t_i), \qquad
Y_i = \mathbf{1}\{\text{qualifying delinquency in months }t_i+1,\ldots,t_i+24\}.
$$

For a January 2015 decision, follow-up covers February 2015 through January 2017 inclusive. A subsequent cure leaves an observed event positive. Serious delinquency is a credit-risk indicator. Default, foreclosure and monetary loss are distinct outcomes.

| Observed history | Proposed treatment |
|---|---|
| Valid numeric delinquency status of 03 or higher during follow-up | Positive from the first qualifying report. Preserve the event date. |
| Complete event-free follow-up through month 24 | Negative. |
| Verified voluntary payoff or maturity before month 24, with complete event-free history through exit | Negative for this loan-level endpoint. Retain the exit date and reason. |
| Unresolved sale, defect, foreclosure-related code, missing periods or ambiguous exit without a confirmed event | Flag as unresolved. Audit codes and chronology before assigning any outcome. |
| Cohort has yet to complete its 24-month horizon | Unavailable for supervised updating, even for known early events or payoffs. |

Measure time in calendar months, not row counts. Reconcile duplicate months, special statuses such as RA and XX, and event/exit collisions. Use a common outcome mask across strategies. Report unresolved counts and exposure by cohort and selection group. Show how selected delinquency rates change if unresolved outcomes are all negative versus all positive. If ambiguity materially changes conclusions, revise the endpoint or population before final evaluation.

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

M0 will distinguish an assumed internal reporting delay from the public release schedule. A current historical extract may contain revisions. Unless historical snapshots are available, describe this as a retrospective replay with explicit availability rules. Record the chosen lag and its justification.

### Worked example

Assume a January 2015 launch and zero extra delay for illustration. December 2014 is the last closed month. December 2012 is the last mature decision cohort. The first update uses training cohorts from January 2007 through December 2011 and calibrates on 2012.

| Scoring year | Base fit for frozen and recalibrated | Base fit for retrained | Frozen calibration | Updated calibration |
|---|---|---|---|---|
| 2015 | 2007–2011 | 2007–2011 | 2012 | 2012 |
| 2016 | 2007–2011 | 2008–2012 | 2012 | 2013 |
| 2017 | 2007–2011 | 2009–2013 | 2012 | 2014 |
| 2018 | 2007–2011 | 2010–2014 | 2012 | 2015 |
| 2019 | 2007–2011 | 2011–2015 | 2012 | 2016 |

A positive lag shifts both fitting windows backward. For example, three extra months move the January 2015 calibration window to October 2011 through September 2012.

### Historical launches and the final test

Use several launch dates so that model age and calendar year can be examined separately. These provisional periods assume sufficient history and mature outcomes.

| Launch | Scoring years | Role |
|---|---|---|
| 2007 | 2007–2011 | Early development replay, subject to available history. |
| 2010 | 2010–2014 | Development replay. |
| 2013 | 2013–2017 | Development replay. |
| 2016 | 2016–2018 | Shorter development replay. |
| 2019 | 2019–2023 | Final replay with 2019–2020 as run-in and 2021–2023 as the reserved evaluation. |

Use 2007–2018 decision cohorts for development only to the extent their outcomes are available by the pre-test cutoff. With a positive lag, trim the end of development accordingly. If a full six years of fitting data plus the maturity gap are unavailable for the first launch, move that launch forward. Never shorten its training window silently.

Do not use run-in performance to select the design. Reconstruct the 2019 launch and subsequent updates with the locked recipe, using only data eligible at each step. Treat the run-in as historical initialization. For the proposed final window, follow-up for the last decision in December 2023 ends in December 2025. Score test loans only once, including when multiple launches were examined during development. The eventual maturity of 2019–2020 cohorts can legitimately affect later annual updates.

Overlapping launches share loans and economic conditions. Report them separately. Avoid counting the same loan multiple times in a headline estimate.

## 5. Controlled comparison of maintenance strategies

### Model families

| Family | Role | Fitting constraints |
|---|---|---|
| Regularized logistic regression | Interpretable reference | Fit imputation, encoding and scaling inside each training window. |
| Weight of Evidence (WoE) scorecard | Traditional credit modeling benchmark | Learn bins, smoothing, WoE mappings and any feature screening from training labels alone. |
| LightGBM | Nonlinear challenger | Use a limited search budget. Keep any early stopping split inside the training window. |

Use the same eligible loans and underlying candidate information for all families. Fix the feature definitions, fitting procedure and hyperparameters within each family before the final replay. Any tuning inside a simulated fit must respect chronological label availability. Keep calibration data out of model selection. Use the natural event prevalence for calibration and evaluation.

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

Specify a minimum event count and a common response to unstable fits during development. If a calibration window cannot support the planned comparison, flag the update and apply the predeclared rule to both adaptive strategies. Never silently extend one strategy's window or use future outcomes.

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

## 8. Final evaluation and reproducibility

Before viewing final outcomes, record a dated protocol covering eligibility, labels, unresolved cases, feature availability, reporting lag, launch dates, fitting windows, fallback rules, model settings, numerical tolerances, policy parameters, payoff scenarios, aggregation and uncertainty. Record any changes since this proposal and why they were necessary.

Run the locked historical procedure once for the reserved period. Annual updates may use earlier cohorts only as they mature under the agreed rule. Code must enforce information cutoffs independently of analyst access. Save predictions and decisions before joining the corresponding future outcomes for reporting. Disclose any correction after unblinding and distinguish exploratory reruns from the original evaluation.

### Checks that must pass

1. One entry per loan. All follow-up months lie in the specified calendar window. Test month 24 versus month 25, early cures, payoffs, missing months and ambiguous exits.
2. Training and calibration are disjoint and fully mature. Changing future outcomes cannot change earlier predictions, transformations or decisions.
3. F, C and R give identical predictions at launch. Frozen artifacts remain unchanged across updates.
4. C and R share calibration IDs, candidate IDs and scoring cutoffs. Compare all strategies on the same resolved outcomes.
5. F and C preserve within-month ordering, valid AUC and fixed-share membership. Track numerical ties separately.
6. The two log-loss improvements sum to the total. Portfolio totals reconcile to loan-level selections. A constant payoff ratio reproduces the corresponding threshold decisions.

Keep a release manifest, configuration and seed records, per-update data cutoffs, fitted model references, calibration parameters and a prediction ledger keyed by loan, decision month, launch, family and strategy. Store outcomes separately with their availability dates. Keep portfolio membership independent of later outcome availability. Public documentation and code are in English.

## 9. Milestones and completion criteria

| Stage | Deliverable | Decision to advance |
|---|---|---|
| M0 · Feasibility | Development-only audit of access, schema, linkage, loan age, outcome coverage, exits, event counts and release timing. | Identify viable windows and population. Resolve or quantify ambiguities before modeling. |
| M1 · Analytical dataset | Reproducible entries, labels, availability dates, cohort accounting and temporal splits. | Reconcile counts and pass chronology and leakage checks. |
| M2 · Predictive benchmark | Three model families with common launch calibration and temporal development comparisons. | Establish reproducible settings and viable calibration windows. |
| M3 · Temporal robustness | Historical launches, maintenance contrasts, drift diagnostics and uncertainty assessment. | Explain performance changes and lock the update procedure. |
| M4 · Decision analysis | Monthly policy comparison, switched-loan analysis and economic sensitivity on development data. | Fix the primary policy, metrics and scenario assumptions. Sign off on the final protocol. |
| M5 · Final evaluation | Reserved-period replay, paired results, limitations and a concise public README. | Answer each research question with supporting evidence or an explicit limit on inference. |

**M0 decisions still open.** Confirm the first usable decision month, treatment of pre-first-payment and seasoned loans, reliable feature set, reporting lag, exit-code mapping, minimum event support and final cohort boundaries. Check reserved-period file coverage from metadata without exploring its targets. If annual samples are too sparse, consider a larger development extract or fewer launches before adding complexity.

**V1 boundaries.** Defer separate PD/LGD/EAD models, survival and competing-risk models, reject inference, pricing, macroeconomic covariates, deep learning, production serving and adaptive update triggers. Consider intercept-only calibration or extra label delays only after the core comparison is sound.

**Definition of done.** The public report should show when a model's probabilities deteriorated, what each update changed, which loans crossed the decision boundary and how outcomes varied across periods. Include one time-series comparison, one calibration diagnostic and one portfolio table. A strong frozen baseline, a harmful update or an inconclusive economic advantage are valid findings. Close the study once the evidence supports those conclusions and the limitations are clear.
