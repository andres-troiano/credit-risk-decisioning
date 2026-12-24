# M0 feasibility report

**Decision: Proceed with revisions**

The annual Freddie Mac samples can support development of the recalibration-versus-retraining study after documented design changes. Access checks passed, cohort totals reconciled, and every proposed development calibration window from 2008 through 2018 contains both resolved classes. The original 2007 launch cannot be fitted from the available history. Reserved 2019–2023 support remains unverified.

This report uses permitted aggregates only. Raw records, keys and row-level derivatives stay local.

## Supporting evidence

The audit used the pinned development extract `20261224T165250Z_full`, index `m0.1-entry-v2`, and matching M0.2 evidence. The pointer and file hashes were confirmed before the run and again before outputs were accepted. Sample archives were not reopened. Reserved 2019–2026 records were not inspected.

| Check | Result |
|---|---|
| Indexed development loans | 979,520 |
| Reported entry balances | USD 180,262,036,540.53 |
| Full-index provisional outcomes | 11,922 positive, 965,218 negative, 2,380 unresolved |
| Loans with no follow-up | 833, all inactive at entry |
| Same-month event/exit collisions on the full index | 525 |
| Monthly identity | indexed = eligible + excluded + pending; eligible = E + N + U |
| Entry-balance identity | Reconciled independently at source precision |

The [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), [General User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf) and [Release Notes](https://www.freddiemac.com/fmac-resources/research/pdf/release_notes.pdf) remain the official source references. Local schema files labeled July 2026 are compatible with the opened development files. The exact downloaded release remains unverified.

## Eligibility

The first observed report is the single decision month. A loan is eligible only with a consistent key and month, active status, positive entry UPB, delinquency status `00`, and no current or prior modification. Otherwise valid entries before or during the first scheduled payment month are admitted. Follow-up never advances entry or removes a loan. `needs_review` from the earlier audit is not an exclusion rule.

| Waterfall step | Removed | Remaining |
|---|---:|---:|
| Indexed | — | 979,520 |
| Inconsistent key or month | 0 | 979,520 |
| Inactive at entry | 833 | 978,687 |
| Nonpositive entry UPB | 7 | 978,680 |
| Status other than `00` | 520 | 978,160 |
| Modified at entry | 4 | 978,156 |
| Pending indeterminate | 0 | 978,156 |
| Eligible | — | 978,156 |

Observed counts match the working expectation of 1,360 basic failures and four further modified loans. One of the five modified entries was already ineligible on a basic check. Eligible entry balances sum to USD 180,177,977,716.96. No entry balance is missing. Changing outcome states leaves eligibility unchanged.

Overlapping flags on the full index include 834,529 pre-first-payment entries, 95,465 same-month first payments, 28,415 delayed entries and 5 current modifications. Those timing flags do not exclude an otherwise valid loan.

## Labels and uncertainty

The original endpoint is at least one report of 90 or more days past due in calendar months 1–24. A confirmed event before exit stays positive after a later cure or payoff. A negative requires complete event-free evidence through month 24, or a verified payoff or maturity with complete event-free history through exit. Ambiguous cases stay unresolved. Same-month event/exit collisions without an earlier confirmed positive stay unresolved. Masked dates were not recovered, and within-month ordering was not inferred.

On the eligible population:

| Quantity | Count | Entry UPB |
|---|---:|---:|
| Eligible D | 978,156 | 180,177,977,716.96 |
| Events E | 11,874 | 2,220,703,225.06 |
| Negatives N | 964,739 | 177,686,556,606.67 |
| Unresolved U | 1,543 | 270,717,885.23 |
| Verified code `01` exits among negatives, months 1–24 inclusive | 249,844 | 48,949,249,306.68 |

The 249,844 figure is the M0.3 inclusive total of verified code `01` exits among negatives. It covers months 1–24, including a verified exit at month 24. A month-24 exit alone cannot establish a negative. The negative still requires complete valid event-free evidence.

### M1.2 reconciliation note · 24 December 2026

The accepted M1.2 development build splits that inclusive total into the two mutually exclusive definitions below. The first two rows partition the third. All three rows are subsets of the 964,739 negatives.

| Verified code `01` exits among negatives | Loans | Entry UPB in USD |
|---|---:|---:|
| Months 1–23, M1.2 early payoff or maturity | 237,336 | 46,615,111,480.55 |
| Month 24, complete event-free horizon | 12,508 | 2,334,137,826.13 |
| Months 1–24, M0.3 comparison total | 249,844 | 48,949,249,306.68 |

Resolved incidence E/(E+N) is 1.215835% by count and 1.234360% by entry UPB. Identification bounds [E/D, (E+U)/D] are [1.213917%, 1.371663%] by count and [1.232505%, 1.382756%] by entry UPB. These bounds measure label ambiguity. They are not sampling intervals.

Eligible unresolved cases comprise 523 same-month collisions, 987 other exits and 33 loans with missing months. Of the 525 full-index collisions, 523 remain in the eligible set. Treating those 523 collisions as positive, while leaving other unresolved loans unresolved, raises resolved incidence to 1.268708% and the lower bound to 1.267385%. The upper bound is unchanged. Window-level collision sensitivity was not stored in the generated aggregates.

Events concentrate in 2007–2008: 4,602 of 11,874 eligible events, or 38.8%. Resolved incidence is 4.52% in 2007 and 0.36% in 2003. These identification bounds describe label ambiguity. They do not measure sampling error, calibration stability or the size of any remaining bias.

## Loan age

No primary age cap is applied. Reported entry age is retained as a candidate predictor known at selection. Age is distinct from the entry-to-first-payment gap. On 979,515 unmodified loans with a usable age and first-payment date, reported age matched contractual month arithmetic. No exception was observed. Missing or invalid age did not occur.

After eligibility, 833,876 loans (85.25%) have age 0, 95,014 have age 1, 32,972 have ages 2–6, 5,519 have ages 7–12 and 10,775 have age 13 or more. Age 13+ is more concentrated in 2000, 2008 and 2015. The age ≤ 6 months sensitivity keeps 961,862 eligible loans on the same calendar periods. Resolved incidence is 1.207557%, close to the primary 1.215835%. The weakest 2016 calibration window keeps 209 of 210 events under that sensitivity. Age was not used to choose a cap from observed risk.

## Calendar feasibility

Supervised labels use a 24-month horizon and three additional months. At each January update, T is the previous December and m = T − 27 months. Training covers m−71 through m−12. Calibration covers m−11 through m. The windows are disjoint. An early event or payoff does not accelerate maturity.

January 2008 uses October 1999–September 2004 for training and October 2004–September 2005 for calibration. The 2008 fit has every required calendar month from October 1999. That coverage statement is not a claim that every historical opportunity is represented. The annual samples contribute about 50,000 loans per origination year, January 1999 contains one indexed loan, and early-1999 months remain thin relative to later pools. Calendar months can be present while the sampled population is incomplete.

Development decisions end in September 2018. A September 2018 decision has follow-up through September 2020 and becomes mature at the December 2020 pre-test cutoff under the 3-month lag. October–December 2018 decisions are outside this development audit. They are protected for fitting in the locked replay: they first enter calibration in January 2022 and training in January 2023. The 2019–2020 run-in and 2021–2023 evaluation remain untouched. January 2021 has September 2018 as the latest mature cohort. December 2023 decisions require observation through December 2025 and mature in March 2026 under the assumed lag. Empirical support for those reserved updates is unverified.

The 2007 launch is not supported. Its January 2007 training window would start in October 1998. The annual samples begin in 1999. A larger extract of later loans cannot recover that missing history.

| Launch | Scoring period | Support |
|---|---|---|
| 2007 | 2007–2011 | Unsupported. October 1998 training history is unavailable. |
| 2008 | 2008–2012 | Supported replacement. Required months from October 1999 are present. |
| 2010 | 2010–2014 | Supported for development. |
| 2013 | 2013–2017 | Supported for development. |
| 2016 | January 2016–September 2018 | Supported, cut at the approved development boundary. |
| 2019 | 2019–2020 run-in, 2021–2023 evaluation | Calendar and metadata only. Empirical support unverified. |

Each of the 11 development updates from January 2008 through January 2018 has 60/60 training months and 12/12 calibration months, with no absent months, no zero-event months and complete entry UPB. Training and calibration both contain events and non-events. No development scoring month from January 2008 through September 2018 is missing or single-class. Overlapping launches share months. Those months are counted once. Unique development scoring months run from January 2008 through September 2018. Year-by-age counts, exposure and shares were produced before and after eligibility, with events, unresolved counts and resolved rates after eligibility.

### Calibration windows

| Update | Calibration months | Eligible | Events | Non-events | Unresolved | Unresolved share |
|---|---|---:|---:|---:|---:|---:|
| 2008 | 2004-10 to 2005-09 | 50,018 | 427 | 49,526 | 65 | 0.13% |
| 2009 | 2005-10 to 2006-09 | 48,124 | 723 | 47,352 | 49 | 0.10% |
| 2010 | 2006-10 to 2007-09 | 49,472 | 1,683 | 47,727 | 62 | 0.13% |
| 2011 | 2007-10 to 2008-09 | 53,412 | 2,798 | 50,530 | 84 | 0.16% |
| 2012 | 2008-10 to 2009-09 | 51,164 | 720 | 50,365 | 79 | 0.15% |
| 2013 | 2009-10 to 2010-09 | 48,649 | 367 | 48,206 | 76 | 0.16% |
| 2014 | 2010-10 to 2011-09 | 49,279 | 336 | 48,859 | 84 | 0.17% |
| 2015 | 2011-10 to 2012-09 | 49,267 | 266 | 48,890 | 111 | 0.23% |
| 2016 | 2012-10 to 2013-09 | 50,438 | 210 | 50,163 | 65 | 0.13% |
| 2017 | 2013-10 to 2014-09 | 48,669 | 272 | 48,321 | 76 | 0.16% |
| 2018 | 2014-10 to 2015-09 | 50,875 | 210 | 50,614 | 51 | 0.10% |

The observed calibration minimum is a tie: January 2016 and January 2018 each have 210 resolved events. Both classes are observed in every development calibration window. Calibration stability remains an M2 question. Remaining label or sampling error is still unquantified here.

January 2015 is a short example. Its calibration window, October 2011–September 2012, has 49,267 eligible loans, 266 events, 48,890 negatives and 111 unresolved cases. Resolved incidence is 0.541134%. Identification bounds are [0.539915%, 0.765218%]. The window contains both classes, so a calibration fit can be attempted. Absolute risk in that window remains uncertain within those bounds. Collision sensitivity is kept separate: on the full eligible population, treating eligible collisions as positive raises resolved incidence from 1.215835% to 1.268708%. Window-level collision counts for January 2015 are not in the generated aggregates.

A single-class calibration window cannot support the proposed two-parameter calibration. Observed class counts alone do not establish calibration stability. Numerical failure criteria remain open for M2. In M2, compare calibration approaches on subsequent development decisions, without using those later outcomes to fit the update. Windows are not silently extended.

Proposal for M2 review: if either post-launch calibration fails within a family and launch, skip both adaptive updates for that step. Recalibration retains the original base score and its last accepted mapping. Retraining retains its previous complete fitted pipeline, including preprocessing and the matching calibration. An old mapping is never applied to a newly refitted score. A failed launch is flagged separately, because no previous pipeline exists. A larger development sample is not recommended: the specific limitation of the 2007 launch is missing calendar history.

## Annual eligible support

| Decision year | Eligible | Events | Negatives | Unresolved | Resolved incidence | Identification bounds |
|---|---:|---:|---:|---:|---:|---|
| 1999 | 39,542 | 298 | 39,176 | 68 | 0.754927% | [0.753629%, 0.925598%] |
| 2000 | 49,914 | 662 | 49,070 | 182 | 1.331135% | [1.326281%, 1.690908%] |
| 2001 | 52,399 | 574 | 51,709 | 116 | 1.097871% | [1.095441%, 1.316819%] |
| 2002 | 51,056 | 432 | 50,545 | 79 | 0.847441% | [0.846130%, 1.000862%] |
| 2003 | 50,115 | 178 | 49,896 | 41 | 0.355474% | [0.355183%, 0.436995%] |
| 2004 | 48,885 | 357 | 48,467 | 61 | 0.731198% | [0.730285%, 0.855068%] |
| 2005 | 50,225 | 465 | 49,707 | 53 | 0.926812% | [0.925834%, 1.031359%] |
| 2006 | 47,856 | 877 | 46,921 | 58 | 1.834805% | [1.832581%, 1.953778%] |
| 2007 | 50,239 | 2,270 | 47,904 | 65 | 4.524256% | [4.518402%, 4.647784%] |
| 2008 | 51,913 | 2,332 | 49,498 | 83 | 4.499325% | [4.492131%, 4.652014%] |
| 2009 | 51,491 | 398 | 51,000 | 93 | 0.774349% | [0.772951%, 0.953565%] |
| 2010 | 50,085 | 362 | 49,662 | 61 | 0.723653% | [0.722771%, 0.844564%] |
| 2011 | 49,141 | 313 | 48,735 | 93 | 0.638150% | [0.636943%, 0.826194%] |
| 2012 | 48,959 | 267 | 48,590 | 102 | 0.546493% | [0.545354%, 0.753692%] |
| 2013 | 48,835 | 224 | 48,549 | 62 | 0.459270% | [0.458687%, 0.585646%] |
| 2014 | 49,647 | 254 | 49,317 | 76 | 0.512396% | [0.511612%, 0.664693%] |
| 2015 | 50,903 | 221 | 50,636 | 46 | 0.434552% | [0.434159%, 0.524527%] |
| 2016 | 49,139 | 335 | 48,747 | 57 | 0.682531% | [0.681740%, 0.797737%] |
| 2017 | 51,223 | 396 | 50,739 | 88 | 0.774421% | [0.773090%, 0.944888%] |
| 2018 | 36,589 | 659 | 35,871 | 59 | 1.803997% | [1.801088%, 1.962338%] |

2018 contains January–September decisions only. Follow-up for those development decisions runs through September 2020.

## Design changes from the original proposal

- Adopt a 3-month internal label lag. This is a retrospective operational scenario. The public release schedule cannot establish historical internal availability.
- Replace the 2007 launch with 2008 because October 1998 training history is unavailable.
- Cut the 2016 launch at September 2018, the latest development decision that is mature under the lag and the December 2020 pre-test cutoff.
- Admit otherwise valid pre-first-payment and same-month entries. Historical status `00` can precede the first payment.
- Exclude documented modifications at entry.
- Keep seasoned loans. Use entry age as a predictor rather than an eligibility cap.
- Keep unresolved outcomes unresolved in the primary result.

## M1 contract

M1 should build one analytical row per eligible loan at the first observed month, with labels stored separately from predictors.

- Population: the 978,156 eligible loans defined above. No re-entry. No outcome-based filtering.
- Target: 90+ DPD in months 1–24, with the unresolved policy above. Keep provisional M0.2 states for reconciliation.
- Availability: a cohort is usable for supervised fitting only at t+27.
- Predictors: Classic FICO, original LTV, original DTI, original principal, contractual rate, original term, purpose, occupancy, harmonized borrower count, and entry loan age.
- Harmonize borrower count to one, multiple or missing. Keep DTI missingness explicit. On the eligible set, Classic FICO is missing for 2,001 loans, DTI for 95,265, LTV for 43, purpose for 3 and borrower count for 193. VantageScore 4.0 is missing for every eligible loan and is excluded.
- Original LTV disclosed range changed for 2018Q2 originations. DTI missingness peaks in source vintages 2010–2013. HARP is not treated as the explanation without a released indicator.
- Reserve entry UPB for exposure and entry status for eligibility.
- Supported development launches: 2008, 2010, 2013 and 2016. Keep 2019–2023 reserved.
- Sample: continue with the annual samples. Do not download a larger extract for this feasibility result.

## Unresolved risks

- Reserved-period outcome support is unverified.
- Calibration stability is unverified. Both classes in a window do not establish a usable or stable fit. M2 must compare calibration approaches on later development decisions and lock numerical failure criteria.
- The generated unresolved-reason table covers eligible loans by year and exit code. A full cross-tabulation by eligibility, year and exit code is not in the generated aggregates.
- This is a retrospective extract. Filtering by reporting month does not prove that every field was available at the historical decision date.
- The exact downloaded release remains unverified.
- Eighteen follow-up exit dates were masked in the earlier extract and cannot be identified from a blank field alone.
- DTI missingness in 2010–2013 remains unexplained from released fields.
- Early 1999 months are incomplete relative to later monthly pools.

## Reproduction

Public tests use synthetic records only and need no private reports:

```bash
uv sync --group dev
uv run pytest
```

The historical feasibility result remains tied to run `20261224T165250Z_full`, index `m0.1-entry-v2`, and the published development totals. Place authorized sample archives in `data/raw/freddie_mac/sample`, then rebuild M0.1 with the public commands:

```bash
uv run credit-risk m01 inventory --root .
uv run credit-risk m01 schema-check --root .
uv run credit-risk m01 coverage-scan --root .
uv run credit-risk m01 freeze-config --root . --coverage-end 2026-06 --coverage-basis development_archive_period_scan_lower_bound_reserved_archives_not_opened
uv run credit-risk m01 boundary-checks --root .
uv run credit-risk m01 build --root . --label full
```

The historical coverage scan reported `max_period` `202606`. Freeze the scanned development coverage end from `artifacts/m0_1/development_coverage_scan.json`. A successful full build writes the accepted pointer to `data/interim/m0/CURRENT.json`. Read the accepted identifier from that pointer:

```bash
uv run python -c "import json; print(json.load(open('data/interim/m0/CURRENT.json'))['run_id'])"
```

M0.2 and M0.3 keep the historical identifier as the default. If `CURRENT.json` still records `20261224T165250Z_full`, run:

```bash
uv run credit-risk m02 preflight --root .
uv run credit-risk m02 population --root .
uv run credit-risk m02 follow-up --root .
uv run credit-risk m02 integrate --root .
uv run credit-risk m03 preflight --root .
uv run credit-risk m03 audit --root .
```

A rebuilt extract receives a new timestamp. After that accepted full run is present, pass the independently expected identifier from `CURRENT.json` on every later command:

```bash
uv run credit-risk m02 preflight --root . --expected-run-id <accepted-run-id>
uv run credit-risk m02 population --root . --expected-run-id <accepted-run-id>
uv run credit-risk m02 follow-up --root . --expected-run-id <accepted-run-id>
uv run credit-risk m02 integrate --root . --expected-run-id <accepted-run-id>
uv run credit-risk m03 preflight --root . --expected-run-id <accepted-run-id>
uv run credit-risk m03 audit --root . --expected-run-id <accepted-run-id>
```

The expected identifier must match the accepted pointer. Each command reads `CURRENT.json` and the accepted views at `data/interim/m0/accepted`. The same schema, field restrictions, index version, full-run status, original input-integrity checks, development boundaries, monthly offsets and published reference totals remain required. The December 2020 information cutoff, September 2018 decision cutoff, September 2020 follow-up limit, 24-month horizon and three-month allowance are unchanged. A mismatched pointer, stale M0.2 evidence, wrong index, changed file content, incorrect totals, expanded cutoff, partial run or pointer change during execution fails. A different release or changed totals are outside this reproduction path.

This documentation update did not rebuild the historical extract and did not rerun the real-data M0.2 or M0.3 audits.

## Test results

The original M0.3 audit recorded `uv run pytest`: 63 passed, 0 failed, 0 skipped.

The current public regression suite, including the synthetic reproduction checks, records `uv run pytest`: 83 passed, 0 failed, 0 skipped.

The M0.3 synthetic suite covers month boundaries, no re-entry, entry independence from future outcomes, disjoint windows and maturity, 2007 versus 2008, eligibility exclusions, age sensitivity, unresolved bounds, collisions, zero denominators, exact balances and overlapping launch accounting.

The real-data audit completed in 32.5 seconds. Pointer recheck after the run: `20261224T165250Z_full` / `m0.1-entry-v2`.
