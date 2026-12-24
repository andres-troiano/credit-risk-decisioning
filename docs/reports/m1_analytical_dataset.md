# M1 analytical dataset

**Decision: Ready with limitations**

M2 can use the accepted development dataset through the M1.3 temporal-access interface. Eligibility, labels, chronology and isolation checks passed. Follow-up ambiguity is uncommon overall and is not uniform across years or some entry profiles. Those associations do not identify the event rate of unresolved loans, a missingness mechanism, calibration stability or a model ranking.

This report uses permitted aggregates only. Raw records, keys and row-level derivatives stay local.

## Access rules

One analytical row is one eligible loan at its first observed performance month. Predictors, exposure and outcomes stay separate. A January update may use only cohorts whose 24-month horizon and 3-month reporting allowance have elapsed by the previous December. Training covers 60 months. Calibration covers the next 12 mature months. Scoring returns every eligible loan in the requested month and does not consult outcomes.

| Operation | What the caller receives |
|---|---|
| Training | Resolved loans and the ten approved predictors for the canonical 60 months. |
| Primary calibration | Resolved loans for the next 12 mature months. Recalibration and retraining share these keys. |
| Calibration sensitivity | The same mature calibration months, including unresolved loans. Labels and collision flags stay outside the predictor matrix. |
| Monthly scoring | Every eligible key, the ten predictors and separate exposure. No outcome, resolution or future-exit field. |
| Later assessment | Saved predictions joined only after complete key coverage is verified. Mature unresolved rows keep a null label. |

Development launches start in January 2008, 2010, 2013 and 2016. Scoring runs through September 2018. Each historical update keeps its own earlier cutoff. December 2020 is only the outer retrospective assessment cutoff. October–December 2018 and all later records remain sealed.

The ten predictors are Classic FICO, original LTV, original DTI, original principal, contractual rate, original term, purpose, occupancy, harmonized borrower count and entry age. Entry UPB is reserved for exposure. Missing DTI is retained.

## Input identity

| Item | Value |
|---|---|
| Run | `20261224T165250Z_full` |
| Index | `m0.1-entry-v2` |
| Entries | `m1.1-entries-v1.1` |
| Outcomes | `m1.2-outcomes-v1` |
| Access | `m1.3-temporal-access-v1` |
| Calendar | `m1.3-calendar-v1` |
| Reconciliation | `m1.4-reconciliation-v1` |

The pointer, manifests, file hashes and versions were checked before the run and again before the outputs were accepted. Sample archives were not opened. Follow-up histories were not reread. Earlier M0 and M1 artifacts were left unchanged.

## Population and labels

| Population | Loans | Reported entry UPB in USD |
|---|---:|---:|
| Indexed | 979,520 | 180,262,036,540.53 |
| Eligible | 978,156 | 180,177,977,716.96 |
| Events | 11,874 | 2,220,703,225.06 |
| Negatives | 964,739 | 177,686,556,606.67 |
| Unresolved | 1,543 | 270,717,885.23 |

Indexed loans equal eligible plus 1,364 excluded plus zero pending. Eligible loans equal events plus negatives plus unresolved outcomes, by count and by exact entry balance. All 237 decision months reconciled. Candidate, feature and outcome keys are one-to-one. Horizon end is entry plus 24 months. Supervised availability is entry plus 27 months. Every mature unresolved loan has a null label.

Unresolved eligible outcomes comprise 523 same-month collisions without an earlier confirmed event, 987 other exits and 33 missing-month cases. Verified code `01` negatives split into 237,336 months 1–23 exits and 12,508 month-24 exits. Those rows partition the inclusive total of 249,844.

Resolved incidence is 1.215835%. Identification bounds are [1.213917%, 1.371663%]. Treating the 523 collisions as positive, while leaving other unresolved loans unresolved, raises resolved incidence to 1.268708% and the lower bound to 1.267385%. The upper bound is unchanged. These figures describe label ambiguity. They are not sampling intervals.

## Replay validation

All 11 January updates from 2008 through 2018 were requested through the M1.3 interface and compared with an independent date-range calculation on the accepted tables. Training and primary calibration returned the resolved loans only. The sensitivity path returned every mature calibration candidate. Primary calibration keys equalled the resolved sensitivity subset. Training and calibration keys were disjoint. Each window matched the M0.3 monthly reference.

For updates 2013–2018, the training cohort equalled the union of the five preceding annual calibration cohorts. January 2018 training contains 246,302 eligible loans: 1,451 events, 244,439 negatives and 412 unresolved cases, hence 245,890 resolved loans. The 2008 and 2018 primary calibrations contain 49,953 and 50,824 resolved loans.

All 213 launch-month scoring requests returned the complete monthly candidate set. The 84 shared months returned the same keys, predictors and balances under both launches. Counting each loan once across the 129 scoring months from January 2008 through September 2018 gives 537,925 eligible loans, 5,761 events, 531,344 negatives and 820 unresolved outcomes. That scoring total is not a pooled maintenance-effect estimate. The entry profile uses all 978,156 development candidates.

Assessment coverage was exercised with synthetic predictions only. No predictions were generated on real loans.

### Calibration windows

| Update | Months | Eligible | Events | Unresolved | Resolved | Collisions | Resolved incidence | Bounds |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 2008 | 2004-10 to 2005-09 | 50,018 | 427 | 65 | 49,953 | 41 | 0.854804% | [0.853693%, 0.983646%] |
| 2009 | 2005-10 to 2006-09 | 48,124 | 723 | 49 | 48,075 | 29 | 1.503900% | [1.502369%, 1.604189%] |
| 2010 | 2006-10 to 2007-09 | 49,472 | 1,683 | 62 | 49,410 | 26 | 3.406193% | [3.401924%, 3.527248%] |
| 2011 | 2007-10 to 2008-09 | 53,412 | 2,798 | 84 | 53,328 | 23 | 5.246775% | [5.238523%, 5.395791%] |
| 2012 | 2008-10 to 2009-09 | 51,164 | 720 | 79 | 51,085 | 13 | 1.409416% | [1.407239%, 1.561645%] |
| 2013 | 2009-10 to 2010-09 | 48,649 | 367 | 76 | 48,573 | 5 | 0.755564% | [0.754383%, 0.910605%] |
| 2014 | 2010-10 to 2011-09 | 49,279 | 336 | 84 | 49,195 | 8 | 0.682996% | [0.681832%, 0.852290%] |
| 2015 | 2011-10 to 2012-09 | 49,267 | 266 | 111 | 49,156 | 5 | 0.541134% | [0.539915%, 0.765218%] |
| 2016 | 2012-10 to 2013-09 | 50,438 | 210 | 65 | 50,373 | 5 | 0.416890% | [0.416353%, 0.545224%] |
| 2017 | 2013-10 to 2014-09 | 48,669 | 272 | 76 | 48,593 | 5 | 0.559751% | [0.558877%, 0.715034%] |
| 2018 | 2014-10 to 2015-09 | 50,875 | 210 | 51 | 50,824 | 9 | 0.413191% | [0.412776%, 0.513022%] |

Every development calibration window contains both resolved classes and no zero-event month. January 2016 and January 2018 remain the lowest event counts, at 210 each. Class support does not establish calibration stability.

January 2015 is the unresolved-heavy calibration example: 111 unresolved loans, of which 5 are collisions. Treating those collisions as positive raises resolved incidence from 0.541134% to 0.551250%. The upper bound stays 0.765218%.

## Resolution profiles

Unresolved outcomes are 0.158% of eligible loans. Year 2000 has the highest unresolved share, 0.365%, and 27 of the 33 missing-month cases. Collisions are concentrated in 1999–2006. From 2009 onward, other exits are the main unresolved reason. Early 1999 months remain incomplete, and 2018 covers January–September only.

Lower Classic FICO bands have higher unresolved rates. Below 620, 156 of 23,662 loans are unresolved (0.659%). At 780 or above, 229 of 261,484 are unresolved (0.088%). The 740–779 band holds the largest unresolved count because it is large, not because its rate is high. The FICO gradient is visible in most years, including after 2008. Some low-FICO year cells are small.

Missing DTI is 95,265 eligible loans and 203 unresolved cases. DTI missingness concentrates in 2010–2013. Within those years, missing DTI often has higher resolved incidence than observed DTI. That pattern is consistent with changing disclosure. It is not evidence of HARP membership, and it does not identify the unknown event rate.

Most eligible loans enter at age 0, so that group holds most unresolved counts. Ages 7–12 have a higher unresolved rate on 5,519 loans. Age 13+ rates are unstable within years because several year cells are small.

Investment occupancy has a higher unresolved rate than primary occupancy. Purpose rates are close. Sparse cells, including missing LTV and missing purpose, stay in the local tables and are omitted from this summary.

These profiles describe observed associations. They do not support reclassification, weighting or a claim about unresolved-loan risk.

## Limitations

- The extract is retrospective. Filtering by reporting month does not prove that every field was available on the historical decision date.
- The exact downloaded Freddie Mac release remains unverified.
- Reserved 2019–2023 support remains unverified.
- Calibration stability and numerical failure rules remain M2 questions.
- Window-level collision sensitivity is now available for M2. The primary labels are unchanged.
- A full unresolved-reason cross-tab by eligibility, year and exit code is stored locally. Excluded loans keep provisional M0.2 states only. They receive no M1 label and do not enter eligible incidence.
- The full development replay audit took 271 seconds in one validated reader session. M2 should keep pinning and identity checks, and should avoid rehashing the accepted follow-up view after every small request unless that cost is acceptable.

## Reproduction

Public tests use synthetic records only:

```bash
uv sync --group dev
uv run pytest
```

Restricted development path, with the accepted pointer and current M1 artifacts in place:

```bash
uv run credit-risk m13 preflight --root . --expected-run-id 20261224T165250Z_full
uv run credit-risk m14 preflight --root . --expected-run-id 20261224T165250Z_full
uv run credit-risk m14 reconcile --root . --expected-run-id 20261224T165250Z_full
```

A later accepted full run requires the same dataset versions and an explicit `--expected-run-id` matching `CURRENT.json`.
