# Portfolio tables · Held-out temporal evaluation

*January 2021–December 2023 · 27 December 2026*

[M5 report and methodological note](m5_final_evaluation_report.md#methodological-note-on-execution)

## Base value of changing the system

F freezes, C recalibrates and R retrains. For a move A → B, additions are loans selected only by B. Drops are loans selected only by A. Counts include all eligible selections, irrespective of resolution. A positive value difference favors B. Each bound uses one shared label per unresolved loan in the pair. Intervals are separate for each comparison.

Resolved basis points divide the resolved difference by USD 44,743,409,909.60 of resolved eligible entry principal and multiply by 10,000. The bounds use the common full USD 44,891,259,909.60. Each figure uses the entire eligible pool for its denominator, including skipped loans. All amounts are hypothetical.

### Absolute risk limit

| Recipe | A → B | Added / dropped | Resolved USD | Full USD bounds | Resolved bp | Full bp bounds |
|---|---|---:|---:|---:|---:|---:|
| RCS-01 | C→R | 694 / 3,525 | 168,332.15 | [133,809.99, 469,009.99] | 0.037622 | [0.029808, 0.104477] |
| RCS-01 | F→C | 0 / 39,153 | −896,499.94 | [−927,408.49, 2,396,091.51] | −0.200365 | [−0.206590, 0.533755] |
| RCS-01 | F→R | 0 / 41,984 | −728,167.79 | [−761,598.50, 2,833,101.50] | −0.162743 | [−0.169654, 0.631103] |
| WOE-01 | C→R | 484 / 6,524 | 1,137,834.63 | [1,104,605.13, 1,480,205.13] | 0.254302 | [0.246062, 0.329731] |
| WOE-01 | F→C | 0 / 55,617 | −3,292,740.85 | [−3,342,171.28, 1,972,928.72] | −0.735916 | [−0.744504, 0.439491] |
| WOE-01 | F→R | 11 / 61,668 | −2,154,906.22 | [−2,207,266.15, 3,422,833.85] | −0.481614 | [−0.491692, 0.762472] |
| LGB-04 | C→R | 2,018 / 2,830 | 253,121.44 | [114,909.35, 392,609.35] | 0.056572 | [0.025597, 0.087458] |
| LGB-04 | F→C | 0 / 69,314 | −2,930,298.39 | [−2,993,969.91, 3,852,430.09] | −0.654912 | [−0.666938, 0.858169] |
| LGB-04 | F→R | 24 / 70,150 | −2,677,176.95 | [−2,740,860.56, 4,106,839.44] | −0.598340 | [−0.610555, 0.914842] |

### Fixed monthly quota

F → C has zero switches and exactly zero difference in all three recipes. F → R equals C → R for each loan, so each row covers both comparisons.

| Recipe | A → B | Added / dropped | Resolved USD | Full USD bounds | Resolved bp | Full bp bounds |
|---|---|---:|---:|---:|---:|---:|
| RCS-01 | C → R or F → R | 5,484 / 5,484 | 1,569,846.56 | [1,202,841.87, 3,098,141.87] | 0.350855 | [0.267946, 0.690144] |
| WOE-01 | C → R or F → R | 6,199 / 6,199 | 2,833,361.92 | [1,887,494.32, 3,712,494.32] | 0.633247 | [0.420459, 0.826997] |
| LGB-04 | C → R or F → R | 7,844 / 7,844 | 1,975,469.97 | [1,257,818.32, 3,468,918.32] | 0.441511 | [0.280192, 0.772738] |

## How much exposure was selected?

All eligible loans are included. Each cell gives the number selected and their entry UPB in USD millions. Every monthly quota is floored separately.

| Recipe | Policy | F | C | R |
|---|---|---:|---:|---:|
| RCS-01 | Limit | 85,708 / 25,754.03 | 46,555 / 13,608.54 | 43,724 / 12,837.58 |
| RCS-01 | Quota | 120,274 / 37,125.89 | 120,274 / 37,125.89 | 120,274 / 36,061.85 |
| WOE-01 | Limit | 102,333 / 30,993.49 | 46,716 / 13,606.00 | 40,676 / 12,017.94 |
| WOE-01 | Quota | 120,274 / 36,984.27 | 120,274 / 36,984.27 | 120,274 / 36,534.69 |
| LGB-04 | Limit | 111,962 / 34,597.52 | 42,648 / 12,766.27 | 41,836 / 12,519.93 |
| LGB-04 | Quota | 120,274 / 37,346.13 | 120,274 / 37,346.13 | 120,274 / 36,133.35 |

## Risk in the selected portfolios

Each resolved event rate uses its own selected denominator. The count rate divides events by selected resolved loans. The balance rate divides event principal by selected resolved principal. Rate differences are **C − R**, in percentage points. Positive means lower risk under R. The last column indicates whether each rate difference keeps its sign over all label assignments, in count / balance order. An open sign means both directions are possible.

| Recipe | Policy | Events / resolved C | Events / resolved R | Count Δ, pp | Balance Δ, pp | Full signs |
|---|---|---:|---:|---:|---:|---|
| RCS-01 | Limit | 237 / 46,475 | 210 / 43,650 | +0.0289 | +0.0361 | Positive / Positive |
| WOE-01 | Limit | 254 / 46,639 | 166 / 40,605 | +0.1358 | +0.1409 | Positive / Positive |
| LGB-04 | Limit | 205 / 42,576 | 192 / 41,763 | +0.0218 | +0.0280 | Positive / Positive |
| RCS-01 | Quota | 943 / 119,958 | 960 / 119,972 | -0.0141 | +0.0472 | Open / Positive |
| WOE-01 | Quota | 945 / 119,958 | 900 / 119,949 | +0.0375 | +0.0791 | Positive / Positive |
| LGB-04 | Quota | 927 / 119,948 | 983 / 119,956 | -0.0466 | +0.0582 | Negative / Positive |

## Which balances entered and left the portfolio?

The amounts below use only resolved loans. Net change is added less dropped. Multiplying net selected UPB by 0.00093 and subtracting 0.10 times net event UPB reproduces the base value difference in each row.

| Recipe | Policy | Added UPB | Dropped UPB | Added event UPB | Dropped event UPB | R − C, USD |
|---|---|---:|---:|---:|---:|---:|
| RCS-01 | Limit | 185,615,000.00 | 953,860,000.00 | 2,539,000.00 | 11,367,000.00 | 168,332.15 |
| WOE-01 | Limit | 148,463,000.00 | 1,733,372,000.00 | 923,000.00 | 27,041,000.00 | 1,137,834.63 |
| LGB-04 | Limit | 521,060,969.31 | 767,382,000.00 | 7,519,000.00 | 12,341,000.00 | 253,121.44 |
| RCS-01 | Quota | 1,198,580,000.00 | 2,250,788,000.00 | 37,486,000.00 | 62,970,000.00 | 1,569,846.56 |
| WOE-01 | Quota | 1,577,071,000.00 | 2,027,327,000.00 | 34,574,000.00 | 67,095,000.00 | 2,833,361.92 |
| LGB-04 | Quota | 1,728,713,000.00 | 2,933,584,000.00 | 53,683,000.00 | 84,643,000.00 | 1,975,469.97 |

## Changing the event charge without changing decisions

The amounts are resolved USD differences R − C. Letters in parentheses indicate the preferred system under **every** assignment of unknown labels. A question mark means the full interval crosses zero. The three columns charge 4.9535%, 9.907% and 19.814% of event UPB. All three credit 0.093% of non-event UPB. The first 33 months and the final quarter partition the primary period.

| Policy | Recipe | Entry period | Half | Base | Double |
|---|---|---|---:|---:|---:|
| Limit | RCS-01 | All 36 months | −268,962.83 (C) | 168,332.15 (R) | 1,042,922.11 (R) |
| Limit | RCS-01 | First 33 months | −266,353.25 (C) | 170,941.73 (R) | 1,045,531.69 (R) |
| Limit | RCS-01 | Oct–Dec 2023 | −2,609.58 (C) | −2,609.58 (C) | −2,609.58 (C) |
| Limit | WOE-01 | All 36 months | −155,920.50 (?) | 1,137,834.63 (R) | 3,725,344.89 (R) |
| Limit | WOE-01 | First 33 months | −155,711.25 (?) | 1,138,043.88 (R) | 3,725,554.14 (R) |
| Limit | WOE-01 | Oct–Dec 2023 | −209.25 (C) | −209.25 (C) | −209.25 (C) |
| Limit | LGB-04 | All 36 months | 14,263.67 (?) | 253,121.44 (R) | 730,836.98 (R) |
| Limit | LGB-04 | First 33 months | 14,751.92 (?) | 253,609.69 (R) | 731,325.23 (R) |
| Limit | LGB-04 | Oct–Dec 2023 | −488.25 (C) | −488.25 (C) | −488.25 (C) |
| Quota | RCS-01 | All 36 months | 307,496.62 (R) | 1,569,846.56 (R) | 4,094,546.44 (R) |
| Quota | RCS-01 | First 33 months | 372,397.40 (R) | 1,477,325.11 (R) | 3,687,180.53 (R) |
| Quota | RCS-01 | Oct–Dec 2023 | −64,900.78 (?) | 92,521.45 (R) | 407,365.91 (R) |
| Quota | WOE-01 | All 36 months | 1,222,434.19 (R) | 2,833,361.92 (R) | 6,055,217.39 (R) |
| Quota | WOE-01 | First 33 months | 1,000,498.92 (R) | 2,303,418.02 (R) | 4,909,256.23 (R) |
| Quota | WOE-01 | Oct–Dec 2023 | 221,935.27 (R) | 529,943.90 (R) | 1,145,961.16 (R) |
| Quota | LGB-04 | All 36 months | 441,866.37 (R) | 1,975,469.97 (R) | 5,042,677.17 (R) |
| Quota | LGB-04 | First 33 months | 478,691.61 (R) | 1,852,099.02 (R) | 4,598,913.84 (R) |
| Quota | LGB-04 | Oct–Dec 2023 | −36,825.24 (?) | 123,370.95 (R) | 443,763.33 (R) |

## Exposure near the risk limit

The near band includes frozen probabilities from 0.744% through 1.116%. A probability of exactly 0.93% belongs to the upper side and fails the limit. Each cell shows a count share followed by a share weighted by entry UPB. The last two columns use all loans within the indicated band as their denominator. All F → C changes at the limit were drops. F → C quota membership was unchanged.

| Recipe | Near share of pool | Near share of switches | Switch rate inside | Switch rate outside |
|---|---:|---:|---:|---:|
| RCS-01 | 9.71% / 10.05% | 20.47% / 20.48% | 54.92% / 55.12% | 22.94% / 23.92% |
| WOE-01 | 12.48% / 12.82% | 22.85% / 23.02% | 67.73% / 69.57% | 32.61% / 34.20% |
| LGB-04 | 10.37% / 9.93% | 12.66% / 11.54% | 56.25% / 56.53% | 44.93% / 47.76% |

For RCS-01, 7,992 resolved loans lay just below the limit within the band and 6,553 just above or at it. Observed event rates were approximately 1.45% on both sides. C predicted an average 3.942% and 4.949% respectively, compared with 0.833% and 1.019% for F. With 24 and 28 additional unresolved loans, the full incidence bounds were 1.447%–1.747% and 1.444%–1.869%. The two sides describe groups defined before outcomes were joined. They cannot establish a causal discontinuity at the cutoff.
