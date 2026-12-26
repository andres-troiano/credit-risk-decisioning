# M4.4 aggregate cell schema

The independent reconstructor consumes JSON objects of this shape. Production evaluation may emit a superset. Extra keys are ignored. Missing required keys fail.

## Group cell

```json
{
  "n_events": 0,
  "n_negatives": 0,
  "n_unresolved": 0,
  "upb_events": "0",
  "upb_negatives": "0",
  "upb_unresolved": "0"
}
```

Decimals are strings with exact source or computed precision. Counts are integers.

Derived:

- `n_resolved = n_events + n_negatives`
- `n_eligible = n_resolved + n_unresolved`
- `upb_resolved = upb_events + upb_negatives`
- `upb_eligible = upb_resolved + upb_unresolved`

## Pair cell

```json
{
  "launch": 2008,
  "recipe": "RCS-01",
  "policy_id": "absolute_risk_limit",
  "pair": "C_R",
  "scenario_id": "base",
  "decision_month": "2009-01",
  "calendar_year": 2009,
  "control": false,
  "groups": {
    "both": {},
    "added": {},
    "dropped": {},
    "neither": {}
  },
  "eligible": {},
  "gain_per_upb": "0.00093",
  "loss_per_upb": "0.09907",
  "u_added_n": 0,
  "u_dropped_n": 0,
  "u_added_upb": "0",
  "u_dropped_upb": "0",
  "near_switch_n": 0,
  "far_switch_n": 0,
  "near_switch_upb": "0",
  "far_switch_upb": "0",
  "n_compared": 0,
  "abs_p_move_sum": 0.0
}
```

`groups` and `eligible` use the group-cell shape. Scenario coefficients may also be inferred from `scenario_id`:

| `scenario_id` | gain per UPB | loss per UPB |
|---|---|---|
| `half_loss` | `0.00093` | `0.049535` |
| `base` | `0.00093` | `0.09907` |
| `double_loss` | `0.00093` | `0.19814` |

Payoff for a group is the corresponding coefficient times that group's UPB. Unresolved added/dropped gain and loss equal coefficient times unresolved added/dropped UPB.

## Pool input

```json
{
  "cells": [ { "pair cell": "..." } ]
}
```

All cells in one pool must share launch, recipe, policy, pair and scenario. Control cells must not be pooled into maintenance results.

## Reconstruct output

The reconstructor returns at least:

```json
{
  "groups": {},
  "eligible": {},
  "gross_switches": 0,
  "net_count_change": 0,
  "added_upb": "0",
  "dropped_upb": "0",
  "net_upb_change": "0",
  "mean_added_upb": null,
  "mean_dropped_upb": null,
  "value_b_minus_a": {
    "arm_a_resolved": "0",
    "arm_b_resolved": "0",
    "added_resolved": "0",
    "foregone_resolved": "0",
    "contrast_resolved": "0",
    "contrast_lower": "0",
    "contrast_upper": "0",
    "width": "0",
    "bps_resolved": null,
    "bps_lower": null,
    "bps_upper": null,
    "interval_class": "collapsed_zero"
  },
  "rate_count_a_minus_b": {
    "resolved": null,
    "lower": null,
    "upper": null,
    "available": false,
    "reason": "empty_portfolio",
    "W_a": 0,
    "W_b": 0,
    "interval_class": "undefined"
  },
  "rate_upb_a_minus_b": {
    "resolved": null,
    "lower": null,
    "upper": null,
    "available": false,
    "reason": "empty_portfolio",
    "W_a": "0",
    "W_b": "0",
    "interval_class": "undefined"
  },
  "base_decomposition": null
}
```

`mean_added_upb` is added eligible UPB divided by added count, or null if added count is zero. Same for dropped.

`bps_*` is `10000 × value / eligible UPB` using resolved eligible UPB for the resolved result and full eligible UPB for bounds. Undefined if that denominator is zero.

`base_decomposition` is present for `scenario_id = base` and equals `0.10 × (0.0093 × net_resolved_upb − net_event_upb)`.

Undefined continuous results are JSON `null`. Observed zeros are numeric zero.
