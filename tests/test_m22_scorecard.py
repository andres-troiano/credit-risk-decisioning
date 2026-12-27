"""Synthetic scorecard representation tests. No helper fit and no private files."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m22_scorecard import (
    AGE_BANDS,
    FALLBACK_INFEASIBLE,
    FALLBACK_NO_OBSERVED,
    MISSING_TOKEN,
    PROFILE_CONSERVATIVE,
    PROFILE_MODERATE,
    ScorecardError,
    ScorecardSettings,
    age_band,
    assign_numeric_bin,
    encode_evidence_row,
    fit_scorecard_representation,
    marginal_iv,
    parse_predictor_row,
    smoothed_woe,
    support_report,
    unsmoothed_woe,
)


def _row(**overrides: str) -> dict[str, str]:
    values = {
        "classic_fico": "720",
        "original_ltv": "80",
        "original_dti": "35",
        "original_principal": "200000",
        "contractual_rate": "4.25",
        "original_term": "360",
        "loan_purpose": "P",
        "occupancy_status": "P",
        "borrower_count": "one",
        "entry_age": "2",
    }
    values.update(overrides)
    return {name: values[name] for name in PREDICTOR_FIELDS}


def _keys(n: int) -> tuple[KeyRow, ...]:
    return tuple(KeyRow(f"L{index:04d}", "2007-01") for index in range(n))


def _settings(**overrides: object) -> ScorecardSettings:
    values: dict[str, object] = {
        "profile": PROFILE_CONSERVATIVE,
        "min_share": 0.05,
        "min_events": 1,
        "min_negatives": 1,
        "max_ordinary_bins": 5,
    }
    values.update(overrides)
    return ScorecardSettings(**values)  # type: ignore[arg-type]


def _independent_iv(events: Sequence[int], counts: Sequence[int]) -> float:
    total_events = sum(events)
    total_negatives = sum(count - event for count, event in zip(counts, events, strict=True))
    iv = 0.0
    for event, count in zip(events, counts, strict=True):
        negatives = count - event
        event_share = event / total_events
        nonevent_share = negatives / total_negatives
        iv += (event_share - nonevent_share) * math.log(event_share / nonevent_share)
    return iv


def _independent_partitions(n_prebins: int, n_groups: int) -> list[tuple[int, ...]]:
    if n_groups == 1:
        return [(n_prebins,)]
    found: list[tuple[int, ...]] = []

    def walk(start: int, remaining: int, cuts: list[int]) -> None:
        if remaining == 1:
            found.append(tuple(cuts + [n_prebins]))
            return
        last_cut = n_prebins - remaining + 1
        for cut in range(start + 1, last_cut + 1):
            walk(cut, remaining - 1, cuts + [cut])

    walk(0, n_groups, [])
    return found


def test_default_profiles_are_not_silently_weakened() -> None:
    conservative = ScorecardSettings(profile=PROFILE_CONSERVATIVE)
    moderate = ScorecardSettings(profile=PROFILE_MODERATE)
    assert conservative.max_ordinary_bins == 5
    assert conservative.min_share == 0.05
    assert conservative.min_events == 30
    assert conservative.min_negatives == 30
    assert moderate.max_ordinary_bins == 8
    assert moderate.min_share == 0.02
    assert moderate.min_events == 20
    assert moderate.min_negatives == 20
    assert conservative.h == 200.0
    assert conservative.ltv_special_cuts is False
    assert conservative.max_prebins == 20
    with pytest.raises(ScorecardError, match="optional LTV special cuts"):
        ScorecardSettings(ltv_special_cuts=True)


def test_parse_keeps_zeros_and_rejects_invalid_codes() -> None:
    parsed = parse_predictor_row(_row(original_dti="0", entry_age="0"))
    assert parsed.numeric["original_dti"] == 0.0
    assert parsed.categorical["entry_age"] == "0"
    missing = parse_predictor_row(_row(original_dti="", loan_purpose="", borrower_count="missing"))
    assert missing.numeric["original_dti"] is None
    assert missing.categorical["loan_purpose"] == MISSING_TOKEN
    assert missing.categorical["borrower_count"] == MISSING_TOKEN
    with pytest.raises(ScorecardError, match="classic FICO"):
        parse_predictor_row(_row(classic_fico="299"))
    with pytest.raises(ScorecardError, match="loan purpose"):
        parse_predictor_row(_row(loan_purpose="X"))
    with pytest.raises(ScorecardError, match="original principal"):
        parse_predictor_row(_row(original_principal="0"))
    with pytest.raises(ScorecardError, match="borrower count"):
        parse_predictor_row(_row(borrower_count="2"))
    with pytest.raises(ScorecardError, match="original term"):
        parse_predictor_row(_row(original_term="0"))
    with pytest.raises(ScorecardError, match="original DTI"):
        parse_predictor_row(_row(original_dti="999"))
    with pytest.raises(ScorecardError, match="loan purpose"):
        parse_predictor_row(_row(loan_purpose="p"))
    with pytest.raises(ScorecardError, match="occupancy"):
        parse_predictor_row(_row(occupancy_status="p"))


def test_age_bands_and_expanded_term_vocabulary() -> None:
    assert [age_band(age) for age in (0, 1, 2, 6, 7, 12, 13, 40)] == [
        "0",
        "1",
        "2-6",
        "2-6",
        "7-12",
        "7-12",
        "13+",
        "13+",
    ]
    assert AGE_BANDS == ("0", "1", "2-6", "7-12", "13+")
    parsed = parse_predictor_row(_row(original_term="120"))
    assert parsed.categorical["original_term"] == "120"
    other = parse_predictor_row(_row(original_term="200"))
    assert other.categorical["original_term"] == "other"
    compact = parse_predictor_row(
        _row(original_term="120"),
        term_vocabulary=(180, 240, 360),
    )
    assert compact.categorical["original_term"] == "other"


def test_exact_boundary_repeated_values_and_open_tails() -> None:
    cuts = (700.0, 740.0)
    assert assign_numeric_bin(700.0, cuts) == 0
    assert assign_numeric_bin(700.1, cuts) == 1
    assert assign_numeric_bin(740.0, cuts) == 1
    assert assign_numeric_bin(740.1, cuts) == 2
    assert assign_numeric_bin(300.0, cuts) == 0
    assert assign_numeric_bin(850.0, cuts) == 2

    rows = []
    labels = []
    for index in range(40):
        fico = "680" if index < 20 else "760"
        rows.append(_row(classic_fico=fico, original_ltv="80"))
        labels.append(1 if index < 8 or (index >= 20 and index < 24) else 0)
    representation = fit_scorecard_representation(_keys(40), rows, labels, _settings(min_share=0.2))
    fico = representation.field("classic_fico")
    ltv = representation.field("original_ltv")
    assert fico.prebin_cuts == ()
    assert ltv.prebin_cuts == ()
    assert ltv.observed_min == 80.0
    assert assign_numeric_bin(80.0, ltv.final_cuts) == 0
    scored = encode_evidence_row(representation, _row(original_ltv="80"))
    low = encode_evidence_row(representation, _row(original_ltv="1"))
    high = encode_evidence_row(representation, _row(original_ltv="998"))
    assert scored[PREDICTOR_FIELDS.index("original_ltv")] == low[PREDICTOR_FIELDS.index("original_ltv")]
    assert scored[PREDICTOR_FIELDS.index("original_ltv")] == high[PREDICTOR_FIELDS.index("original_ltv")]


def test_constrained_search_matches_independent_enumeration() -> None:
    rows = []
    labels = []
    # Four FICO plateaus, 10 loans each. Event rates decline, then a cheap split appears.
    plateaus = [
        ("640", [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]),
        ("680", [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]),
        ("720", [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("780", [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    ]
    missing_rows = [
        (_row(classic_fico="", original_dti=""), 1),
        (_row(classic_fico="", original_dti=""), 0),
    ]
    for fico, plateau_labels in plateaus:
        for label in plateau_labels:
            rows.append(_row(classic_fico=fico))
            labels.append(label)
    for row, label in missing_rows:
        rows.append(row)
        labels.append(label)
    settings = _settings(min_share=0.15, min_events=1, min_negatives=1, max_ordinary_bins=4)
    representation = fit_scorecard_representation(_keys(len(rows)), rows, labels, settings)
    fico = representation.field("classic_fico")
    assert fico.n_missing == 2
    n_prebins = len(fico.prebin_counts)
    assert 1 <= n_prebins <= 4
    observed_n = fico.observed_n
    min_count = math.ceil(settings.min_share * observed_n)
    prefix_n = [0]
    prefix_e = [0]
    for count, events in fico.prebin_counts:
        prefix_n.append(prefix_n[-1] + count)
        prefix_e.append(prefix_e[-1] + events)
    best = None
    for n_groups in range(1, min(settings.max_ordinary_bins, n_prebins) + 1):
        for ends in _independent_partitions(n_prebins, n_groups):
            starts = (0,) + ends[:-1]
            counts = []
            events = []
            feasible = True
            for start, end in zip(starts, ends, strict=True):
                count = prefix_n[end] - prefix_n[start]
                event = prefix_e[end] - prefix_e[start]
                negatives = count - event
                if count < min_count or event < 1 or negatives < 1:
                    feasible = False
                    break
                counts.append(count)
                events.append(event)
            if not feasible:
                continue
            rates = [event / count for event, count in zip(events, counts, strict=True)]
            if any(right > left for left, right in zip(rates, rates[1:], strict=False)):
                continue
            iv = _independent_iv(events, counts)
            woes = [
                smoothed_woe(event, count, representation.prevalence, settings.h)
                for event, count in zip(events, counts, strict=True)
            ]
            if any(right > left for left, right in zip(woes, woes[1:], strict=False)):
                continue
            candidate = (iv, n_groups, ends)
            if best is None or iv > best[0] or (
                iv == best[0] and (n_groups < best[1] or (n_groups == best[1] and ends < best[2]))
            ):
                best = candidate
    assert best is not None
    assert fico.selected_prebin_ends == best[2]
    assert fico.iv == pytest.approx(best[0])
    missing_only = fit_scorecard_representation(
        _keys(len(rows)),
        rows,
        labels,
        settings,
    ).field("classic_fico")
    assert missing_only.missing is not None
    # Missing rows never enter the ordinary IV totals.
    assert missing_only.observed_n == 40
    assert missing_only.observed_events == sum(labels[:40])


def test_tied_optima_prefer_fewer_bins_then_cut_order() -> None:
    rows = []
    labels = []
    # Identical event rates make every feasible IV equal to zero.
    for index in range(40):
        rows.append(_row(classic_fico=str(640 + (index % 4) * 40)))
        labels.append(1 if index % 5 == 0 else 0)
    settings = _settings(min_share=0.2, min_events=1, min_negatives=1, max_ordinary_bins=4)
    representation = fit_scorecard_representation(_keys(40), rows, labels, settings)
    fico = representation.field("classic_fico")
    assert fico.iv == pytest.approx(0.0)
    assert fico.selected_prebin_ends == (len(fico.prebin_counts),)
    assert len(fico.bins) == 1


def test_feasible_single_ordinary_bin_keeps_missing_contrast() -> None:
    rows = []
    labels = []
    for index in range(30):
        rows.append(_row(original_ltv="80"))
        labels.append(1 if index < 6 else 0)
    for index in range(10):
        rows.append(_row(original_ltv=""))
        labels.append(1 if index < 4 else 0)
    settings = _settings(min_share=0.2, min_events=1, min_negatives=1, max_ordinary_bins=4)
    representation = fit_scorecard_representation(_keys(len(rows)), rows, labels, settings)
    ltv = representation.field("original_ltv")
    assert ltv.fallback_reason is None
    assert len(ltv.bins) == 1
    assert ltv.missing is not None
    observed = encode_evidence_row(representation, _row(original_ltv="80"))
    low = encode_evidence_row(representation, _row(original_ltv="1"))
    high = encode_evidence_row(representation, _row(original_ltv="998"))
    missing = encode_evidence_row(representation, _row(original_ltv=""))
    ltv_index = PREDICTOR_FIELDS.index("original_ltv")
    assert observed[ltv_index] == pytest.approx(ltv.bins[0].woe)
    assert low[ltv_index] == pytest.approx(observed[ltv_index])
    assert high[ltv_index] == pytest.approx(observed[ltv_index])
    assert missing[ltv_index] == pytest.approx(ltv.missing.woe)
    assert missing[ltv_index] != pytest.approx(observed[ltv_index])


def test_infeasible_partition_and_all_missing_field_are_distinct() -> None:
    rows = [_row(classic_fico=str(650 + index), original_dti="") for index in range(8)]
    labels = [1, 0, 1, 0, 1, 0, 1, 0]
    infeasible = fit_scorecard_representation(
        _keys(8),
        rows,
        labels,
        _settings(min_share=0.6, min_events=6, min_negatives=6, max_ordinary_bins=3),
    )
    dti = infeasible.field("original_dti")
    fico = infeasible.field("classic_fico")
    assert dti.fallback_reason == FALLBACK_NO_OBSERVED
    assert dti.bins == ()
    assert dti.missing is not None
    assert fico.fallback_reason == FALLBACK_INFEASIBLE
    encoded_missing = encode_evidence_row(infeasible, _row(original_dti=""))
    encoded_observed = encode_evidence_row(infeasible, _row(original_dti="40"))
    dti_index = PREDICTOR_FIELDS.index("original_dti")
    assert encoded_missing[dti_index] == dti.missing.woe
    assert encoded_observed[dti_index] == 0.0
    fico_index = PREDICTOR_FIELDS.index("classic_fico")
    assert encode_evidence_row(infeasible, _row(classic_fico="700"))[fico_index] == 0.0


def test_hand_checked_evidence_smoothing_unseen_and_identity() -> None:
    rows = []
    labels = []
    # Purpose P: 6 events / 20; C: 2 / 20; missing: 2 / 10. Occupancy stays P.
    for index in range(20):
        rows.append(_row(loan_purpose="P", occupancy_status="P"))
        labels.append(1 if index < 6 else 0)
    for index in range(20):
        rows.append(_row(loan_purpose="C", occupancy_status="P"))
        labels.append(1 if index < 2 else 0)
    for index in range(10):
        rows.append(_row(loan_purpose="", occupancy_status="P"))
        labels.append(1 if index < 2 else 0)
    settings = _settings()
    representation = fit_scorecard_representation(_keys(50), rows, labels, settings)
    pi = representation.prevalence
    assert pi == pytest.approx(10 / 50)
    purpose = representation.field("loan_purpose")
    by_label = {item.label: item for item in purpose.bins}
    expected_p = smoothed_woe(6, 20, pi, 200.0)
    expected_c = smoothed_woe(2, 20, pi, 200.0)
    assert by_label["P"].woe == pytest.approx(expected_p)
    assert by_label["C"].woe == pytest.approx(expected_c)
    assert expected_p > 0.0
    assert expected_c < 0.0
    assert purpose.missing is not None
    assert purpose.missing.woe == pytest.approx(smoothed_woe(2, 10, pi, 200.0))
    unseen = encode_evidence_row(representation, _row(loan_purpose="N"))
    assert unseen[PREDICTOR_FIELDS.index("loan_purpose")] == 0.0
    missing = encode_evidence_row(representation, _row(loan_purpose=""))
    assert missing[PREDICTOR_FIELDS.index("loan_purpose")] == pytest.approx(purpose.missing.woe)
    identity = math.log(pi / (1.0 - pi)) + unsmoothed_woe(6, 20, pi)
    assert identity == pytest.approx(math.log((6 / 20) / (1.0 - 6 / 20)))
    zero_event = smoothed_woe(0, 12, pi, 200.0)
    assert math.isfinite(zero_event)
    assert zero_event < 0.0


def test_shrinkage_can_reverse_raw_fico_order() -> None:
    pi = 0.08
    low_n, low_e = 8, 1
    high_n, high_e = 200, 20
    assert low_e / low_n > high_e / high_n
    low_woe = smoothed_woe(low_e, low_n, pi, 200.0)
    high_woe = smoothed_woe(high_e, high_n, pi, 200.0)
    assert high_woe > low_woe


def test_training_contract_rejects_mismatch_and_single_class() -> None:
    rows = [_row(), _row(classic_fico="680")]
    with pytest.raises(ScorecardError, match="both classes"):
        fit_scorecard_representation(_keys(2), rows, [0, 0], _settings())
    with pytest.raises(ScorecardError, match="not aligned"):
        fit_scorecard_representation(_keys(2), rows, [1], _settings())
    swapped = [_keys(2)[1], _keys(2)[0]]
    representation = fit_scorecard_representation(swapped, rows, [1, 0], _settings())
    assert representation.n_rows == 2
    report = support_report(representation, [_row(classic_fico="850", loan_purpose="N")])
    assert report["fields"]["loan_purpose"]["unseen_valid"] == 1
    assert report["fields"]["classic_fico"]["out_of_training_range"] == 1
