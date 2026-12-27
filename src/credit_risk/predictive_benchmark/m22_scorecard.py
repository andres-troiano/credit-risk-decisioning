"""M2.2 Weight of Evidence scorecard. Training-only binning and evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from credit_risk.analytical_dataset.m13_access import FittingBatch, KeyRow
from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, fitting_target
from credit_risk.predictive_benchmark.m21_estimator import (
    EstimatorContractError,
    validate_estimator_matrix,
    validate_margins,
)
from credit_risk.predictive_benchmark.m21_identity import (
    ArtifactRef,
    CandidateIdentity,
    DataLineage,
    UpdateFitRef,
    VersionedSettings,
    digest_payload,
    make_artifact_ref,
)

SCORECARD_VERSION = "m2.2-scorecard-v1"
SETTINGS_VERSION = "m2.2-scorecard-settings-v1"
FAMILY = "scorecard"
SPECIFICATION = "scorecard"

NUMERIC_FIELDS: tuple[str, ...] = (
    "classic_fico",
    "original_ltv",
    "original_dti",
    "original_principal",
    "contractual_rate",
)
CATEGORICAL_FIELDS: tuple[str, ...] = (
    "original_term",
    "loan_purpose",
    "occupancy_status",
    "borrower_count",
    "entry_age",
)
PURPOSE_LEVELS: tuple[str, ...] = ("P", "C", "N", "R")
OCCUPANCY_LEVELS: tuple[str, ...] = ("P", "I", "S")
BORROWER_LEVELS: tuple[str, ...] = ("one", "multiple")
AGE_BANDS: tuple[str, ...] = ("0", "1", "2-6", "7-12", "13+")
DEFAULT_TERM_VOCABULARY: tuple[int, ...] = (120, 180, 240, 300, 360)
COMPACT_TERM_VOCABULARY: tuple[int, ...] = (180, 240, 360)

PROFILE_CONSERVATIVE = "conservative"
PROFILE_MODERATE = "moderate"
PROFILE_DEFAULTS: dict[str, dict[str, float | int]] = {
    PROFILE_CONSERVATIVE: {
        "max_ordinary_bins": 5,
        "min_share": 0.05,
        "min_events": 30,
        "min_negatives": 30,
    },
    PROFILE_MODERATE: {
        "max_ordinary_bins": 8,
        "min_share": 0.02,
        "min_events": 20,
        "min_negatives": 20,
    },
}

DEFAULT_MAX_PREBINS = 20
DEFAULT_H = 200.0
DEFAULT_L2 = 1.0
DEFAULT_MAX_ITER = 1000
DEFAULT_TOL = 1e-9
MISSING_TOKEN = "missing"
OTHER_TERM_TOKEN = "other"
FICO_FIELD = "classic_fico"
FICO_INDEX = PREDICTOR_FIELDS.index(FICO_FIELD)

QUANTILE_CONVENTION = (
    "inverse_ecdf_ceil_rank; unique cuts strictly inside the observed min/max; "
    "right-closed interior; open unbounded outer tails"
)
IV_FORMULA = (
    "sum_k (e_k/E - g_k/N) * ln((e_k/E)/(g_k/N)) over ordinary bins; "
    "E and N are observed-value event and non-event totals"
)
FALLBACK_NO_OBSERVED = "no_observed_training_values"
FALLBACK_INFEASIBLE = "ordinary_partition_infeasible"
FALLBACK_SINGLE_CLASS_OBSERVED = "observed_class_support_absent"


class ScorecardError(ValueError):
    """Invalid scorecard input or unsupported class support."""


def _logit(probability: float) -> float:
    if not math.isfinite(probability) or probability <= 0.0 or probability >= 1.0:
        raise ScorecardError("logit requires a probability strictly inside (0, 1)")
    return math.log(probability / (1.0 - probability))


def smoothed_probability(events: int, count: int, prevalence: float, h: float) -> float:
    if count < 0 or events < 0 or events > count:
        raise ScorecardError("bin counts are invalid")
    if not math.isfinite(prevalence) or prevalence <= 0.0 or prevalence >= 1.0:
        raise ScorecardError("training prevalence is unsupported")
    if not math.isfinite(h) or h <= 0.0:
        raise ScorecardError("shrinkage strength must be positive and finite")
    return (events + h * prevalence) / (count + h)


def smoothed_woe(events: int, count: int, prevalence: float, h: float) -> float:
    return _logit(smoothed_probability(events, count, prevalence, h)) - _logit(prevalence)


def unsmoothed_woe(events: int, count: int, prevalence: float) -> float:
    if count <= 0 or events < 0 or events > count:
        raise ScorecardError("unsmoothed evidence requires a nonempty valid bin")
    rate = events / count
    if rate <= 0.0 or rate >= 1.0:
        raise ScorecardError("unsmoothed evidence requires both classes in the bin")
    return _logit(rate) - _logit(prevalence)


def _ceil_count(share: float, n_obs: int) -> int:
    return int(math.ceil(share * n_obs))


def _canonical_int_token(token: str) -> int | None:
    if token == "" or not token.isdigit():
        return None
    return int(token)


def _canonical_positive_decimal(token: str) -> float | None:
    if token == "":
        return None
    try:
        value = Decimal(token.replace(",", ""))
    except (InvalidOperation, ValueError):
        return None
    if not value.is_finite() or value <= 0:
        return None
    return float(value)


def age_band(age: int) -> str:
    if age == 0:
        return "0"
    if age == 1:
        return "1"
    if 2 <= age <= 6:
        return "2-6"
    if 7 <= age <= 12:
        return "7-12"
    if age >= 13:
        return "13+"
    raise ScorecardError("entry age is outside the documented domain")


def term_level(term: int, vocabulary: tuple[int, ...]) -> str:
    if term in vocabulary:
        return str(term)
    return OTHER_TERM_TOKEN


@dataclass(frozen=True)
class ParsedPredictor:
    numeric: dict[str, float | None]
    categorical: dict[str, str]


def parse_predictor_row(
    row: Mapping[str, Any],
    *,
    term_vocabulary: tuple[int, ...] = DEFAULT_TERM_VOCABULARY,
) -> ParsedPredictor:
    extra = [name for name in row if name not in PREDICTOR_FIELDS]
    if extra:
        raise ScorecardError("unexpected predictor fields")
    missing = [name for name in PREDICTOR_FIELDS if name not in row]
    if missing:
        raise ScorecardError("predictor row is missing approved fields")
    if tuple(row) != PREDICTOR_FIELDS:
        raise ScorecardError("predictor field order mismatch")

    numeric: dict[str, float | None] = {}
    categorical: dict[str, str] = {}

    fico_token = "" if row["classic_fico"] is None else str(row["classic_fico"]).strip()
    if fico_token == "":
        numeric["classic_fico"] = None
    else:
        fico = _canonical_int_token(fico_token)
        if fico is None or fico < 300 or fico > 850:
            raise ScorecardError("classic FICO is outside the documented domain")
        numeric["classic_fico"] = float(fico)

    ltv_token = "" if row["original_ltv"] is None else str(row["original_ltv"]).strip()
    if ltv_token == "":
        numeric["original_ltv"] = None
    else:
        ltv = _canonical_int_token(ltv_token)
        if ltv is None or ltv < 1 or ltv > 998:
            raise ScorecardError("original LTV is outside the documented domain")
        numeric["original_ltv"] = float(ltv)

    dti_token = "" if row["original_dti"] is None else str(row["original_dti"]).strip()
    if dti_token == "":
        numeric["original_dti"] = None
    else:
        dti = _canonical_int_token(dti_token)
        # M1 maps the source sentinel 999 to missing. Canonical missing is blank.
        if dti is None or dti < 0 or dti == 999:
            raise ScorecardError("original DTI is outside the documented domain")
        numeric["original_dti"] = float(dti)

    principal_token = (
        "" if row["original_principal"] is None else str(row["original_principal"]).strip()
    )
    if principal_token == "":
        numeric["original_principal"] = None
    else:
        principal = _canonical_positive_decimal(principal_token)
        if principal is None:
            raise ScorecardError("original principal is outside the documented domain")
        numeric["original_principal"] = principal

    rate_token = "" if row["contractual_rate"] is None else str(row["contractual_rate"]).strip()
    if rate_token == "":
        numeric["contractual_rate"] = None
    else:
        rate = _canonical_positive_decimal(rate_token)
        if rate is None:
            raise ScorecardError("contractual rate is outside the documented domain")
        numeric["contractual_rate"] = rate

    term_token = "" if row["original_term"] is None else str(row["original_term"]).strip()
    if term_token == "":
        categorical["original_term"] = MISSING_TOKEN
    else:
        term = _canonical_int_token(term_token)
        if term is None or term <= 0:
            raise ScorecardError("original term is outside the documented domain")
        categorical["original_term"] = term_level(term, term_vocabulary)

    purpose_token = "" if row["loan_purpose"] is None else str(row["loan_purpose"]).strip()
    if purpose_token == "":
        categorical["loan_purpose"] = MISSING_TOKEN
    elif purpose_token not in PURPOSE_LEVELS:
        raise ScorecardError("loan purpose is an undocumented code")
    else:
        categorical["loan_purpose"] = purpose_token

    occupancy_token = (
        "" if row["occupancy_status"] is None else str(row["occupancy_status"]).strip()
    )
    if occupancy_token == "":
        categorical["occupancy_status"] = MISSING_TOKEN
    elif occupancy_token not in OCCUPANCY_LEVELS:
        raise ScorecardError("occupancy status is an undocumented code")
    else:
        categorical["occupancy_status"] = occupancy_token

    borrower_token = "" if row["borrower_count"] is None else str(row["borrower_count"]).strip()
    if borrower_token in {"", MISSING_TOKEN}:
        categorical["borrower_count"] = MISSING_TOKEN
    elif borrower_token not in BORROWER_LEVELS:
        raise ScorecardError("borrower count is an undocumented code")
    else:
        categorical["borrower_count"] = borrower_token

    age_token = "" if row["entry_age"] is None else str(row["entry_age"]).strip()
    if age_token == "":
        categorical["entry_age"] = MISSING_TOKEN
    else:
        age = _canonical_int_token(age_token)
        if age is None or age < 0:
            raise ScorecardError("entry age is outside the documented domain")
        categorical["entry_age"] = age_band(age)

    return ParsedPredictor(numeric=numeric, categorical=categorical)


@dataclass(frozen=True)
class ScorecardSettings:
    profile: str = PROFILE_CONSERVATIVE
    l2: float = DEFAULT_L2
    h: float = DEFAULT_H
    max_prebins: int = DEFAULT_MAX_PREBINS
    max_ordinary_bins: int | None = None
    min_share: float | None = None
    min_events: int | None = None
    min_negatives: int | None = None
    term_vocabulary: tuple[int, ...] = DEFAULT_TERM_VOCABULARY
    ltv_special_cuts: bool = False
    max_iter: int = DEFAULT_MAX_ITER
    tol: float = DEFAULT_TOL
    seed: int = 0

    def __post_init__(self) -> None:
        if self.profile not in PROFILE_DEFAULTS:
            raise ScorecardError("scorecard profile is not declared")
        if not math.isfinite(self.l2) or self.l2 <= 0.0:
            raise ScorecardError("l2 must be positive and finite")
        if not math.isfinite(self.h) or self.h <= 0.0:
            raise ScorecardError("shrinkage strength must be positive and finite")
        if not isinstance(self.max_prebins, int) or isinstance(self.max_prebins, bool) or self.max_prebins < 1:
            raise ScorecardError("max pre-bins must be a positive integer")
        if self.ltv_special_cuts:
            raise ScorecardError("optional LTV special cuts are off for M2.2")
        if not isinstance(self.max_iter, int) or isinstance(self.max_iter, bool) or self.max_iter < 1:
            raise ScorecardError("max_iter must be a positive integer")
        if not math.isfinite(self.tol) or self.tol <= 0.0:
            raise ScorecardError("solver tolerance must be positive and finite")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ScorecardError("seed must be an integer")
        vocabulary = tuple(int(item) for item in self.term_vocabulary)
        if not vocabulary or any(item <= 0 for item in vocabulary):
            raise ScorecardError("term vocabulary must contain positive months")
        if len(set(vocabulary)) != len(vocabulary):
            raise ScorecardError("term vocabulary contains duplicates")
        object.__setattr__(self, "term_vocabulary", vocabulary)
        defaults = PROFILE_DEFAULTS[self.profile]
        max_bins = defaults["max_ordinary_bins"] if self.max_ordinary_bins is None else self.max_ordinary_bins
        min_share = defaults["min_share"] if self.min_share is None else self.min_share
        min_events = defaults["min_events"] if self.min_events is None else self.min_events
        min_negatives = defaults["min_negatives"] if self.min_negatives is None else self.min_negatives
        if not isinstance(max_bins, int) or isinstance(max_bins, bool) or max_bins < 1:
            raise ScorecardError("maximum ordinary bins must be a positive integer")
        if not math.isfinite(float(min_share)) or float(min_share) <= 0.0 or float(min_share) > 1.0:
            raise ScorecardError("minimum share must be in (0, 1]")
        if not isinstance(min_events, int) or isinstance(min_events, bool) or min_events < 0:
            raise ScorecardError("minimum events must be a nonnegative integer")
        if not isinstance(min_negatives, int) or isinstance(min_negatives, bool) or min_negatives < 0:
            raise ScorecardError("minimum negatives must be a nonnegative integer")
        object.__setattr__(self, "max_ordinary_bins", int(max_bins))
        object.__setattr__(self, "min_share", float(min_share))
        object.__setattr__(self, "min_events", int(min_events))
        object.__setattr__(self, "min_negatives", int(min_negatives))

    def as_mapping(self) -> dict[str, str]:
        return {
            "fallback_policy": "neutral_ordinary_evidence_keep_supported_missing",
            "feature_order": ",".join(PREDICTOR_FIELDS),
            "fico_nonnegative_bound": "true",
            "h": repr(self.h),
            "interval_closure": "right_closed_interior_open_outer_tails",
            "iv_formula": IV_FORMULA,
            "l2": repr(self.l2),
            "ltv_special_cuts": "false",
            "max_iter": str(self.max_iter),
            "max_ordinary_bins": str(self.max_ordinary_bins),
            "max_prebins": str(self.max_prebins),
            "min_events": str(self.min_events),
            "min_negatives": str(self.min_negatives),
            "min_share": repr(self.min_share),
            "objective": "mean_binary_nll_plus_0.5_l2_sum_coef_sq",
            "profile": self.profile,
            "quantile_convention": QUANTILE_CONVENTION,
            "scorecard_version": SCORECARD_VERSION,
            "seed": str(self.seed),
            "share_denominator": "observed_nonmissing_training_count",
            "solver": "credit_risk.predictive_benchmark.m22_logit.fit_logit",
            "solver_defaults": f"max_iter={self.max_iter};tol={self.tol};no_post_fit_clipping",
            "term_vocabulary": ",".join(str(item) for item in self.term_vocabulary),
            "tie_break": "fewer_bins_then_lexicographic_prebin_cuts",
            "tol": repr(self.tol),
        }

    def versioned(self) -> VersionedSettings:
        return VersionedSettings.from_mapping(SETTINGS_VERSION, self.as_mapping())


@dataclass(frozen=True)
class BinDiagnostics:
    label: str
    kind: str
    n: int
    events: int
    negatives: int
    event_rate: float | None
    smoothed_p: float
    woe: float
    lower: float | None = None
    upper: float | None = None


@dataclass(frozen=True)
class FieldRepresentation:
    name: str
    kind: str
    fallback_reason: str | None
    prebin_cuts: tuple[float, ...]
    prebin_counts: tuple[tuple[int, int], ...]
    final_cuts: tuple[float, ...]
    selected_prebin_ends: tuple[int, ...]
    bins: tuple[BinDiagnostics, ...]
    missing: BinDiagnostics | None
    observed_n: int
    observed_events: int
    observed_min: float | None
    observed_max: float | None
    training_levels: tuple[str, ...]
    iv: float | None
    empirical_rates_nonincreasing: bool | None
    smoothed_evidence_nonincreasing: bool | None
    n_missing: int


@dataclass(frozen=True)
class ScorecardRepresentation:
    settings: ScorecardSettings
    n_rows: int
    n_events: int
    prevalence: float
    fields: tuple[FieldRepresentation, ...]

    def field(self, name: str) -> FieldRepresentation:
        for item in self.fields:
            if item.name == name:
                return item
        raise ScorecardError("unknown scorecard field")


def _quantile_cuts(values: Sequence[float], max_prebins: int) -> tuple[float, ...]:
    if not values:
        return ()
    ordered = sorted(values)
    n = len(ordered)
    lo = ordered[0]
    hi = ordered[-1]
    raw: list[float] = []
    for index in range(1, max_prebins):
        quantile = index / max_prebins
        rank = math.ceil(quantile * n) - 1
        rank = min(max(rank, 0), n - 1)
        raw.append(ordered[rank])
    cuts: list[float] = []
    for cut in raw:
        if lo < cut < hi and (not cuts or cut != cuts[-1]):
            cuts.append(cut)
    return tuple(cuts)


def assign_numeric_bin(value: float, cuts: Sequence[float]) -> int:
    for index, cut in enumerate(cuts):
        if value <= cut:
            return index
    return len(cuts)


def _prefix_counts(
    values: Sequence[float],
    labels: Sequence[int],
    cuts: Sequence[float],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n_bins = len(cuts) + 1
    counts = [0] * n_bins
    events = [0] * n_bins
    for value, label in zip(values, labels, strict=True):
        index = assign_numeric_bin(value, cuts)
        counts[index] += 1
        events[index] += int(label)
    prefix_n = [0]
    prefix_e = [0]
    for count, event in zip(counts, events, strict=True):
        prefix_n.append(prefix_n[-1] + count)
        prefix_e.append(prefix_e[-1] + event)
    return tuple(prefix_n), tuple(prefix_e)


def _interval_stats(
    prefix_n: Sequence[int],
    prefix_e: Sequence[int],
    start: int,
    end: int,
) -> tuple[int, int, int]:
    count = prefix_n[end] - prefix_n[start]
    events = prefix_e[end] - prefix_e[start]
    return count, events, count - events


def marginal_iv(bin_events: Sequence[int], bin_counts: Sequence[int]) -> float:
    total_events = sum(bin_events)
    total_count = sum(bin_counts)
    total_negatives = total_count - total_events
    if total_events <= 0 or total_negatives <= 0:
        raise ScorecardError("marginal IV requires both classes among observed values")
    iv = 0.0
    for events, count in zip(bin_events, bin_counts, strict=True):
        negatives = count - events
        if events <= 0 or negatives <= 0:
            raise ScorecardError("marginal IV requires both classes in every ordinary bin")
        event_share = events / total_events
        nonevent_share = negatives / total_negatives
        iv += (event_share - nonevent_share) * math.log(event_share / nonevent_share)
    return iv


def _rates_nonincreasing(events: Sequence[int], counts: Sequence[int]) -> bool:
    previous = None
    for event, count in zip(events, counts, strict=True):
        if count <= 0:
            return False
        rate = event / count
        if previous is not None and rate > previous + 0.0:
            return False
        previous = rate
    return True


def _values_nonincreasing(values: Sequence[float]) -> bool:
    previous = None
    for value in values:
        if previous is not None and value > previous:
            return False
        previous = value
    return True


def _enumerate_partitions(n_prebins: int, n_groups: int) -> tuple[tuple[int, ...], ...]:
    if n_groups == 1:
        return ((n_prebins,),)
    partitions: list[tuple[int, ...]] = []

    def _walk(start: int, remaining: int, cuts: list[int]) -> None:
        if remaining == 1:
            partitions.append(tuple(cuts + [n_prebins]))
            return
        last_cut = n_prebins - remaining + 1
        for cut in range(start + 1, last_cut + 1):
            _walk(cut, remaining - 1, cuts + [cut])

    _walk(0, n_groups, [])
    return tuple(partitions)


def _bin_diagnostics(
    *,
    label: str,
    kind: str,
    count: int,
    events: int,
    prevalence: float,
    h: float,
    lower: float | None = None,
    upper: float | None = None,
) -> BinDiagnostics:
    rate = None if count == 0 else events / count
    return BinDiagnostics(
        label=label,
        kind=kind,
        n=count,
        events=events,
        negatives=count - events,
        event_rate=rate,
        smoothed_p=smoothed_probability(events, count, prevalence, h),
        woe=smoothed_woe(events, count, prevalence, h),
        lower=lower,
        upper=upper,
    )


def _select_numeric_partition(
    *,
    field_name: str,
    prefix_n: Sequence[int],
    prefix_e: Sequence[int],
    n_prebins: int,
    n_obs: int,
    settings: ScorecardSettings,
    prevalence: float,
) -> tuple[tuple[int, ...] | None, float | None, str | None]:
    min_count = max(1, _ceil_count(settings.min_share or 0.0, n_obs))
    min_events = int(settings.min_events or 0)
    min_negatives = int(settings.min_negatives or 0)
    max_bins = min(int(settings.max_ordinary_bins or 1), n_prebins)
    observed_events = prefix_e[-1]
    observed_negatives = prefix_n[-1] - observed_events
    if observed_events <= 0 or observed_negatives <= 0:
        return None, None, FALLBACK_SINGLE_CLASS_OBSERVED

    best: tuple[float, int, tuple[int, ...]] | None = None
    for n_groups in range(1, max_bins + 1):
        for ends in _enumerate_partitions(n_prebins, n_groups):
            starts = (0,) + ends[:-1]
            counts: list[int] = []
            events: list[int] = []
            feasible = True
            for start, end in zip(starts, ends, strict=True):
                count, event, negatives = _interval_stats(prefix_n, prefix_e, start, end)
                if (
                    count < min_count
                    or event < min_events
                    or negatives < min_negatives
                    or event <= 0
                    or negatives <= 0
                ):
                    feasible = False
                    break
                counts.append(count)
                events.append(event)
            if not feasible:
                continue
            if field_name == FICO_FIELD and not _rates_nonincreasing(events, counts):
                continue
            iv = marginal_iv(events, counts)
            if field_name == FICO_FIELD:
                woes = [
                    smoothed_woe(event, count, prevalence, settings.h)
                    for event, count in zip(events, counts, strict=True)
                ]
                if not _values_nonincreasing(woes):
                    continue
            candidate = (iv, n_groups, ends)
            if best is None:
                best = candidate
                continue
            best_iv, best_groups, best_ends = best
            if iv > best_iv or (
                iv == best_iv and (n_groups < best_groups or (n_groups == best_groups and ends < best_ends))
            ):
                best = candidate
    if best is None:
        return None, None, FALLBACK_INFEASIBLE
    return best[2], best[0], None


def _final_cuts_from_prebins(prebin_cuts: Sequence[float], ends: Sequence[int]) -> tuple[float, ...]:
    cuts: list[float] = []
    for end in ends[:-1]:
        if end <= 0 or end > len(prebin_cuts):
            raise ScorecardError("selected partition cut is invalid")
        cuts.append(prebin_cuts[end - 1])
    return tuple(cuts)


def _fit_numeric_field(
    name: str,
    values: Sequence[float | None],
    labels: Sequence[int],
    *,
    settings: ScorecardSettings,
    prevalence: float,
) -> FieldRepresentation:
    observed_values: list[float] = []
    observed_labels: list[int] = []
    missing_n = 0
    missing_events = 0
    for value, label in zip(values, labels, strict=True):
        if value is None:
            missing_n += 1
            missing_events += int(label)
        else:
            observed_values.append(value)
            observed_labels.append(int(label))
    missing = None
    if missing_n:
        missing = _bin_diagnostics(
            label=MISSING_TOKEN,
            kind="missing",
            count=missing_n,
            events=missing_events,
            prevalence=prevalence,
            h=settings.h,
        )
    if not observed_values:
        return FieldRepresentation(
            name=name,
            kind="numeric",
            fallback_reason=FALLBACK_NO_OBSERVED,
            prebin_cuts=(),
            prebin_counts=(),
            final_cuts=(),
            selected_prebin_ends=(),
            bins=(),
            missing=missing,
            observed_n=0,
            observed_events=0,
            observed_min=None,
            observed_max=None,
            training_levels=(),
            iv=None,
            empirical_rates_nonincreasing=None,
            smoothed_evidence_nonincreasing=None,
            n_missing=missing_n,
        )

    prebin_cuts = _quantile_cuts(observed_values, settings.max_prebins)
    prefix_n, prefix_e = _prefix_counts(observed_values, observed_labels, prebin_cuts)
    n_prebins = len(prebin_cuts) + 1
    prebin_counts = tuple(
        (prefix_n[index + 1] - prefix_n[index], prefix_e[index + 1] - prefix_e[index])
        for index in range(n_prebins)
    )
    ends, iv, fallback = _select_numeric_partition(
        field_name=name,
        prefix_n=prefix_n,
        prefix_e=prefix_e,
        n_prebins=n_prebins,
        n_obs=len(observed_values),
        settings=settings,
        prevalence=prevalence,
    )
    observed_min = min(observed_values)
    observed_max = max(observed_values)
    if fallback is not None or ends is None:
        return FieldRepresentation(
            name=name,
            kind="numeric",
            fallback_reason=fallback,
            prebin_cuts=prebin_cuts,
            prebin_counts=prebin_counts,
            final_cuts=(),
            selected_prebin_ends=(),
            bins=(),
            missing=missing,
            observed_n=len(observed_values),
            observed_events=sum(observed_labels),
            observed_min=observed_min,
            observed_max=observed_max,
            training_levels=(),
            iv=None,
            empirical_rates_nonincreasing=None,
            smoothed_evidence_nonincreasing=None,
            n_missing=missing_n,
        )

    starts = (0,) + ends[:-1]
    final_cuts = _final_cuts_from_prebins(prebin_cuts, ends)
    bins: list[BinDiagnostics] = []
    events_list: list[int] = []
    counts_list: list[int] = []
    for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
        count, events, _negatives = _interval_stats(prefix_n, prefix_e, start, end)
        lower = None if index == 0 else final_cuts[index - 1]
        upper = None if index == len(ends) - 1 else final_cuts[index]
        bins.append(
            _bin_diagnostics(
                label=f"bin_{index}",
                kind="ordinary",
                count=count,
                events=events,
                prevalence=prevalence,
                h=settings.h,
                lower=lower,
                upper=upper,
            )
        )
        events_list.append(events)
        counts_list.append(count)
    woes = [item.woe for item in bins]
    empirical_ok = _rates_nonincreasing(events_list, counts_list)
    smoothed_ok = _values_nonincreasing(woes)
    if name == FICO_FIELD and (not empirical_ok or not smoothed_ok):
        raise ScorecardError("selected FICO partition failed a required trend check")
    return FieldRepresentation(
        name=name,
        kind="numeric",
        fallback_reason=None,
        prebin_cuts=prebin_cuts,
        prebin_counts=prebin_counts,
        final_cuts=final_cuts,
        selected_prebin_ends=ends,
        bins=tuple(bins),
        missing=missing,
        observed_n=len(observed_values),
        observed_events=sum(observed_labels),
        observed_min=observed_min,
        observed_max=observed_max,
        training_levels=(),
        iv=iv,
        empirical_rates_nonincreasing=empirical_ok if name == FICO_FIELD else None,
        smoothed_evidence_nonincreasing=smoothed_ok if name == FICO_FIELD else None,
        n_missing=missing_n,
    )


def _documented_levels(name: str, settings: ScorecardSettings) -> tuple[str, ...]:
    if name == "original_term":
        return tuple(str(item) for item in settings.term_vocabulary) + (OTHER_TERM_TOKEN,)
    if name == "loan_purpose":
        return PURPOSE_LEVELS
    if name == "occupancy_status":
        return OCCUPANCY_LEVELS
    if name == "borrower_count":
        return BORROWER_LEVELS
    if name == "entry_age":
        return AGE_BANDS
    raise ScorecardError("unknown categorical field")


def _fit_categorical_field(
    name: str,
    levels: Sequence[str],
    labels: Sequence[int],
    *,
    settings: ScorecardSettings,
    prevalence: float,
) -> FieldRepresentation:
    documented = _documented_levels(name, settings)
    counts = {level: 0 for level in documented}
    events = {level: 0 for level in documented}
    missing_n = 0
    missing_events = 0
    for level, label in zip(levels, labels, strict=True):
        if level == MISSING_TOKEN:
            missing_n += 1
            missing_events += int(label)
            continue
        if level not in counts:
            counts[level] = 0
            events[level] = 0
        counts[level] += 1
        events[level] += int(label)
    bins: list[BinDiagnostics] = []
    training_levels: list[str] = []
    for level in list(documented) + [item for item in counts if item not in documented]:
        count = counts.get(level, 0)
        if count == 0:
            continue
        training_levels.append(level)
        bins.append(
            _bin_diagnostics(
                label=level,
                kind="ordinary",
                count=count,
                events=events[level],
                prevalence=prevalence,
                h=settings.h,
            )
        )
    missing = None
    if missing_n:
        missing = _bin_diagnostics(
            label=MISSING_TOKEN,
            kind="missing",
            count=missing_n,
            events=missing_events,
            prevalence=prevalence,
            h=settings.h,
        )
    fallback = None
    if not training_levels:
        fallback = FALLBACK_NO_OBSERVED
    return FieldRepresentation(
        name=name,
        kind="categorical",
        fallback_reason=fallback,
        prebin_cuts=(),
        prebin_counts=(),
        final_cuts=(),
        selected_prebin_ends=(),
        bins=tuple(bins),
        missing=missing,
        observed_n=sum(counts.values()),
        observed_events=sum(events.values()),
        observed_min=None,
        observed_max=None,
        training_levels=tuple(training_levels),
        iv=None,
        empirical_rates_nonincreasing=None,
        smoothed_evidence_nonincreasing=None,
        n_missing=missing_n,
    )


def _require_aligned_training(
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, Any]],
    labels: Sequence[int],
) -> tuple[tuple[KeyRow, ...], tuple[dict[str, str], ...], tuple[int, ...]]:
    try:
        validated_keys, validated_predictors = validate_estimator_matrix(
            keys, predictors, labels=labels
        )
    except EstimatorContractError as exc:
        raise ScorecardError(str(exc)) from exc
    if any(label not in {0, 1} for label in labels):
        raise ScorecardError("fitting target must be a resolved binary label")
    if len(set(labels)) < 2:
        raise ScorecardError("training target does not contain both classes")
    return validated_keys, validated_predictors, tuple(int(label) for label in labels)


def fit_scorecard_representation(
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, Any]],
    labels: Sequence[int],
    settings: ScorecardSettings | None = None,
) -> ScorecardRepresentation:
    recipe = ScorecardSettings() if settings is None else settings
    _keys, rows, target = _require_aligned_training(keys, predictors, labels)
    parsed = [parse_predictor_row(row, term_vocabulary=recipe.term_vocabulary) for row in rows]
    n_rows = len(target)
    n_events = sum(target)
    prevalence = n_events / n_rows
    fields: list[FieldRepresentation] = []
    for name in PREDICTOR_FIELDS:
        if name in NUMERIC_FIELDS:
            fields.append(
                _fit_numeric_field(
                    name,
                    [row.numeric[name] for row in parsed],
                    target,
                    settings=recipe,
                    prevalence=prevalence,
                )
            )
        else:
            fields.append(
                _fit_categorical_field(
                    name,
                    [row.categorical[name] for row in parsed],
                    target,
                    settings=recipe,
                    prevalence=prevalence,
                )
            )
    return ScorecardRepresentation(
        settings=recipe,
        n_rows=n_rows,
        n_events=n_events,
        prevalence=prevalence,
        fields=tuple(fields),
    )


def _lookup_numeric_woe(field: FieldRepresentation, value: float | None) -> float:
    if value is None:
        if field.missing is None:
            return 0.0
        return field.missing.woe
    if field.fallback_reason is not None or not field.bins:
        return 0.0
    index = assign_numeric_bin(value, field.final_cuts)
    if index < 0 or index >= len(field.bins):
        raise ScorecardError("numeric bin assignment is out of range")
    return field.bins[index].woe


def _lookup_categorical_woe(field: FieldRepresentation, level: str) -> float:
    if level == MISSING_TOKEN:
        if field.missing is None:
            return 0.0
        return field.missing.woe
    for item in field.bins:
        if item.label == level:
            return item.woe
    return 0.0


def encode_evidence_row(
    representation: ScorecardRepresentation,
    row: Mapping[str, Any],
) -> tuple[float, ...]:
    parsed = parse_predictor_row(row, term_vocabulary=representation.settings.term_vocabulary)
    values: list[float] = []
    for field in representation.fields:
        if field.kind == "numeric":
            values.append(_lookup_numeric_woe(field, parsed.numeric[field.name]))
        else:
            values.append(_lookup_categorical_woe(field, parsed.categorical[field.name]))
    return tuple(values)


def encode_evidence_matrix(
    representation: ScorecardRepresentation,
    predictors: Sequence[Mapping[str, Any]],
) -> tuple[tuple[float, ...], ...]:
    return tuple(encode_evidence_row(representation, row) for row in predictors)


def support_report(
    representation: ScorecardRepresentation,
    predictors: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    parsed_rows = [
        parse_predictor_row(row, term_vocabulary=representation.settings.term_vocabulary)
        for row in predictors
    ]
    fields: dict[str, dict[str, int]] = {}
    for field in representation.fields:
        missing = 0
        out_of_range = 0
        unseen = 0
        rare = 0
        for parsed in parsed_rows:
            if field.kind == "numeric":
                value = parsed.numeric[field.name]
                if value is None:
                    missing += 1
                    continue
                if field.observed_min is not None and field.observed_max is not None:
                    if value < field.observed_min or value > field.observed_max:
                        out_of_range += 1
                elif field.observed_n == 0:
                    unseen += 1
            else:
                level = parsed.categorical[field.name]
                if level == MISSING_TOKEN:
                    missing += 1
                    continue
                match = next((item for item in field.bins if item.label == level), None)
                if match is None:
                    unseen += 1
                elif match.n < 5:
                    rare += 1
        fields[field.name] = {
            "missing": missing,
            "out_of_training_range": out_of_range,
            "unseen_valid": unseen,
            "rare_training_level": rare,
        }
    return {"n_rows": len(parsed_rows), "fields": fields}


def _representation_payload(representation: ScorecardRepresentation) -> dict[str, Any]:
    payload_fields = []
    for field in representation.fields:
        payload_fields.append(
            {
                "name": field.name,
                "fallback_reason": field.fallback_reason,
                "prebin_cuts": list(field.prebin_cuts),
                "final_cuts": list(field.final_cuts),
                "selected_prebin_ends": list(field.selected_prebin_ends),
                "woe": [item.woe for item in field.bins],
                "missing_woe": None if field.missing is None else field.missing.woe,
            }
        )
    return {
        "scorecard_version": SCORECARD_VERSION,
        "prevalence": representation.prevalence,
        "n_rows": representation.n_rows,
        "n_events": representation.n_events,
        "fields": payload_fields,
        "settings": representation.settings.as_mapping(),
    }


@dataclass(frozen=True)
class FittedScorecard:
    representation: ScorecardRepresentation
    intercept: float
    coef: tuple[float, ...]
    candidate: CandidateIdentity
    update_year: int
    preprocessing_ref: ArtifactRef
    base_ref: ArtifactRef
    fit_diagnostics: dict[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "coef", tuple(float(value) for value in self.coef))
        object.__setattr__(self, "intercept", float(self.intercept))
        object.__setattr__(self, "fit_diagnostics", dict(self.fit_diagnostics))
        if len(self.coef) != len(PREDICTOR_FIELDS):
            raise ScorecardError("fitted coefficients are not aligned with the feature order")
        if self.coef[FICO_INDEX] < 0.0:
            raise ScorecardError("FICO evidence coefficient violated the nonnegative bound")

    @property
    def identity(self) -> CandidateIdentity:
        return self.candidate

    @property
    def fit_ref(self) -> UpdateFitRef:
        return self.raw_fit_ref()

    def raw_fit_ref(self) -> UpdateFitRef:
        return UpdateFitRef(
            lineage=self.candidate.lineage,
            candidate=self.candidate,
            update_year=self.update_year,
            preprocessing=self.preprocessing_ref,
            base=self.base_ref,
            mapping_variant="raw",
            calibration_scenario="resolved_only",
            mapping=None,
        )

    def signed_contributions(self, row: Mapping[str, Any]) -> tuple[float, ...]:
        evidence = encode_evidence_row(self.representation, row)
        return tuple(coef * value for coef, value in zip(self.coef, evidence, strict=True))

    def reconstruct_margin(self, row: Mapping[str, Any]) -> float:
        return self.intercept + sum(self.signed_contributions(row))

    def fico_signed_contributions(self) -> tuple[tuple[str, float], ...]:
        field = self.representation.field(FICO_FIELD)
        coef = self.coef[FICO_INDEX]
        return tuple((item.label, coef * item.woe) for item in field.bins)

    def predict_margins(
        self,
        keys: Sequence[KeyRow],
        predictors: Sequence[Mapping[str, str]],
    ) -> tuple[float, ...]:
        try:
            validated_keys, validated_predictors = validate_estimator_matrix(keys, predictors)
        except EstimatorContractError as exc:
            raise ScorecardError(str(exc)) from exc
        del validated_keys
        margins = [self.reconstruct_margin(row) for row in validated_predictors]
        try:
            return validate_margins(margins, len(validated_predictors))
        except EstimatorContractError as exc:
            raise ScorecardError(str(exc)) from exc


def _fit_logit_helper(X: Sequence[Sequence[float]], y: Sequence[int], settings: ScorecardSettings):
    try:
        from credit_risk.predictive_benchmark.m22_logit import fit_logit
    except ImportError as exc:
        raise RuntimeError("shared logit helper is unavailable") from exc
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("numpy is required to call the shared logit helper") from exc
    design = np.asarray(X, dtype=float)
    target = np.asarray(y, dtype=float)
    if design.ndim != 2 or design.shape[1] != len(PREDICTOR_FIELDS):
        raise ScorecardError("evidence matrix is not aligned with the feature order")
    if not np.isfinite(design).all():
        raise ScorecardError("evidence matrix contains non-finite values")
    return fit_logit(
        design,
        target,
        l2=settings.l2,
        nonnegative=(FICO_INDEX,),
        max_iter=settings.max_iter,
        tol=settings.tol,
    )


def fit_scorecard(
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, Any]],
    labels: Sequence[int],
    *,
    lineage: DataLineage,
    update_year: int,
    settings: ScorecardSettings | None = None,
) -> FittedScorecard:
    recipe = ScorecardSettings() if settings is None else settings
    representation = fit_scorecard_representation(keys, predictors, labels, recipe)
    design = encode_evidence_matrix(representation, predictors)
    fitted = _fit_logit_helper(design, labels, recipe)
    coef = tuple(float(value) for value in fitted.coef)
    candidate = CandidateIdentity(
        family=FAMILY,
        specification=SPECIFICATION,
        settings=recipe.versioned(),
        seed=recipe.seed,
        lineage=lineage,
    )
    preprocessing = make_artifact_ref(
        "preprocessing",
        candidate.candidate_id,
        update_year,
        digest_payload(_representation_payload(representation)),
    )
    base = make_artifact_ref(
        "base",
        candidate.candidate_id,
        update_year,
        float(fitted.intercept),
        list(coef),
        preprocessing.token,
    )
    diagnostics = {
        "scorecard_version": SCORECARD_VERSION,
        "prevalence": representation.prevalence,
        "n_rows": representation.n_rows,
        "n_events": representation.n_events,
        "feature_order": list(PREDICTOR_FIELDS),
        "fico_index": FICO_INDEX,
        "fico_coefficient": coef[FICO_INDEX],
        "fico_bound_active": coef[FICO_INDEX] <= 0.0,
        "helper": dict(fitted.diagnostics),
        "fallback_reasons": {
            field.name: field.fallback_reason for field in representation.fields
        },
        "ltv_special_cuts": False,
    }
    model = FittedScorecard(
        representation=representation,
        intercept=float(fitted.intercept),
        coef=coef,
        candidate=candidate,
        update_year=update_year,
        preprocessing_ref=preprocessing,
        base_ref=base,
        fit_diagnostics=diagnostics,
    )
    contributions = model.fico_signed_contributions()
    signed = [value for _label, value in contributions]
    if signed and not _values_nonincreasing(signed):
        raise ScorecardError("fitted FICO signed contributions are not nonincreasing")
    return model


def fit_scorecard_from_training(
    access: BenchmarkAccess,
    update_year: int,
    *,
    settings: ScorecardSettings | None = None,
) -> FittedScorecard:
    batch = access.training(update_year)
    if not isinstance(batch, FittingBatch) or batch.operation != "training":
        raise ScorecardError("scorecard fitting requires the training route")
    target = fitting_target(batch)
    return fit_scorecard(
        batch.keys,
        batch.predictors,
        target,
        lineage=access.lineage,
        update_year=update_year,
        settings=settings,
    )
