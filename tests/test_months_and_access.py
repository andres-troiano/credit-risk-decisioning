from credit_risk.core.access import freeze_access_config, latest_allowed_decision
from credit_risk.core.months import Month, parse_yyyymm


def test_month_add_crosses_year() -> None:
    assert Month(2015, 1).add(24).iso() == "2017-01"
    assert Month(2020, 12).add(-27).iso() == "2018-09"
    assert Month(2018, 9).add(24).iso() == "2020-09"


def test_parse_yyyymm_rejects_invalid() -> None:
    assert parse_yyyymm("201513") is None
    assert parse_yyyymm("2015-1") is None
    assert parse_yyyymm("201501").iso() == "2015-01"


def test_latest_decision_zero_lag_and_allowance() -> None:
    coverage = Month(2020, 12)
    assert latest_allowed_decision(coverage_end=coverage, allowance_months=0).iso() == "2018-12"
    assert latest_allowed_decision(coverage_end=coverage, allowance_months=3).iso() == "2018-09"


def test_earlier_coverage_tightens() -> None:
    coverage = Month(2020, 6)
    assert latest_allowed_decision(coverage_end=coverage, allowance_months=3).iso() == "2018-06"


def test_frozen_config_records_allowance_role() -> None:
    config = freeze_access_config(
        coverage_end=Month(2020, 12),
        coverage_basis="test",
        allowance_months=3,
    )
    assert config.latest_allowed_decision == "2018-09"
    assert config.extraction_allowance_role == "provisional_extraction_allowance"
    assert config.horizon_months == 24
    assert config.index_version == "m0.1-entry-v2"
