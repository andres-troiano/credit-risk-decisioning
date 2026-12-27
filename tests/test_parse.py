from credit_risk.core.parse import ParseError, parse_record, split_fields


def test_split_preserves_empty_and_leading_zeros() -> None:
    fields = split_fields("0700|021||XX|")
    assert fields == ("0700", "021", "", "XX", "")


def test_parse_rejects_wrong_count_without_row_text() -> None:
    raw = b"SECRETKEY|201501|too-few\n"
    try:
        parse_record(
            raw,
            expected_fields=35,
            line_number=4,
            file_role="performance",
            vintage=2014,
        )
    except ParseError as exc:
        message = str(exc)
        assert "SECRETKEY" not in message
        assert "too-few" not in message
        assert "line 4" in message
        assert "observed 3" in message
    else:
        raise AssertionError("expected ParseError")
