"""Tests for comments and expiration handling in mtdata.core.trading.

Covers:
- _normalize_trade_comment (pure)
- _normalize_close_trade_comment (pure)
- _normalize_pending_expiration (mixed)
"""

import importlib
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# conftest.py installs this stand-in for every test of this file.
_mt5_stub = MagicMock()
_mt5_stub.ORDER_TYPE_BUY = 0
_mt5_stub.ORDER_TYPE_SELL = 1
_mt5_stub.ORDER_TYPE_BUY_LIMIT = 2
_mt5_stub.ORDER_TYPE_SELL_LIMIT = 3
_mt5_stub.ORDER_TYPE_BUY_STOP = 4
_mt5_stub.ORDER_TYPE_SELL_STOP = 5
_mt5_stub.TRADE_ACTION_DEAL = 1
_mt5_stub.TRADE_ACTION_PENDING = 5
_mt5_stub.TRADE_ACTION_SLTP = 6
_mt5_stub.TRADE_ACTION_MODIFY = 7
_mt5_stub.TRADE_ACTION_REMOVE = 8
_mt5_stub.TRADE_RETCODE_DONE = 10009
_mt5_stub.ORDER_TIME_GTC = 0
_mt5_stub.ORDER_TIME_SPECIFIED = 2
_mt5_stub.ORDER_FILLING_IOC = 1
_mt5_stub.POSITION_TYPE_BUY = 0
_mt5_stub.POSITION_TYPE_SELL = 1

from mtdata.core.trading.comments import (
    _comment_row_metadata,
    _invalid_comment_error_text,
    _normalize_close_trade_comment,
    _normalize_trade_comment,
    _send_order_with_comment_fallback,
)
from mtdata.core.trading.time import (
    _GTC_EXPIRATION_TOKENS,
    PendingExpirationValidationError,
    _normalize_pending_expiration,
)

# ===================================================================
# Helpers
# ===================================================================

# Patch MT5 connection helpers to avoid real terminal access in tests
@pytest.fixture(autouse=True)
def _bypass_auto_connect(monkeypatch):
    """Neutralize MT5 connection guards so no real terminal access is needed."""
    passthrough = lambda fn=None, **kw: fn if fn else (lambda f: f)
    monkeypatch.setattr("mtdata.core.trading.gateway.ensure_mt5_connection_or_raise", lambda: None)
    monkeypatch.setattr("mtdata.core.trading.gateway.ensure_mt5_connection_or_raise", lambda: None)
    for module_name in [
        "mtdata.core.trading.account",
        "mtdata.core.trading.execution",
        "mtdata.core.trading.orders",
        "mtdata.core.trading.positions",
        "mtdata.core.trading.risk",
        "mtdata.core.trading.validation",
    ]:
        module = importlib.import_module(module_name)
        if hasattr(module, "ensure_mt5_connection_or_raise"):
            monkeypatch.setattr(f"{module_name}.ensure_mt5_connection_or_raise", lambda: None)
    return passthrough


# ===================================================================
#  _normalize_trade_comment (pure)
# ===================================================================

class TestNormalizeTradeComment:

    def test_default_used_when_empty(self):
        assert _normalize_trade_comment("", default="MyDef") == "MyDef"

    def test_none_uses_default(self):
        assert _normalize_trade_comment(None, default="MyDef") == "MyDef"

    def test_custom_comment(self):
        assert _normalize_trade_comment("hello", default="x") == "hello"

    def test_suffix_appended(self):
        assert _normalize_trade_comment("base", default="x", suffix="!") == "base!"

    def test_truncation_at_31(self):
        long = "a" * 50
        result = _normalize_trade_comment(long, default="x")
        assert len(result) == 31

    def test_suffix_truncation(self):
        base = "a" * 30
        result = _normalize_trade_comment(base, default="x", suffix="XX")
        assert len(result) <= 31

    def test_empty_default_falls_back_to_mtdata(self):
        result = _normalize_trade_comment(None, default="")
        assert result == "mtdata"


class TestNormalizeCloseTradeComment:

    def test_truncation_at_close_limit(self):
        result = _normalize_close_trade_comment("a" * 50)
        assert len(result) == 24

    def test_very_long_suffix(self):
        result = _normalize_trade_comment("b", default="x", suffix="S" * 40)
        assert result == "b" + ("S" * 30)

    def test_comment_row_metadata_marks_only_limit_length_as_truncated(self):
        short_meta = _comment_row_metadata("audit short")
        exact_limit_meta = _comment_row_metadata("x" * 31)

        assert short_meta["comment_may_be_truncated"] is False
        assert exact_limit_meta["comment_may_be_truncated"] is True

    def test_comment_row_metadata_keeps_literal_nan_comment(self):
        numeric_nan_meta = _comment_row_metadata(float("nan"))
        literal_nan_meta = _comment_row_metadata("nan")

        assert numeric_nan_meta == {}
        assert literal_nan_meta["comment_visible_length"] == 3
        assert literal_nan_meta["comment_may_be_truncated"] is False

    def test_successful_retcode_does_not_trigger_comment_retry(self):
        mt5 = MagicMock()
        mt5.TRADE_RETCODE_DONE = 10009
        result = SimpleNamespace(retcode=10009, comment="Done; original comment invalid format")
        mt5.order_send.return_value = result
        mt5.last_error.return_value = (0, "")

        returned, fallback, last_error = _send_order_with_comment_fallback(
            mt5,
            {"comment": "strategy_EURUSD"},
        )

        assert returned is result
        assert fallback is None
        assert last_error == (0, "")
        mt5.order_send.assert_called_once()

    def test_invalid_comment_text_ignores_successful_retcode(self):
        result = SimpleNamespace(retcode=10009, comment="Done; original comment invalid format")
        assert _invalid_comment_error_text(result, (0, "")) is None

    @pytest.mark.parametrize("retcode", [10008, 10010])
    def test_comment_fallback_stops_after_any_accepted_retcode(self, retcode):
        mt5 = MagicMock()
        mt5.TRADE_RETCODE_PLACED = 10008
        mt5.TRADE_RETCODE_DONE = 10009
        mt5.TRADE_RETCODE_DONE_PARTIAL = 10010
        rejected = SimpleNamespace(retcode=10013, comment="Invalid comment")
        accepted = SimpleNamespace(retcode=retcode, comment="accepted")
        mt5.order_send.side_effect = [rejected, accepted]
        mt5.last_error.return_value = (0, "")

        returned, fallback, _last_error = _send_order_with_comment_fallback(
            mt5,
            {"comment": "strategy_EURUSD"},
        )

        assert returned is accepted
        assert fallback["used"] is True
        assert mt5.order_send.call_count == 2

    def test_comment_fallback_does_not_retry_when_order_send_returns_none(self):
        mt5 = MagicMock()
        mt5.TRADE_RETCODE_DONE = 10009
        mt5.order_send.side_effect = [None, SimpleNamespace(retcode=10009, comment="done")]
        mt5.last_error.return_value = (1, 'Invalid "comment" argument')

        returned, fallback, _last_error = _send_order_with_comment_fallback(
            mt5,
            {"comment": "x" * 40},
        )

        assert returned is None
        assert fallback is None
        assert mt5.order_send.call_count == 1

    def test_comment_fallback_stops_when_secondary_send_returns_none(self):
        mt5 = MagicMock()
        mt5.TRADE_RETCODE_DONE = 10009
        rejected = SimpleNamespace(retcode=10013, comment="Invalid comment")
        would_be_done = SimpleNamespace(retcode=10009, comment="done")
        mt5.order_send.side_effect = [rejected, None, would_be_done]
        mt5.last_error.side_effect = [(0, ""), (1, "IPC timeout")]

        returned, fallback, last_error = _send_order_with_comment_fallback(
            mt5,
            {"comment": "strategy_EURUSD"},
        )

        assert returned is None
        assert fallback["error_code"] == "order_send_ambiguous"
        assert fallback["ambiguous"] is True
        assert fallback["strategies"] == ["minimal"]
        assert last_error == (1, "IPC timeout")
        assert mt5.order_send.call_count == 2

    def test_comment_fallback_stops_when_secondary_send_times_out(self):
        mt5 = MagicMock()
        mt5.TRADE_RETCODE_DONE = 10009
        mt5.TRADE_RETCODE_TIMEOUT = 10012
        rejected = SimpleNamespace(retcode=10013, comment="Invalid comment")
        timed_out = SimpleNamespace(retcode=10012, comment="Timeout")
        would_be_done = SimpleNamespace(retcode=10009, comment="done")
        mt5.order_send.side_effect = [rejected, timed_out, would_be_done]
        mt5.last_error.return_value = (1, 'Invalid "comment" argument')

        returned, fallback, _last_error = _send_order_with_comment_fallback(
            mt5,
            {"comment": "strategy_EURUSD"},
        )

        assert returned is timed_out
        assert fallback["error_code"] == "order_send_ambiguous"
        assert fallback["ambiguous"] is True
        assert fallback["strategies"] == ["minimal"]
        assert mt5.order_send.call_count == 2

    def test_comment_fallback_stops_after_unrelated_secondary_rejection(self):
        mt5 = MagicMock()
        mt5.TRADE_RETCODE_DONE = 10009
        rejected = SimpleNamespace(retcode=10013, comment="Invalid comment")
        invalid_stops = SimpleNamespace(retcode=10016, comment="Invalid stops")
        would_be_done = SimpleNamespace(retcode=10009, comment="done")
        mt5.order_send.side_effect = [rejected, invalid_stops, would_be_done]
        mt5.last_error.return_value = (1, 'Invalid "comment" argument')

        returned, fallback, _last_error = _send_order_with_comment_fallback(
            mt5,
            {"comment": "strategy_EURUSD"},
        )

        assert returned is invalid_stops
        assert fallback["used"] is False
        assert fallback["strategies"] == ["minimal"]
        assert "ambiguous" not in fallback
        assert mt5.order_send.call_count == 2

    def test_comment_fallback_advances_after_fresh_comment_rejection(self):
        mt5 = MagicMock()
        mt5.TRADE_RETCODE_DONE = 10009
        rejected = SimpleNamespace(retcode=10013, comment="Invalid comment")
        minimal_rejected = SimpleNamespace(retcode=10013, comment="Invalid comment")
        accepted = SimpleNamespace(retcode=10009, comment="done")
        mt5.order_send.side_effect = [rejected, minimal_rejected, accepted]
        mt5.last_error.return_value = (0, "")

        returned, fallback, _last_error = _send_order_with_comment_fallback(
            mt5,
            {"comment": "strategy_EURUSD"},
        )

        assert returned is accepted
        assert fallback["used"] is True
        assert fallback["strategy"] == "none"
        assert mt5.order_send.call_count == 3

    def test_invalid_comment_text_ignores_none_result(self):
        assert _invalid_comment_error_text(None, (1, 'Invalid "comment" argument')) is None


# ===================================================================
#  _normalize_pending_expiration (mixed: some paths need config mock)
# ===================================================================

class TestNormalizePendingExpiration:

    def test_none_not_explicit(self):
        val, explicit = _normalize_pending_expiration(None)
        assert val is None and explicit is False

    def test_empty_string_not_explicit(self):
        val, explicit = _normalize_pending_expiration("")
        assert val is None and explicit is False

    def test_whitespace_string_not_explicit(self):
        val, explicit = _normalize_pending_expiration("   ")
        assert val is None and explicit is False

    @pytest.mark.parametrize("token", list(_GTC_EXPIRATION_TOKENS))
    def test_gtc_tokens(self, token):
        val, explicit = _normalize_pending_expiration(token)
        assert val is None and explicit is True

    def test_gtc_case_insensitive(self):
        val, explicit = _normalize_pending_expiration("gtc")
        assert val is None and explicit is True

    def test_negative_number_rejected(self):
        with pytest.raises(PendingExpirationValidationError):
            _normalize_pending_expiration(-1)

    def test_zero_rejected(self):
        with pytest.raises(PendingExpirationValidationError):
            _normalize_pending_expiration(0)

    def test_inf_rejected(self):
        with pytest.raises(PendingExpirationValidationError):
            _normalize_pending_expiration(float("inf"))

    @patch("mtdata.core.trading.time._to_server_time_naive", side_effect=lambda dt: dt.replace(tzinfo=None) if dt.tzinfo else dt)
    def test_datetime_returns_timestamp(self, _mock):
        dt = datetime(2099, 6, 1, 12, 0, 0)
        val, explicit = _normalize_pending_expiration(dt)
        assert isinstance(val, int) and explicit is True

    @patch("mtdata.core.trading.time._to_server_time_naive", side_effect=lambda dt: dt.replace(tzinfo=None) if dt.tzinfo else dt)
    def test_positive_numeric_epoch(self, _mock):
        ts = 4083998400.0
        val, explicit = _normalize_pending_expiration(ts)
        assert isinstance(val, int) and explicit is True

    @patch("mtdata.core.trading.time._to_server_time_naive", side_effect=lambda dt: dt.replace(tzinfo=None) if dt.tzinfo else dt)
    def test_string_numeric_epoch(self, _mock):
        val, explicit = _normalize_pending_expiration("4083998400")
        assert isinstance(val, int) and explicit is True

    @patch("mtdata.core.trading.time._to_server_time_naive", side_effect=lambda dt: dt.replace(tzinfo=None) if dt.tzinfo else dt)
    def test_iso8601_string(self, _mock):
        val, explicit = _normalize_pending_expiration("2099-06-01T12:00:00")
        assert isinstance(val, int) and explicit is True

    def test_date_only_expiration_is_good_through_client_day(self):
        with patch(
            "mtdata.core.trading.time._to_server_time_naive",
            side_effect=lambda dt: dt,
        ), patch(
            "mtdata.core.trading.time._server_time_naive_to_mt5_timestamp",
            side_effect=lambda dt: int(dt.replace(tzinfo=timezone.utc).timestamp()),
        ):
            value, explicit = _normalize_pending_expiration("2099-08-20")

        assert explicit is True
        assert datetime.fromtimestamp(value, tz=timezone.utc) == datetime(
            2099,
            8,
            20,
            23,
            59,
            59,
            tzinfo=timezone.utc,
        )

    def test_string_negative_numeric(self):
        with pytest.raises(PendingExpirationValidationError):
            _normalize_pending_expiration("-1")

    def test_unsupported_type_raises(self):
        with pytest.raises(TypeError, match="Unsupported expiration type"):
            _normalize_pending_expiration([1, 2, 3])

    @patch("mtdata.core.trading.time._to_server_time_naive", side_effect=lambda dt: dt.replace(tzinfo=None) if dt.tzinfo else dt)
    def test_relative_time_30m(self, _mock):
        val, explicit = _normalize_pending_expiration("30m")
        assert isinstance(val, int) and explicit is True

    @patch("mtdata.core.trading.time._to_server_time_naive", side_effect=lambda dt: dt.replace(tzinfo=None) if dt.tzinfo else dt)
    def test_relative_time_in_2_hours(self, _mock):
        val, explicit = _normalize_pending_expiration("in 2 hours")
        assert isinstance(val, int) and explicit is True

    @patch("mtdata.core.trading.time._to_server_time_naive", side_effect=lambda dt: dt.replace(tzinfo=None) if dt.tzinfo else dt)
    def test_relative_time_1d(self, _mock):
        val, explicit = _normalize_pending_expiration("1d")
        assert isinstance(val, int) and explicit is True

    @patch("mtdata.core.trading.time._to_server_time_naive", side_effect=lambda dt: dt.replace(tzinfo=None) if dt.tzinfo else dt)
    def test_relative_time_seconds(self, _mock):
        val, explicit = _normalize_pending_expiration("60s")
        assert isinstance(val, int) and explicit is True

    @patch("mtdata.core.trading.time._to_server_time_naive", side_effect=lambda dt: dt.replace(tzinfo=None) if dt.tzinfo else dt)
    def test_relative_time_weeks(self, _mock):
        val, explicit = _normalize_pending_expiration("2w")
        assert isinstance(val, int) and explicit is True

    def test_string_inf_rejected(self):
        with pytest.raises(PendingExpirationValidationError):
            _normalize_pending_expiration("inf")

    def test_quoted_gtc(self):
        val, explicit = _normalize_pending_expiration('"GTC"')
        assert val is None and explicit is True
