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
    _normalize_close_trade_comment,
    _normalize_trade_comment,
)
from mtdata.core.trading.time import (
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

    def test_a_long_comment_is_cut_to_what_the_package_accepts(self):
        long = "a" * 50
        result = _normalize_trade_comment(long, default="x")
        assert len(result) == 29

    def test_empty_default_falls_back_to_mtdata(self):
        result = _normalize_trade_comment(None, default="")
        assert result == "mtdata"


class TestNormalizeCloseTradeComment:

    def test_truncation_at_close_limit(self):
        result = _normalize_close_trade_comment("a" * 50)
        assert len(result) == 24

    def test_comment_row_metadata_marks_only_limit_length_as_truncated(self):
        # place-6: MetaTrader stores comments as they were sent, so nobody can tell by the length that something is missing.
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

    @pytest.mark.parametrize("token", ["GTC"])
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

    def test_string_negative_numeric(self):
        with pytest.raises(PendingExpirationValidationError):
            _normalize_pending_expiration("-1")

    def test_unsupported_type_raises(self):
        with pytest.raises(TypeError, match="Unsupported expiration type"):
            _normalize_pending_expiration([1, 2, 3])

    def test_string_inf_rejected(self):
        with pytest.raises(PendingExpirationValidationError):
            _normalize_pending_expiration("inf")

    def test_quoted_gtc(self):
        val, explicit = _normalize_pending_expiration('"GTC"')
        assert val is None and explicit is True
