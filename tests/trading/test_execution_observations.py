from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core.trading import comments, common, validation


@pytest.mark.parametrize("code", [10009.1, "10009.000000000000000001", float("inf"), True, None])
def test_malformed_broker_response_cannot_confirm_execution(code):
    broker = SimpleNamespace(TRADE_RETCODE_DONE=10009)
    assert not validation._retcode_is_accepted(broker, code)
    assert validation._trade_execution_status(broker, code) == "rejected"
    assert common._retcode_name(broker, code) is None
    assert validation._safe_int_attr(SimpleNamespace(retcode=code), "retcode", -1) == -1


@pytest.mark.parametrize("code,expected", [("10008", "queued"), (10009, "complete"), (10010., "partial")])
def test_broker_response_classification_agrees_with_acceptance(code, expected):
    broker = SimpleNamespace()
    assert validation._retcode_is_accepted(broker, code)
    assert validation._trade_execution_status(broker, code) == expected


@pytest.mark.parametrize("code,message", [
    (10012, "Timeout"), (10012, "Invalid comment"), (10016, "Invalid stops"),
    (10013, "Invalid volume"), (10013, "Invalid price; comment accepted"),
    (10013.2, "Invalid comment"), (None, "Invalid comment"),
])
def test_sticky_comment_error_never_resubmits_an_unrelated_or_ambiguous_send(code, message):
    first = SimpleNamespace(retcode=code, comment=message)
    broker = SimpleNamespace(
        order_send=Mock(return_value=first), last_error=lambda: (1, 'Invalid "comment" argument'),
    )
    result, fallback, last_error = comments._send_order_with_comment_fallback(broker, {"comment": "close"})
    assert result is first
    assert fallback is None
    assert last_error[1] == 'Invalid "comment" argument'
    broker.order_send.assert_called_once()
