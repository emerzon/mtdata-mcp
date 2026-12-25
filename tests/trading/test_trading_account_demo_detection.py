from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtdata.core.trading.common import _build_trade_preflight
from mtdata.core.trading.safety import (
    _account_is_demo,
    _guardrails_ignored_for_demo,
)
from mtdata.shared.trade_limits import TradeLimits


@pytest.mark.parametrize(
    ("account_info", "expected"),
    [
        (None, False),
        (SimpleNamespace(), False),
        (SimpleNamespace(trade_mode=None), False),
        (SimpleNamespace(trade_mode=0), True),
        (SimpleNamespace(trade_mode=1), False),
        (SimpleNamespace(trade_mode=2), False),
        (SimpleNamespace(trade_mode=" Demo "), True),
        (SimpleNamespace(trade_mode="real"), False),
        (SimpleNamespace(account_type="DEMO"), True),
        (SimpleNamespace(account_type="real", trade_mode=0), False),
        (SimpleNamespace(is_demo=True, account_type="real"), True),
        (SimpleNamespace(is_demo=False, trade_mode=0), False),
    ],
)
def test_account_demo_detection_is_conservative(account_info, expected: bool) -> None:
    assert _account_is_demo(account_info) is expected


@pytest.mark.parametrize("mode", [False, True, .5, -.125, "0", "not demo", 999, [], None])
def test_unverified_account_mode_cannot_enable_demo_exemption(mode):
    account = SimpleNamespace(trade_mode=mode)
    config = TradeLimits(guardrails_ignore_on_demo=True)
    assert not _guardrails_ignored_for_demo(config, account_info=account)
    result = _build_trade_preflight(SimpleNamespace(), account, SimpleNamespace())
    assert result["account_type"] is result["is_demo"] is result["is_live"] is None


@pytest.mark.parametrize("flag", [0, "false", 2])
def test_malformed_explicit_demo_flag_cannot_fall_through_to_trade_mode(flag):
    assert not _account_is_demo(SimpleNamespace(is_demo=flag, trade_mode=0))


def test_explicit_terminal_account_mode_precedes_missing_constant_fallback():
    terminal = SimpleNamespace(ACCOUNT_TRADE_MODE_REAL=0)
    result = _build_trade_preflight(terminal, SimpleNamespace(trade_mode=0), SimpleNamespace())
    assert result["is_live"] is True and result["is_demo"] is False
