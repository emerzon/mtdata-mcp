"""Tests for account-level risk gate."""

from types import SimpleNamespace

from mtdata.core.trading.safety import _evaluate_account_risk_gate
from mtdata.shared.trade_limits import TradeLimits

# ---------------------------------------------------------------------------
# No-limits pass-through
# ---------------------------------------------------------------------------

def test_empty_limits_returns_none():
    limits = TradeLimits()
    assert _evaluate_account_risk_gate(limits) is None


# ---------------------------------------------------------------------------
# Margin level
# ---------------------------------------------------------------------------

def test_margin_level_blocks_low():
    limits = TradeLimits(min_margin_level_pct=200.0)
    acct = SimpleNamespace(margin_level=150.0, profit=0.0)
    result = _evaluate_account_risk_gate(limits, account_info=acct)
    assert result is not None
    assert "margin level" in result["violations"][0].lower()


def test_margin_level_allows_sufficient():
    limits = TradeLimits(min_margin_level_pct=200.0)
    acct = SimpleNamespace(margin_level=300.0, profit=0.0)
    assert _evaluate_account_risk_gate(limits, account_info=acct) is None


def test_margin_level_no_account_info_fails_closed():
    limits = TradeLimits(min_margin_level_pct=200.0)
    result = _evaluate_account_risk_gate(limits, account_info=None)

    assert result is not None
    assert result["error_code"] == "account_snapshot_unavailable"
    assert "snapshot is unavailable" in result["violations"][0].lower()


def test_floating_loss_without_profit_field_fails_closed():
    limits = TradeLimits(max_floating_loss=500.0)
    result = _evaluate_account_risk_gate(limits, account_info=SimpleNamespace())

    assert result is not None
    assert result["error_code"] == "account_snapshot_incomplete"
    assert "snapshot is incomplete" in result["violations"][0].lower()


def test_margin_level_allows_flat_account_with_zero_margin_level():
    """MT5 reports margin_level=0 with no open margin; treat as N/A, not low."""
    limits = TradeLimits(min_margin_level_pct=200.0)
    acct = SimpleNamespace(margin_level=0.0, margin=0.0, profit=0.0)
    assert _evaluate_account_risk_gate(limits, account_info=acct) is None


def test_margin_level_blocks_low_level_when_margin_is_used():
    limits = TradeLimits(min_margin_level_pct=200.0)
    acct = SimpleNamespace(margin_level=150.0, margin=500.0, profit=-50.0)
    result = _evaluate_account_risk_gate(limits, account_info=acct)
    assert result is not None
    assert "margin level" in result["violations"][0].lower()


# ---------------------------------------------------------------------------
# Floating loss
# ---------------------------------------------------------------------------

def test_floating_loss_blocks_excessive():
    limits = TradeLimits(max_floating_loss=500.0)
    acct = SimpleNamespace(margin_level=500.0, profit=-750.0)
    result = _evaluate_account_risk_gate(limits, account_info=acct)
    assert result is not None
    assert "floating loss" in result["violations"][0].lower()


def test_floating_loss_allows_within_limit():
    limits = TradeLimits(max_floating_loss=500.0)
    acct = SimpleNamespace(margin_level=500.0, profit=-200.0)
    assert _evaluate_account_risk_gate(limits, account_info=acct) is None


def test_floating_loss_ignores_positive_profit():
    limits = TradeLimits(max_floating_loss=500.0)
    acct = SimpleNamespace(margin_level=500.0, profit=10000.0)
    assert _evaluate_account_risk_gate(limits, account_info=acct) is None


# ---------------------------------------------------------------------------
# Total exposure
# ---------------------------------------------------------------------------

def test_exposure_blocks_over_limit():
    limits = TradeLimits(max_total_exposure_lots=5.0)
    result = _evaluate_account_risk_gate(
        limits, projected_exposure_lots=6.0,
    )
    assert result is not None
    assert "exposure" in result["violations"][0].lower()


def test_exposure_allows_within_limit():
    limits = TradeLimits(max_total_exposure_lots=5.0)
    assert _evaluate_account_risk_gate(
        limits, projected_exposure_lots=4.5,
    ) is None


# ---------------------------------------------------------------------------
# Multiple violations
# ---------------------------------------------------------------------------

def test_multiple_violations():
    limits = TradeLimits(min_margin_level_pct=300.0, max_floating_loss=100.0, max_total_exposure_lots=1.0)
    acct = SimpleNamespace(margin_level=100.0, profit=-500.0)
    result = _evaluate_account_risk_gate(
        limits, account_info=acct, projected_exposure_lots=3.0,
    )
    assert result is not None
    assert len(result["violations"]) == 3
    assert "account risk gate" in result["error"].lower()
