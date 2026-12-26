"""One place to set the bars and the quote that every barrier tool sees."""

from types import SimpleNamespace

import pytest

from ._helpers import SHARED, bars


@pytest.fixture
def market(monkeypatch):
    """``market(frame, bid=..., ask=...)`` sets what the tools load. Without a quote they use the last close.

    ``commission`` is what past deals of the account have paid per fill in basis points, None if there are none.
    """
    state = SimpleNamespace(frame=bars([100.0] * 200), quote={}, loads=[], tick=0.0001, pip=0.0001, commission=0.0)

    def fetch(symbol, timeframe, count, **period):
        state.loads.append((count, period))
        return state.frame.iloc[-count:].copy()

    def quote(symbol):
        if not state.quote:
            return {"reference_usable_for_live": False}
        return {"reference_usable_for_live": True, "reference_price_stale": False, **state.quote}

    def fresh(frame, timeframe, *, symbol):
        return {"history_bars_used": len(frame), "history_policy_ok": True, "data_as_of": "2025-01-01T00:00Z"}

    def set_market(frame, *, bid=None, ask=None, tick=0.0001, pip=0.0001, commission=0.0, **age):
        state.frame, state.tick, state.pip, state.commission = frame, tick, pip, commission
        state.quote = {} if bid is None and ask is None else {"reference_bid": bid, "reference_ask": ask, **age}
        return state

    monkeypatch.setattr(f"{SHARED}._fetch_history", fetch)
    monkeypatch.setattr(f"{SHARED}._live_reference_time_context", quote)
    monkeypatch.setattr(f"{SHARED}._history_freshness_context", fresh)
    monkeypatch.setattr(f"{SHARED}._learned_commission", lambda symbol: state.commission)
    monkeypatch.setattr(f"{SHARED}._get_tick_size", lambda symbol: state.tick)
    monkeypatch.setattr(f"{SHARED}._get_pip_size", lambda symbol: state.pip)
    monkeypatch.setattr(f"{SHARED}._symbol_price_precision", lambda symbol: 5)
    monkeypatch.setattr(f"{SHARED}.resolve_forecast_symbol", lambda symbol: (symbol, None))
    set_market.state = state
    return set_market
