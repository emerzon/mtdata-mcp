"""Statistical engines for the advanced MT5-native analytics tools."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mtdata.analytics.requests import PortfolioRiskDecomposeRequest

from ..core.trading.sizing import PriceSensitivity, price_sensitivity
from ..core.trading.validation import snapshot_unavailable_error
from ..shared.constants import TIMEFRAME_SECONDS
from ..utils.coercion import finite_real, round_significant
from ..utils.market_metadata import build_tick_freshness_context
from ..utils.mt5 import broker_now_epoch, money_digits
from ..utils.quote import (
    enforce_quote_execution_readiness,
    positive_quote_value,
    resolve_quote_tick,
    tick_epoch,
    tick_value,
)
from ..utils.time import bar_close_epoch, format_epoch_utc
from .engine_common import (
    _mapping,
    _rates,
)
from .return_scenarios import (
    MIN_TAIL_OBSERVATIONS,
    FilteredHistory,
    asked_at,
    cover_same_period,
    default_lookback,
    filter_history,
    history_warnings,
    holding_period,
    shared_returns,
    stopped_trading,
    too_few_shared_bars,
    value_changes,
    window_returns,
)
from .tail_risk import empirical_loss_tail, tail_average

_MIN_RETURNS = 100


def _from_a_closed_market(mark: Dict[str, Any]) -> bool:
    """Whether a quote is the last one before the market closed. Nobody can get a newer one until it opens.

    That holds without a broker, too, as on many weekends. The answer warns about the lost connection anyway.
    """
    conflict = mark.get("quote_source_conflict")
    return (
        mark.get("market_status") == "closed" and not mark.get("timestamp_in_future") and mark.get("spread_valid") is True
        and not (isinstance(conflict, dict) and conflict.get("material") is not False)
    )


def _portfolio_mark_context(gateway: Any, positions: List[Dict[str, Any]]) -> Dict[str, Any]:
    contexts: List[Dict[str, Any]] = []
    valid_times: List[float] = []
    symbol_counts: Dict[str, int] = {}
    for row in positions:
        symbol = str(row.get("symbol") or "").strip()
        if not symbol:
            continue
        symbol_counts[symbol] = symbol_counts.get(symbol, 0) + 1
    for symbol, position_count in symbol_counts.items():
        try:
            raw_tick = gateway.symbol_info_tick(symbol)
        except Exception:
            raw_tick = None
        query_epoch = broker_now_epoch()
        tick, quote_source = resolve_quote_tick(
            gateway,
            symbol,
            raw_tick,
            now_epoch=query_epoch,
        )
        quote_epoch = tick_epoch(tick)
        observed_epoch = broker_now_epoch()
        freshness = build_tick_freshness_context(
            symbol,
            tick_epoch=quote_epoch,
            now_epoch=observed_epoch,
        )
        if quote_epoch is not None:
            try:
                valid_times.append(float(quote_epoch))
            except (TypeError, ValueError):
                pass
        if not freshness:
            freshness = {
                "data_stale": None,
                "usable_for_live_trading": False,
                "freshness_state": "unknown",
                "freshness_reason": "missing_tick_timestamp",
            }
        freshness["symbol"] = symbol
        freshness["positions"] = position_count
        freshness["quote_time"] = format_epoch_utc(quote_epoch)
        freshness.update(quote_source)
        bid = finite_real(tick_value(tick, "bid"))
        ask = finite_real(tick_value(tick, "ask"))
        freshness["bid"] = bid if bid is not None and bid > 0 else None
        freshness["ask"] = ask if ask is not None and ask > 0 else None
        enforce_quote_execution_readiness(
            freshness,
            bid=bid,
            ask=ask,
            quote_source_conflict=freshness.get("quote_source_conflict"),
        )
        if _from_a_closed_market(freshness):
            freshness.pop("warning", None)  # The closure explains the age, and the answer names it once.
        contexts.append(freshness)
    if not contexts:
        return {
            "valuation_time": None,
            "valuation_basis": "no_position_marks",
            "data_stale": None,
            "mark_freshness_status": "not_applicable",
            "marks_evaluated": 0,
            "unusable_marks": [],
            "mark_freshness": [],
        }
    live_ready = bool(contexts) and all(
        item.get("usable_for_live_trading") is True for item in contexts
    )
    stale_values = [item.get("data_stale") for item in contexts]
    data_stale = (
        True
        if any(value is True for value in stale_values)
        else False
        if all(value is False for value in stale_values)
        else None
    )
    return {
        "valuation_time": format_epoch_utc(min(valid_times)) if valid_times else None,
        "valuation_basis": (
            "live_position_marks_with_completed_bar_return_history"
            if live_ready
            else "stale_or_unverified_position_marks_with_completed_bar_return_history"
        ),
        "data_stale": data_stale,
        "usable_for_live_trading": live_ready,
        "marks_evaluated": len(contexts),
        "unusable_marks": [
            {
                "symbol": item.get("symbol"),
                "reason": (
                    "quote_source_conflict"
                    if isinstance(item.get("quote_source_conflict"), dict)
                    else item.get("freshness_reason") or "mark_not_live_ready"
                ),
            }
            for item in contexts
            if item.get("usable_for_live_trading") is not True
        ],
        "mark_freshness": contexts,
    }



def _portfolio_error(error: str, error_code: str, **extra: Any) -> Dict[str, Any]:
    return {"success": False, "error": error, "error_code": error_code, **extra}


def _equity_percent(value: float, equity: float) -> Optional[float]:
    """Only publish percentages representable in the response."""
    percent = finite_real(float(value) / equity * 100.0)
    return None if percent is None else round(percent, 4)


def _portfolio_model_context_for_detail(
    context: Dict[str, Any],
    detail: str,
) -> Dict[str, Any]:
    out = dict(context)
    if detail == "compact":
        marks = out.get("mark_freshness")
        if isinstance(marks, list):
            out["mark_freshness"] = [
                {
                    key: item.get(key)
                    for key in (
                        "symbol",
                        "quote_source_state",
                        "warning",
                    )
                    if item.get(key) not in (None, "")
                }
                for item in marks
                if isinstance(item, dict)
                and item.get("warning")
            ]
            if not out["mark_freshness"]:
                out.pop("mark_freshness", None)
    return out



def _position_side(row: Dict[str, Any], gateway: Any) -> Optional[str]:
    value = row.get("type")
    normalized = str(value).strip().lower()
    buy_values = {
        "buy",
        "long",
        "0",
        str(getattr(gateway, "POSITION_TYPE_BUY", 0)).strip().lower(),
    }
    sell_values = {
        "sell",
        "short",
        "1",
        str(getattr(gateway, "POSITION_TYPE_SELL", 1)).strip().lower(),
    }
    if normalized in buy_values:
        return "buy"
    if normalized in sell_values:
        return "sell"
    return None



def _position_sensitivity(
    gateway: Any, row: Dict[str, Any], mark: Dict[str, Any], symbol_info: Any = None,
) -> Tuple[Optional[PriceSensitivity], Optional[str]]:
    try:
        symbol = str(row.get("symbol") or "")
        volume = finite_real(row.get("volume"))
        side = _position_side(row, gateway)
        if side is None:
            return None, f"unknown position side: {row.get('type')!r}"
        price = finite_real(mark.get("bid" if side == "sell" else "ask"))
        if not symbol or volume is None or volume <= 0 or price is None or price <= 0:
            return None, "missing symbol, volume, or mark price"
        return price_sensitivity(
            gateway, symbol, symbol_info, side=side.upper(), volume=volume, price=price,
            opened=positive_quote_value(row.get("price_open")),
        ), None
    except Exception as exc:
        return None, str(exc)


def _nearest_broker_volume(
    requested: float,
    *,
    minimum: Optional[float],
    maximum: Optional[float],
    step: Optional[float],
) -> Optional[float]:
    """Return the closest positive volume that satisfies known broker bounds."""
    if step is None:
        candidate = requested
        if minimum is not None:
            candidate = max(candidate, minimum)
        if maximum is not None:
            candidate = min(candidate, maximum)
        return float(f"{candidate:.10f}") if candidate > 0.0 else None

    nearby_steps = {
        math.floor(requested / step),
        math.ceil(requested / step),
        round(requested / step),
    }
    if minimum is not None:
        nearby_steps.add(math.ceil(minimum / step - 1e-12))
    if maximum is not None:
        nearby_steps.add(math.floor(maximum / step + 1e-12))
    candidates = []
    for count in nearby_steps:
        candidate = float(f"{float(count) * step:.10f}")
        if candidate <= 0.0:
            continue
        if minimum is not None and candidate < minimum - 1e-12:
            continue
        if maximum is not None and candidate > maximum + 1e-12:
            continue
        candidates.append(candidate)
    if not candidates:
        return None
    return min(candidates, key=lambda value: (abs(value - requested), value))



def _validate_proposed_trade(
    gateway: Any,
    proposed: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Resolve a proposed trade and validate its volume before risk simulation."""
    from ..core.trading.validation import _validate_volume, coerce_finite_float
    from ..utils.mt5 import resolve_broker_symbol_name

    input_symbol = str(proposed.symbol)
    resolved_symbol = resolve_broker_symbol_name(input_symbol, gateway=gateway)
    try:
        symbol_info = gateway.symbol_info(resolved_symbol)
    except Exception:
        symbol_info = None
    if symbol_info is None:
        return None, _portfolio_error(
            f"Symbol {input_symbol!r} was not found by MT5.",
            "symbol_not_found",
            field="proposed_trade.symbol",
            symbol=input_symbol,
            remediation="Use symbols_list to discover the exact broker symbol name.",
        )

    volume, volume_error = _validate_volume(proposed.volume, symbol_info)
    if volume_error is not None:
        minimum = coerce_finite_float(getattr(symbol_info, "volume_min", None))
        maximum = coerce_finite_float(getattr(symbol_info, "volume_max", None))
        step = coerce_finite_float(getattr(symbol_info, "volume_step", None))
        minimum = minimum if minimum is not None and minimum > 0.0 else None
        maximum = maximum if maximum is not None and maximum > 0.0 else None
        step = step if step is not None and step > 0.0 else None
        requested = float(proposed.volume)
        nearest = _nearest_broker_volume(
            requested,
            minimum=minimum,
            maximum=maximum,
            step=step,
        )
        return None, _portfolio_error(
            (
                f"Invalid proposed_trade.volume for {resolved_symbol}: "
                f"{volume_error}."
            ),
            "invalid_proposed_trade_volume",
            field="proposed_trade.volume",
            symbol=resolved_symbol,
            requested_volume=requested,
            constraints={
                "volume_min": minimum,
                "volume_max": maximum,
                "volume_step": step,
            },
            nearest_valid_volume=nearest,
            remediation=(
                "Choose a lot size within the broker range and aligned to "
                "volume_step."
            ),
        )

    proposed_side = str(proposed.side)
    mark_price_basis = "ask" if proposed_side == "buy" else "bid"
    return {
        "symbol": resolved_symbol,
        "symbol_input": input_symbol,
        "side": proposed_side,
        "volume": float(volume),
        "mark_price_basis": mark_price_basis,
    }, None



def decompose_portfolio_risk(  # noqa: C901
    request: PortfolioRiskDecomposeRequest,
    gateway: Any,
) -> Dict[str, Any]:
    bar_seconds = TIMEFRAME_SECONDS[request.timeframe]
    lookback = request.lookback or default_lookback(bar_seconds)
    model_context: Dict[str, Any] = {
        "timeframe": request.timeframe,
        "horizon_bars": list(request.horizon_bars),
        "lookback": lookback,
        "confidence_levels": list(request.confidence),
        "completion_policy": "allow_partial" if request.allow_partial else "fail_closed",
    }
    if request.method == "filtered_historical":
        model_context.update(
            scenario_generation="filtered_historical_simulation",
            ewma_half_life=request.ewma_half_life,
            simulations=request.simulations,
            random_seed=request.seed,
        )
    else:
        model_context["scenario_generation"] = "historical_windows"
    proposed = request.proposed_trade
    proposed_validated: Optional[Dict[str, Any]] = None
    if proposed is not None:
        proposed_validated, proposed_error = _validate_proposed_trade(
            gateway,
            proposed,
        )
        if proposed_error is not None:
            return proposed_error
    account = None
    try:
        account_info = getattr(gateway, "account_info", None)
        if callable(account_info):
            account = account_info()
    except Exception:
        account = None
    equity = finite_real(getattr(account, "equity", None))
    equity_value = equity or 0.0

    def _money(value: Any) -> Optional[float]:
        amount = finite_real(value)
        return None if amount is None else round(amount, money_digits(account))

    position_rows = gateway.positions_get()
    if position_rows is None:
        return snapshot_unavailable_error(
            gateway, snapshot="positions", context="calculate portfolio exposure"
        )
    positions = [_mapping(row) for row in position_rows]
    base_position_count = len(positions)
    proposed_position = None
    if proposed_validated is not None:
        proposed_symbol = str(proposed_validated["symbol"])
        proposed_side = str(proposed_validated["side"])
        proposed_position = {
            "ticket": "proposed",
            "symbol": proposed_symbol,
            "type": getattr(gateway, "POSITION_TYPE_BUY", 0) if proposed_side == "buy" else getattr(gateway, "POSITION_TYPE_SELL", 1),
            "volume": proposed_validated["volume"],
        }
        positions.append(proposed_position)
    all_positions = list(positions)
    total_position_count = len(all_positions)
    requested_symbols = sorted(
        {
            str(row.get("symbol") or "")
            for row in all_positions
            if row.get("symbol")
        }
    )
    mark_context = _portfolio_mark_context(gateway, all_positions)
    # Freeze one resolved quote per symbol for readiness, P&L and margin.
    marks = {item["symbol"]: item for item in mark_context["mark_freshness"]}
    if proposed_validated is not None:
        mark = marks[proposed_validated["symbol"]]
        proposed_validated["mark_price"] = mark[proposed_validated["mark_price_basis"]]
        proposed_validated["quote_time"] = mark["quote_time"]
    model_context.update(mark_context)
    closed_marks = [item for item in marks.values() if _from_a_closed_market(item)]
    unusable_marks = [
        item for item in marks.values()
        if item.get("usable_for_live_trading") is not True and not _from_a_closed_market(item)
    ]
    unusable_mark_symbols = {item["symbol"] for item in unusable_marks}
    mark_omissions = [
        {
            "symbol": str(item.get("symbol") or ""),
            "stage": "mark_freshness",
            "reason": (
                "quote_source_conflict"
                if isinstance(item.get("quote_source_conflict"), dict)
                else item.get("spread_quality")
                if item.get("spread_valid") is False
                else item.get("usable_for_live_trading_basis")
                or item.get("freshness_reason")
                or "mark_not_live_ready"
            ),
            "freshness_state": item.get("freshness_state"),
            "data_age_seconds": item.get("data_age_seconds"),
            "quote_source": item.get("quote_source"),
        }
        for item in unusable_marks
    ]
    if mark_omissions and not request.allow_partial:
        return _portfolio_error(
            "One or more material position marks are not live-ready.",
            "portfolio_mark_unusable",
            failures=mark_omissions,
            model_context=_portfolio_model_context_for_detail(
                model_context, request.detail
            ),
            remediation=(
                "Refresh MT5 quotes or set allow_partial=true to omit unsafe marks."
            ),
        )
    if mark_omissions:
        positions = [
            row
            for row in all_positions
            if str(row.get("symbol") or "") not in unusable_mark_symbols
        ]
        if not positions:
            return {
                "success": True,
                "empty": True,
                "partial_failure": True,
                "positions": base_position_count,
                "message": "No positions had a live-ready mark.",
                "summary": {
                    "positions": base_position_count,
                    "positions_after_proposed": total_position_count,
                    "symbols": 0,
                    "symbols_requested": len(requested_symbols),
                },
                "risk": [],
                "timeframe": request.timeframe,
                "model_context": _portfolio_model_context_for_detail(
                    model_context, request.detail
                ),
                "data_quality": {
                    "allow_partial": True,
                    "mark_omissions": mark_omissions,
                    "symbols_requested": requested_symbols,
                    "symbols_modeled": [],
                    "symbols_omitted": requested_symbols,
                },
                "warnings": [
                    "All material positions were omitted because their marks were not live-ready."
                ],
            }
    if not positions:
        valuation_time = format_epoch_utc(datetime.now(timezone.utc).timestamp())
        model_context.update(
            {
                "valuation_time": valuation_time,
                "valuation_basis": "account_snapshot_no_position_marks",
            }
        )
        summary: Dict[str, Any] = {"positions": 0}
        account_context: Dict[str, Any] = {}
        if equity is not None:
            account_context["equity"] = equity
            summary["equity"] = equity
        currency = str(getattr(account, "currency", "") or "").strip()
        if currency:
            account_context["currency"] = currency
            summary["currency"] = currency
        return {
            "success": True,
            "empty": True,
            "status": "no_open_positions",
            "portfolio_status": "no_open_positions",
            "actionability": "informational_no_exposure",
            "positions": 0,
            "message": "No open positions.",
            "summary": summary,
            "risk": [],
            "timeframe": request.timeframe,
            "valuation_time": valuation_time,
            **account_context,
            "model_context": _portfolio_model_context_for_detail(
                model_context, request.detail
            ),
        }
    base_legs: Dict[str, List[float]] = {}
    proposed_sensitivity: Optional[Tuple[str, float]] = None
    symbol_infos: Dict[str, Any] = {}
    inverse_symbols: set[str] = set()
    failures = []
    for row in positions:
        symbol = str(row.get("symbol") or "")
        if symbol and symbol not in symbol_infos:
            try:
                symbol_infos[symbol] = gateway.symbol_info(symbol)
            except Exception:
                symbol_infos[symbol] = None
        sensitivity, error = _position_sensitivity(
            gateway, row, marks.get(symbol, {}), symbol_infos.get(symbol),
        )
        if error or sensitivity is None:
            failures.append({"symbol": symbol, "ticket": row.get("ticket"), "reason": error})
            continue
        if sensitivity.inverse:
            inverse_symbols.add(symbol)
        legs = base_legs.setdefault(symbol, [])
        if row is proposed_position:
            proposed_sensitivity = (symbol, sensitivity.exposure)
        else:
            legs.append(sensitivity.exposure)
    if failures and not request.allow_partial:
        return _portfolio_error(
            "One or more material positions could not be priced safely.",
            "portfolio_pricing_incomplete",
            failures=failures,
        )
    # Compute the original book directly. Subtracting a much larger proposal
    # from the combined exposure can round the entire original book to zero.
    try:
        base_sensitivities = {symbol: math.fsum(legs) for symbol, legs in base_legs.items()}
        sensitivities = base_sensitivities.copy()
        if proposed_sensitivity is not None:
            symbol, proposed_value = proposed_sensitivity
            sensitivities[symbol] = math.fsum([*base_legs[symbol], proposed_value])
    except OverflowError:
        return _portfolio_error(
            "Combined position sensitivity exceeds the supported range.", "portfolio_pricing_incomplete",
        )
    histories: Dict[str, pd.DataFrame] = {}
    history_failures: List[Dict[str, Any]] = []

    def load_history(symbol: str, count: int) -> pd.DataFrame:
        return _rates(gateway, symbol, request.timeframe, count)

    for symbol in sensitivities:
        try:
            bars = load_history(symbol, lookback + 1)
        except (RuntimeError, ValueError, OSError) as exc:
            history_failures.append({
                "symbol": symbol,
                "stage": "return_history",
                "reason": f"completed history unavailable: {exc}",
            })
            continue
        returns_available = 0 if bars.empty else len(shared_returns({symbol: bars}))
        if returns_available >= _MIN_RETURNS:
            histories[symbol] = bars
        else:
            history_failures.append({
                "symbol": symbol,
                "stage": "return_history",
                "bars_available": int(len(bars)),
                "bars_required": _MIN_RETURNS + 1,
                "returns_available": returns_available,
                "returns_required": _MIN_RETURNS,
                "reason": "insufficient completed return history",
            })
    for symbol, opened in (stopped_trading(histories) if histories else {}).items():
        del histories[symbol]
        history_failures.append({
            "symbol": symbol,
            "stage": "return_history",
            "last_bar_closed": format_epoch_utc(bar_close_epoch(opened, request.timeframe)),
            "reason": "no bars since then, for longer than in any pause before, so it seems to trade no more",
        })
    if history_failures and not request.allow_partial:
        return _portfolio_error(
            "One or more material positions lacked sufficient return history.",
            "portfolio_pricing_incomplete",
            failures=history_failures,
            remediation="Set allow_partial=true to leave these positions out.",
        )
    if not histories:
        return _portfolio_error(
            "No aligned return history was available.",
            "insufficient_data",
            failures=[*mark_omissions, *failures, *history_failures],
        )
    histories = cover_same_period(histories, lookback + 1, bar_seconds, load_history)
    returns_available = shared_returns(histories)
    if len(returns_available) < _MIN_RETURNS:
        return _portfolio_error(
            too_few_shared_bars(histories, len(returns_available), _MIN_RETURNS, request.timeframe)
            or f"At least {_MIN_RETURNS} aligned returns are required, and there are {len(returns_available)}. Increase lookback.",
            "insufficient_data",
            aligned_rows=len(returns_available),
        )
    returns = returns_available.tail(lookback)
    symbols = [str(symbol) for symbol in returns.columns]
    history: Optional[FilteredHistory] = None
    if request.method == "filtered_historical":
        try:
            history = filter_history(
                returns, seconds=bar_seconds, half_life=request.ewma_half_life,
                horizon=max(request.horizon_bars), now=asked_at(histories),
            )
        except ValueError as exc:
            return _portfolio_error(str(exc), "insufficient_data", ewma_half_life=request.ewma_half_life)
    calibration_observations = len(returns if history is None else history.shocks)
    proposed_modeled = bool(
        proposed_validated is not None
        and proposed_sensitivity is not None
        and proposed_sensitivity[0] in symbols
    )
    proposed_model_status_reason: Optional[str] = None
    if proposed_validated is not None and not proposed_modeled:
        proposed_model_status_reason = (
            "pricing_unavailable"
            if proposed_sensitivity is None
            else "insufficient_return_history"
        )
    if calibration_observations < 2:
        return _portfolio_error(
            "Prices did not move enough to estimate their risk.",
            "insufficient_data",
            calibration_observations=calibration_observations,
        )
    risk_rows = []
    worst_by_horizon: Dict[int, float] = {}
    sensitivity_vec = np.asarray([sensitivities[symbol] for symbol in symbols], dtype=float)
    base_sensitivity_vec = np.asarray([base_sensitivities[symbol] for symbol in symbols], dtype=float)
    inverse = np.array([symbol in inverse_symbols for symbol in symbols])
    horizon_volatility: Dict[int, np.ndarray] = {}
    thin_tails: List[str] = []
    for horizon in request.horizon_bars:
        window_fields: Dict[str, Any] = {}
        if history is not None:
            scenario_returns = history.scenarios(
                horizon, simulations=request.simulations, seed=request.seed,
            )
            horizon_volatility[horizon] = history.horizon_volatility(horizon)
            independent = calibration_observations
        else:
            scenario_returns = window_returns(returns, horizon).to_numpy()
            window_fields["horizon_windows_available"] = len(scenario_returns)
            if len(scenario_returns) < 2:
                return _portfolio_error(
                    "Insufficient contiguous return windows for the requested horizon.",
                    "insufficient_data", horizon_bars=horizon, **window_fields,
                )
            horizon_volatility[horizon] = scenario_returns.std(axis=0, ddof=1)
            independent = len(scenario_returns) / horizon
        with np.errstate(over="ignore", invalid="ignore"):
            changes = value_changes(scenario_returns, inverse)
            component_pnl = changes * sensitivity_vec
            pnl = component_pnl.sum(axis=1)
            base_pnl = (changes * base_sensitivity_vec).sum(axis=1)
        if not np.isfinite(pnl).all() or not np.isfinite(base_pnl).all():
            return _portfolio_error(
                "Non-finite simulated portfolio P&L.", "portfolio_pricing_incomplete", horizon_bars=horizon,
            )
        worst_by_horizon[horizon] = float(np.min(pnl))
        for confidence in request.confidence:
            tail_observations = independent * (1.0 - confidence)
            if tail_observations < MIN_TAIL_OBSERVATIONS * (1.0 - 1e-9):
                thin_tails.append(f"{confidence:.6g} over {horizon} bars ({tail_observations:.2g})")
            cutoff, after_es, tail_weights = empirical_loss_tail(pnl, confidence)
            # CVaR is a nonnegative loss. When the tail is profitable, the
            # floored risk has no loss to allocate to any component.
            es_components = (
                -tail_average(component_pnl, tail_weights)
                if after_es > 0 else np.zeros_like(sensitivity_vec)
            )
            if proposed_modeled:
                _, base_es, _ = empirical_loss_tail(base_pnl, confidence)
            var_value = float(max(0.0, -cutoff))
            component_rows = [
                {
                    "symbol": symbol,
                    "value": _money(float(value)),
                    **(
                        {"pct_of_equity": _equity_percent(value, equity_value)}
                        if equity_value > 0.0
                        else {}
                    ),
                }
                for symbol, value in zip(symbols, es_components)
            ]
            risk_rows.append({
                "horizon_bars": horizon,
                "confidence": confidence,
                "calibration_observations": calibration_observations,
                **window_fields,
                "var": _money(var_value),
                "cvar": _money(after_es),
                **(
                    {
                        "var_pct_of_equity": _equity_percent(var_value, equity_value),
                        "cvar_pct_of_equity": _equity_percent(after_es, equity_value),
                    }
                    if equity_value > 0.0
                    else {}
                ),
                **(
                    {
                        "before_cvar": _money(base_es),
                        "incremental_cvar": _money(after_es - base_es),
                    }
                    if proposed_modeled
                    else {}
                ),
                "component_cvar": component_rows,
                "worst_simulated_pnl": _money(worst_by_horizon[horizon]),
            })
    exposure_abs = np.abs(sensitivity_vec)
    scale = exposure_abs.max()
    weights = exposure_abs / scale if scale else exposure_abs
    if scale:
        weights /= weights.sum()
    if request.detail == "full":
        correlation = returns.corr()
        # Correlation is undefined for a constant series, including its own
        # diagonal. Preserve the symbol but expose the missing estimate as null.
        correlation = correlation.astype(object).where(np.isfinite(correlation), None)
    with np.errstate(over="ignore", invalid="ignore"):
        historical_pnl = (value_changes(returns.to_numpy(), inverse) * sensitivity_vec).sum(axis=1)
    # A missing scenario can change the minimum, so a partial minimum is not
    # a worst-case estimate.
    worst_historical = float(historical_pnl.min()) if np.isfinite(historical_pnl).all() else None
    perfect_correlation = []
    for horizon in request.horizon_bars:
        horizon_vol = horizon_volatility[horizon]
        with np.errstate(over="ignore", invalid="ignore"):
            signed_loading = finite_real(np.dot(sensitivity_vec, horizon_vol))
        shock_direction = None if signed_loading is None else (-1.0 if signed_loading >= 0.0 else 1.0)
        perfect_correlation.append({
            "horizon_bars": int(horizon),
            "shock_sigma": 1.0,
            "common_factor_direction": shock_direction,
            "pnl": _money(-abs(signed_loading)) if signed_loading is not None else None,
            "marginal_volatility": {
                symbol: round_significant(float(value), 4) for symbol, value in zip(symbols, horizon_vol)
            },
        })
    two_times_worst_simulated_loss = [
        {
            "horizon_bars": int(horizon),
            "pnl": _money(worst * 2.0),
            "basis": "2 * worst_simulated_pnl",
        }
        for horizon, worst in sorted(worst_by_horizon.items())
    ]
    worst_two_times_loss = None
    if all(row["pnl"] is not None for row in two_times_worst_simulated_loss):
        worst_two_times_loss = min(two_times_worst_simulated_loss, key=lambda row: row["pnl"])
    stresses = {
        "two_times_worst_simulated_loss": two_times_worst_simulated_loss,
        "two_times_worst_simulated_loss_worst_across_horizons": worst_two_times_loss,
        "perfect_positive_correlation_1sigma": perfect_correlation,
        "worst_historical_bar_pnl": _money(worst_historical),
    }
    proposed_context = None
    if proposed_validated is not None:
        proposed_symbol = str(proposed_validated["symbol"])
        proposed_side = str(proposed_validated["side"])
        proposed_volume = float(proposed_validated["volume"])
        proposed_context = {
            "symbol": proposed_symbol,
            "side": proposed_side,
            "volume": proposed_volume,
            "model_status": "modeled" if proposed_modeled else "unmodeled",
            **(
                {"model_status_reason": proposed_model_status_reason}
                if proposed_model_status_reason is not None
                else {}
            ),
            "mark_price": proposed_validated.get("mark_price"),
            "mark_price_basis": proposed_validated.get("mark_price_basis"),
            "quote_time": proposed_validated.get("quote_time"),
            "margin_required": None,
        }
        if proposed_validated["symbol_input"] != proposed_symbol:
            proposed_context["symbol_input"] = proposed_validated["symbol_input"]
        try:
            action = getattr(gateway, "ORDER_TYPE_BUY", 0) if proposed_side == "buy" else getattr(gateway, "ORDER_TYPE_SELL", 1)
            price = proposed_validated.get("mark_price")
            if price is None or proposed_symbol in unusable_mark_symbols:
                raise ValueError("proposed trade mark price is unavailable")
            margin = finite_real(gateway.order_calc_margin(
                action,
                proposed_symbol,
                proposed_volume,
                float(price),
            ))
            if margin is not None and margin >= 0.0:
                proposed_context["margin_required"] = _money(margin)
        except Exception:
            proposed_context["margin_required"] = None
    account_context = {
        key: value
        for key, value in {
            "currency": getattr(account, "currency", None),
            "equity": equity,
        }.items()
        if value is not None
    }
    omitted_symbols = sorted(set(requested_symbols) - set(symbols))
    warnings_out: List[str] = []
    if worst_historical is None or worst_two_times_loss is None or any(row["pnl"] is None for row in perfect_correlation):
        warnings_out.append("Some stress estimates exceeded the supported numeric range and are unavailable.")
    for mark in model_context.get("mark_freshness") or []:
        if not isinstance(mark, dict):
            continue
        warning = str(mark.get("warning") or "").strip()
        if not warning:
            continue
        symbol = str(mark.get("symbol") or "").strip() or "unknown"
        qualified = f"{symbol}: {warning}"
        if qualified not in warnings_out:
            warnings_out.append(qualified)
    if mark_omissions:
        warnings_out.append(
            "Some positions had non-live marks and were omitted because allow_partial=true."
        )
    if failures:
        warnings_out.append(
            "Some positions could not be priced and were omitted because allow_partial=true."
        )
    if history_failures:
        warnings_out.append(
            "Some priced symbols lacked sufficient return history and were omitted because allow_partial=true."
        )
    if proposed_model_status_reason == "insufficient_return_history":
        warnings_out.append(
            "The proposed trade lacked sufficient return history and was omitted "
            "from portfolio scenarios; incremental CVaR is unavailable."
        )
    elif proposed_model_status_reason == "pricing_unavailable":
        warnings_out.append(
            "The proposed trade could not be priced and was omitted from portfolio "
            "scenarios; incremental CVaR is unavailable."
        )
    if thin_tails:
        warnings_out.append(
            "Too few independent observations lie in the tail for a reliable estimate at confidence "
            f"{', '.join(thin_tails)}. At least {MIN_TAIL_OBSERVATIONS:g} are needed: use a longer "
            "lookback, a lower confidence or a shorter horizon."
        )
    periods = [holding_period(histories, returns, horizon, request.timeframe) for horizon in request.horizon_bars]
    warnings_out += next((notes for _, notes in periods if notes), [])
    warnings_out += history_warnings(histories, lookback, request.timeframe)
    data_start, data_end = (
        format_epoch_utc(bar_close_epoch(opened, request.timeframe)) for opened in (returns.index[0][0], returns.index[-1][1])
    )
    model_context.update(
        {
            "aligned_returns": len(returns),
            "data_start": data_start,
            "data_end": data_end,
        }
    )
    return {
        "success": True,
        **({"partial_failure": True} if mark_omissions or failures or history_failures else {}),
        **({"market_status": "closed", "market_status_reason": closed_marks[0]["market_status_reason"]} if closed_marks else {}),
        "holding_periods": [text for text, _ in periods],
        "risk": risk_rows,
        "proposed_trade": proposed_context,
        **account_context,
        "summary": {
            "positions": base_position_count,
            "positions_after_proposed": total_position_count,
            "symbols": len(symbols),
            "symbols_requested": len(requested_symbols),
            "aligned_rows": len(returns),
            "concentration_hhi": round(float(np.sum(weights**2)), 4),
        },
        "stresses": stresses,
        "timeframe": request.timeframe,
        "method": request.method,
        "model_context": _portfolio_model_context_for_detail(
            model_context, request.detail
        ),
        "data_quality": {
            "pricing_failures": failures,
            "history_failures": history_failures,
            "mark_omissions": mark_omissions,
            "allow_partial": request.allow_partial,
            "symbols_requested": requested_symbols,
            "symbols_modeled": symbols,
            "symbols_omitted": omitted_symbols,
            "aligned_coverage": round(len(returns_available) / min(len(bars) - 1 for bars in histories.values()), 4),
            **(
                {"proposed_trade_modeled": proposed_modeled}
                if proposed_validated is not None
                else {}
            ),
        },
        "warnings": warnings_out,
        "units": {
            "var": "account_currency",
            "cvar": "account_currency",
            "var_pct_of_equity": "percent (1.0 = 1%)",
            "cvar_pct_of_equity": "percent (1.0 = 1%)",
            "component_cvar.*.pct_of_equity": "percent (1.0 = 1%)",
            "sensitivity": "account_currency_per_1.0_return",
            "stresses": "account_currency",
        },
        **({"correlation": correlation.to_dict()} if request.detail == "full" else {}),
    }
