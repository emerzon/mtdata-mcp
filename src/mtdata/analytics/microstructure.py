"""Statistical engines for the advanced MT5-native analytics tools."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from mtdata.analytics.requests import MarketMicrostructureRequest

from ..services.data_service import TicksUnavailable
from ..shared.market_units import forex_points_per_pip
from ..utils.coercion import finite_real
from ..utils.freshness import (
    closed_session_context,
    forex_closure_window,
)
from ..utils.market_metadata import build_tick_freshness_context
from ..utils.mt5 import (
    broker_now_epoch,
    resolve_public_symbol,
    symbol_price_digits,
    symbol_price_point,
)
from ..utils.quote import (
    enforce_quote_execution_readiness,
    resolve_quote_tick,
    tick_epoch,
    tick_value,
)
from ..utils.statistics import decimal_weighted_mean
from ..utils.tick_flags import TRADE_FLAGS
from ..utils.time import format_datetime_utc, format_epoch_utc
from ..utils.utils import (
    validate_historical_range,
)
from .engine_common import (
    _analysis_window_metadata,
    _log_price_returns,
    _percentiles,
    _round_execution_stat,
    _tick_frame,
    _window,
)


def _classify_trade_sides(
    trades: pd.DataFrame, prevailing_mid: pd.Series
) -> pd.Series:
    """Apply prevailing-quote classification, then the full-series tick rule."""
    sides = np.sign(trades["last"] - prevailing_mid.loc[trades.index])
    tick_sides = (
        np.sign(trades["last"].diff())
        .replace(0.0, np.nan)
        .ffill()
        .fillna(0.0)
    )
    unresolved = (sides == 0) | sides.isna()
    sides.loc[unresolved] = tick_sides.loc[unresolved]
    return sides



def _spread_statistics(spreads: pd.Series, epochs: pd.Series) -> Dict[str, Any]:
    """Describe the spreads of the quotes. ``mean`` counts each quote once.

    ``mean_by_time`` counts it for as long as it was valid, but a minute at most, so that breaks do not count.
    Spreads are wide when little happens, so only this one says what to expect at any time.
    """
    seconds = epochs.diff().shift(-1).clip(upper=60.0).fillna(0.0)
    by_time = float(np.average(spreads, weights=seconds)) if seconds.sum() > 0 else None
    counted = _percentiles(spreads)
    return {"mean": counted.pop("mean"), "mean_by_time": by_time, **counted}


def _spread_regime(spread: float, usual: float, step: float) -> str:
    """Compare a spread with the usual one: at least twice or at most half of it, and at least a point away.

    With raw spreads the usual one is often zero, and everything is a multiple of that.
    """
    if spread != usual and abs(spread - usual) >= step * (1 - 1e-6):
        if spread >= 2 * usual * (1 - 1e-6):
            return "wider_than_window"
        if spread <= usual / 2 * (1 + 1e-6):
            return "tighter_than_window"
    return "near_window_median"


def _time_buckets(millis: pd.Series, quotes: pd.DataFrame, seconds: int) -> List[Dict[str, Any]]:
    """Describe the window in pieces of so many seconds, in the order of time."""
    bucket = (millis - millis.iloc[0]) // (1000 * seconds)
    of_quote = bucket.loc[quotes.index]
    ticks, spreads = millis.groupby(bucket), quotes["spread"].groupby(of_quote)
    returns = quotes["mid_return"].where(of_quote.diff() == 0).groupby(of_quote)
    table = pd.DataFrame({
        "first": ticks.first(), "last": ticks.last(), "ticks": ticks.size(), "quotes": spreads.size(),
        "observations": returns.count(), "median": spreads.median(), "p95": spreads.quantile(0.95),
        "deviation": returns.std(ddof=0),
    })
    return [
        {
            "bucket": int(number),
            "start": format_epoch_utc(row.first / 1000, timespec="auto"),
            "end": format_epoch_utc(row.last / 1000, timespec="auto"),
            "start_epoch": row.first / 1000,
            "end_epoch": row.last / 1000,
            "ticks": int(row.ticks),
            "quotes": int(row.quotes) if row.quotes > 0 else 0,
            "mid_return_observations": int(row.observations) if row.observations > 0 else 0,
            "ticks_per_second": (row.ticks - 1) * 1000 / (row.last - row.first) if row.last > row.first else None,
            "spread_median": finite_real(row.median),
            "spread_p95": finite_real(row.p95),
            "mid_log_return_std_per_quote_update": finite_real(row.deviation) if row.observations > 1 else None,
        }
        for number, row in zip(table.index, table.itertuples(index=False))
    ]


def _volume_impact(signed: pd.Series, returns: pd.Series) -> Dict[str, Any]:
    """Estimate the through-origin slope and mean impact in actual volume units."""
    valid = signed.notna() & signed.ne(0) & returns.notna()
    count = int(valid.sum())
    result = {"volume_impact_observations": count}
    if count < 20:
        return result
    cross = squares = absolute = Decimal(0)
    for volume, change in zip(signed[valid], returns[valid], strict=True):
        x, y = Decimal(str(volume)), Decimal(str(change))
        cross += x * y
        squares += x * x
        absolute += abs(y / x)
    result["broker_tick_signed_volume_impact_slope"] = finite_real(cross / squares)
    result["broker_tick_abs_return_per_real_volume"] = finite_real(absolute / count)
    return result


def _microstructure_latest_quote(
    gateway: Any,
    symbol: str,
    latest_tick: pd.Series,
    *,
    reconcile_live_quote: bool,
    now_epoch: float,
    point: float,
) -> Dict[str, Any]:
    """Return execution quote state while retaining the final raw update state."""
    raw_epoch = float(latest_tick["epoch"])
    raw_quality = str(latest_tick["spread_quality"])
    out: Dict[str, Any] = {
        "bid": latest_tick.get("bid"),
        "ask": latest_tick.get("ask"),
        "epoch": raw_epoch,
        "spread_quality": raw_quality,
        "quote_source": "mt5.copy_ticks_range",
        "quote_source_state": "latest_raw_update",
        "raw_update_quality": raw_quality,
        "raw_update_epoch": raw_epoch,
        "reconciled": False,
    }
    if not reconcile_live_quote or raw_quality == "two_sided":
        return out

    try:
        cached_tick = gateway.symbol_info_tick(symbol)
    except Exception:
        cached_tick = None
    resolved_tick, quote_source = resolve_quote_tick(
        gateway,
        symbol,
        cached_tick,
        now_epoch=now_epoch,
    )
    resolved_epoch = tick_epoch(resolved_tick)
    freshness = build_tick_freshness_context(
        symbol, tick_epoch=resolved_epoch, now_epoch=now_epoch,
    )
    readiness = enforce_quote_execution_readiness(
        {**freshness, **quote_source},
        bid=tick_value(resolved_tick, "bid"),
        ask=tick_value(resolved_tick, "ask"),
        quote_source_conflict=quote_source.get("quote_source_conflict"),
    )
    if resolved_epoch is None or readiness.get("usable_for_live_trading") is not True:
        return out

    out.update(
        {
            "bid": tick_value(resolved_tick, "bid"),
            "ask": tick_value(resolved_tick, "ask"),
            "epoch": float(resolved_epoch),
            "spread_quality": "two_sided",
            "quote_source": quote_source.get("quote_source"),
            "quote_source_state": quote_source.get("quote_source_state"),
            "reconciled": True,
        }
    )
    return out



def analyze_microstructure(  # noqa: C901
    request: MarketMicrostructureRequest, gateway: Any
) -> Dict[str, Any]:
    range_error = validate_historical_range(request.start, request.end)
    if range_error is not None:
        return range_error
    symbol, symbol_input = resolve_public_symbol(request.symbol, gateway=gateway)
    try:
        symbol_info = gateway.symbol_info(symbol)
    except Exception:
        symbol_info = None
    if symbol_info is None:
        payload = {
            "error": f"Symbol '{symbol}' was not found by MT5.",
            "error_code": "symbol_not_found",
            "symbol": symbol,
            "remediation": (
                "Use symbols_list to find the broker's exact symbol name and suffix."
            ),
            "related_tools": ["symbols_list"],
        }
        if symbol_input:
            payload["symbol_input"] = symbol_input
        return payload
    start, end = _window(request.start, request.end, request.minutes_back)
    try:
        df, truncated = _tick_frame(gateway, symbol, start, end, request.max_ticks)
    except TicksUnavailable as exc:
        return {
            "error": str(exc),
            "error_code": "tick_unavailable",
            "symbol": symbol,
            **({"symbol_input": symbol_input} if symbol_input else {}),
            "remediation": "Try again in a moment. If it goes on, choose a newer window: brokers keep ticks for a limited time.",
        }
    completed_session_context = None
    session = closed_session_context(
        symbol,
        now_epoch=end.timestamp(),
        item="tick stream",
    )
    if (
        len(df) < 20
        and session is not None
        and request.start is None
        and request.end is None
    ):
        closure = forex_closure_window(end)
        if closure is not None:
            completed_end = closure[0]
            completed_start = completed_end - timedelta(minutes=request.minutes_back)
            completed_df, completed_truncated = _tick_frame(
                gateway,
                symbol,
                completed_start,
                completed_end,
                request.max_ticks,
            )
            if len(completed_df) > len(df):
                start, end = completed_start, completed_end
                df, truncated = completed_df, completed_truncated
                last_epoch = float(df["epoch"].iloc[-1])
                completed_session_context = closed_session_context(
                    symbol,
                    now_epoch=broker_now_epoch(),
                    item="tick stream",
                    data_age_seconds=max(
                        0.0,
                        broker_now_epoch() - last_epoch,
                    ),
                )
    window_metadata = _analysis_window_metadata(
        request,
        start,
        end,
        source_override=(
            "latest_completed_session"
            if completed_session_context is not None
            else None
        ),
    )
    if len(df) < 20:
        last_tick_epoch = float(df["epoch"].iloc[-1]) if len(df) else None
        explicit_window = request.start is not None and request.end is not None
        window_details: Dict[str, Any] = {
            "window": window_metadata,
            "requested_start": format_datetime_utc(start),
            "requested_end": format_datetime_utc(end),
            "window_mode": "explicit" if explicit_window else "relative",
            "ticks_available": int(len(df)),
            "minimum_ticks_required": 20,
            "max_ticks": int(request.max_ticks),
            "truncated": bool(truncated),
            "last_tick_time": (
                format_epoch_utc(last_tick_epoch, timespec="auto")
                if last_tick_epoch is not None
                else None
            ),
        }
        error_session = closed_session_context(
            symbol,
            now_epoch=broker_now_epoch(),
            item="tick stream",
            data_age_seconds=(
                max(0.0, end.timestamp() - last_tick_epoch)
                if last_tick_epoch is not None
                else None
            ),
        )
        if error_session and error_session.get("market_status") == "closed":
            payload = {
                "error": "Market is closed and fewer than 20 recent usable ticks are available.",
                "error_code": "market_closed",
                "symbol": symbol,
                "remediation": (
                    "Select or widen an active or latest completed trading-session "
                    "window with --start and --end."
                    if explicit_window
                    else "Increase --minutes-back to include the latest completed "
                    "session, wait for the market to reopen, or choose an active "
                    "window with --start and --end."
                ),
                **window_details,
                **error_session,
                "related_tools": ["market_status"],
                "note": (
                    "Market is closed; fewer than 20 ticks were found in the "
                    "latest completed-session analysis window."
                ),
            }
            if symbol_input:
                payload["symbol_input"] = symbol_input
            return payload
        payload = {
            "error": "At least 20 usable ticks are required in the requested window.",
            "error_code": "insufficient_data",
            "symbol": symbol,
            "remediation": (
                "Widen or move the tick window with --start and --end to include "
                "a period when the instrument traded."
                if explicit_window
                else "Increase --minutes-back to include more traded time, or use "
                "--start and --end to select an active or completed session."
            ),
            **window_details,
            "related_tools": ["market_status"],
        }
        if symbol_input:
            payload["symbol_input"] = symbol_input
        return payload
    quote_mask = np.isfinite(df["mid"])
    flag_values = df["flags"].astype(np.int64)
    trade_mask = (flag_values & TRADE_FLAGS) != 0
    trade_mask &= df["last"] > 0
    real_mask = trade_mask & (df["volume_real"] > 0)
    trade_count = int(trade_mask.sum())
    real_share = float(real_mask.sum() / trade_count) if trade_count else 0.0
    tier = "trade_volume" if trade_count and real_share >= 0.80 else "trade_ticks" if trade_count else "quote_only"
    q = df.loc[quote_mask].copy()
    # MT5 reports millisecond ticks. Subtract integers to preserve exact
    # bucket boundaries and distinguish a short burst from zero elapsed time.
    millis = (df["epoch"] * 1000).round().astype(np.int64)
    q["dt"] = millis.loc[quote_mask].diff() / 1000
    q["mid_return"] = _log_price_returns(q["mid"])
    q["bid_revision"] = np.sign(q["bid"].diff())
    q["ask_revision"] = np.sign(q["ask"].diff())
    point = symbol_price_point(symbol_info) or 0.0
    digits = symbol_price_digits(symbol_info)
    points_per_pip = forex_points_per_pip(
        symbol,
        path=str(getattr(symbol_info, "path", "") or ""),
        point=point,
        digits=digits,
    )
    revision_pressure = (
        float(((q["bid_revision"] + q["ask_revision"]) / 2.0).mean())
        if len(q) > 1 else None
    )
    elapsed_ms = millis - millis.iloc[0]
    duration = float(elapsed_ms.iloc[-1]) / 1000
    tick_rate = (len(df) - 1) / duration if duration > 0 else None
    requested_duration = max(0.0, float((end - start).total_seconds()))
    temporal_coverage_pct = (
        min(100.0, (duration / requested_duration) * 100.0)
        if requested_duration > 0.0
        else 100.0
    )
    summary: Dict[str, Any] = {
        "feed_tier": tier,
        "ticks": int(len(df)),
        "duration_seconds": duration,
        "ticks_per_second": tick_rate,
        "tick_rate_basis": "broker_tick_updates_per_second",
        "spread": _spread_statistics(q["spread"], q["epoch"]),
        "quote_gap_seconds": _percentiles(q["dt"].dropna()),
        "mid_return_observations": int(q["mid_return"].notna().sum()),
        "mid_log_return_realized_volatility_observed_window": (
            float(np.sqrt(np.nansum(np.square(q["mid_return"]))))
            if len(q) > 1
            else None
        ),
        "broker_quote_revision_imbalance": revision_pressure,
    }
    if point > 0:
        for key, unit in (("spread_points", point), ("spread_pips", point * (points_per_pip or 0))):
            if unit <= 0 or not np.isfinite(unit):
                continue
            converted = q["spread"] / unit
            if np.isfinite(converted).all():
                summary[key] = _spread_statistics(converted, q["epoch"])
    applicability = {
        "quote_metrics": bool(len(q) >= 20),
        "trade_direction_metrics": tier in {"trade_ticks", "trade_volume"},
        "volume_impact_metrics": False,
    }
    if trade_count:
        trades = df.loc[trade_mask].copy()
        prevailing_mid = df["mid"].ffill().shift(1)
        trades["side"] = _classify_trade_sides(trades, prevailing_mid)
        summary["trade_count"] = trade_count
        summary["trade_count_imbalance"] = float(trades["side"].sum() / max(1, trade_count))
        if tier == "trade_volume":
            sized = trades.loc[trades["volume_real"] > 0]
            weights = sized["volume_real"]
            summary["signed_volume_imbalance"] = float(decimal_weighted_mean(sized["side"], weights))
            summary["vwap"] = float(decimal_weighted_mean(sized["last"], weights))
            # An unsized trade still supplies the preceding price for the next return.
            returns = _log_price_returns(trades["last"])
            impact = _volume_impact(weights * sized["side"], returns.loc[sized.index])
            summary.update(impact)
            applicability["volume_impact_metrics"] = (
                impact.get("broker_tick_signed_volume_impact_slope") is not None
                and impact.get("broker_tick_abs_return_per_real_volume") is not None
            )
    warnings = []
    if completed_session_context is not None:
        warnings.append(
            "Market is closed; metrics use the latest completed-session tick window."
        )
    if tier != "trade_volume":
        warnings.append("Real trade volume is insufficient; volume-impact metrics were omitted.")
    elif summary["volume_impact_observations"] < 20:
        warnings.append(
            "Volume-impact metrics require at least 20 trade returns with nonzero signed real volume."
        )
    elif not applicability["volume_impact_metrics"]:
        warnings.append("Some volume-impact estimates exceeded the numeric reporting range.")
    if truncated:
        warnings.append(
            "Only the newest ticks of the window were read, so all numbers cover the time since "
            f"{format_epoch_utc(float(df['epoch'].iloc[0]))}. Use a shorter window or a higher max_ticks for all of it."
        )
    if temporal_coverage_pct < 90.0:
        warnings.append(
            "Observed ticks span less than 90% of the requested elapsed window; "
            "interpret temporal comparisons with caution."
        )
    warnings.append(
        "Metrics describe the connected broker's tick feed and do not establish centralized market-wide order flow or liquidity."
    )
    data_quality = {
        "feed_tier": tier,
        "quote_coverage": float(quote_mask.mean()),
        "trade_tick_coverage": float(trade_mask.mean()),
        "real_volume_trade_coverage": real_share,
        "invalid_partial_quote_ticks": int((~df["spread_valid"]).sum()),
        "locked_quote_ticks": int((df["spread"] == 0).sum()),
        "latest_raw_update_quality": str(df["spread_quality"].iloc[-1]),
        "truncated": truncated,
        "retained": "latest" if truncated else "complete_window",
        "requested_start": format_datetime_utc(start),
        "requested_end": format_datetime_utc(end),
        "requested_duration_seconds": requested_duration,
        "observed_duration_seconds": duration,
        "temporal_coverage_pct": temporal_coverage_pct,
        "observed_start_epoch": float(df["epoch"].iloc[0]),
        "observed_end_epoch": float(df["epoch"].iloc[-1]),
    }
    if request.detail in {"compact", "summary"}:
        spread_key, unit, spread_unit = next(option for option in (
            ("spread_pips", point * (points_per_pip or 0), "fx_pips"),
            ("spread_points", point, "broker_points"),
            ("spread", 1.0, "absolute_price"),
        ) if option[0] in summary)
        spread_stats = summary[spread_key]
        latest_tick = df.iloc[-1]
        raw_update_epoch = float(latest_tick["epoch"])
        latest_quote = _microstructure_latest_quote(
            gateway,
            symbol,
            latest_tick,
            point=point,
            reconcile_live_quote=(
                request.start is None
                and request.end is None
                and completed_session_context is None
            ),
            now_epoch=broker_now_epoch(),
        )
        latest_spread_quality = str(latest_quote["spread_quality"])
        latest_quote_epoch = float(latest_quote["epoch"])
        latest_spread = latest_to_window_ratio = None
        if latest_spread_quality == "two_sided":
            latest_spread = (float(latest_quote["ask"]) - float(latest_quote["bid"])) / unit
        recent_spreads = q.loc[q["epoch"] >= raw_update_epoch - 300.0, "spread"] / unit
        window_median = spread_stats["median"]
        if latest_spread is None:
            spread_regime = "unreliable_quote"
        elif len(q) < 20:
            spread_regime = "insufficient_two_sided_history"
        else:
            spread_regime = _spread_regime(latest_spread, window_median, 0.0 if spread_key == "spread" else point / unit)
            latest_to_window_ratio = latest_spread / window_median if window_median > 0 else None
        if latest_quote.get("reconciled"):
            warnings.append(
                "The final raw tick-stream update was not executable; latest spread "
                "uses the canonical reconciled live quote while raw update quality "
                "remains in data_quality."
            )
        elif latest_spread_quality != "two_sided":
            warnings.append(
                "Latest analyzed quote is not a valid two-sided quote; do not "
                "use it for execution."
            )
        if len(q) < 20:
            warnings.append(
                "Fewer than 20 ticks have a valid bid and ask, so the latest spread is not compared with the usual one."
            )
        if spread_regime in {"wider_than_window", "tighter_than_window"}:
            warnings.append(
                "Latest analyzed spread differs materially from the full-window "
                "median; use latest and recent_5m_median for near-term execution context."
            )
        compact_result = {
            "success": True,
            "symbol": symbol,
            "window": window_metadata,
            "summary": {
                "feed_tier": tier,
                "ticks": int(len(df)),
                "duration_seconds": duration,
                "ticks_per_second": tick_rate,
                "tick_rate_basis": "broker_tick_updates_per_second",
                "spread": {
                    "latest": _round_execution_stat(latest_spread),
                    "latest_as_of": format_epoch_utc(latest_quote_epoch, timespec="auto"),
                    "spread_valid": latest_spread_quality == "two_sided",
                    "spread_quality": latest_spread_quality,
                    "raw_update_quality": latest_quote["raw_update_quality"],
                    "raw_update_as_of": format_epoch_utc(
                        float(latest_quote["raw_update_epoch"]), timespec="auto",
                    ),
                    "recent_5m_median": _round_execution_stat(
                        recent_spreads.median() if len(recent_spreads) else None
                    ),
                    "window_mean": _round_execution_stat(spread_stats["mean"]),
                    "window_mean_by_time": _round_execution_stat(spread_stats["mean_by_time"]),
                    "window_median": _round_execution_stat(window_median),
                    "window_p95": _round_execution_stat(spread_stats.get("p95")),
                    "latest_to_window_median_ratio": _round_execution_stat(
                        latest_to_window_ratio
                    ),
                    "regime": spread_regime,
                    "unit": spread_unit,
                    "basis": (
                        "canonical_live_quote_against_historical_tick_window_distribution"
                        if latest_quote.get("reconciled")
                        else "historical_tick_window_distribution"
                    ),
                    "source": latest_quote.get("quote_source"),
                    "source_state": latest_quote.get("quote_source_state"),
                },
            },
            "observed_window": {
                "start": format_epoch_utc(float(df["epoch"].iloc[0]), timespec="auto"),
                "end": format_epoch_utc(float(df["epoch"].iloc[-1]), timespec="auto"),
            },
            "units": {
                "ticks_per_second": "broker_tick_updates_per_second",
            },
            "data_quality": {
                key: data_quality[key]
                for key in (
                    "quote_coverage",
                    "invalid_partial_quote_ticks",
                    "locked_quote_ticks",
                    "latest_raw_update_quality",
                    "truncated",
                    "retained",
                    "requested_start",
                    "requested_end",
                    "requested_duration_seconds",
                    "observed_duration_seconds",
                    "temporal_coverage_pct",
                )
            },
            "warnings": warnings,
        }
        if completed_session_context is not None:
            compact_result.update(completed_session_context)
        if symbol_input:
            compact_result["symbol_input"] = symbol_input
        return compact_result
    buckets = _time_buckets(millis, q, request.bucket_seconds)
    usual_spread = summary["spread"]["median"]
    wide = [
        row for row in buckets
        if row["quotes"] >= 20 and _spread_regime(row["spread_median"], usual_spread, point) == "wider_than_window"
    ]
    events = [
        {key: value for key, value in row.items() if key not in {"start_epoch", "end_epoch"}}
        for row in sorted(wide, key=lambda row: -row["spread_median"])[:10]
    ]
    result = {
        "success": True,
        "symbol": symbol,
        "timezone": "UTC",
        "window": window_metadata,
        "summary": summary,
        "liquidity_events": events,
        "liquidity_events_order": "spread_median_desc",
        **({"windows": buckets} if request.detail == "full" else {}),
        **({"windows_order": "chronological"} if request.detail == "full" else {}),
        "data_quality": data_quality,
        "method_applicability": applicability,
        "estimator_scope": {
            "market_scope": "connected_broker_tick_feed",
            "trade_sign_method": "prevailing_quote_then_tick_rule",
            "volume_source": "volume_real" if tier == "trade_volume" else None,
            "volume_unit": "broker_reported_real_volume" if tier == "trade_volume" else None,
            "volatility_metrics": {
                "mid_log_return_realized_volatility_observed_window": {
                    "formula": "sqrt(sum(tick_to_tick_log_return_squared))",
                    "sampling_basis": "successive_valid_quote_updates",
                    "horizon": "observed_window",
                    "annualized": False,
                },
                "mid_log_return_std_per_quote_update": {
                    "formula": "population_stddev(tick_to_tick_log_returns)",
                    "sampling_basis": "successive_valid_quote_updates_within_bucket",
                    "horizon": "bucket",
                    "annualized": False,
                },
                "cross_metric_comparable": False,
                "cross_window_comparable": False,
            },
        },
        "units": {
            "spread": "absolute_price",
            "spread_points": "broker_points",
            "spread_pips": "fx_pips_when_symbol_is_identifiable_as_forex",
            "quote_gap_seconds": "seconds",
            "ticks_per_second": "broker_tick_updates_per_second",
            "mid_log_return_realized_volatility_observed_window": (
                "decimal_log_return_realized_over_observed_window"
            ),
            "mid_log_return_std_per_quote_update": (
                "decimal_log_return_stddev_per_quote_update"
            ),
            "broker_quote_revision_imbalance": "signed_fraction",
            "broker_tick_signed_volume_impact_slope": "log_return_per_broker_real_volume",
            "broker_tick_abs_return_per_real_volume": "absolute_log_return_per_broker_real_volume",
        },
        "warnings": warnings,
    }
    if completed_session_context is not None:
        result.update(completed_session_context)
    if symbol_input:
        result["symbol_input"] = symbol_input
    return result
