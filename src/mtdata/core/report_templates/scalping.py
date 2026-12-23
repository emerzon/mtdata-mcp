from typing import Any, Dict, Optional

from ...shared.schema import DenoiseSpec
from ...utils.barriers import get_tick_size as _get_tick_size
from ..report.utils import (
    is_bounded_report_window,
    merge_params,
    report_market_quote,
    report_section_enabled,
)
from .common import build_report_with_market


def template_scalping(
    symbol: str,
    horizon: int,
    denoise: Optional[DenoiseSpec],
    params: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    user_keys = set(params.keys()) if isinstance(params, dict) else set()
    p = merge_params(params, {
        'context_limit': 250,
        'context_tail': 40,
        'backtest_steps': 6,
        'backtest_spacing': 6,
        'backtest_rmse_tolerance': 0.10,
        'patterns_limit': 120,
        'patterns_mode': 'candlestick',
        'patterns_last_n_bars': 3,
        'mode': 'ticks',
        'grid_style': 'fixed',
        'tp_min': 2.0, 'tp_max': 15.0, 'tp_steps': 3,
        'sl_min': 4.0, 'sl_max': 30.0, 'sl_steps': 3,
        'top_k': 3,
        # Tight levels are often touched and left within a bar.
        'barrier_method': 'mc_gbm_bb',
        'search_profile': 'fast',
        'fast_defaults': True,
        # Barrier optimization defaults
        'objective': 'ev',
        'params': {'spread_bps': 1.0, 'slippage_bps': 0.5, 'rr_min': 0.7, 'rr_max': 1.6},
    })
    # Choose default timeframe for scalping if not provided
    if 'timeframe' not in p:
        p['timeframe'] = 'M5'
    needs_snapshot = (
        report_section_enabled(p, 'market')
        or report_section_enabled(p, 'execution_gates')
        or report_section_enabled(p, 'barriers')
    )
    bounded_window = is_bounded_report_window(p.get('start'), p.get('end'))
    snap = report_market_quote(symbol) if needs_snapshot and not bounded_window else {}
    if str(p.get('mode', '')).lower() == 'ticks':
        last_price = None
        spread_ticks = None
        if isinstance(snap, dict) and not snap.get('error'):
            bid = snap.get('bid')
            ask = snap.get('ask')
            try:
                if bid is not None and ask is not None:
                    last_price = (float(bid) + float(ask)) / 2.0
                elif bid is not None:
                    last_price = float(bid)
                elif ask is not None:
                    last_price = float(ask)
            except Exception:
                last_price = None
            try:
                spread_ticks = float(snap.get('spread_ticks')) if snap.get('spread_ticks') is not None else None
            except Exception:
                spread_ticks = None
        tick_size = _get_tick_size(symbol) if last_price is not None else None
        if last_price and tick_size:
            def _set_default(key: str, value: float) -> None:
                if key in user_keys:
                    return
                p[key] = value

            if spread_ticks and spread_ticks > 0:
                tp_min_ticks = max(spread_ticks * 2.0, 50.0)
                tp_max_ticks = max(spread_ticks * 6.0, tp_min_ticks * 1.5)
                sl_min_ticks = max(spread_ticks * 2.5, 50.0)
                sl_max_ticks = max(spread_ticks * 8.0, sl_min_ticks * 1.5)
            else:
                tp_min_ticks = (last_price * 0.0001) / tick_size
                tp_max_ticks = (last_price * 0.0006) / tick_size
                sl_min_ticks = (last_price * 0.00015) / tick_size
                sl_max_ticks = (last_price * 0.0010) / tick_size

            _set_default('tp_min', tp_min_ticks)
            _set_default('tp_max', tp_max_ticks)
            _set_default('sl_min', sl_min_ticks)
            _set_default('sl_max', sl_max_ticks)

    return build_report_with_market(symbol, horizon, denoise, p, default_extra=['M1','M5','M15'], default_pivots=['D1'], snapshot=snap)
