"""Target series construction and transformation logic."""
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..utils.coercion import exact_integer
from ..utils.indicators import _apply_ta_indicators, shown_column
from ..utils.indicators import _parse_ti_specs as _parse_ti_specs_util
from ..utils.market_metadata import TICK_VOLUME_UNIT
from ..utils.ohlcv import paired_returns

logger = logging.getLogger(__name__)


def _custom_target_contract(df: pd.DataFrame, base: str, transform: str) -> Dict[str, Any]:
    price_columns = {"open", "high", "low", "close", "typical", "tp", "hl2", "ohlc4", "ha_close", "haclose"}
    source = df.attrs.get("volume_source") if base == "volume" else base
    if base in price_columns:
        quantity, units = "price", "price"
    elif base in {"volume", "tick_volume", "real_volume"}:
        quantity = "volume"
        units = TICK_VOLUME_UNIT if source == "tick_volume" else "broker_traded_volume" if source == "real_volume" else "broker_volume_unspecified"
    else:
        quantity, units = "indicator", "indicator_units"
    base_units = units
    transform_name = transform.split("(", 1)[0]
    if transform_name in {"return", "pct_change"}:
        units = "fractional_change"
    elif transform_name == "pct":
        units = "percent_change"
    elif transform_name == "log_return":
        units = "log_ratio"
    elif transform_name == "log":
        units = "natural_log_of_" + units
    target_quantity = quantity
    if transform_name == "log":
        target_quantity = "log_" + quantity
    elif transform_name == "diff":
        target_quantity = quantity + "_change"
    elif transform_name in {"return", "pct_change", "pct", "log_return"}:
        target_quantity = "return" if quantity == "price" else quantity + "_relative_change"
    contract: Dict[str, Any] = {"quantity": target_quantity, "units": units, "base_units": base_units}
    if quantity == "volume":
        contract["volume_source"] = source or "unspecified"
        contract["volume_type"] = base_units
    return contract


# Transforms whose values say how much something changed.
_CHANGES = ("return", "log_return", "pct", "pct_change", "diff")


def series_quantity(target: Dict[str, Any]) -> str:
    """What a method has to know about the values that it learns from: ``price``, ``return`` or ``other``.

    A return says nothing about the next one, so the simplest forecast is zero. Changes over several bars are
    ``other``, because they overlap.
    """
    if target["mode"] != "custom":
        return target["mode"]
    name, _, lag = target["transform"].partition("(")
    return "return" if name in _CHANGES and lag == "k=1)" else "other"


def target_lag(target_spec: Optional[Dict[str, Any]]) -> int:
    """Public target lags must identify one exact historical bar."""
    try:
        lag = exact_integer((target_spec or {}).get("k", 1))
    except ValueError:
        lag = 0
    if not 1 <= lag <= np.iinfo(np.intp).max:
        raise ValueError("target_spec.k must be a positive integer.")
    return lag


def _log_return_array(prices: np.ndarray, k: int = 1) -> np.ndarray:
    """Canonical log-return computation for target series.

    A return is missing when either price is non-finite or non-positive. The
    first *k* elements are also missing because they have no lag reference.
    """
    prices = np.asarray(prices, dtype=float).reshape(-1)
    k = max(1, exact_integer(k))
    y = np.full(prices.shape, np.nan, dtype=float)
    if prices.size <= k:
        return y
    y[k:] = paired_returns(prices[k:], prices[:-k], log=True)
    return y


def _simple_return_array(values: np.ndarray, k: int = 1) -> np.ndarray:
    """Compute lagged simple returns while masking invalid denominators."""
    values = np.asarray(values, dtype=float).reshape(-1)
    k = max(1, exact_integer(k))
    y = np.full(values.shape, np.nan, dtype=float)
    if values.size <= k:
        return y
    y[k:] = paired_returns(values[k:], values[:-k], log=False)
    return y


def resolve_alias_base(arrs: Dict[str, np.ndarray], name: str) -> Optional[np.ndarray]:
    """Resolve alias base columns like 'typical', 'hl2', 'ohlc4'."""
    nm = name.strip().lower()
    if nm in ('typical', 'tp'):
        if all(k in arrs for k in ('high', 'low', 'close')):
            return (arrs['high'] + arrs['low'] + arrs['close']) / 3.0
        return None
    if nm == 'hl2':
        if all(k in arrs for k in ('high', 'low')):
            return (arrs['high'] + arrs['low']) / 2.0
        return None
    if nm in ('ohlc4', 'ha_close', 'haclose'):
        if all(k in arrs for k in ('open', 'high', 'low', 'close')):
            return (arrs['open'] + arrs['high'] + arrs['low'] + arrs['close']) / 4.0
        return None
    return None


def validate_target_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Use the same target contract in request preflight and model execution."""
    example = "Example: column=close,transform=return,k=2."
    selectors = ("base", "column", "col")
    unknown = set(spec).difference(selectors, {"transform", "k", "indicators"})
    if unknown:
        raise ValueError(f"Unknown target_spec field(s): {', '.join(sorted(unknown))}. {example}")
    values = [spec[key] for key in selectors if key in spec]
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"target_spec column must be a nonempty string. {example}")
    if len(set(values)) > 1:
        raise ValueError(f"Conflicting target_spec base and column selectors. {example}")
    out = dict(spec)
    if "transform" in out:
        transform = out["transform"]
        if not isinstance(transform, str) or transform.lower() not in {
            "none", "return", "log_return", "diff", "pct_change", "log", "pct",
        }:
            raise ValueError(f"Unsupported target transform '{transform}'. {example}")
        out["transform"] = transform.lower()
    if "k" in out:
        out["k"] = target_lag(out)
    return out


def build_target_series(
    df: pd.DataFrame,
    base_col: str,
    target_spec: Optional[Dict[str, Any]] = None,
    quantity: str = 'price',
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build target series from base column with optional transformations.
    
    Returns:
        (y_array, target_info_dict)
    """
    target_info: Dict[str, Any] = {}
    
    if not target_spec or not isinstance(target_spec, dict):
        if str(quantity).strip().lower() == 'return':
            y = _log_return_array(df[base_col].astype(float).to_numpy(), k=1)
            target_info = {'mode': 'return', 'base': base_col, 'transform': 'log_return'}
        else:
            y = df[base_col].astype(float).to_numpy()
            target_info = {'mode': 'price', 'base': base_col, 'transform': 'none'}
        return y, target_info
    
    # Custom target_spec mode
    ts = validate_target_spec(target_spec)
    
    # Compute indicators if requested
    ts_inds = ts.get('indicators')
    if ts_inds:
        try:
            specs = _parse_ti_specs_util(str(ts_inds)) if isinstance(ts_inds, str) else ts_inds
            try:
                _apply_ta_indicators(df, str(ts_inds) if isinstance(ts_inds, str) else ts_inds)
            except TypeError:
                _apply_ta_indicators(df, specs)
        except Exception as exc:
            logger.warning("Failed to apply target_spec indicators %r: %s", ts_inds, exc)
            raise ValueError(f"Failed to apply target_spec indicators: {exc}") from exc
    
    base_name = str(ts.get('base', ts.get('column', ts.get('col', base_col))))
    
    # Resolve base series
    if base_name not in df.columns:
        # Candles show rsi_14 where the library says RSI_14.
        wanted = base_name.strip().casefold()
        base_name = next(
            (str(name) for name in df.columns if wanted in (str(name).casefold(), shown_column(name))), base_name,
        )
    if base_name in df.columns:
        y_base = df[base_name].astype(float).to_numpy()
    else:
        # Try alias resolution
        arrs = {c: df[c].to_numpy() for c in df.columns if c in ('open', 'high', 'low', 'close')}
        y_base = resolve_alias_base(arrs, base_name)
        if y_base is None:
            known = ", ".join(shown_column(name) for name in df.columns if not str(name).startswith("_"))
            raise ValueError(f"target_spec has no column '{base_name}'. Available: {known}.")
        base_name = base_name.strip().lower()
    
    target_info['base'] = base_name
    
    # Apply transform
    default_transform = (
        'log_return' if str(quantity).strip().lower() == 'return' else 'none'
    )
    transform = str(ts.get('transform', default_transform)).lower()
    k = ts.get('k', 1)
    
    if transform == 'none':
        y = y_base
        target_info['transform'] = 'none'
    elif transform in ('return',):
        y = _simple_return_array(y_base, k=k)
        target_info['transform'] = f'return(k={k})'
    elif transform == 'log_return':
        y = _log_return_array(y_base, k=k)
        target_info['transform'] = f'log_return(k={k})'
    elif transform == 'log':
        y = np.full(np.asarray(y_base).shape, np.nan, dtype=float)
        valid = np.isfinite(y_base) & (y_base > 0.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            y[valid] = np.log(y_base[valid])
        target_info['transform'] = 'log'
    elif transform == 'diff':
        prev = np.roll(y_base, k)
        y = y_base - prev
        y = y.astype(float, copy=False)
        y[:k] = np.nan
        target_info['transform'] = f'diff(k={k})'
    elif transform in ('pct_change', 'pct'):
        y = _simple_return_array(y_base, k=k)
        if transform == 'pct':
            y = 100.0 * y
        target_info['transform'] = f'{"pct" if transform == "pct" else "pct_change"}(k={k})'
    else:
        raise ValueError(
            f"Unsupported target transform '{transform}'. Use none, return, "
            "log_return, diff, pct_change, log, or pct."
        )
    
    target_info['mode'] = 'custom'
    target_info.update(_custom_target_contract(df, base_name, target_info['transform']))
    return y, target_info
