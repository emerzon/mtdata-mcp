"""Utility helpers for Finviz service."""
import math
import re
from typing import Any, Dict, List, Optional


def finviz_calendar_impact(value: Any) -> Optional[str]:
    """Interpret only the three exact provider importance levels."""
    match = re.fullmatch(r"([123])(?:\.0+)?", str(value).strip())
    return {"1": "low", "2": "medium", "3": "high"}[match[1]] if match else None


# Country code: (name, currency) of the regions that a release can belong to.
RELEASE_REGIONS = {
    "US": ("United States", "USD"),
    "CA": ("Canada", "CAD"),
    "DE": ("Germany", "EUR"),
    "EU": ("Eurozone", "EUR"),
    "GB": ("United Kingdom", "GBP"),
    "JP": ("Japan", "JPY"),
    "AU": ("Australia", "AUD"),
    "NZ": ("New Zealand", "NZD"),
    "CH": ("Switzerland", "CHF"),
    "CN": ("China", "CNY"),
}
_FOREIGN_TICKER_STARTS = {
    "CANADA": "CA",
    "CAD": "CA",
    "GERMANY": "DE",
    "DEU": "DE",
    "EUROZONE": "EU",
    "EUR": "EU",
    "UNITEDKIN": "GB",
    "GBP": "GB",
    "JAPAN": "JP",
    "JPY": "JP",
    "AUSTRALIA": "AU",
    "AUD": "AU",
    "NEWZEALAND": "NZ",
    "NZD": "NZ",
    "SWITZERLAND": "CH",
    "CHF": "CH",
    "CHINA": "CN",
    "CNY": "CN",
}


def economic_release_country(ticker: Any) -> str:
    """Return the country code of a release from its Finviz ticker, a key of RELEASE_REGIONS.

    Finviz names no country. Its calendar covers the US, with tickers such as UNITEDSTANONFAR, CPI YOY or FDTR, so a
    release is a US one unless its ticker begins like that of another region.
    """
    letters = re.sub(r"[^A-Z]", "", str(ticker or "").upper())
    return next((code for start, code in _FOREIGN_TICKER_STARTS.items() if letters.startswith(start)), "US")


def to_float_or_none(value: Any) -> Optional[float]:
    """Convert a value to float, returning None if conversion fails.

    Handles bool rejection, NaN, comma-separated numbers, and percentage
    strings like ``"12.34%"``.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            out = float(value)
            return out if math.isfinite(out) else None
        except Exception:
            return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    if text.endswith("%"):
        text = text[:-1].strip()
    try:
        out = float(text)
        return out if math.isfinite(out) else None
    except Exception:
        return None


def finviz_percent_value(
    value: Any,
    *,
    fraction_input: bool = True,
    decimals: Optional[int] = 6,
) -> Optional[float]:
    """Normalize to percent, optionally retaining full precision for ranking."""
    parsed = to_float_or_none(value)
    if parsed is None:
        return None
    if fraction_input:
        if isinstance(value, (int, float)):
            parsed *= 100.0
        else:
            text = str(value).strip()
            if text and not text.endswith("%"):
                parsed *= 100.0
    if not math.isfinite(parsed):
        return None
    return parsed if decimals is None else round(parsed, decimals)


def values_equivalent(lhs: Any, rhs: Any) -> bool:
    """Compare two values for near-equality, preferring numeric comparison."""
    left_num = to_float_or_none(lhs)
    right_num = to_float_or_none(rhs)
    if left_num is not None and right_num is not None:
        scale = max(1.0, abs(left_num), abs(right_num))
        return abs(left_num - right_num) <= (1e-9 * scale)
    return lhs == rhs


def crypto_day_week_identical(
    rows: List[Dict[str, Any]],
    *,
    day_key: str = "Perf Day",
    week_key: str = "Perf Week",
) -> bool:
    """Return True when day/week performance columns match on every matched row.

    Requires at least one row that contains both keys.
    """
    matched = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        week = finviz_percent_value(row.get(week_key), decimals=None)
        if week is None:
            continue
        day = finviz_percent_value(row.get(day_key), decimals=None)
        if day is None or not math.isclose(day, week, rel_tol=1e-12):
            return False
        matched += 1
    return matched > 0


__all__ = [
    "to_float_or_none",
    "finviz_percent_value",
    "values_equivalent",
    "crypto_day_week_identical",
]
