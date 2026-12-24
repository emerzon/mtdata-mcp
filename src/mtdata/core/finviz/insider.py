"""Insider trades, analyst ratings and peers of a company, and the insider trades of the whole market."""

import math
import re
from datetime import (
    datetime,
    timedelta,
)
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    Optional,
)
from zoneinfo import ZoneInfo

from pydantic import Field

from mtdata.core.finviz.common import (
    _apply_finviz_pagination_contract,
    _normalize_finviz_output_rows,
    _parse_finviz_numeric_value,
    _run_company_tool,
    _run_logged_tool,
    _validate_finviz_detail,
)
from mtdata.services.finviz import dates as finviz_dates
from mtdata.services.finviz import (
    get_insider_activity,
    get_stock_insider_trades,
    get_stock_peers,
    get_stock_ratings,
)
from mtdata.shared.output_contract import (
    build_pagination_meta,
    normalize_output_verbosity_detail,
)
from mtdata.shared.schema import DetailLiteral


def _normalize_finviz_date_value(value: Any) -> Any:
    if value in (None, ""):
        return value
    if hasattr(value, "date") and callable(value.date):
        try:
            return value.date().isoformat()
        except Exception:
            pass
    text = str(value).strip()
    if not text:
        return text
    if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
        return text[:10]
    return text


_FINVIZ_PRICE_TARGET_ARROW_TOKENS = (
    "\u2192",
    "\u00e2\u0086\u0092",
    "\u00e2\u2020\u2019",
    "\u00d4\u00e5\u00c6",
)
_FINVIZ_AMOUNT = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_PRICE_TARGET = re.compile(rf"(?:\$?\s*({_FINVIZ_AMOUNT})\s*->\s*)?\$?\s*({_FINVIZ_AMOUNT})")


_RATING_UNITS = {
    "price_target_change_pct": "percent (1.0 = 1%)",
    "price_target_previous": "USD_per_share",
    "price_target_new": "USD_per_share",
}


def _clean_finviz_price_target_display(value: Any) -> str:
    display = str(value or "").strip()
    for token in _FINVIZ_PRICE_TARGET_ARROW_TOKENS:
        display = display.replace(token, " -> ")
    return re.sub(r"\s+", " ", display).strip()


def _finviz_price_target_fields(value: Any) -> Dict[str, Any]:
    if value in (None, ""):
        return {}
    display = _clean_finviz_price_target_display(value)
    if not display:
        return {}
    match = _PRICE_TARGET.fullmatch(display)
    if match is None:
        return {"price_target_display": display}
    previous = float(match[1].replace(",", "")) if match[1] else None
    latest = float(match[2].replace(",", ""))
    if any(not math.isfinite(price) or price <= 0 for price in (previous, latest) if price is not None):
        return {"price_target_display": display}
    out: Dict[str, Any] = {
        "price_target_display": display,
        "price_target_new": latest,
    }
    if previous is not None:
        out["price_target_previous"] = previous
        change_pct = ((latest - previous) / previous) * 100.0
        if math.isfinite(change_pct):
            out["price_target_change_pct"] = round(change_pct, 2)
    return out


def _read_ratings(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ratings = _normalize_finviz_output_rows(rows)
    for rating in ratings:
        rating["date"] = _normalize_finviz_date_value(rating.get("date"))
        # The column "Price" holds the price target.
        rating.update(_finviz_price_target_fields(rating.pop("price", None)))
    return ratings


def _compact_rating(rating: Dict[str, Any]) -> Dict[str, Any]:
    """Leave out empty cells, and the text of a price target whose numbers are known."""
    repeated = {"price_target_display"} if "price_target_new" in rating else set()
    return {name: value for name, value in rating.items() if value is not None and name not in repeated}


def _insider_transaction_class(row: Dict[str, Any]) -> str:
    text = str(row.get("transaction") or "").lower()
    if "proposed sale" in text or "planned sale" in text:
        return "proposed_sale"
    if "purchase" in text or re.search(r"\bbuy\b", text):
        return "purchase"
    if re.search(r"\b(?:sale|sell|sold)\b", text):
        return "executed_sale"
    if "exercise" in text:
        return "option_exercise"
    return "other"


def _insider_transaction_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    classes = [_insider_transaction_class(row) for row in rows]
    return {
        "buy_transactions": classes.count("purchase"),
        "sell_transactions": classes.count("executed_sale"),
        "proposed_sale_transactions": classes.count("proposed_sale"),
        "option_exercise_transactions": classes.count("option_exercise"),
        "other_transactions": classes.count("other"),
    }


def _insider_amount(value: Any, *, dollars: bool) -> Optional[float]:
    if isinstance(value, str):
        value = value.strip()
        if dollars:
            value = value.removeprefix("$").strip()
        if "%" in value or ("," in value and not re.fullmatch(rf"[+-]?{_FINVIZ_AMOUNT}", value)):
            return None
    number = _parse_finviz_numeric_value(value)
    return abs(number) if number is not None else None


def _summarize_company_insider_trades(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Count all trades that Finviz lists for a company, and add up what was bought and what was sold."""
    days = [row["transaction_date"] for row in trades if row.get("transaction_date")]
    out: Dict[str, Any] = {
        "scope": "all_rows_on_provider_page",
        "first_transaction_date": min(days, default=None),
        "last_transaction_date": max(days, default=None),
        **_insider_transaction_counts(trades),
    }
    for name, transaction_class in (("purchases_usd", "purchase"), ("executed_sales_usd", "executed_sale")):
        amounts = [
            _insider_amount(row.get("value_usd"), dollars=True)
            for row in trades
            if _insider_transaction_class(row) == transaction_class
        ]
        out[name] = None if None in amounts else round(sum(amounts), 2)
    return out


def _summarize_insider_activity_tickers(
    rows: List[Dict[str, Any]],
    *,
    transaction_class: str,
) -> List[Dict[str, Any]]:
    by_ticker: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if _insider_transaction_class(row) != transaction_class:
            continue
        symbol = str(row.get("symbol") or "").strip().upper()
        if not symbol:
            continue
        item = by_ticker.setdefault(
            symbol,
            {"symbol": symbol, "transactions": 0, "shares": 0.0, "value_usd": 0.0},
        )
        item["transactions"] += 1
        for field in ("shares", "value_usd"):
            amount = _insider_amount(row.get(field), dollars=field == "value_usd")
            total = item[field] + amount if item[field] is not None and amount is not None else None
            item[field] = total if total is not None and math.isfinite(total) else None
    ranked = sorted(
        (item for item in by_ticker.values() if item["value_usd"] is not None),
        key=lambda item: (item["value_usd"], item["shares"] if item["shares"] is not None else -1,
                          item["transactions"]),
        reverse=True,
    )
    return [
        {
            "symbol": item["symbol"],
            "transactions": int(item["transactions"]),
            "shares": round(item["shares"], 2) if item["shares"] is not None else None,
            "value_usd": round(float(item["value_usd"]), 2),
        }
        for item in ranked[:5]
    ]


_INSIDER_COMPACT_FIELDS = (
    "symbol",
    "owner",
    "relationship",
    "transaction_date",
    "filed_at",
    "transaction",
    "price_per_share",
    "shares",
    "value_usd",
)


def _show_insider_trades(trades: List[Dict[str, Any]], *, detail: str) -> List[Dict[str, Any]]:
    if normalize_output_verbosity_detail(detail) == "full":
        return trades
    return [
        {field: row[field] for field in _INSIDER_COMPACT_FIELDS if row.get(field) not in (None, "")}
        | {"transaction_class": _insider_transaction_class(row)}
        for row in trades
    ]


def _normalize_finviz_filing_timestamp(
    value: Any,
    *,
    transaction_date: Any = None,
) -> Optional[str]:
    """Normalize Finviz's yearless SEC filing time as US Eastern ISO-8601."""
    text = str(value or "").strip()
    if not text:
        return None
    reference_date = None
    try:
        reference_date = datetime.fromisoformat(str(transaction_date)).date()
    except (TypeError, ValueError):
        pass
    eastern = ZoneInfo("America/New_York")
    if reference_date is None:
        # Without a transaction date this is an already published filing.
        # Use the most recent matching date, even late in the calendar year.
        reference_date = finviz_dates.finviz_now().date()
        for year in (reference_date.year, reference_date.year - 1):
            try:
                candidate = datetime.strptime(f"{year} {text}", "%Y %b %d %I:%M %p")
            except ValueError:
                continue
            if candidate.date() <= reference_date:
                return candidate.replace(tzinfo=eastern).isoformat()
        return None
    try:
        parsed = datetime.strptime(
            f"{reference_date.year} {text}",
            "%Y %b %d %I:%M %p",
        )
    except ValueError:
        return None
    year = reference_date.year
    candidate = parsed.replace(tzinfo=eastern)
    if candidate.date() < reference_date - timedelta(days=180):
        candidate = candidate.replace(year=year + 1)
    elif candidate.date() > reference_date + timedelta(days=180):
        candidate = candidate.replace(year=year - 1)
    return candidate.isoformat()


def _read_insider_trades(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    trades = _normalize_finviz_output_rows(rows)
    for trade in trades:
        for old, new in (("cost", "price_per_share"), ("date", "transaction_date")):
            if old in trade:
                trade[new] = trade.pop(old)
        filed_at = _normalize_finviz_filing_timestamp(
            trade.get("sec_form_4"), transaction_date=trade.get("transaction_date")
        )
        if filed_at is not None:
            trade["filed_at"] = filed_at
    return trades


def _page_of(rows: List[Any], *, limit: int, offset: int) -> Dict[str, Any]:
    """The asked part of a list, and where it stands in the whole."""
    shown = rows[offset : offset + limit]
    return {
        "items": shown,
        "count": len(shown),
        "pagination": build_pagination_meta(total=len(rows), returned=len(shown), offset=offset, limit=limit),
    }


def finviz_insider(symbol: str, limit: int = 5, offset: int = 0, detail: DetailLiteral = "compact") -> Dict[str, Any]:
    """Get the insider trades of a US company, the latest first, with a summary of all that Finviz lists."""

    def show(result: Dict[str, Any]) -> Dict[str, Any]:
        trades = _read_insider_trades(result.pop("insider_trades"))
        summary = _summarize_company_insider_trades(trades)
        out = {**result, "summary": summary, **_page_of(trades, limit=limit, offset=offset)}
        out["items"] = _show_insider_trades(out["items"], detail=detail)
        out["hint"] = "For the insider trades of the whole market use asset_performance --universe insider."
        return out

    return _run_company_tool("finviz_insider", symbol, get_stock_insider_trades, show)


def finviz_ratings(symbol: str, limit: int = 5, offset: int = 0, detail: DetailLiteral = "compact") -> Dict[str, Any]:
    """Get the analyst ratings of a US company, the latest first, with action, firm, rating and price target."""

    def show(result: Dict[str, Any]) -> Dict[str, Any]:
        ratings = _read_ratings(result.pop("ratings"))
        out = {**result, **_page_of(ratings, limit=limit, offset=offset)}
        shown = {name for rating in out["items"] for name in rating}
        units = {name: unit for name, unit in _RATING_UNITS.items() if name in shown}
        if units:
            out["units"] = units
        if normalize_output_verbosity_detail(detail) != "full":
            out["items"] = [_compact_rating(rating) for rating in out["items"]]
        return out

    return _run_company_tool("finviz_ratings", symbol, get_stock_ratings, show)


def finviz_peers(symbol: str, limit: int = 5, offset: int = 0) -> Dict[str, Any]:
    """Get the tickers of companies that Finviz takes for similar."""

    def show(result: Dict[str, Any]) -> Dict[str, Any]:
        peers = result.pop("peers")
        return {**result, **_page_of(peers, limit=limit, offset=offset)}

    return _run_company_tool("finviz_peers", symbol, get_stock_peers, show)


def finviz_insider_activity(
    option: Literal[
        "latest",
        "latest buys",
        "latest sales",
        "top week",
        "top week buys",
        "top week sales",
        "top owner trade",
        "top owner buys",
        "top owner sales",
    ] = "latest",
    limit: Annotated[int, Field(ge=1)] = 50,
    page: Annotated[int, Field(ge=1)] = 1,
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """
    Get general insider trading activity across the market.
    
    Parameters
    ----------
    option : str
        Activity type:
        - "latest", "latest buys", "latest sales": newest SEC filings first
        - "top week", "top week buys", "top week sales"
        - "top owner trade", "top owner buys", "top owner sales"
    limit : int
        Max items per page (default 50)
    page : int
        Page number for pagination (default 1)
    detail : {"compact", "full"}
        Response detail level. Compact normalizes every row in the requested
        page and adds separate executed-sale, proposed-sale, and purchase
        summaries; full keeps all fields including SEC links.
    
    Returns
    -------
    dict
        List of insider trades with ticker, owner, transaction details
    """
    def _run() -> Dict[str, Any]:
        detail_error = _validate_finviz_detail(detail, operation="finviz_insider_activity")
        if detail_error is not None:
            return detail_error
        out = get_insider_activity(option=option, limit=limit, page=page)
        if not out.get("success"):
            return out
        trades = _read_insider_trades(out.pop("insider_trades"))
        out |= {
            "items": _show_insider_trades(trades, detail=detail),
            "row_key": "items",
            "count": len(trades),
            "detail": normalize_output_verbosity_detail(detail),
            "summary": {
                **_insider_transaction_counts(trades),
                "top_executed_sales": _summarize_insider_activity_tickers(trades, transaction_class="executed_sale"),
                "top_proposed_sales": _summarize_insider_activity_tickers(trades, transaction_class="proposed_sale"),
                "top_purchases": _summarize_insider_activity_tickers(trades, transaction_class="purchase"),
                "aggregation_note": (
                    "Executed sales, proposed sales, and purchases are aggregated separately for this page. Rankings "
                    "require a USD value for every transaction of that class and ticker; incomplete share totals are "
                    "omitted."
                ),
            },
            "hint": "For one company use equity_profile SYMBOL --sections=insider.",
        }
        if option.startswith("latest"):
            out["ordering"] = "filed_at_descending"
        return _apply_finviz_pagination_contract(
            out, returned=len(trades), limit=out["limit"], page=out["page"], total=out["total"]
        )

    return _run_logged_tool(
        "finviz_insider_activity",
        {"option": option, "limit": limit, "page": page, "detail": detail},
        _run,
    )
