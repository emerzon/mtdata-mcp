"""The Finviz pages that mtdata reads. Each function loads one page, checks that it is the right one, and reads it."""

import warnings
from importlib import import_module
from typing import Any, Callable, Dict, List, NamedTuple, Tuple
from urllib.parse import parse_qs, urlparse

from ...shared.symbols import normalize_equity_provider_symbol
from .client import finviz_page
from .errors import FinvizUnknownTicker
from .pagination import _sanitize_row

SCREEN_PAGE_ROWS = 20
CALENDAR_PAGE_ROWS = 50
_PERFORMANCE_TABLES = {
    "forex": ("finvizfinance.forex", "Forex"),
    "crypto": ("finvizfinance.crypto", "Crypto"),
    "futures": ("finvizfinance.future", "Future"),
}
# Both only say what the answers of the tools say anyway.
warnings.filterwarnings("ignore", message="Limit parameter is ignored when page is selected")
warnings.filterwarnings("ignore", message="Optional element .* not found at https://finviz.com")


class ListPage(NamedTuple):
    """Some rows of a list, and how many the whole list has."""

    rows: List[Dict[str, Any]]
    total: int


def _records(frame: Any) -> List[Dict[str, Any]]:
    return [] if frame is None else [_sanitize_row(row) for row in frame.to_dict(orient="records")]


def _screen_view(name: str) -> Any:
    """The library's view, but with all cells as text and with the number of matches."""
    from finvizfinance.util import require

    view = getattr(import_module(f"finvizfinance.screener.{name}"), name.capitalize())

    class TextView(view):
        def _get_table(self, rows, df, num_col_index, table_header, limit=-1):
            # The library makes 0.0947 of "9.47%" in some columns and leaves others as text.
            return super()._get_table(rows, df, [], table_header, limit)

        def _get_page(self, soup):
            self.total = require(self._ssr_data(soup), self.url, "script[data-ssr-props]")["totalCount"]
            return super()._get_page(soup)

    return TextView()


@finviz_page
def screen_page(
    view: str,
    filters: Tuple[Tuple[str, str], ...] = (),
    signal: str = "",
    order: str = "Ticker",
    ascend: bool = True,
    number: int = 1,
) -> ListPage:
    """Read one page of a screen: up to 20 stocks."""
    screener = _screen_view(view)
    screener.set_filter(signal=signal, filters_dict=dict(filters))
    frame = screener.screener_view(order=order, ascend=ascend, select_page=number, verbose=0)
    return ListPage(_records(frame), screener.total)


def _part(read: Callable[[], Any]) -> Any:
    """Read one part of a page. If that fails, return the error, so that the other parts stay usable."""
    try:
        part = read()
    except (AttributeError, LookupError, TypeError, ValueError) as exc:
        return exc
    return _records(part) if part is None or hasattr(part, "to_dict") else part


@finviz_page
def company_page(symbol: str) -> Dict[str, Any]:
    """Read the page of a company: its name, and the parts that the tools use."""
    from finvizfinance.quote import finvizfinance
    from finvizfinance.util import require

    company = finvizfinance(symbol)
    if not company.flag:
        raise FinvizUnknownTicker(symbol)
    selector = "h2.quote-header_ticker-wrapper_company"
    heading = require(company.soup.select_one(selector), company.quote_url, selector)
    return {
        "name": heading.get_text(" ", strip=True),
        "fundamentals": _part(company.ticker_fundament),
        "description": _part(company.ticker_description),
        "news": _part(company.ticker_news),
        "insider_trades": _part(company.ticker_inside_trader),
        "ratings": _part(company.ticker_outer_ratings),
        "peers": _part(company.ticker_peer),
    }


@finviz_page
def performance_page(market: str) -> List[Dict[str, Any]]:
    """Read the table of forex, crypto or futures. Changes are fractions: 0.025 is 2.5%."""
    from finvizfinance.util import perf_frame, require

    module, name = _PERFORMANCE_TABLES[market]
    frame = getattr(import_module(module), name)().performance()
    if market == "futures":
        # The library passes these rows on as Finviz sends them, so they still need its usual names.
        raw = frame.to_dict(orient="records")
        frame = perf_frame(raw, "Label").assign(Group=[row.get("group") for row in raw])
    rows = _records(frame)
    # If the page calls its numbers otherwise, the library leaves them out without an error.
    has_numbers = any(isinstance(value, (int, float)) for row in rows for value in row.values())
    return require(rows if has_numbers else None, f"{market} performance page", "table with numbers")


@finviz_page
def news_page() -> Dict[str, List[Dict[str, Any]]]:
    """Read the general headlines (``news``) and blog posts (``blogs``)."""
    from finvizfinance.news import News

    return {kind: _records(frame) for kind, frame in News().get_news().items()}


@finviz_page
def insider_page(option: str) -> List[Dict[str, Any]]:
    """Read the market-wide table of insider trades."""
    from finvizfinance.insider import Insider
    from finvizfinance.util import find_table_by_headers

    insider = Insider(option=option)
    rows = _records(insider.get_insider())
    table = find_table_by_headers(insider.soup, ["Ticker", "Owner", "Transaction"], insider.url, "insider trades")
    header, *lines = table.find_all("tr")
    column = [cell.get_text(strip=True) for cell in header.find_all("th")].index("Ticker")
    # The library takes the text of the ticker cell, which can hold the ticker twice.
    ticker_cells = [cells[column] for line in lines if len(cells := line.find_all("td")) >= 5]
    for row, cell in zip(rows, ticker_cells):
        row["Ticker"] = _cell_symbol(cell) or row["Ticker"]
    return rows


def _cell_symbol(cell: Any) -> str:
    marked = cell if cell.get("data-boxover-ticker") else cell.find(attrs={"data-boxover-ticker": True})
    if marked is not None:
        return normalize_equity_provider_symbol(marked["data-boxover-ticker"])
    for link in cell.find_all("a", href=True):
        ticker = parse_qs(urlparse(link["href"]).query).get("t")
        if ticker:
            return normalize_equity_provider_symbol(ticker[0])
    return ""


@finviz_page
def economic_page(date_from: str, date_to: str) -> List[Dict[str, Any]]:
    """Read economic releases."""
    from finvizfinance.util import require, web_scrap_json

    url = "https://finviz.com/api/calendar/economic"
    rows = web_scrap_json(url, {"dateFrom": date_from, "dateTo": date_to})
    # If the feed calls its dates otherwise, the week would look like one without releases.
    right = isinstance(rows, list) and (not rows or any("date" in row for row in rows))
    require(rows if right else None, url, "list of releases with a date")
    return [row for row in rows if isinstance(row, dict)]


@finviz_page
def calendar_page(kind: str, date_from: str, date_to: str, number: int) -> ListPage:
    """Read one page of the earnings or dividends calendar: up to 50 companies."""
    from finvizfinance.util import require, web_scrap_json

    url = f"https://finviz.com/api/calendar/{kind}"
    params = {"dateFrom": date_from, "dateTo": date_to, "page": number, "pageSize": CALENDAR_PAGE_ROWS}
    page = web_scrap_json(url, params)
    rows = page.get("items") if isinstance(page, dict) else None
    # Which rows a page holds follows from its size, so another size than the wanted one would skip or repeat rows.
    right = isinstance(rows, list) and page.get("pageSize", CALENDAR_PAGE_ROWS) == CALENDAR_PAGE_ROWS
    require(rows if right else None, url, f"items in pages of {CALENDAR_PAGE_ROWS}")
    rows = [{k: v for k, v in row.items() if k != "boxoverData"} for row in rows if isinstance(row, dict)]
    return ListPage(rows, int(page.get("totalItemsCount") or len(rows)))
