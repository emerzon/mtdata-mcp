"""A stand-in for finviz.com below finvizfinance: the library and our code run unchanged on small pages.

The markup is that of pages recorded on 24 December 2026, cut down to what is read. Values are made up where a test needs
them, otherwise they are the recorded ones.
"""

from __future__ import annotations

import html
import json
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence
from urllib.parse import parse_qsl, urlsplit

import requests

PAGE = 20
VIEWS = {
    "111": ("Ticker", "Company", "Sector", "Industry", "Country", "Market Cap", "P/E", "Price", "Change %", "Volume"),
    "121": (
        "Ticker", "Market Cap", "P/E", "Forward P/E", "PEG", "P/S", "P/B", "P/C", "P/FCF", "EPS This Y", "EPS Next Y",
        "EPS Past 5Y", "EPS Next 5Y", "Sales Past 5Y", "Price", "Change %", "Volume",
    ),
    "131": (
        "Ticker", "Market Cap", "Outstanding", "Float", "Insider Own", "Insider Trans", "Inst Own", "Inst Trans",
        "Short Float", "Short Ratio", "Avg Volume", "Price", "Change %", "Volume",
    ),
    "141": (
        "Ticker", "Perf Week", "Perf Month", "Perf Quart", "Perf Half", "Perf YTD", "Perf Year", "Volatility W",
        "Volatility M", "Recom", "Avg Volume", "Rel Volume", "Price", "Change %", "Volume",
    ),
    "161": (
        "Ticker", "Market Cap", "Dividend Yield", "ROA", "ROE", "ROIC", "Curr R", "Quick R", "LTDebt/Eq", "Debt/Eq",
        "Gross M", "Oper M", "Profit M", "Earnings", "Price", "Change %", "Volume",
    ),
    "171": (
        "Ticker", "Beta", "ATR", "SMA20", "SMA50", "SMA200", "52W High", "52W Low", "RSI", "Price", "Change %",
        "Change from Open %", "Gap", "Volume",
    ),
}  # fmt: skip


class Request(NamedTuple):
    path: str
    params: Dict[str, str]
    timeout: Any


def answer(body: Any, status: int = 200, **headers: str) -> requests.Response:
    """An HTTP response. A list or dictionary becomes JSON, and bytes are sent as they are."""
    response = requests.Response()
    response.status_code = status
    response.headers.update({key.replace("_", "-"): value for key, value in headers.items()})
    response.encoding = "utf-8"
    text = body if isinstance(body, (str, bytes)) else json.dumps(body)
    response._content = text.encode() if isinstance(text, str) else text
    return response


class Site:
    """Answers the library's requests from memory and keeps them in ``requests``.

    ``pages`` maps a path such as "/quote.ashx" to a page, or to a function of the request's parameters. A page is a text,
    a list or dictionary (sent as JSON), a response from ``answer``, or an exception to raise.
    """

    def __init__(self) -> None:
        self.pages: Dict[str, Any] = {}
        self.requests: List[Request] = []

    def get(self, url: str, params: Optional[dict] = None, timeout: Any = None, **_options: Any) -> requests.Response:
        parts = urlsplit(url)
        request = Request(
            parts.path, dict(parse_qsl(parts.query)) | {k: str(v) for k, v in (params or {}).items()}, timeout
        )
        self.requests.append(request)
        page = self.pages[parts.path]
        page = page(request.params) if callable(page) else page
        if isinstance(page, Exception):
            raise page
        response = page if isinstance(page, requests.Response) else answer(page)
        response.url = url
        return response

    def paths(self) -> List[str]:
        return [request.path for request in self.requests]


def screener(
    stocks: Sequence[Dict[str, str]], matches: Optional[Callable[[str, Dict[str, str]], bool]] = None
) -> Callable[[Dict[str, str]], str]:
    """A screener with these stocks, 20 to a page, in the given order. ``matches`` applies the filter ``f``."""

    def page(params: Dict[str, str]) -> str:
        wanted = params.get("f")
        found = [stock for stock in stocks if matches is None or not wanted or matches(wanted, stock)]
        first = int(params.get("r", 1)) - 1
        return screen_page(VIEWS[params["v"]], found[first : first + PAGE], len(found))

    return page


def screen_page(labels: Iterable[str], rows: Sequence[Dict[str, str]], total: int) -> str:
    """One page of the results grid, whose exact total stands in a JSON block."""
    labels = list(labels)

    def cell(role: str, index: int, label: str, text: str, ticker: str = "") -> str:
        name = "row" if index == 1 else label
        marker = f' data-ticker="{ticker}"' if ticker else ""
        return (
            f'<div role="{role}" aria-colindex="{index}" data-column-id="{name}"{marker}>{html.escape(text)}</div>'
            if role == "gridcell"
            else f'<div role="{role}" aria-colindex="{index}" data-column-id="{name}">'
            f'<span class="fv-table_header-label">{html.escape(text)}</span></div>'
        )

    header = "".join(cell("columnheader", i, label, label) for i, label in enumerate(["No.", *labels], 1))
    lines = ""
    for number, row in enumerate(rows, 1):
        cells = [cell("gridcell", 1, "No.", str(number))]
        for i, label in enumerate(labels, 2):
            # The logo tile repeats the first letter, so the text of the cell is not the ticker.
            text = row[label][0] + row[label] if label == "Ticker" else row.get(label, "-")
            cells.append(cell("gridcell", i, label, text, row["Ticker"] if label == "Ticker" else ""))
        lines += f'<div role="row" data-row-key="{row["Ticker"]}">{"".join(cells)}</div>'
    data = {"data": {"rows": [{} for _ in rows], "totalCount": total, "firstRow": 0, "pageSize": PAGE}}
    return (
        f'<div role="grid" aria-label="Screener results" aria-colcount="{len(labels) + 1}">'
        f'<div role="row">{header}</div>{lines}</div>'
        f'<script type="application/json" data-ssr-props="ssr-island-1">{json.dumps(data)}</script>'
    )


def company_page(
    metrics: Optional[Iterable[tuple]] = (("P/E", "38.16"), ("Price", "342.43")),
    *,
    name: str = "Apple Inc",
    description: str = "Apple, Inc. engages in the design, manufacture, and sale of smartphones.",
    peers: str = "AAPL,MSFT,SONY",
    news: Iterable[tuple] = (),
    trades: Iterable[tuple] = (),
    ratings: Iterable[tuple] = (),
) -> str:
    """The page of a company. ``metrics`` are (label, text) pairs, because a label can occur twice.

    ``news`` rows are (time, title, source), ``trades`` are (owner, role, date, kind, price, shares, value, filing time)
    and ``ratings`` are (date, action, firm, rating, target).
    """
    body = f'<h2 class="quote-header_ticker-wrapper_company"><a href="http://example.com">\n {name} </a></h2>'
    body += (
        '<div class="quote-header_categories"><a href="/screener/stocks?v=111&f=sec_technology">Technology</a>'
        '<a href="/screener/stocks?v=111&f=industry_consumerelectronics">Consumer Electronics</a>'
        '<a href="/screener/stocks?v=111&f=geo_usa">USA</a><a href="/screener/stocks?v=111&f=cap_mega">Mega</a>'
        '<a href="/screener/stocks?v=111&f=exch_nasd">NASD</a></div>'
    )
    if metrics is not None:
        cells = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>" for k, v in metrics)
        body += f'<table class="js-snapshot-table snapshot-table2">{cells}</table>'
    body += f'<div class="fullview-profile">{description}</div>' if description else ""
    body += f'<a href="/screener?t={peers}">Peers</a>' if peers else ""
    if ratings := list(ratings):
        keys = ("date", "action", "firm", "rating", "priceTarget")
        island = json.dumps({"ratings": [dict(zip(keys, row)) for row in ratings]})
        body += f'<script type="application/json" data-ssr-props="ssr-island-analyst-ratings-0">{island}</script>'
    if news := list(news):
        body += '<table class="fullview-news-outer">' + "".join(
            f'<tr><td>\n {time}\n </td><td><a href="https://example.com/{i}">\n {html.escape(title)}\n </a>'
            f"<span>({source})</span></td></tr>"
            for i, (time, title, source) in enumerate(news)
        ) + "</table>"  # fmt: skip
    if trades := list(trades):
        body += '<table class="body-table">' + _trades(("Insider Trading",), [((), row) for row in trades]) + "</table>"
    return body


def _trades(first: Sequence[str], rows: Iterable[tuple]) -> str:
    """Rows of insider trades: ready-made cells for the ``first`` columns, then the texts of the common ones."""
    header = (*first, "Relationship", "Date", "Transaction", "Cost", "#Shares", "Value ($)", "#Shares Total", "SEC Form 4")
    body = "<tr>" + "".join(f"<th>{name}</th>" for name in header) + "</tr>"
    for i, (cells, row) in enumerate(rows):
        body += "<tr>" + "".join(cells) + "".join(f"<td>{html.escape(str(value))}</td>" for value in row[:7])
        filed = row[7] if len(row) > 7 else "Dec 23 06:31 PM"
        body += f'<td>1,000</td><td><a href="http://www.sec.gov/{i}">{filed}</a></td></tr>'
    return body


def insider_page(rows: Iterable[tuple]) -> str:
    """The insider trades of the whole market: a ticker, then the same columns as in ``company_page``."""
    # The text of a ticker cell holds the letter of its logo as well: "TTAK".
    cells = [([f'<td data-boxover-ticker="{row[0]}"><span>{row[0][0]}</span>{row[0]}</td>'], row[1:]) for row in rows]
    return f"<table><tr><th>Unrelated</th></tr></table><table>{_trades(('Ticker', 'Owner'), cells)}</table>"


def performance_page(market: str, rows: Iterable[Dict[str, Any]]) -> str:
    """The table of forex, crypto or futures: percent changes in points, as Finviz sends them."""
    return f'<script type="application/json" id="{market}-perf-init-data">{json.dumps({"rows": list(rows)})}</script>'


def calendar_feed(rows: Sequence[Dict[str, Any]], *, date_field: str = "earningsDate", stops_after: Optional[int] = None):
    """A feed of earnings or dividends in pages, optionally one that ends before its reported total."""

    def page(params: Dict[str, str]) -> Dict[str, Any]:
        found = [row for row in rows if params["dateFrom"] <= str(row[date_field])[:10] <= params["dateTo"]]
        number, size = int(params["page"]), int(params["pageSize"])
        sent = found[: len(found) if stops_after is None else stops_after]
        items = sent[(number - 1) * size : number * size]
        return {"items": items, "page": number, "pageSize": size, "totalItemsCount": len(found)}

    return page


BLOCK_PAGE = "<html><head><title>Just a moment...</title></head><body>Enable JavaScript and cookies to continue</body></html>"
