"""Which market a news request is about, and what headlines call it.

One table each for currencies, for indices and commodities, and for coins. Everything that depends on the instrument is
read from them: the words that make a headline related, the currencies whose releases move it, and its names elsewhere.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from itertools import chain
from types import SimpleNamespace
from typing import Any, Dict, Mapping, NamedTuple, Optional

from ..shared.symbol_catalog import _symbol_category
from ..shared.symbols import (
    CRYPTO_SYMBOL_HINTS,
    FOREX_CURRENCY_CODES,
    is_probably_crypto_symbol,
    is_probably_forex_symbol,
    non_us_venue_suffix,
    normalize_equity_provider_symbol,
)
from ..utils.security import without_hidden_text


def _terms(text: str) -> tuple[str, ...]:
    return tuple(term.strip() for term in text.split(",") if term.strip())


class Currency(NamedTuple):
    """What headlines call a currency, its central bank and its economy."""

    money: tuple[str, ...]
    bank: tuple[str, ...]
    places: tuple[str, ...]


# Terms with a capital letter count only if they are written that way: "Fed", but not "fed".
CURRENCIES = {
    code: Currency(_terms(f"{code}, {money}"), _terms(bank), _terms(places))
    for code, money, bank, places in (
        ("USD", "dollar, greenback", "Fed, FOMC, Federal Reserve, Warsh",
         "US, United States, America, American, White House, Trump"),
        ("EUR", "euro", "ECB, European Central Bank, Lagarde",
         "euro zone, eurozone, euro area, Germany, German, Bund, France, French, Italy, Italian, Spain, Spanish"),
        ("GBP", "pound, sterling", "BoE, Bank of England", "UK, Britain, British, gilt"),
        ("JPY", "yen", "BoJ, Bank of Japan, Ueda", "Japan, Japanese, Tokyo"),
        ("AUD", "Aussie", "RBA", "Australia, Australian"),
        ("NZD", "kiwi", "RBNZ", "New Zealand"),
        ("CAD", "loonie", "BoC, Bank of Canada", "Canada, Canadian"),
        ("CHF", "franc", "SNB, Swiss National Bank", "Switzerland, Swiss"),
        ("CNY", "yuan, renminbi, CNH", "PBOC, People's Bank of China", "China, Chinese, Beijing"),
        ("SEK", "krona", "Riksbank", "Sweden, Swedish"),
        ("NOK", "krone", "Norges Bank", "Norway, Norwegian"),
        ("MXN", "peso", "Banxico", "Mexico, Mexican"),
        ("ZAR", "rand", "SARB", "South Africa, South African"),
        ("SGD", "", "MAS", "Singapore"),
        ("HKD", "", "HKMA", "Hong Kong"),
    )
}  # fmt: skip
# The currency whose economy counts for another code. Coins have none: ETHBTC follows the dollar.
_SAME_CURRENCY = {
    "USDT": "USD", "USDC": "USD", "BUSD": "USD", "USX": "USD", "BTC": "USD", "ETH": "USD", "CNH": "CNY", "GBX": "GBP",
}  # fmt: skip


class Asset(NamedTuple):
    """An index or commodity: its words in headlines, how brokers begin its name, and its names at Finviz and CNBC."""

    names: tuple[str, ...]
    symbols: tuple[str, ...]
    currency: str
    finviz: str
    cnbc: str


def _assets(*rows: tuple[str, str, str, str, str, str]) -> Dict[str, Asset]:
    return {key: Asset(_terms(names), _terms(symbols), *rest) for key, names, symbols, *rest in rows}


INDICES = _assets(
    ("SPX", "S&P 500, S&P, SPX, Nasdaq, Dow", "US500, SPX500, SP500, SPX, S&P 500", "USD", "ES", ".SPX"),
    ("NAS", "Nasdaq, NDX, tech stocks, tech shares, technology stocks, chip stocks, Big Tech, Magnificent Seven",
     "NAS100, US100, USTEC, NDX, NASDAQ", "USD", "NQ", ".NDX"),
    ("DJI", "Dow, DJIA", "US30, DJ30, DJI, WS30, DOW30, DOW JONES", "USD", "YM", ".DJI"),
    ("RUT", "Russell 2000, small-cap stocks", "US2000, RUSSELL", "USD", "ER2", ".RUT"),
    ("DAX", "DAX, European stocks, European shares", "GER40, GER30, DE40, DE30, DAX", "EUR", "DY", ".GDAXI"),
    ("STOXX", "Stoxx, European stocks, European shares", "EU50, EUSTX50, STOXX50", "EUR", "EX", ".STOXX50E"),
    ("CAC", "CAC 40, European stocks, European shares", "FRA40, F40, CAC40, CAC 40", "EUR", "", ".FCHI"),
    # Not FTSE alone: those of Milan, China and South Africa are called FTSE, too.
    ("FTSE", "FTSE, London stocks", "UK100, FTSE100, FTSE 100", "GBP", "", ".FTSE"),
    ("NIKKEI", "Nikkei, Topix", "JP225, JPN225, NIKKEI, N225", "JPY", "NKD", ".N225"),
    ("HSI", "Hang Seng, Hong Kong stocks, Hong Kong shares", "HK50, HANG SENG", "HKD", "", ".HSI"),
    ("CN50", "Chinese stocks, Chinese shares, CSI 300, Shanghai Composite", "CN50, CHINA50, CHINA A50", "CNY", "", ""),
    ("ASX", "ASX, Australian stocks, Australian shares", "AUS200, ASX200, ASX 200", "AUD", "", ".AXJO"),
    ("DXY", "dollar, greenback", "DXY, USDX, USDINDEX, DOLLAR INDEX", "USD", "DX", ".DXY"),
)  # fmt: skip
COMMODITIES = _assets(
    ("XAU", "gold, bullion, XAU", "XAU, GOLD", "USD", "GC", "@GC.1"),
    ("XAG", "silver, bullion, XAG", "XAG, SILVER", "USD", "SI", "@SI.1"),
    ("XPT", "platinum", "XPT, PLATINUM", "USD", "PL", "@PL.1"),
    ("XPD", "palladium", "XPD, PALLADIUM", "USD", "PA", "@PA.1"),
    ("XCU", "copper", "XCU, COPPER", "USD", "HG", "@HG.1"),
    ("BRENT", "oil, crude, OPEC, Brent, WTI", "BRENT, UKOIL, XBR", "USD", "QA", "@LCO.1"),
    ("WTI", "oil, crude, OPEC, WTI, Brent", "WTI, USOIL, XTI, CRUDE", "USD", "CL", "@CL.1"),
    ("NG", "natural gas, natgas, LNG", "NATGAS, NGAS, XNG, NATURAL GAS", "USD", "NG", "@NG.1"),
)
# The other coins have ordinary words as names, such as Stellar or Avalanche. Headlines about them need the code.
COINS = {code: (code,) for code in CRYPTO_SYMBOL_HINTS} | {
    "BTC": ("BTC", "bitcoin"),
    "ETH": ("ETH", "ethereum", "ether"),
    "XRP": ("XRP", "Ripple"),
    "LTC": ("LTC", "litecoin"),
    "BCH": ("BCH", "bitcoin cash"),
    "DOGE": ("DOGE", "dogecoin"),
    "SOL": ("SOL", "solana"),
    "ADA": ("ADA", "cardano"),
    "DOT": ("DOT", "polkadot"),
    "LINK": ("LINK", "chainlink"),
}
_CRYPTO_MARKET = ("crypto", "cryptocurrency", "cryptocurrencies", "digital asset", "stablecoin")
_US_STOCKS = ("Wall Street", "US stocks", "US shares", "stock futures", "stock market", "stocks")
_ASSET_CLASSES = {
    "forex": "forex", "crypto": "crypto", "indices": "index", "commodities": "commodity", "bonds": "bond",
    "stocks": "equity", "etfs": "equity",
}  # fmt: skip
_QUOTE_CODES = sorted({*FOREX_CURRENCY_CODES, *_SAME_CURRENCY}, key=len, reverse=True)
_NO_NAMES = frozenset("cash cfd contract dollar future futures index new rolling spot".split())
# Coins, metals and currencies that are called like something else. Headlines about them need the code or the country.
_ORDINARY_WORDS = frozenset(
    "compound curve dash flow lead maker near optimism pound real render sandbox stacks waves won".split()
)


@dataclass(frozen=True)
class InstrumentContext:
    """What a symbol stands for, and which words make a headline news about it."""

    symbol: str
    asset_class: str  # forex, crypto, index, commodity, bond or equity
    base_asset: Optional[str]
    quote_asset: Optional[str]
    names: tuple[str, ...] = ()
    market_names: tuple[str, ...] = ()  # of its market as a whole, or of the dollar's side
    description: Optional[str] = None
    metadata_hints: Mapping[str, str] = field(default_factory=dict)

    @property
    def currencies(self) -> set[str]:
        """The currencies whose releases move the instrument."""
        known = INDICES.get(self.base_asset or "") if self.asset_class == "index" else None
        profit = self.metadata_hints.get("currency_profit", "").upper()
        codes = {known.currency if known else profit or self.quote_asset or "USD"}
        if self.asset_class == "forex":
            codes = {self.base_asset, self.quote_asset}
        elif self.asset_class in {"commodity", "crypto"}:
            codes.add("USD")  # the world trades them in dollars, whatever the broker settles them in
        return {_SAME_CURRENCY.get(code, code) for code in codes if code}

    @property
    def follows_us_economy(self) -> bool:
        """Whether the Fed and US data count as news about it. For oil, coins and shares they are too far off."""
        moved = self.asset_class in {"forex", "index", "bond"} or self.base_asset in {"XAU", "XAG"}
        return moved and "USD" in self.currencies

    @property
    def tickers(self) -> list[str]:
        """The tickers of a share at sites that know US listings only."""
        if self.asset_class != "equity" or non_us_venue_suffix(self.symbol):
            return []
        if self.metadata_hints.get("currency_profit", "USD") != "USD":
            return []
        # MT5 names are case-sensitive, and some brokers add small letters to a ticker: AAPLm.
        name = re.sub(r"(?<=[A-Z])[a-z]{1,3}$", "", self.symbol.lstrip("#"))
        ticker = normalize_equity_provider_symbol(name)
        # What stands before an unknown suffix is a US ticker only if the broker says that the share trades in dollars.
        root = re.match(r"[A-Z0-9]+(?=[._])", ticker)
        return [ticker, root[0]] if root and "currency_profit" in self.metadata_hints else [ticker]

    @property
    def finviz_row(self) -> Optional[str]:
        """Its ticker in the performance table of Finviz: forex, crypto or futures."""
        if self.asset_class == "forex":
            return f"{self.base_asset}{self.quote_asset}"
        if self.asset_class == "crypto":
            return f"{self.base_asset}USD"
        asset = (INDICES | COMMODITIES).get(self.base_asset or "")
        return asset.finviz or None if asset else None

    @property
    def cnbc_symbols(self) -> list[str]:
        if self.asset_class == "equity":
            return [ticker.replace("-", ".") for ticker in self.tickers[-1:]]  # BRK.B, and AAPL for AAPL.OQ
        if self.asset_class == "crypto":
            return [f"{self.base_asset}.CM="]
        if self.asset_class == "forex":
            pair = f"{self.base_asset}{self.quote_asset}"
            return [f"{pair.replace('USD', '') or pair}="]
        asset = (INDICES | COMMODITIES).get(self.base_asset or "")
        return [asset.cnbc] if asset and asset.cnbc else []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "asset_class": self.asset_class,
            "base_asset": self.base_asset,
            "quote_asset": self.quote_asset,
            "names": [*self.names, *self.market_names],
            "description": self.description,
            "metadata_hints": dict(self.metadata_hints),
        }


def _name_in(description: str) -> str:
    """The name in a broker's description, for example Hong Kong in "Hong Kong 50 Index", or "" if it says too little."""
    words = re.findall(r"[^\W\d_]{3,}", description)
    name = " ".join(word for word in words if word.lower() not in _NO_NAMES)
    return "" if name.lower() in _ORDINARY_WORDS else name


def _economy_words(code: str) -> tuple[str, ...]:
    known = CURRENCIES.get(_SAME_CURRENCY.get(code, code))
    if known is None:
        return ()
    # "US" alone says little: most headlines are about something in the US.
    return known.bank if known is CURRENCIES["USD"] else known.bank + known.places


def _currency_words(code: str, description: str = "") -> tuple[str, ...]:
    known = CURRENCIES.get(_SAME_CURRENCY.get(code, code))
    if known:
        return known.money + _economy_words(code)
    country, _space, money = description.strip().rpartition(" ")  # Turkish Lira
    return tuple(filter(None, (code, _name_in(country).title(), _name_in(money).lower())))


def _find_asset(table: Mapping[str, Asset], name: str, description: str) -> Optional[str]:
    """Find an index or commodity by how its symbol begins, or else by a word of the description."""
    text = description.upper()
    by_name = (key for key, asset in table.items() if name.startswith(asset.symbols))
    by_word = (key for key, asset in table.items() if re.search(rf"\b(?:{'|'.join(asset.symbols)})\b", text))
    return next(chain(by_name, by_word), None)


def _guess_by_name(name: str) -> Optional[str]:
    """Tell the kind of a symbol that the broker does not describe. Its whole name has to fit: SOLUSD, but not SOLV.

    Only behind a currency there can be letters that a broker adds: XAUUSDm.
    """
    if is_probably_forex_symbol(name[:6]):
        return "forex"
    quote = rf"(?:(?:{'|'.join(_QUOTE_CODES)})[A-Z]{{0,3}})"
    for asset_class, table in (("index", INDICES), ("commodity", COMMODITIES)):
        starts = "|".join(re.escape(start) for asset in table.values() for start in asset.symbols)
        if re.fullmatch(rf"(?:{starts})\d*{quote}?", name):
            return asset_class
    is_coin = name in COINS or is_probably_crypto_symbol(name) or re.fullmatch(r"[A-Z0-9]{2,10}USD[TC]?", name)
    return "crypto" if is_coin else None


def describe_instrument(symbol: str, info: Any = None) -> InstrumentContext:
    """Tell what a symbol stands for. ``info`` are the broker's details of it, if there are any."""
    fields = ("path", "description", "currency_base", "currency_profit")
    given = {key: getattr(info, key, None) for key in fields}
    hints = {
        key: text for key, value in given.items() if isinstance(value, str) and (text := without_hidden_text(value).strip())
    }
    description, profit = hints.get("description", ""), hints.get("currency_profit", "").upper()
    # Without what brokers put around a name: "US500" for .US500, [US500] or US500.cash.
    name = next(iter(re.findall(r"[A-Z0-9/]+", symbol.upper())), "").replace("/", "")
    broker_says = SimpleNamespace(name=symbol, path=hints.get("path", ""), description=description)
    pair = hints.get("currency_base", "").upper(), profit
    if len({*filter(None, pair)}) < 2:
        pair = (name[:3], name[3:6]) if is_probably_forex_symbol(name[:6]) else None
    category = _symbol_category(broker_says) if hints else "other"
    if category == "forex" and (
        pair is None or _find_asset(COMMODITIES, name, "") or is_probably_crypto_symbol(name)
    ):
        category = "other"  # the dollar index, gold or a coin in a group of currencies
    asset_class = _ASSET_CLASSES.get(category) or _guess_by_name(name)
    if asset_class is None:
        asset_class = "forex" if pair and name.startswith("".join(pair)) else "equity"
    # "US Dollar vs Turkish Lira", "Euro / Dollar"
    first, _vs, second = re.sub(r"\s(?:vs?\.?|versus|to|/)\s", "/", description, flags=re.IGNORECASE).partition("/")
    base = quote = None
    names: tuple[str, ...] = ()
    market: tuple[str, ...] = ()
    if asset_class == "forex":
        base, quote = pair
        words = {base: _currency_words(base, first), quote: _currency_words(quote, second)}
        market = words.pop("USD", ())
        names = tuple(word for side in words.values() for word in side)
    elif asset_class == "crypto":
        known = max((code for code in COINS if name.startswith(code)), key=len, default="")
        fits = name.removeprefix(known).startswith if known else name.endswith
        quote = profit or next(filter(fits, _QUOTE_CODES), None)
        base = known or name.partition(quote or " ")[0]
        names, market = COINS.get(base) or (base, _name_in(first).title()), _CRYPTO_MARKET
    elif asset_class in {"index", "commodity"}:
        table = INDICES if asset_class == "index" else COMMODITIES
        base = _find_asset(table, name, description)
        # Headlines write Singapore, but cocoa.
        called = _name_in(description).title() if asset_class == "index" else _name_in(first).lower()
        names = table[base].names + table[base].symbols if base else (called,)
        base = base or name
    elif asset_class == "bond":
        names = ("bond market", "bond yield")
    if asset_class == "commodity":
        quote = profit or next((code for code in _QUOTE_CODES if name.endswith(code)), "USD")
    if asset_class != "equity":
        # Headlines of brokers write the symbol, too: "EURUSD: technical outlook".
        names = tuple(dict.fromkeys(filter(None, (*names, name, f"{base}{quote}" if quote else ""))))
    context = InstrumentContext(symbol, asset_class, base, quote, names, market, description or None, hints)
    if asset_class in {"index", "bond"}:
        (code,) = context.currencies
        stocks = _US_STOCKS if (asset_class, code) == ("index", "USD") and base != "DXY" else ()
        return replace(context, market_names=stocks + _economy_words(code))
    if asset_class == "commodity" and context.follows_us_economy:
        return replace(context, market_names=_currency_words("USD"))
    return context
