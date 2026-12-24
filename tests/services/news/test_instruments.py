"""What a symbol stands for: from the broker's data, or from its name if there are none."""

from types import SimpleNamespace

import pytest

from mtdata.services.news_markets import describe_instrument
from mtdata.services.news_words import related_words


def described(symbol, group, description, base="USD", profit="USD"):
    path = f"{group}\\{symbol}"
    info = SimpleNamespace(path=path, description=description, currency_base=base, currency_profit=profit)
    return describe_instrument(symbol, info)


@pytest.mark.parametrize(
    ("symbol", "group", "description", "asset_class", "tickers"),
    [
        ("GS.NYSE", "Stock CFD's\\NYSE", "Goldman Sachs Group Inc", "equity", ["GS"]),
        ("NEE.NYSE", "Stock CFD's\\NYSE", "NextEra Energy Inc", "equity", ["NEE"]),
        ("GOLD.NYSE", "Stocks\\NYSE", "Barrick Gold Corp", "equity", ["GOLD"]),
        ("SOLV.NYSE", "Stock CFD's\\NYSE", "Solventum Corp", "equity", ["SOLV"]),
        ("ETHA.NAS", "Stock CFD's\\Nasdaq", "iShares Ethereum Trust", "equity", ["ETHA"]),
        ("MSFT", "Equities\\US", "Microsoft Corp", "equity", ["MSFT"]),
        ("WMT", "NYSE", "Walmart Inc", "equity", ["WMT"]),
        ("SONY", "CFD\\US", "Sony Group Corp ADR", "equity", ["SONY"]),
        ("SPY", "ETFs", "SPDR S&P 500 ETF Trust", "equity", ["SPY"]),
        ("TSLA.NAS-24", "Stock CFD's\\Nasdaq", "Tesla Inc", "equity", ["TSLA"]),
        ("BRK.B", "Stock CFD's\\NYSE", "Berkshire Hathaway Inc", "equity", ["BRK-B"]),
        ("AAPLm", "Stocks", "Apple Inc", "equity", ["AAPL"]),
        # An unknown suffix is tried first, because it may belong to the ticker.
        ("AAPL.OQ", "Stocks", "Apple Inc", "equity", ["AAPL.OQ", "AAPL"]),
    ],
)
def test_the_brokers_group_makes_a_share_a_share(symbol, group, description, asset_class, tickers):
    context = described(symbol, group, description)
    assert (context.asset_class, context.tickers) == (asset_class, tickers)
    assert (context.base_asset, context.quote_asset) == (None, None)


@pytest.mark.parametrize(
    ("symbol", "group", "description", "base", "profit", "expected"),
    [
        ("XTIUSD", "Commodities", "West Texas Intermediate Crude Oil", "USD", "USD", ("commodity", "WTI", "USD")),
        ("XNGUSD", "Commodities", "Natural Gas", "USD", "USD", ("commodity", "NG", "USD")),
        ("XPTUSD", "Metals", "Platinum vs US Dollar", "XPT", "USD", ("commodity", "XPT", "USD")),
        ("XAUUSDm", "Forex\\Metals", "Gold vs US Dollar", "XAU", "USD", ("commodity", "XAU", "USD")),
        ("XAGUSD", "Metals", "Silver, moves with gold", "XAG", "USD", ("commodity", "XAG", "USD")),
        ("USOILm", "Energies", "WTI Crude Oil", "USD", "USD", ("commodity", "WTI", "USD")),
        ("OILB", "Energies", "Brent Crude Oil", "USD", "USD", ("commodity", "BRENT", "USD")),
        ("COCOA", "Softs", "US Cocoa Cash", "USD", "USD", ("commodity", "COCOA", "USD")),
        ("BTCUSDT", "Crypto", "Bitcoin vs Tether", "BTC", "USDT", ("crypto", "BTC", "USDT")),
        ("BTCUSDm", "Crypto", "Bitcoin vs US Dollar", "BTC", "USD", ("crypto", "BTC", "USD")),
        ("PEPEUSDm", "Crypto", "Pepe vs US Dollar", "PEP", "USD", ("crypto", "PEPE", "USD")),
        ("US100", "Indices", "Nasdaq 100 Index", "USD", "USD", ("index", "NAS", None)),
        ("SP500", "Indices", "S&P 500 Index", "USD", "USD", ("index", "SPX", None)),
        ("USTECH", "Indices", "US Tech 100 Index", "USD", "USD", ("index", "NAS", None)),
        ("US500.cash", "Indices", "US 500 Cash", "USD", "USD", ("index", "SPX", None)),
        ("[SP500]", "Indices", "Standard index CFD", "USD", "USD", ("index", "SPX", None)),
        ("GER30", "Indices", "Germany 30 Index", "EUR", "EUR", ("index", "DAX", None)),
        ("EURUSDm", "Forex", "Euro vs US Dollar", "EUR", "USD", ("forex", "EUR", "USD")),
        ("US10Y", "Bonds", "US 10-Year Treasury Note", "USD", "USD", ("bond", None, None)),
        # One currency is no pair, whatever the group is called.
        ("DXY", "Forex", "US Dollar Index", "USD", "USD", ("index", "DXY", None)),
        ("USDX", "FX Majors", "US Dollar Index", "USD", "USD", ("index", "DXY", None)),
        ("DX_FUT", "Futures", "US Dollar Index", "USD", "USD", ("index", "DXY", None)),
        # Neither are gold and coins.
        ("XAUUSD", "Forex", "Gold vs US Dollar", "XAU", "USD", ("commodity", "XAU", "USD")),
        ("GOLD", "Forex", "Gold", "XAU", "USD", ("commodity", "XAU", "USD")),
        ("BTCUSD", "Forex", "Bitcoin vs US Dollar", "BTC", "USD", ("crypto", "BTC", "USD")),
        ("USA30", "Indices", "Dow Jones Industrial Average", "USD", "USD", ("index", "DJI", None)),
        ("USA500", "Indices", "S&P 500", "USD", "USD", ("index", "SPX", None)),
        ("CL-OIL", "Energies", "US Crude Oil Cash", "USD", "USD", ("commodity", "WTI", "USD")),
    ],
)
def test_other_kinds_come_from_the_group_and_the_table(symbol, group, description, base, profit, expected):
    context = described(symbol, group, description, base, profit)
    assert (context.asset_class, context.base_asset, context.quote_asset) == expected
    assert context.currencies == ({"EUR", "USD"} if expected[0] == "forex" else {"EUR"} if base == "EUR" else {"USD"})
    assert context.names and context.tickers == []


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [
        ("EURUSD", ("forex", "EUR", "USD")),
        ("EUR/USD", ("forex", "EUR", "USD")),
        ("DOGEUSD", ("crypto", "DOGE", "USD")),
        ("BNBUSDT", ("crypto", "BNB", "USDT")),
        ("AAVEUSDT", ("crypto", "AAVE", "USDT")),
        ("LINKUSD", ("crypto", "LINK", "USD")),
        ("BTC", ("crypto", "BTC", None)),
        ("NAS100.cash", ("index", "NAS", None)),
        ("US500.cash", ("index", "SPX", None)),
        ("USTEC", ("index", "NAS", None)),
        ("FTSE100", ("index", "FTSE", None)),
        ("HK50", ("index", "HSI", None)),
        ("NIKKEI225", ("index", "NIKKEI", None)),
        ("JPN225", ("index", "NIKKEI", None)),
        ("XAUUSD.a", ("commodity", "XAU", "USD")),
        ("XAUUSDM", ("commodity", "XAU", "USD")),
        ("BTCUSDM", ("crypto", "BTC", "USD")),
        ("GOLD", ("commodity", "XAU", "USD")),
        ("USOIL", ("commodity", "WTI", "USD")),
        ("XBRUSD", ("commodity", "BRENT", "USD")),
        ("NGAS", ("commodity", "NG", "USD")),
        # Tickers that only begin like a coin or an index.
        ("SOLV", ("equity", None, None)),
        ("SPXL", ("equity", None, None)),
        ("DOW", ("equity", None, None)),
        ("ZZZZNOTREAL", ("equity", None, None)),
    ],
)
def test_without_a_broker_the_whole_name_has_to_fit(symbol, expected):
    context = describe_instrument(symbol)
    assert (context.asset_class, context.base_asset, context.quote_asset) == expected
    assert context.description is None


def test_an_index_or_currency_outside_the_tables_takes_its_words_from_the_broker():
    singapore = described("SING30", "Stock Indices\\Asia", "Singapore 30 Index", "SGD", "SGD")
    assert (singapore.asset_class, singapore.base_asset, singapore.currencies) == ("index", "SING30", {"SGD"})
    assert singapore.names == ("Singapore", "SING30") and "Singapore" in singapore.market_names
    for group in ("Forex", "Exotics", "Raw"):
        lira = described("USDTRY.r", group, "US Dollar vs Turkish Lira", "USD", "TRY")
        assert (lira.asset_class, lira.currencies) == ("forex", {"USD", "TRY"})
        assert lira.names == ("TRY", "Turkish", "lira", "USDTRY") and "Fed" in lira.market_names


@pytest.mark.parametrize(
    ("symbol", "description", "profit", "currency"),
    [
        ("IT40", "FTSE MIB 40 Index", "EUR", "EUR"),
        ("SA40", "FTSE/JSE Top 40", "ZAR", "ZAR"),
        ("CHINA50", "FTSE China A50 Index", "USD", "CNY"),  # settled in dollars, but moved by China
    ],
)
def test_only_the_index_of_london_is_called_ftse_alone(symbol, description, profit, currency):
    context = described(symbol, "Indices", description, profit, profit)
    assert context.currencies == {currency}
    assert related_words("FTSE 100 slips as London stocks fall", context) == ([], [])


@pytest.mark.parametrize(
    ("symbol", "group", "description", "own", "others"),
    [
        ("XPBUSD", "Metals", "Lead vs US Dollar", None, "Nvidia, Micron lead chip sector higher"),
        ("LCATTLE", "Commodities", "Live Cattle", "Live cattle futures slip", "We now live in the age of assets"),
        ("COCOA", "Softs", "US Cocoa Cash", "Cocoa futures extend losses", "Cash piles grow"),
        ("USDBRL", "Forex", "US Dollar vs Brazilian Real", "Brazilian inflation tops 5%", "Gold and real rates"),
        ("USDPLN", "Forex", "US Dollar vs Polish Zloty", "Polish zloty slips", "Nail polish maker recalls product"),
        ("TRUMPUSD", "Crypto", "Official Trump vs US Dollar", "TRUMP token jumps", "Treasury official speaks"),
        ("MKRUSD", "Crypto", "Maker vs US Dollar", "MKR jumps 10%", "Chip Maker Raises Outlook"),
        ("XMRUSD", "Crypto", "Monero vs US Dollar", "Monero jumps 10%", "Shop opens"),
    ],
)
def test_ordinary_words_of_a_description_do_not_name_the_instrument(symbol, group, description, own, others):
    base, profit = (symbol[:3], symbol[3:]) if group == "Forex" else ("USD", "USD")
    context = described(symbol, group, description, base, profit)
    assert own is None or related_words(own, context)[0]
    assert related_words(others, context)[0] == []


def test_prices_in_pence_and_cents_belong_to_the_currency():
    assert described("VOD", "Shares UK", "Vodafone Group", "GBX", "GBX").currencies == {"GBP"}
    assert described("CORN", "Grains", "Corn", "USX", "USX").currencies == {"USD"}


def test_a_name_without_letters_does_not_match_every_headline():
    context = described("!!", "Crypto", "", "", "EUR")
    assert related_words("Coffee chain, bakery - open (new) shops", context) == ([], [])


def test_the_yuan_is_one_currency_at_home_and_abroad():
    for symbol in ("USDCNH", "USDCNY"):
        context = describe_instrument(symbol)
        assert {"yuan", "PBOC"} <= {*context.names} and context.currencies == {"USD", "CNY"}


@pytest.mark.parametrize(
    ("symbol", "description", "profit"),
    [
        ("BA.L", "BAE Systems plc", "GBP"),
        ("MC.PA", "LVMH", "EUR"),
        ("ALV.DE", "Allianz SE", "EUR"),
        ("BAE", "BAE Systems", "GBX"),
    ],
)
def test_foreign_shares_have_no_ticker_at_us_sites(symbol, description, profit):
    # BA is Boeing in the US.
    assert described(symbol, "Stock CFD's\\Europe", description, profit, profit).tickers == []


def test_without_a_broker_only_the_symbol_tells_where_a_share_is_listed():
    assert describe_instrument("BA.L").tickers == []
    assert described("BA.L", "Stock CFD's\\Europe", "BAE Systems plc").tickers == []  # whatever it is settled in
    # What stands before an unknown suffix can be another company.
    assert describe_instrument("AAPL.OQ").tickers == ["AAPL.OQ"]


def test_names_at_finviz_and_cnbc():
    def elsewhere(symbol):
        context = describe_instrument(symbol)
        return context.finviz_row, context.cnbc_symbols

    assert elsewhere("EURUSD.pro") == ("EURUSD", ["EUR="])
    assert elsewhere("USDJPY") == ("USDJPY", ["JPY="])
    assert elsewhere("EURGBP") == ("EURGBP", ["EURGBP="])
    assert elsewhere("BTCUSDT") == ("BTCUSD", ["BTC.CM="])
    assert elsewhere("XAUUSD") == ("GC", ["@GC.1"])
    assert elsewhere("XAGUSD") == ("SI", ["@SI.1"])
    assert elsewhere("NAS100") == ("NQ", [".NDX"])
    assert elsewhere("AAPL") == (None, ["AAPL"])
    assert elsewhere("BRK.B") == (None, ["BRK.B"])
    assert described("AAPL.OQ", "Stocks", "Apple Inc").cnbc_symbols == ["AAPL"]
