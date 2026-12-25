"""The kind of an instrument follows from the broker's group, then from its name, then from its description."""

from types import SimpleNamespace

import pytest

from mtdata.shared.symbol_catalog import _symbol_category


def category(name, group, description=""):
    return _symbol_category(SimpleNamespace(name=name, path=f"{group}\\{name}", description=description))


@pytest.mark.parametrize(
    ("name", "group", "description", "expected"),
    [
        ("NFLX.NAS", "Stock CFD's\\Nasdaq", "Netflix Inc", "stocks"),
        ("BTU.NYSE", "Stock CFD's\\NYSE", "Peabody Energy Corp", "stocks"),
        ("TWE.AX", "Stock CFD's\\Australia", "Treasury Wine Estates", "stocks"),
        ("SOLV.NYSE", "Stock CFD's\\NYSE", "Solventum Corp", "stocks"),
        ("NEAR.US", "Stock CFD's\\Other US", "Interlink Electronics", "stocks"),
        ("XOM", "Stocks\\Energy", "Exxon Mobil", "stocks"),
        ("LINK.US", "Stock CFD's\\Other US", "Interlink Electronics shares", "stocks"),
        ("LINKUSD", "Crypto\\Majors", "Chainlink vs US Dollar", "crypto"),
        ("XPTUSD", "Commodities\\Metals", "Platinum spot", "commodities"),
        ("GBPSGD", "Forex\\Exotics", "Great Britain Pound vs Singapore Dollar", "forex"),
        ("OMX30", "Indices", "OMX Stockholm 30 Index", "indices"),
        ("NAS100", "Indices\\Nasdaq", "US Tech 100", "indices"),
        ("HK50", "Stock Indices\\Asia", "Hong Kong 50", "indices"),
        ("NATGAS.F", "Commodities", "Natural Gas (near month)", "commodities"),
        ("Coffee_H7", "Softs", "US Coffee C Future", "commodities"),
        ("XAUUSD", "Forex\\Metals", "Gold vs US Dollar", "commodities"),
        ("USDDKK", "Forex\\Exotics", "US Dollar vs Danish Krone", "forex"),
        ("SPY", "ETFs", "SPDR S&P 500 Trust", "etfs"),
        ("TLT", "ETFs", "iShares 20+ Year Treasury Bond", "etfs"),
        ("BTC10", "Crypto\\Indices", "Crypto 10", "indices"),
    ],
)
def test_the_brokers_group_comes_first(name, group, description, expected):
    assert category(name, group, description) == expected


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        ("StockCFDs", "stocks"), ("USShares", "stocks"), ("SharesUS", "stocks"), ("CFDStocks", "stocks"),
        ("IndicesCFD", "indices"), ("SpotMetals", "commodities"), ("FXMajors", "forex"), ("ForexExotics", "forex"),
        ("ETFsUS", "etfs"), ("BondETFs", "etfs"), ("CryptoCFD", "crypto"), ("Vagabonds", "other"),
    ],
)  # fmt: skip
def test_the_words_of_a_group_can_be_written_as_one(group, expected):
    assert category("ABC", group) == expected


def test_a_fund_in_a_group_of_shares_is_an_etf():
    assert category("FXI.NYSE", "Stock CFD's\\NYSE", "iShares China Large-Cap ETF") == "etfs"


@pytest.mark.parametrize(
    ("name", "group", "description", "expected"),
    [
        # Groups that name an exchange or only a region.
        ("AAPL", "NYSE", "Apple", "stocks"),
        ("AAPL", "Nasdaq", "Apple", "stocks"),
        ("WMT", "CFD\\US", "Walmart Inc", "stocks"),
        ("NEM", "CFD\\US", "Newmont Gold Corp", "stocks"),
        ("SONY", "US", "Sony Group Corp ADR", "stocks"),
        ("EURUSD.a", "Majors", "Euro vs US Dollar", "forex"),
        ("LTCUSD", "Majors", "Litecoin vs US Dollar", "crypto"),
        ("XCUUSD", "Markets\\Spot", "Copper spot", "commodities"),
        ("GOLD", "Spot", "", "commodities"),
        ("XAUUSD.r", "Raw", "", "commodities"),
        ("XAGUSD", "Majors", "", "commodities"),
        ("US10Y", "CFD", "US 10-Year Treasury", "bonds"),
        ("US100", "CFD", "Nasdaq 100", "indices"),
        ("DE40", "CFD", "Germany 40 Index", "indices"),
        ("ABC", "CFD", "Something else", "other"),
    ],
)
def test_without_a_clear_group_the_name_and_the_description_decide(name, group, description, expected):
    assert category(name, group, description) == expected
