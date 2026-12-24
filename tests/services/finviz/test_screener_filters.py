"""Every way to write a filter, checked by the tokens that reach the site."""

import pytest

from mtdata.core.screener import screener as screener_tool
from tests.services.finviz._site import screener

screen = screener_tool.__wrapped__


@pytest.mark.parametrize(
    ("filters", "tokens"),
    [
        ({"Exchange": "NASDAQ", "Sector": "Technology"}, {"exch_nasd", "sec_technology"}),
        ('{"Exchange": "NASDAQ"}', {"exch_nasd"}),
        ('{"marketcap": "mega"}', {"cap_mega"}),
        ("cap_largeover,exch_nyse", {"cap_largeover", "exch_nyse"}),
        ("country=USA,marketcap=+mega", {"geo_usa", "cap_mega"}),
        ("country:USA,marketcap:large", {"geo_usa", "cap_large"}),
        ("pe_under=15,beta_under=1", {"fa_pe_u15", "ta_beta_u1"}),
    ],
)
def test_all_notations_reach_the_site_as_its_own_tokens(site, filters, tokens):
    site.pages["/screener.ashx"] = screener([])
    assert screen(filters=filters)["success"] is True
    (request,) = site.requests
    assert set(request.params["f"].split(",")) == tokens


@pytest.mark.parametrize(
    ("filters", "message", "invalid"),
    [
        ("not valid json", "Finviz screener shorthand tokens", None),
        ('["NASDAQ"]', "Got: '[\"NASDAQ\"]'", None),
        ("cap_largeover,sec_stock", "Unrecognized Finviz shorthand token(s): sec_stock", ["sec_stock"]),
        ("sharpe_above=2,beta_under=1", "Unsupported Finviz key=value filter or option", ["sharpe_above=2", "beta_under=1"]),
    ],
)
def test_a_filter_that_finviz_does_not_know_is_refused_before_a_request(site, filters, message, invalid):
    result = screen(filters=filters)
    assert result["success"] is False
    assert result["error_code"] == "finviz_screen_filters_invalid"
    assert message in result["error"]
    assert result["details"].get("invalid_tokens") == invalid
    assert result["details"]["valid_filter_examples"]
    assert "list_filters=true" in result["remediation"]
    assert site.requests == []
