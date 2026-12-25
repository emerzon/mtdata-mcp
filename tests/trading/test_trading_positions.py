from types import SimpleNamespace

from mtdata.core.trading import positions, validation


def test_position_side_resolution_accepts_text_without_mt5_constants():
    assert validation._resolve_position_side(SimpleNamespace(type="buy")) == "BUY"
    assert validation._resolve_position_side(SimpleNamespace(type="SELL_LIMIT")) == "SELL"
    assert validation._resolve_position_side(SimpleNamespace(type=0)) == "BUY"
    assert validation._resolve_position_side(SimpleNamespace(type=1)) == "SELL"


def test_normalize_trade_read_output_keeps_request_echoes_by_default():
    out = positions._normalize_trade_read_output(
        [{"ticket": 1, "symbol": "EURUSD"}],
        request=SimpleNamespace(symbol="EURUSD", limit=5),
        kind="open_positions",
    )

    assert out["symbol"] == "EURUSD"
    assert out["pagination"]["limit"] == 5
    assert out["scope"] == "symbol"
    assert out["count"] == 1
    assert out["row_key"] == "items"


def test_normalize_trade_read_output_compact_omits_request_echoes():
    out = positions._normalize_trade_read_output(
        [{"ticket": 1, "symbol": "EURUSD"}],
        request=SimpleNamespace(symbol="EURUSD", ticket=1, limit=5, detail="compact"),
        kind="open_positions",
    )

    assert out["count"] == 1
    assert "scope" not in out
    assert "symbol" not in out
    assert "ticket" not in out
    assert "limit" not in out


def test_normalize_trade_read_output_open_positions_includes_as_of():
    out = positions._normalize_trade_read_output(
        {"items": [{"ticket": 1, "symbol": "EURUSD"}]},
        request=SimpleNamespace(symbol="EURUSD", ticket=1, limit=5, detail="compact"),
        kind="open_positions",
    )
    assert isinstance(out.get("as_of"), str) and out["as_of"].endswith("Z")


def test_normalize_trade_read_output_error_omits_success_collection_fields():
    out = positions._normalize_trade_read_output(
        {
            "error": "Failed to get open positions",
            "error_code": "mt5_connection_error",
            "remediation": "Reconnect MT5.",
        },
        request=SimpleNamespace(symbol="EURUSD", detail="full"),
        kind="open_positions",
    )

    assert out == {
        "success": False,
        "error": "Failed to get open positions",
        "error_code": "mt5_connection_error",
        "remediation": "Reconnect MT5.",
    }
    assert not {"kind", "scope", "count", "items", "as_of", "symbol"} & set(out)


def test_normalize_trade_history_error_omits_success_collection_fields():
    out = positions._normalize_trade_read_output(
        {
            "error": "Could not parse historical datetime bound(s).",
            "error_code": "invalid_datetime",
            "remediation": "Correct the listed start/end value.",
        },
        request=SimpleNamespace(
            start="nonsense",
            end="now",
            detail="compact",
        ),
        kind="trade_history",
        account_currency="USD",
    )

    assert out["success"] is False
    assert out["error_code"] == "invalid_datetime"
    assert not {"kind", "scope", "count", "items", "row_key", "currency", "filters_applied"} & set(out)


def test_normalize_trade_read_output_unexpected_type_is_error_only():
    out = positions._normalize_trade_read_output(
        None,
        request=SimpleNamespace(detail="compact"),
        kind="open_positions",
    )

    assert out == {
        "success": False,
        "error": "Unexpected open_positions payload type: NoneType",
    }


def test_open_position_protection_summary_surfaces_missing_levels():
    out = {
        "success": True,
        "items": [
            {"ticket": 1, "sl": 0.0, "tp": 1.2},
            {"ticket": 2, "sl": None, "tp": 0.0},
            {"ticket": 3, "sl": 1.0, "tp": 1.3},
        ],
    }

    out = positions._attach_open_position_protection_summary(out)

    assert out["protection_summary"] == {
        "positions": 3,
        "positions_without_stop_loss": 2,
        "positions_without_take_profit": 1,
        "positions_missing_any_protection": 2,
        "fully_unprotected_positions": 1,
    }
    assert out["protection_warning"] == "2 of 3 positions have no stop loss, so nothing limits their loss: 1, 2."
    assert list(out).index("protection_warning") < list(out).index("items")


def test_normalize_trade_read_output_compact_empty_keeps_contract_shape():
    out = positions._normalize_trade_read_output(
        [],
        request=SimpleNamespace(detail="compact"),
        kind="open_positions",
    )

    as_of = out.pop("as_of", None)
    assert isinstance(as_of, str) and as_of.endswith("Z")
    assert out.pop("pagination")["total"] == 0
    assert out == {
        "success": True,
        "kind": "open_positions",
        "count": 0,
        "items": [],
        "row_key": "items",
        "empty": True,
        "message": "No open positions matched the request.",
        "hint": (
            "Normal when flat; relax symbol/ticket filters or check trade_account_info."
        ),
    }


def test_normalize_trade_read_output_adds_volume_units():
    out = positions._normalize_trade_read_output(
        [{"ticket": 1, "symbol": "EURUSD", "volume": 0.1}],
        request=SimpleNamespace(detail="compact"),
        kind="open_positions",
    )

    assert out["units"] == {"volume": "broker_lot"}


def test_normalize_trade_read_output_rounds_money_fields():
    out = positions._normalize_trade_read_output(
        [
            {
                "ticket": 1,
                "symbol": "BTCUSD",
                "profit": -1.8900000000000001,
                "swap": 0.07999999999999999,
            }
        ],
        request=SimpleNamespace(detail="compact"),
        kind="open_positions",
    )

    assert out["items"][0]["profit"] == -1.89
    assert out["items"][0]["swap"] == 0.08


def test_normalize_trade_read_output_trims_price_and_millisecond_artifacts():
    out = positions._normalize_trade_read_output(
        [
            {
                "ticket": 1,
                "symbol": "EURUSD",
                "price_open": 1.1627399999999999,
                "price_current": 1.1710099999999999,
                "sl": 1.1600000000000001,
                "tp": 1.1800000000000002,
                "time_msc": 1778822029181.0,
            }
        ],
        request=SimpleNamespace(detail="compact"),
        kind="open_positions",
    )

    row = out["items"][0]
    assert row["price_open"] == 1.16274
    assert row["price_current"] == 1.17101
    assert row["sl"] == 1.16
    assert row["tp"] == 1.18
    assert row["time_msc"] == 1778822029181


def test_normalize_trade_read_output_converts_unset_sl_tp_to_null():
    out = positions._normalize_trade_read_output(
        [{"ticket": 1, "symbol": "EURUSD", "sl": 0.0, "tp": 0}],
        request=SimpleNamespace(detail="compact"),
        kind="open_positions",
    )

    assert out["items"][0]["sl"] is None
    assert out["items"][0]["tp"] is None
