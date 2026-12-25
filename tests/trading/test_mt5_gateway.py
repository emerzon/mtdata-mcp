import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import mtdata
from mtdata.core.mt5_gateway import create_mt5_gateway, mt5_connection_error
from mtdata.core.trading.gateway import create_trading_gateway, trading_connection_error
from mtdata.utils.mt5 import MT5ConnectionError
from mtdata.utils.mt5_enums import decode_mt5_enum_label
from mtdata.utils.tick_flags import TickFlag
from tests._terminal import mt5_constants


def test_mt5_gateway_ensure_connection_logs_finish_event(caplog):
    gateway = create_mt5_gateway(
        adapter=SimpleNamespace(),
        ensure_connection_impl=lambda: None,
    )

    with caplog.at_level("DEBUG", logger="mtdata.core.mt5_gateway"):
        gateway.ensure_connection()

    assert any(
        "event=finish operation=mt5_ensure_connection success=True" in record.message
        for record in caplog.records
    )


def test_mt5_gateway_ensure_connection_logs_exception(caplog):
    gateway = create_mt5_gateway(
        adapter=SimpleNamespace(),
        ensure_connection_impl=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with caplog.at_level("ERROR", logger="mtdata.core.mt5_gateway"):
        with pytest.raises(RuntimeError, match="boom"):
            gateway.ensure_connection()

    assert any(
        "event=error operation=mt5_ensure_connection" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("create", [create_mt5_gateway, create_trading_gateway])
def test_the_names_of_constants_are_looked_up_once(create):
    """The gateway could not be a key of the cache, so each deal of a history searched all constants again."""
    class Adapter:
        DEAL_TYPE_BUY, DEAL_TYPE_SELL = 0, 1
        searches = 0

        def __dir__(self):
            Adapter.searches += 1
            return super().__dir__()

    gateway = create(adapter=Adapter(), ensure_connection_impl=lambda: None)
    assert [decode_mt5_enum_label(gateway, code, prefix="DEAL_TYPE_") for code in (0, 1, 0, 1)] == ["Buy", "Sell"] * 2
    assert Adapter.searches == 1


def test_mt5_connection_error_returns_stage1_envelope():
    gateway = create_mt5_gateway(
        adapter=SimpleNamespace(),
        ensure_connection_impl=lambda: (_ for _ in ()).throw(
            MT5ConnectionError("MT5 unavailable")
        ),
    )

    out = mt5_connection_error(gateway)

    assert out is not None
    assert out["success"] is False
    assert out["error"] == "MT5 unavailable"
    assert out["error_code"] == "mt5_connection_error"
    assert out["operation"] == "mt5_ensure_connection"
    assert isinstance(out.get("request_id"), str)
    assert out["request_id"]


def test_trading_connection_error_returns_stage1_envelope():
    gateway = create_trading_gateway(
        adapter=SimpleNamespace(),
        ensure_connection_impl=lambda: (_ for _ in ()).throw(
            MT5ConnectionError("MT5 unavailable")
        ),
    )

    out = trading_connection_error(gateway)

    assert out is not None
    assert out["success"] is False
    assert out["error"] == "MT5 unavailable"
    assert out["error_code"] == "mt5_connection_error"
    assert out["operation"] == "trading"
    assert isinstance(out.get("request_id"), str)
    assert out["request_id"]


def test_trading_gateway_always_exposes_retcode_and_preflight_helpers():
    adapter = SimpleNamespace(
        TRADE_RETCODE_DONE=10009,
        account_info=lambda: SimpleNamespace(
            trade_allowed=True,
            trade_expert=True,
            trade_mode=2,
        ),
        terminal_info=lambda: SimpleNamespace(
            trade_allowed=True,
            tradeapi_disabled=False,
            connected=True,
        ),
    )
    gateway = create_trading_gateway(
        adapter=adapter,
        ensure_connection_impl=lambda: None,
    )

    assert gateway.retcode_name(10009) == "TRADE_RETCODE_DONE"
    preflight = gateway.build_trade_preflight()
    assert preflight["execution_ready"] is True
    assert preflight["execution_ready_strict"] is True


def test_mt5_gateway_exposes_explicit_adapter_methods():
    calls = []

    class Adapter:
        ORDER_TYPE_BUY = 0

        def symbol_info(self, symbol):
            calls.append(("symbol_info", symbol))
            return {"symbol": symbol}

        def positions_get(self, **kwargs):
            calls.append(("positions_get", kwargs))
            return []

    gateway = create_mt5_gateway(
        adapter=Adapter(),
        ensure_connection_impl=lambda: None,
    )

    assert gateway.symbol_info("EURUSD") == {"symbol": "EURUSD"}
    assert gateway.ORDER_TYPE_BUY == 0
    assert gateway.positions_get(symbol="EURUSD") == []
    assert calls == [
        ("symbol_info", "EURUSD"),
        ("positions_get", {"symbol": "EURUSD"}),
    ]


def test_the_gateway_passes_on_every_constant():
    gateway = create_mt5_gateway(adapter=SimpleNamespace(**mt5_constants(), secret=1), ensure_connection_impl=lambda: None)

    assert gateway.ORDER_STATE_CANCELED == 2
    for name in ("ORDER_STATE_CANCELLED", "secret"):
        with pytest.raises(AttributeError):
            getattr(gateway, name)


def test_every_constant_in_the_source_exists_in_metatrader():
    """Callers use getattr with a default, so nobody would notice a wrong name."""
    known = mt5_constants()
    groups = "|".join({name.split("_")[0] for name in known if "_" in name})
    used = set()
    for path in Path(mtdata.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = node.attr if isinstance(node, ast.Attribute) else getattr(node, "value", None)
            if isinstance(name, str) and re.fullmatch(rf"(?:{groups})_[A-Z0-9_]*[A-Z0-9]", name):
                used.add(name)

    # The British spelling is only compared with texts.
    assert len(used) > 40 and used - set(known) == {"ORDER_STATE_CANCELLED"}


def test_the_flags_of_ticks_have_the_numbers_of_metatrader():
    known = {name: value for name, value in mt5_constants().items() if name.startswith("TICK_FLAG_")}
    assert {f"TICK_FLAG_{flag.name}": int(flag) for flag in TickFlag} == known
